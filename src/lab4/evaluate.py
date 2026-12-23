import hashlib
import time
import threading
from pathlib import Path

import mlflow
import numpy as np
import psutil
import pandas as pd
import torch
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.lab3_model import WineMLP
from src.lab4.config import load_config
from src.lab4.validator import WineValidator


def split_indices(cfg):
    """Read only target labels for stratification; feature columns stay on disk."""
    y = pd.read_csv(cfg.data.path, usecols=[cfg.data.target_column])[
        cfg.data.target_column
    ].to_numpy(dtype=np.int64)
    indices = np.arange(len(y))
    trainval, test = train_test_split(
        indices,
        test_size=cfg.data.test_size,
        stratify=y,
        random_state=cfg.data.random_state,
    )
    train, _val = train_test_split(
        trainval,
        test_size=cfg.data.validation_size,
        stratify=y[trainval],
        random_state=cfg.data.random_state,
    )
    return train, test


def iter_csv_rows(path, target, indices, chunk_size):
    """Yield selected rows from CSV chunks; never read all feature rows."""
    selected = set(map(int, indices))
    offset = 0
    for frame in pd.read_csv(path, chunksize=chunk_size):
        row_ids = np.arange(offset, offset + len(frame))
        mask = np.isin(row_ids, list(selected))
        if mask.any():
            part = frame.loc[mask]
            yield (
                part.drop(columns=[target]).to_numpy(dtype=np.float64),
                part[target].to_numpy(dtype=np.int64),
            )
        offset += len(frame)


def load_rows(path, target, indices, chunk_size):
    xs, ys = [], []
    for X, y in iter_csv_rows(path, target, indices, chunk_size):
        xs.append(X)
        ys.append(y)
    if not xs:
        raise ValueError("No selected rows found in CSV")
    return np.concatenate(xs), np.concatenate(ys)


def fit_scaler_streaming(cfg, train_indices):
    scaler = StandardScaler()
    seen = 0
    for X, _ in iter_csv_rows(
        cfg.data.path,
        cfg.data.target_column,
        train_indices,
        cfg.validator.chunk_size,
    ):
        scaler.partial_fit(X)
        seen += len(X)
    if not seen:
        raise ValueError("Training split is empty")
    return scaler


def iter_scaled_training_chunks(cfg, train_indices, scaler):
    for X, y in iter_csv_rows(
        cfg.data.path,
        cfg.data.target_column,
        train_indices,
        cfg.validator.chunk_size,
    ):
        yield scaler.transform(X), y


def load_lab3_model(path, device):
    if not Path(path).exists():
        raise FileNotFoundError(f"Checkpoint {path} not found. Run Lab 3 first.")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    arch = checkpoint.get("architecture", {})
    model = WineMLP(
        arch.get("input_size", 13),
        tuple(arch.get("hidden_sizes", [64, 32])),
        arch.get("dropout", 0.2),
        arch.get("n_classes", 3),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def predict(model, X, device):
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32, device=device))
        prob = torch.softmax(logits, dim=1).cpu().numpy()
    return prob.argmax(axis=1), prob


def make_ood_sets(X, rng, shift, outlier_scale):
    shifted = X + shift
    outliers = X.copy()
    cols = rng.choice(X.shape[1], size=max(1, X.shape[1] // 3), replace=False)
    outliers[:, cols] += outlier_scale
    return shifted, outliers


def binary_metrics(y_ood, rejected, score):
    y_ood = np.asarray(y_ood, dtype=int)
    rejected = np.asarray(rejected, dtype=int)
    return {
        "rejection_precision": float(precision_score(y_ood, rejected, zero_division=0)),
        "rejection_recall": float(recall_score(y_ood, rejected, zero_division=0)),
        "false_rejection_rate": float(np.mean(rejected[y_ood == 0])),
        "roc_auc": float(roc_auc_score(y_ood, score)),
    }


def run(mode, cfg, checkpoint, train_indices, test_indices):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    process = psutil.Process()
    rss_start = process.memory_info().rss
    peak_rss = [rss_start]
    stop_monitor = threading.Event()

    def sample_rss():
        while not stop_monitor.is_set():
            try:
                peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
            except psutil.Error:
                pass
            stop_monitor.wait(0.01)

    monitor = threading.Thread(target=sample_rss, daemon=True)
    monitor.start()
    scaler = fit_scaler_streaming(cfg, train_indices)
    Xtest_raw, ytest = load_rows(
        cfg.data.path,
        cfg.data.target_column,
        test_indices,
        cfg.validator.chunk_size,
    )
    Xtest = scaler.transform(Xtest_raw)
    if mode == "full":
        Xtrain_raw, ytrain = load_rows(
            cfg.data.path,
            cfg.data.target_column,
            train_indices,
            cfg.validator.chunk_size,
        )
        Xtrain = scaler.transform(Xtrain_raw)
        validator = WineValidator(
            cfg.validator.confidence_threshold,
            cfg.validator.distance_percentile,
            cfg.validator.covariance_regularization,
        ).fit(Xtrain, ytrain)
        train_materialized = len(ytrain)
    elif mode == "chunk":
        validator = WineValidator(
            cfg.validator.confidence_threshold,
            cfg.validator.distance_percentile,
            cfg.validator.covariance_regularization,
        ).fit_chunks(lambda: iter_scaled_training_chunks(cfg, train_indices, scaler))
        train_materialized = 0
    else:
        raise ValueError("mode must be full or chunk")

    model = load_lab3_model(checkpoint, device)
    pred, probs = predict(model, Xtest, device)
    clean = validator.score_samples(Xtest, pred, probs)
    rng = np.random.default_rng(42)
    Xshift, Xoutlier = make_ood_sets(
        Xtest, rng, cfg.validator.ood_shift, cfg.validator.outlier_scale
    )
    pshift, probshift = predict(model, Xshift, device)
    pout, probout = predict(model, Xoutlier, device)
    shift_result = validator.score_samples(Xshift, pshift, probshift)
    out_result = validator.score_samples(Xoutlier, pout, probout)
    y_binary = np.concatenate(
        [np.zeros(len(Xtest)), np.ones(len(Xshift)), np.ones(len(Xoutlier))]
    )
    rejected = np.concatenate(
        [clean["rejected"], shift_result["rejected"], out_result["rejected"]]
    )
    score = np.concatenate(
        [clean["ood_score"], shift_result["ood_score"], out_result["ood_score"]]
    )
    metrics = binary_metrics(y_binary, rejected, score)
    stop_monitor.set()
    monitor.join()
    metrics.update(
        {
            "peak_rss_delta_mb": max(0.0, (peak_rss[0] - rss_start) / 1024**2),
            "clean_accuracy": float(np.mean(pred == ytest)),
            "clean_false_rejection_rate": float(np.mean(clean["rejected"])),
            "shift_rejection_rate": float(np.mean(shift_result["rejected"])),
            "outlier_rejection_rate": float(np.mean(out_result["rejected"])),
            "elapsed_sec": time.perf_counter() - started,
            "train_feature_rows_materialized": train_materialized,
        }
    )
    negative_controls = {
        "clean": {"expected": "accept", "rejected": clean["rejected"].tolist()},
        "shift": {"expected": "reject", "rejected": shift_result["rejected"].tolist()},
        "outlier": {"expected": "reject", "rejected": out_result["rejected"].tolist()},
    }
    return validator, metrics, negative_controls


def main():
    cfg = load_config()
    checkpoint = "reports/lab3/dl_model_full.pt"
    output = Path("reports/LAB4")
    output.mkdir(parents=True, exist_ok=True)
    train_idx, test_idx = split_indices(cfg)
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    rows, validators, run_ids, controls = [], [], [], []
    for mode in ("full", "chunk"):
        validator, metrics, negative_controls = run(
            mode, cfg, checkpoint, train_idx, test_idx
        )
        validators.append(validator)
        controls.append(negative_controls)
        with mlflow.start_run(run_name=f"validator_{mode}") as active:
            mlflow.log_params(
                {
                    "variant": cfg.variant,
                    "mode": mode,
                    "confidence_threshold": cfg.validator.confidence_threshold,
                    "distance_percentile": cfg.validator.distance_percentile,
                    "covariance_regularization": cfg.validator.covariance_regularization,
                    "chunk_size": cfg.validator.chunk_size,
                    "train_feature_rows_materialized": metrics[
                        "train_feature_rows_materialized"
                    ],
                }
            )
            mlflow.log_metrics(
                {
                    k: v
                    for k, v in metrics.items()
                    if isinstance(v, (int, float)) and np.isfinite(v)
                }
            )
            run_ids.append(active.info.run_id)
        rows.append({"mode": mode, **metrics, "run_id": run_ids[-1]})

    pd.DataFrame(rows).to_csv(output / "validator_metrics.csv", index=False)
    max_diff = 0.0
    for cls in validators[0].classes_:
        a, b = validators[0].stats_[cls], validators[1].stats_[cls]
        max_diff = max(
            max_diff,
            float(np.max(np.abs(a.mean - b.mean))),
            float(np.max(np.abs(a.covariance_inverse - b.covariance_inverse))),
            abs(a.threshold - b.threshold),
        )
    pd.DataFrame(
        [
            {
                "mode": row["mode"],
                "elapsed_sec": row["elapsed_sec"],
                "peak_rss_delta_mb": row["peak_rss_delta_mb"],
                "train_feature_rows_materialized": row[
                    "train_feature_rows_materialized"
                ],
                "full_vs_chunk_max_abs_diff": max_diff,
                "tolerance": 1e-6,
                "match": max_diff <= 1e-6,
            }
            for row in rows
        ]
    ).to_csv(output / "memory_compare.csv", index=False)

    params_path = output / "validator_params.npz"
    np.savez_compressed(
        params_path,
        classes=validators[0].classes_,
        means=np.stack([validators[0].stats_[c].mean for c in validators[0].classes_]),
        inverse_covariances=np.stack(
            [validators[0].stats_[c].covariance_inverse for c in validators[0].classes_]
        ),
        thresholds=np.array(
            [validators[0].stats_[c].threshold for c in validators[0].classes_]
        ),
        confidence_threshold=cfg.validator.confidence_threshold,
        distance_percentile=cfg.validator.distance_percentile,
        covariance_regularization=cfg.validator.covariance_regularization,
    )
    digest = hashlib.sha256(params_path.read_bytes()).hexdigest()
    (output / "validator_params.sha256").write_text(digest + "\n", encoding="utf-8")
    with (output / "validator_negative.log").open("w", encoding="utf-8") as stream:
        stream.write("mode,case,index,expected,actual,verdict\n")
        for mode, mode_controls in zip(("full", "chunk"), controls):
            for case_name, control in mode_controls.items():
                for index, rejected in enumerate(control["rejected"]):
                    actual = "reject" if rejected else "accept"
                    passed = actual == control["expected"]
                    stream.write(
                        f"{mode},{case_name},{index},{control['expected']},"
                        f"{actual},{'PASS' if passed else 'FAIL'}\n"
                    )
        stream.write(f"\nFull/chunk parameter max difference: {max_diff:.12g}\n")
        stream.write(f"PASS chunk/full equality: {max_diff <= 1e-6}\n")
        stream.write(
            f"Chunk training feature rows materialized: "
            f"{rows[1]['train_feature_rows_materialized']}\n"
        )
        stream.write(f"Parameters SHA256: {digest}\n")

    clean_false_limit = 0.10
    ood_recall_minimum = 0.90
    clean_pass = rows[0]["clean_false_rejection_rate"] <= clean_false_limit
    ood_pass = rows[0]["rejection_recall"] >= ood_recall_minimum
    report = f"""# Lab 4 — Wine Model Validator

## Method
- Split is stratified using only the target column; feature rows are streamed from CSV.
- StandardScaler is fitted with `partial_fit` on training chunks only.
- Full mode materializes the training feature matrix; chunk mode performs two CSV passes, retains sufficient statistics, one chunk and a bounded distance reservoir (4096 values per class).
- Reject if confidence is below `{cfg.validator.confidence_threshold}` or predicted-class Mahalanobis distance exceeds the training percentile `{cfg.validator.distance_percentile}`.
- Chunk size: `{cfg.validator.chunk_size}` rows.

## Results

{pd.DataFrame(rows).drop(columns=["run_id"], errors="ignore").to_string(index=False)}

## Declared acceptance criteria
- Clean false rejection rate <= `{clean_false_limit:.2f}`: `{"PASS" if clean_pass else "FAIL"}`.
- OOD rejection recall >= `{ood_recall_minimum:.2f}`: `{"PASS" if ood_pass else "FAIL"}`.
- Shift rejection rate: `{rows[0]["shift_rejection_rate"]:.4f}`.
- Extreme-value rejection rate: `{rows[0]["outlier_rejection_rate"]:.4f}`.
- Every injected shift/outlier sample is expected to be rejected; per-row expected and actual verdicts are in `validator_negative.log`.

Full-vs-chunk maximum absolute parameter difference: `{max_diff:.12g}` (tolerance 1e-6).
Chunk mode training feature rows materialized simultaneously: `{rows[1]["train_feature_rows_materialized"]}`.
Validator parameters SHA-256: `{digest}`.

## MLflow
- Full run: `{run_ids[0]}`
- Chunk run: `{run_ids[1]}`

## Artifacts
`validator_metrics.csv`, `memory_compare.csv`, `validator_params.npz`, `validator_params.sha256`, `validator_negative.log`.
"""
    (output / "lab4_report.md").write_text(report, encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Parameter parity max diff: {max_diff:.3g}")
    print(f"Artifacts saved to {output}")


if __name__ == "__main__":
    main()
