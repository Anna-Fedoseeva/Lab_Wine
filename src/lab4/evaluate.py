import hashlib
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.lab3_model import WineMLP
from src.lab4.config import load_config
from src.lab4.validator import WineValidator


def split_and_scale(cfg):
    df = pd.read_csv(cfg.data.path)
    X = df.drop(columns=[cfg.data.target_column]).to_numpy(dtype=np.float32)
    y = df[cfg.data.target_column].to_numpy(dtype=np.int64)
    idx = np.arange(len(y))
    trainval, test = train_test_split(
        idx,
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
    scaler = StandardScaler().fit(X[train])
    return (
        scaler.transform(X[train]),
        y[train],
        scaler.transform(X[test]),
        y[test],
        scaler,
    )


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


def chunks_from_arrays(X, y, chunk_size):
    return [
        (X[i : i + chunk_size], y[i : i + chunk_size])
        for i in range(0, len(y), chunk_size)
    ]


def make_ood_sets(X, rng, shift, outlier_scale):
    # Deterministic controls: feature shift, extreme outliers, and shuffled labels.
    shifted = X + shift
    outliers = X.copy()
    rows = rng.choice(len(X), size=max(1, len(X) // 5), replace=False)
    cols = rng.choice(X.shape[1], size=max(1, X.shape[1] // 3), replace=False)
    outliers[np.ix_(rows, cols)] += outlier_scale
    return shifted, outliers


def binary_metrics(y_ood, rejected, score):
    y_ood = np.asarray(y_ood, dtype=int)
    rejected = np.asarray(rejected, dtype=int)
    precision = precision_score(y_ood, rejected, zero_division=0)
    recall = recall_score(y_ood, rejected, zero_division=0)
    auc = roc_auc_score(y_ood, score) if len(np.unique(y_ood)) > 1 else float("nan")
    return {
        "rejection_precision": float(precision),
        "rejection_recall": float(recall),
        "false_rejection_rate": float(np.mean(rejected[y_ood == 0]))
        if np.any(y_ood == 0)
        else float("nan"),
        "roc_auc": float(auc),
    }


def run(mode, cfg, checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtrain, ytrain, Xtest, ytest, scaler = split_and_scale(cfg)
    if mode == "full":
        validator = WineValidator(
            cfg.validator.confidence_threshold,
            cfg.validator.distance_percentile,
            cfg.validator.covariance_regularization,
        ).fit(Xtrain, ytrain)
    elif mode == "chunk":
        validator = WineValidator(
            cfg.validator.confidence_threshold,
            cfg.validator.distance_percentile,
            cfg.validator.covariance_regularization,
        )
        chunks = chunks_from_arrays(Xtrain, ytrain, cfg.validator.chunk_size)
        validator.fit_chunks(iter(chunks))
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
    metrics["clean_accuracy"] = float(np.mean(pred == ytest))
    metrics["clean_false_rejection_rate"] = float(np.mean(clean["rejected"]))
    metrics["shift_rejection_rate"] = float(np.mean(shift_result["rejected"]))
    metrics["outlier_rejection_rate"] = float(np.mean(out_result["rejected"]))
    return validator, metrics, clean, ytest, pred


def main():
    cfg = load_config()
    checkpoint = "reports/lab3/dl_model_full.pt"
    output = Path("reports/LAB4")
    output.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    rows = []
    validators = []
    for mode in ("full", "chunk"):
        validator, metrics, clean, y, pred = run(mode, cfg, checkpoint)
        validators.append(validator)
        row = {"mode": mode, **metrics}
        rows.append(row)
        with mlflow.start_run(run_name=f"validator_{mode}"):
            mlflow.log_params(
                {
                    "variant": cfg.variant,
                    "mode": mode,
                    "confidence_threshold": cfg.validator.confidence_threshold,
                    "distance_percentile": cfg.validator.distance_percentile,
                    "covariance_regularization": cfg.validator.covariance_regularization,
                    "chunk_size": cfg.validator.chunk_size,
                }
            )
            mlflow.log_metrics(metrics)
    pd.DataFrame(rows).to_csv(output / "validator_metrics.csv", index=False)
    # Compare statistical parameters between modes.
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
                "full_vs_chunk_max_abs_diff": max_diff,
                "tolerance": 1e-6,
                "match": max_diff <= 1e-6,
            }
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
    with (output / "validator_negative.log").open("w", encoding="utf-8") as f:
        f.write(f"Full/chunk parameter max difference: {max_diff:.12g}\n")
        f.write(f"PASS chunk/full equality: {max_diff <= 1e-6}\n")
        f.write(
            f"Clean false rejection (full): {rows[0]['clean_false_rejection_rate']:.4f}\n"
        )
        f.write(f"Shift rejection (full): {rows[0]['shift_rejection_rate']:.4f}\n")
        f.write(f"Outlier rejection (full): {rows[0]['outlier_rejection_rate']:.4f}\n")
        f.write(f"Parameters SHA256: {digest}\n")
    report = f"""# Lab 4 — Wine Model Validator\n\n## Goal\nAssess applicability of inputs and prediction reliability using a class-conditional Mahalanobis distance and model confidence gate.\n\n## Method\n- Training-only standardized features are used to calculate per-class means and regularized covariance matrices.\n- Reject if maximum model confidence is below `{cfg.validator.confidence_threshold}` or class Mahalanobis distance exceeds the training percentile threshold (`{cfg.validator.distance_percentile}`).\n- Full mode uses all training rows; chunk mode uses streaming sufficient statistics and a second pass for thresholds.\n- Negative controls: shifted features and injected extreme feature values.\n\n## Results\n\n{pd.DataFrame(rows).to_string(index=False)}\n\nFull-vs-chunk maximum absolute difference: `{max_diff:.12g}` (tolerance 1e-6).\n\nValidator parameters SHA-256: `{digest}`.\n\n## Artifacts\n`validator_metrics.csv`, `memory_compare.csv`, `validator_params.npz`, `validator_params.sha256`, `validator_negative.log`.\n"""
    (output / "lab4_report.md").write_text(report, encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Parameter parity max diff: {max_diff:.3g}")
    print(f"Artifacts saved to {output}")


if __name__ == "__main__":
    main()
