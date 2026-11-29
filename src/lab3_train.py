import hashlib
import os
import random
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.lab3_config import load_lab3_config
from src.lab3_data import (
    CSVStreamingDataset,
    FullDataset,
    fit_scaler_streaming,
    load_selected,
    split_indices,
)
from src.lab3_model import WineMLP, parameter_count


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def bootstrap_ci(y_true, y_pred, metric_fn, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    scores = []
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    for _ in range(n):
        ix = rng.integers(0, len(y_true), len(y_true))
        scores.append(metric_fn(y_true[ix], y_pred[ix]))
    return np.quantile(scores, [0.025, 0.975]).tolist()


def metric_functions():
    return {
        "accuracy": accuracy_score,
        "macro_f1": lambda a, b: f1_score(a, b, average="macro"),
        "balanced_accuracy": balanced_accuracy_score,
    }


def calculate_metrics(y, pred, cfg):
    result = {}
    for name, fn in metric_functions().items():
        low, high = bootstrap_ci(
            y, pred, fn, cfg.training.bootstrap_iterations, cfg.training.random_seed
        )
        result[name] = float(fn(y, pred))
        result[f"{name}_ci_lower"] = float(low)
        result[f"{name}_ci_upper"] = float(high)
    return result


def predict_logits(model, X, device):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32, device=device)).cpu().numpy()


def train_mode(mode, cfg):
    seed_everything(cfg.training.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx, val_idx, test_idx, _ = split_indices(
        cfg.data.path,
        cfg.data.target_column,
        cfg.data.test_size,
        cfg.data.validation_size,
        cfg.data.random_state,
    )
    proc = psutil.Process(os.getpid())
    rss0 = proc.memory_info().rss
    peak = [rss0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                peak[0] = max(peak[0], proc.memory_info().rss)
            except psutil.Error:
                pass
            stop.wait(0.01)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    t0 = time.perf_counter()
    scaler = fit_scaler_streaming(
        cfg.data.path, cfg.data.target_column, train_idx, cfg.training.chunk_size
    )
    Xv, yv = load_selected(
        cfg.data.path, cfg.data.target_column, val_idx, cfg.training.chunk_size
    )
    Xt, yt = load_selected(
        cfg.data.path, cfg.data.target_column, test_idx, cfg.training.chunk_size
    )
    Xv = scaler.transform(Xv).astype(np.float32)
    Xt = scaler.transform(Xt).astype(np.float32)
    if mode == "full":
        Xtr, ytr = load_selected(
            cfg.data.path, cfg.data.target_column, train_idx, cfg.training.chunk_size
        )
        dataset = FullDataset(scaler.transform(Xtr).astype(np.float32), ytr)
        loader = DataLoader(
            dataset,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(cfg.training.random_seed),
        )
    elif mode == "streaming":
        dataset = CSVStreamingDataset(
            cfg.data.path,
            cfg.data.target_column,
            train_idx,
            scaler,
            cfg.training.chunk_size,
        )
        loader = DataLoader(dataset, batch_size=cfg.training.batch_size)
    else:
        raise ValueError("mode must be 'full' or 'streaming'")

    model = WineMLP(13, cfg.model.hidden_sizes, cfg.model.dropout, 3).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.model.learning_rate,
        weight_decay=cfg.model.weight_decay,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    best = float("inf")
    best_state = None
    stale = 0
    history = []
    for epoch in range(cfg.training.epochs):
        model.train()
        batch_losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            batch_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            v_logits = model(torch.tensor(Xv, dtype=torch.float32, device=device))
            v_loss = float(
                loss_fn(
                    v_logits, torch.tensor(yv, dtype=torch.long, device=device)
                ).item()
            )
            v_pred = v_logits.argmax(1).cpu().numpy()
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(batch_losses)),
                "val_loss": v_loss,
                "val_accuracy": float(accuracy_score(yv, v_pred)),
                "val_macro_f1": float(f1_score(yv, v_pred, average="macro")),
            }
        )
        if v_loss < best - cfg.training.min_delta:
            best = v_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if stale >= cfg.training.patience:
            break
    elapsed = time.perf_counter() - t0
    stop.set()
    monitor.join()
    model.load_state_dict(best_state)
    logits_dev = predict_logits(model, Xt, device)
    pred = logits_dev.argmax(1)
    cpu_model = WineMLP(13, cfg.model.hidden_sizes, cfg.model.dropout, 3).cpu()
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    logits_cpu = predict_logits(cpu_model, Xt, torch.device("cpu"))
    parity = float(np.max(np.abs(logits_dev - logits_cpu)))
    m = calculate_metrics(yt, pred, cfg)
    m.update(
        {
            "training_time_sec": elapsed,
            "peak_rss_delta_mb": max(0, (peak[0] - rss0) / 1024**2),
            "epochs_trained": len(history),
            "parameter_count": parameter_count(model),
            "cpu_device_logits_max_abs": parity,
        }
    )
    return model, m, history, yt, pred, device


def main():
    cfg = load_lab3_config()
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    out = Path("reports/lab3")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in ("full", "streaming"):
        model, m, h, _y, _pred, device = train_mode(mode, cfg)
        hdf = pd.DataFrame(h)
        hdf.to_csv(out / f"loss_curve_{mode}.csv", index=False)
        fig, ax = plt.subplots()
        ax.plot(hdf.epoch, hdf.train_loss, label="train loss")
        ax.plot(hdf.epoch, hdf.val_loss, label="validation loss")
        ax.set(xlabel="Epoch", ylabel="Loss", title=f"Loss curve — {mode}")
        ax.legend()
        fig.tight_layout()
        png = out / f"loss_curve_{mode}.png"
        fig.savefig(png, dpi=150)
        plt.close(fig)
        ckpt = out / f"dl_model_{mode}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "architecture": {
                    "input_size": 13,
                    "hidden_sizes": cfg.model.hidden_sizes,
                    "dropout": cfg.model.dropout,
                    "n_classes": 3,
                },
                "seed": cfg.training.random_seed,
            },
            ckpt,
        )
        digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        with mlflow.start_run(run_name=f"{mode}_mode") as run:
            mlflow.log_params(
                {
                    "variant": cfg.variant,
                    "mode": mode,
                    "seed": cfg.training.random_seed,
                    "batch_size": cfg.training.batch_size,
                    "chunk_size": cfg.training.chunk_size,
                    "epochs_limit": cfg.training.epochs,
                    "patience": cfg.training.patience,
                    "architecture": "MLP 13-64-32-3",
                    "device": str(device),
                    "checkpoint_sha256": digest,
                }
            )
            mlflow.log_metrics(m)
            mlflow.log_artifact(str(ckpt))
            mlflow.log_artifact(str(out / f"loss_curve_{mode}.csv"))
            mlflow.log_artifact(str(png))
            run_id = run.info.run_id
        rows.append({"mode": mode, **m, "run_id": run_id, "checkpoint_sha256": digest})
    result = pd.DataFrame(rows)
    result.to_csv(out / "dl_metrics.csv", index=False)
    result[["mode", "training_time_sec", "peak_rss_delta_mb"]].to_csv(
        out / "memory_compare.csv", index=False
    )
    print(result.to_string(index=False))
    print("Saved outputs under reports/lab3")


if __name__ == "__main__":
    main()
