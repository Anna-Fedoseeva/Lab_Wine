from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.datasets import load_wine

from src.lab6.registry import registry
from src.lab7.config import Lab7Config
from src.lab7.parallel import available_workers, predict_batch
from src.lab6.schemas import WineFeatures

ROOT = Path(__file__).resolve().parents[2]


def _features() -> list[WineFeatures]:
    bunch = load_wine(as_frame=True)
    frame = bunch.data
    # Use valid real rows; convert to the public API schema's field names.
    result = []
    for row in frame.to_dict(orient="records"):
        result.append(
            WineFeatures.model_validate(
                {
                    "alcohol": row["alcohol"],
                    "malic_acid": row["malic_acid"],
                    "ash": row["ash"],
                    "alcalinity_of_ash": row["alcalinity_of_ash"],
                    "magnesium": row["magnesium"],
                    "total_phenols": row["total_phenols"],
                    "flavanoids": row["flavanoids"],
                    "nonflavanoid_phenols": row["nonflavanoid_phenols"],
                    "proanthocyanins": row["proanthocyanins"],
                    "color_intensity": row["color_intensity"],
                    "hue": row["hue"],
                    "od280/od315_of_diluted_wines": row["od280/od315_of_diluted_wines"],
                    "proline": row["proline"],
                }
            )
        )
    return result


def run() -> pd.DataFrame:
    config_data = yaml.safe_load(
        (ROOT / "configs/lab7.yaml").read_text(encoding="utf-8")
    )
    cfg = Lab7Config.model_validate(config_data)
    registry.bootstrap()
    data = _features() * ((cfg.benchmark_samples + 177) // 178)
    data = data[: cfg.benchmark_samples]
    workers_to_test = sorted(
        set([1, min(2, available_workers()), available_workers(cfg.max_workers)])
    )
    rows = []
    for workers in workers_to_test:
        for _ in range(cfg.warmup_runs):
            predict_batch(data, n_jobs=workers)
        for repeat in range(cfg.benchmark_repeats):
            started = time.perf_counter()
            predictions = predict_batch(data, n_jobs=workers)
            elapsed = time.perf_counter() - started
            assert len(predictions) == len(data)
            rows.append(
                {
                    "workers": workers,
                    "repeat": repeat + 1,
                    "samples": len(data),
                    "latency_sec": elapsed,
                    "latency_ms_per_item": elapsed * 1000 / len(data),
                    "throughput_rps": len(data) / elapsed,
                    "successful": len(predictions),
                    "errors": 0,
                }
            )
    frame = pd.DataFrame(rows)
    out = ROOT / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "parallel_benchmark.csv", index=False)
    summary = (
        frame.groupby("workers")
        .agg(
            median_latency_sec=("latency_sec", "median"),
            median_latency_ms_per_item=("latency_ms_per_item", "median"),
            median_throughput_rps=("throughput_rps", "median"),
            repeats=("repeat", "count"),
        )
        .reset_index()
    )
    summary.to_csv(out / "parallel_benchmark_summary.csv", index=False)
    print(summary.to_string(index=False))
    return frame


if __name__ == "__main__":
    run()
