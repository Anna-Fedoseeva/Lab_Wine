from __future__ import annotations

import os
from typing import Any

import joblib
import pandas as pd

from src.lab6.registry import registry
from src.lab6.schemas import WineFeatures


def available_workers(requested: int | None = None) -> int:
    cores = max(1, os.cpu_count() or 1)
    return min(requested or cores, cores)


def _predict_chunk(model: Any, rows: list[dict[str, float]]) -> list[int]:
    return [int(value) for value in model.predict(pd.DataFrame(rows))]


def predict_batch(items: list[WineFeatures], n_jobs: int | None = None) -> list[int]:
    if not items:
        return []
    model, _, _ = registry.snapshot()
    rows = [item.as_model_row() for item in items]
    workers = available_workers(n_jobs)
    # Split into contiguous batches so sklearn vectorizes work inside each worker.
    chunks = [rows[i::workers] for i in range(workers) if rows[i::workers]]
    try:
        predictions = joblib.Parallel(n_jobs=workers, prefer="threads")(
            joblib.delayed(_predict_chunk)(model, chunk) for chunk in chunks
        )
        return [prediction for chunk in predictions for prediction in chunk]
    except Exception:
        # A failed worker must not take the API down: retry the complete batch
        # synchronously with the same immutable model snapshot.
        return _predict_chunk(model, rows)
