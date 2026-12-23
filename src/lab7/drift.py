from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.datasets import load_wine

FEATURES = list(load_wine().feature_names)


def reference_frame() -> pd.DataFrame:
    bunch = load_wine(as_frame=True)
    frame = bunch.data.copy()
    frame.columns = FEATURES
    return frame


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(reference, bins=edges)[0].astype(float)
    cur_counts = np.histogram(current, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def window_metrics(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = 0.20,
    ks_pvalue: float = 0.05,
) -> dict[str, Any]:
    rows = []
    for column in FEATURES:
        ref = reference[column].to_numpy(dtype=float)
        cur = current[column].to_numpy(dtype=float)
        statistic, pvalue = ks_2samp(ref, cur)
        value_psi = psi(ref, cur)
        rows.append(
            {
                "feature": column,
                "psi": value_psi,
                "ks_statistic": float(statistic),
                "ks_pvalue": float(pvalue),
                "drift_detected": bool(value_psi >= threshold or pvalue < ks_pvalue),
            }
        )
    drifted_count = sum(x["drift_detected"] for x in rows)
    # Multiple-testing guard: require at least 6 of 13 features to signal.
    # This avoids one-off KS false positives on small clean windows.
    return {
        "features": rows,
        "drifted_features": drifted_count,
        "drift_detected": drifted_count >= 6,
    }


def evidently_report(
    reference: pd.DataFrame, current: pd.DataFrame, output_path: Path
) -> str:
    """Create an Evidently DataDriftPreset HTML report; fail loudly if unavailable."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report([DataDriftPreset()])
    result = report.run(
        reference_data=reference[FEATURES], current_data=current[FEATURES]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(output_path))
    return str(output_path)


def write_metrics(rows: list[dict], csv_path: Path, json_path: Path) -> None:
    frame = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
