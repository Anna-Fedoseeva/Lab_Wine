from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from src.lab5.config import GeneratorConfig
from src.lab5.generator import generate
from src.lab7.config import Lab7Config
from src.lab7.drift import (
    FEATURES,
    evidently_report,
    reference_frame,
    window_metrics,
    write_metrics,
)

ROOT = Path(__file__).resolve().parents[2]


def _generator_config(seed: int, mean_shift: float) -> GeneratorConfig:
    return GeneratorConfig(
        mode="similar",
        n_samples=400,
        seed=seed,
        chunk_size=100,
        mean_shift=mean_shift,
        class_proportions=[0.33, 0.34, 0.33],
        label_flip_rate=0.0,
        output_path="data/synthetic/lab7_stream.csv",
        noise_scale=0.03,
        psi_bins=10,
    )


def run() -> list[dict]:
    raw = yaml.safe_load((ROOT / "configs/lab7.yaml").read_text(encoding="utf-8"))
    cfg = Lab7Config.model_validate(raw)
    reference = reference_frame()
    clean = generate(_generator_config(cfg.seed, 0.0)).drop(columns="target")
    shifted = generate(_generator_config(cfg.seed + 1, 0.75)).drop(columns="target")
    stream = pd.concat([clean, shifted], ignore_index=True)
    drift_start = len(clean)

    window_rows: list[dict] = []
    feature_rows: list[dict] = []
    first_detection: int | None = None
    evidently_created = False

    for window_id, start in enumerate(
        range(0, len(stream) - cfg.window_size + 1, cfg.window_step)
    ):
        end = start + cfg.window_size
        current = stream.iloc[start:end][FEATURES].reset_index(drop=True)
        result = window_metrics(
            reference, current, cfg.drift_psi_threshold, cfg.drift_ks_pvalue
        )
        injected = start >= drift_start
        detected = bool(result["drift_detected"])
        scenario = (
            "drift"
            if start >= drift_start
            else "transition"
            if end > drift_start
            else "clean"
        )
        if injected and detected and first_detection is None:
            first_detection = window_id

        window_rows.append(
            {
                "window_id": window_id,
                "start_row": start,
                "end_row": end,
                "window_size": cfg.window_size,
                "window_step": cfg.window_step,
                "scenario": scenario,
                "injected_drift": injected,
                "drift_detected": detected,
                "drifted_features": result["drifted_features"],
                "max_psi": max(item["psi"] for item in result["features"]),
                "min_ks_pvalue": min(item["ks_pvalue"] for item in result["features"]),
            }
        )
        for item in result["features"]:
            feature_rows.append(
                {
                    "window_id": window_id,
                    "start_row": start,
                    "scenario": scenario,
                    "injected_drift": injected,
                    **item,
                }
            )

        if injected and detected and not evidently_created:
            output_html = ROOT / cfg.output_dir / "evidently_drift_report.html"
            try:
                evidently_report(reference, current, output_html)
                evidently_created = True
            except ImportError as exc:
                output_note = (
                    ROOT / cfg.output_dir / "evidently_dependency_required.txt"
                )
                output_note.write_text(
                    "Evidently не установлен в среде выполнения. Выполните:\n"
                    "python -m pip install -r requirements-lab7.txt\n"
                    f"Причина: {exc}\n",
                    encoding="utf-8",
                )

    output_dir = ROOT / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(
        feature_rows,
        output_dir / "drift_metrics.csv",
        output_dir / "drift_metrics.json",
    )
    pd.DataFrame(window_rows).to_csv(output_dir / "drift_windows.csv", index=False)

    clean_windows = [row for row in window_rows if row["scenario"] == "clean"]
    false_alerts = sum(bool(row["drift_detected"]) for row in clean_windows)
    detection = None
    if first_detection is not None:
        detected_row = next(
            row for row in window_rows if row["window_id"] == first_detection
        )
        detection = {
            "window_id": first_detection,
            "windows_after_drift_start": sum(
                1
                for row in window_rows
                if row["scenario"] in {"transition", "drift"}
                and row["window_id"] < first_detection
            ),
            "delay_rows_from_drift_start": detected_row["start_row"] - drift_start,
        }

    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "reference_rows": len(reference),
        "window_size": cfg.window_size,
        "window_step": cfg.window_step,
        "features": FEATURES,
        "psi_threshold": cfg.drift_psi_threshold,
        "ks_pvalue_threshold": cfg.drift_ks_pvalue,
        "feature_consensus_minimum": 6,
        "clean_windows": len(clean_windows),
        "false_alerts_clean": false_alerts,
        "drift_detection": detection,
        "evidently_report": (
            "evidently_drift_report.html" if evidently_created else None
        ),
    }
    (output_dir / "drift_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return window_rows


if __name__ == "__main__":
    run()
