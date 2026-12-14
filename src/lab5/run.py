from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.lab5.config import load_config
from src.lab5.generator import load_reference, write_generated_chunks
from src.lab5.metrics import compare_distributions


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 5 Wine generator")
    parser.add_argument("--config", default="configs/lab5.yaml")
    parser.add_argument("--mode", choices=["similar", "random"], default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    selected_mode = args.mode or cfg.generator.mode
    reference_X, reference_y = load_reference()
    reference = reference_X.copy()
    reference["target"] = reference_y

    all_metrics = []
    mode_outputs = {}
    for mode in ("similar", "random"):
        mode_cfg = cfg.generator.model_copy(
            update={"mode": mode, "output_path": f"data/synthetic/wine_{mode}.csv"}
        )
        output = write_generated_chunks(mode_cfg)
        generated = pd.concat(
            pd.read_csv(output, chunksize=mode_cfg.chunk_size),
            ignore_index=True,
        )
        mode_metrics = compare_distributions(reference, generated, mode_cfg.psi_bins)
        mode_metrics.insert(0, "mode", mode)
        all_metrics.append(mode_metrics)
        mode_outputs[mode] = {
            "path": str(output),
            "sha256": sha256(output),
        }

    # The selected output is also copied to the conventional path consumed by
    # later labs; the comparison CSV always contains both generation modes.
    selected_source = Path(mode_outputs[selected_mode]["path"])
    selected_output = Path(cfg.generator.output_path)
    selected_output.parent.mkdir(parents=True, exist_ok=True)
    if selected_source.resolve() != selected_output.resolve():
        selected_output.write_bytes(selected_source.read_bytes())

    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics_path = Path("reports/LAB5/synthetic_metrics.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)

    test_process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/lab5",
            "--cov=src.lab5.generator",
            "--cov-report=term-missing",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    test_log = test_process.stdout
    if test_process.returncode != 0:
        test_log += test_process.stderr
    Path("reports/LAB5/generator_tests.log").write_text(test_log, encoding="utf-8")
    print(test_log)
    if test_process.returncode != 0:
        raise SystemExit(f"Lab 5 tests failed with exit code {test_process.returncode}")
    coverage_match = re.search(r"src/lab5/generator.py\s+\d+\s+\d+\s+(\d+)%", test_log)
    passed_match = re.search(r"(\d+) passed", test_log)
    coverage_percent = int(coverage_match.group(1)) if coverage_match else 0
    tests_passed = int(passed_match.group(1)) if passed_match else 0
    commit_result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    commit_hash = (
        commit_result.stdout.strip() if commit_result.returncode == 0 else "unknown"
    )
    raw_data_path = Path("data/raw/wine.csv")
    raw_data_hash = (
        sha256(raw_data_path) if raw_data_path.exists() else "sklearn.load_wine"
    )

    config_payload = {
        "variant": cfg.variant,
        "selected_mode": selected_mode,
        "generator": cfg.generator.model_copy(
            update={"mode": selected_mode, "output_path": str(selected_output)}
        ).model_dump(),
        "selected_output_path": str(selected_output),
        "selected_output_sha256": sha256(selected_output),
        "mode_outputs": mode_outputs,
    }
    Path("reports/LAB5/generator_config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    feature_names = list(reference_X.columns)
    verdicts = {}
    for mode in ("similar", "random"):
        part = metrics[
            (metrics["mode"] == mode) & metrics["feature"].isin(feature_names)
        ]
        if mode == "similar":
            score = float(((part.psi <= 0.1) | (part.ks_statistic <= 0.1)).mean())
            passed = score >= 0.8
            verdicts[mode] = {
                "share": score,
                "passed": bool(passed),
                "criterion": "PSI <= 0.1 or KS <= 0.1 for at least 80% of features",
            }
        else:
            score = float((part.psi >= 0.2).mean())
            passed = score >= 0.5
            verdicts[mode] = {
                "share": score,
                "passed": bool(passed),
                "criterion": "PSI >= 0.2 for at least 50% of features",
            }

    report = f"""# Лабораторная работа №5 — управляемый генератор синтетических данных

## Паспорт
- Вариант: `{cfg.variant}`
- Работа: 5
- Дата: `{dt.date.today().isoformat()}`
- Автор: Федосеева Анна
- Git HEAD до коммита ЛР5: `{commit_hash}`
- SHA-256 исходного `data/raw/wine.csv`: `{raw_data_hash}`
- Источник: Wine, `sklearn.datasets.load_wine`
- Выбранный режим для последующих лабораторных: `{selected_mode}`
- Объём одной генерации: `{cfg.generator.n_samples}`
- Seed: `{cfg.generator.seed}`
- Размер чанка записи: `{cfg.generator.chunk_size}`
- SHA-256 выбранного CSV: `{config_payload["selected_output_sha256"]}`

## Сравнение режимов
Метрики PSI и KS по 13 признакам, а также отличия долей классов сохранены в `synthetic_metrics.csv`.

| Режим | Проверяемый критерий | Доля признаков | Вердикт |
|---|---|---:|---|
| similar | PSI <= 0.1 или KS <= 0.1 минимум для 80% признаков | {verdicts["similar"]["share"]:.3f} | {"PASS" if verdicts["similar"]["passed"] else "CHECK"} |
| random | PSI >= 0.2 минимум для 50% признаков | {verdicts["random"]["share"]:.3f} | {"PASS" if verdicts["random"]["passed"] else "CHECK"} |

## Воспроизводимость
SHA-256 для `similar`: `{mode_outputs["similar"]["sha256"]}`.
SHA-256 для `random`: `{mode_outputs["random"]["sha256"]}`.
Повторная генерация с тем же seed и конфигурацией должна давать тот же хеш.

## Тестирование и покрытие

| Модуль | Покрытие | Требование | Вердикт |
|---|---:|---:|---|
| `src/lab5/generator.py` | {coverage_percent}% | не менее 80% | {"PASS" if coverage_percent >= 80 else "FAIL"} |

Успешно пройдено тестов: `{tests_passed}`. Полный вывод pytest-cov сохранён в `generator_tests.log`.
Проверяются схема, диапазоны, дрейф средних, доли классов, переворот меток, воспроизводимость, отличие режимов и потоковая запись.

## Ограничения
Режим `similar` использует стратифицированный bootstrap исходных наблюдений с небольшим гауссовым шумом. Это сохраняет эмпирические свойства небольшого Wine-датасета, но не создаёт независимую новую популяцию.
Режим `random` генерирует признаки независимо и равномерно в диапазонах исходного набора.
"""
    Path("reports/LAB5/lab5_report.md").write_text(report, encoding="utf-8")
    print(f"Selected generated dataset: {selected_output}")
    print(f"SHA-256: {config_payload['selected_output_sha256']}")
    print(metrics.to_string(index=False))
    print("Report: reports/LAB5/lab5_report.md")


if __name__ == "__main__":
    main()
