"""Полный контрактный и нагрузочный прогон; пишет service_tests.log."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from src.lab6.service import app

VALID = {
    "alcohol": 13.2,
    "malic_acid": 2.77,
    "ash": 2.51,
    "alcalinity_of_ash": 18.5,
    "magnesium": 96,
    "total_phenols": 2.45,
    "flavanoids": 2.03,
    "nonflavanoid_phenols": 0.37,
    "proanthocyanins": 1.4,
    "color_intensity": 4.6,
    "hue": 1.05,
    "od280/od315_of_diluted_wines": 3.2,
    "proline": 1050,
}


def main():
    from pathlib import Path

    report = Path("reports/LAB6")
    report.mkdir(parents=True, exist_ok=True)
    lines, errors = [], 0

    def record(label, status, expected):
        nonlocal errors
        ok = status == expected
        errors += int(not ok)
        lines.append(
            f"{label}: HTTP {status}; expected {expected}; {'PASS' if ok else 'FAIL'}"
        )

    with TestClient(app) as client:
        record("GET /health", client.get("/health").status_code, 200)
        record(
            "POST /predict valid", client.post("/predict", json=VALID).status_code, 200
        )
        bad = dict(VALID)
        bad.pop("alcohol")
        record(
            "POST /predict missing field",
            client.post("/predict", json=bad).status_code,
            422,
        )
        bad = dict(VALID)
        bad["alcohol"] = "abc"
        record(
            "POST /predict wrong type",
            client.post("/predict", json=bad).status_code,
            422,
        )
        bad = dict(VALID)
        bad["alcohol"] = 99
        record(
            "POST /predict out of range",
            client.post("/predict", json=bad).status_code,
            422,
        )
        record("GET /metrics", client.get("/metrics").status_code, 200)
        record("GET /models", client.get("/models").status_code, 200)
        record(
            "POST /promote",
            client.post(
                "/promote", json={"version": "1.1.0", "reason": "Нагрузочная проверка"}
            ).status_code,
            200,
        )
        record("POST /rollback", client.post("/rollback").status_code, 200)

        # 100 запросов на каждый endpoint (включая переключение и откат).
        endpoints = [
            ("GET /health", lambda: client.get("/health")),
            ("POST /predict", lambda: client.post("/predict", json=VALID)),
            ("GET /metrics", lambda: client.get("/metrics")),
            ("GET /models", lambda: client.get("/models")),
            (
                "POST /promote",
                lambda: client.post(
                    "/promote",
                    json={"version": "1.1.0", "reason": "100-request load drill"},
                ),
            ),
            ("POST /rollback", lambda: client.post("/rollback")),
        ]
        load_results = {}
        for label, call in endpoints:
            started = time.perf_counter()
            responses = [call() for _ in range(100)]
            elapsed = time.perf_counter() - started
            ok = sum(r.status_code < 400 for r in responses)
            lost = 100 - len(responses)
            load_results[label] = {
                "requests": len(responses),
                "success": ok,
                "errors": 100 - ok,
                "lost": lost,
                "elapsed_sec": round(elapsed, 4),
            }
            lines.append(
                f"LOAD {label}: {ok}/100 successful; lost={lost}; elapsed={elapsed:.4f}s"
            )
            errors += 100 - ok

        # Concurrent predict load while versions are promoted and rolled back.
        def predict_one(_):
            return client.post("/predict", json=VALID).status_code

        started = time.perf_counter()

        def switch_during_load():
            switch_codes = []
            for _ in range(25):
                switch_codes.append(
                    client.post(
                        "/promote",
                        json={
                            "version": "1.1.0",
                            "reason": "Переключение под конкурентной нагрузкой",
                        },
                    ).status_code
                )
                switch_codes.append(client.post("/rollback").status_code)
            return switch_codes

        with ThreadPoolExecutor(max_workers=20) as pool:
            switch_future = pool.submit(switch_during_load)
            codes = list(pool.map(predict_one, range(500)))
            switch_codes = switch_future.result()
        concurrent_ok = sum(code == 200 for code in codes)
        switch_ok = sum(code == 200 for code in switch_codes)
        errors += len(switch_codes) - switch_ok
        lines.append(
            f"SWITCH/ROLLBACK CONCURRENT: predictions {concurrent_ok}/500 successful; switch calls {switch_ok}/50 successful; lost={500 - len(codes)}"
        )
        errors += 500 - concurrent_ok
        success_fraction = concurrent_ok / 500
        summary = {
            "timestamp": datetime.now(UTC).isoformat(),
            "errors_total": errors,
            "concurrent_requests": 500,
            "concurrent_success": concurrent_ok,
            "success_fraction": success_fraction,
            "lost_requests": 500 - len(codes),
            "load": load_results,
        }
        lines.append("SUMMARY: " + json.dumps(summary, ensure_ascii=False))
        lines.append(
            "FINAL: "
            + (
                "PASS"
                if errors == 0
                and success_fraction >= 0.999
                and summary["lost_requests"] == 0
                else "FAIL"
            )
        )
    (report / "service_tests.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
