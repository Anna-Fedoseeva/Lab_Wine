"""Отдельный процесс мониторинга: опрос API, текстовый лог и график."""

import argparse
import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "LAB6"


def fetch_metrics(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=3) as response:
        return json.loads(response.read().decode("utf-8"))


def run_monitor(url="http://127.0.0.1:8000", interval=2, samples=15):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = REPORT_DIR / "monitor.log"
    history = []
    with log_path.open("a", encoding="utf-8") as log:
        for _ in range(samples):
            try:
                item = fetch_metrics(url)
                item["timestamp"] = datetime.now(UTC).isoformat()
                item["service_status"] = "ok"
                history.append(item)
                line = json.dumps(item, ensure_ascii=False)
            except Exception as exc:
                line = json.dumps(
                    {
                        "timestamp": datetime.now(UTC).isoformat(),
                        "service_status": "error",
                        "error": str(exc),
                    },
                    ensure_ascii=False,
                )
            print(line)
            log.write(line + "\n")
            log.flush()
            time.sleep(interval)
    if history:
        x = list(range(1, len(history) + 1))
        y = [item["success_ratio"] * 100 for item in history]
        plt.figure(figsize=(9, 4.5))
        plt.plot(x, y, marker="o")
        plt.ylim(0, 105)
        plt.xlabel("Номер измерения")
        plt.ylabel("Успешные запросы, %")
        plt.title("Wine API — доля успешных запросов")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "monitoring.png", dpi=140)
        plt.close()
    print(f"Лог: {log_path}")
    print(f"График: {REPORT_DIR / 'monitoring.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--samples", type=int, default=15)
    args = parser.parse_args()
    run_monitor(args.url, args.interval, args.samples)
