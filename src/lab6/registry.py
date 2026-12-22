from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score

from src.data import load_data
from src.pipeline import create_pipeline

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "reports" / "LAB6" / "registry.json"
MODEL_DIR = ROOT / "reports" / "LAB6" / "models"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ModelRegistry:
    """Thread-safe registry; readers capture one immutable model pointer per request."""

    def __init__(self):
        self._lock = threading.RLock()
        self.models: dict[str, dict] = {}
        self.active_version: str | None = None
        self.previous_version: str | None = None
        self.history: list[dict] = []
        self.request_total = 0
        self.request_failed = 0
        self._bootstrapped = False

    def _persist(self):
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_version": self.active_version,
            "previous_version": self.previous_version,
            "versions": [
                {k: v for k, v in item.items() if k != "model"}
                for item in self.models.values()
            ],
            "history": self.history,
        }
        tmp = REGISTRY_PATH.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, REGISTRY_PATH)

    def bootstrap(self):
        with self._lock:
            if self._bootstrapped:
                return
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            old_model = ROOT / "reports" / "lab2" / "ml_model.joblib"
            data_path = ROOT / "data" / "raw" / "wine.csv"
            if not old_model.exists():
                X, y = load_data(str(data_path))
                model = create_pipeline(random_state=42)
                model.fit(X, y)
                old_model.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, old_model)
            v1_path = MODEL_DIR / "wine_v1.joblib"
            if not v1_path.exists() or sha256(v1_path) != sha256(old_model):
                import shutil

                shutil.copy2(old_model, v1_path)
            X, y = load_data(str(data_path))
            challenger = create_pipeline(random_state=17)
            challenger.fit(X, y)
            v2_path = MODEL_DIR / "wine_v2.joblib"
            joblib.dump(challenger, v2_path)
            for version, path, status, description in [
                ("1.0.0", v1_path, "рабочая", "Модель из лабораторной 2"),
                (
                    "1.1.0",
                    v2_path,
                    "пробная",
                    "Новая модель-кандидат, обученная с random_state=17",
                ),
            ]:
                loaded = joblib.load(path)
                self.models[version] = {
                    "version": version,
                    "path": str(path.relative_to(ROOT)),
                    "hash": sha256(path),
                    "metrics": {
                        "training_accuracy": float(accuracy_score(y, loaded.predict(X)))
                    },
                    "status": status,
                    "description": description,
                    "model": loaded,
                }
            self.active_version = "1.0.0"
            self.previous_version = None
            self.history = [
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "action": "bootstrap",
                    "version": "1.0.0",
                    "reason": "Инициализация сервиса; версия 1.0.0 назначена рабочей.",
                }
            ]
            self._bootstrapped = True
            self._persist()

    def snapshot(self):
        with self._lock:
            item = self.models[self.active_version]
            return item["model"], item["version"], item["hash"]

    def list_versions(self):
        with self._lock:
            return [
                {k: v for k, v in item.items() if k != "model"}
                for item in self.models.values()
            ]

    def switch(self, version: str, action: str, reason: str):
        with self._lock:
            if version not in self.models:
                raise KeyError(f"Версия {version} не найдена")
            item = self.models[version]
            path = ROOT / item["path"]
            actual_hash = sha256(path)
            if actual_hash != item["hash"]:
                raise ValueError(f"SHA-256 не совпадает для версии {version}")
            # Load and validate candidate before touching the active pointer.
            candidate = joblib.load(path)
            if not hasattr(candidate, "predict"):
                raise ValueError("Файл версии не содержит совместимую модель")
            old = self.active_version
            self.previous_version = old
            self.active_version = version  # atomic pointer update under lock
            for key, entry in self.models.items():
                entry["status"] = (
                    "рабочая"
                    if key == version
                    else ("пробная" if entry["status"] != "снята" else "снята")
                )
            item["model"] = candidate
            self.history.append(
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "action": action,
                    "from": old,
                    "version": version,
                    "reason": reason,
                }
            )
            self._persist()
            return old, version

    def promote(
        self, version: str, reason: str = "Плановое продвижение пробной версии"
    ):
        return self.switch(version, "promote", reason)

    def rollback(self, reason: str = "Возврат к предыдущей рабочей версии"):
        with self._lock:
            target = self.previous_version
        if target is None:
            raise KeyError("Нет предыдущей версии для отката")
        return self.switch(target, "rollback", reason)

    def record_request(self, failed=False):
        with self._lock:
            self.request_total += 1
            self.request_failed += int(failed)


registry = ModelRegistry()
