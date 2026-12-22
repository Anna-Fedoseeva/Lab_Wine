import os

import pytest
from fastapi.testclient import TestClient

from src.lab6.schemas import WineFeatures
from src.lab6.service import app
from src.lab7.config import Lab7Config
from src.lab7.drift import FEATURES, reference_frame, window_metrics
from src.lab7.parallel import available_workers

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


def test_batch_endpoint_returns_all_predictions():
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch", json={"items": [VALID] * 25, "n_jobs": 2}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 25
        assert len(body["predictions"]) == 25
        assert body["n_jobs"] <= (os.cpu_count() or 1)


def test_batch_rejects_empty_and_invalid_items():
    with TestClient(app) as client:
        assert client.post("/predict/batch", json={"items": []}).status_code == 422
        invalid = dict(VALID)
        invalid.pop("alcohol")
        assert (
            client.post("/predict/batch", json={"items": [invalid]}).status_code == 422
        )


def test_worker_count_never_exceeds_cpu_count():
    assert 1 <= available_workers(10**6) <= (os.cpu_count() or 1)


def test_config_rejects_more_workers_than_cores():
    with pytest.raises(ValueError):
        Lab7Config(max_workers=(os.cpu_count() or 1) + 1)


def test_drift_metrics_detect_strong_mean_shift():
    reference = reference_frame()
    current = reference.copy()
    for column in FEATURES:
        current[column] += reference[column].std() * 1.5
    result = window_metrics(reference, current, threshold=0.20, ks_pvalue=0.05)
    assert result["drift_detected"]
    assert result["drifted_features"] >= 1


def test_worker_failure_falls_back_to_sequential(monkeypatch):
    from src.lab7 import parallel
    from src.lab6.registry import registry

    registry.bootstrap()
    items = [WineFeatures.model_validate(VALID)]

    def broken_parallel(*args, **kwargs):
        raise RuntimeError("simulated worker crash")

    monkeypatch.setattr(parallel.joblib, "Parallel", broken_parallel)
    predictions = parallel.predict_batch(items, n_jobs=2)
    assert len(predictions) == 1
