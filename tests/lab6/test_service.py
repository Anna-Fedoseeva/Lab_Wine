from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from src.lab6.registry import registry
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


def test_contract_validation():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=VALID).status_code == 200
        missing = dict(VALID)
        missing.pop("alcohol")
        response = client.post("/predict", json=missing)
        assert response.status_code == 422 and "detail" in response.json()
        wrong = dict(VALID)
        wrong["alcohol"] = "not-a-number"
        assert client.post("/predict", json=wrong).status_code == 422
        out_of_range = dict(VALID)
        out_of_range["alcohol"] = 100
        assert client.post("/predict", json=out_of_range).status_code == 422
        assert client.get("/metrics").status_code == 200
        assert client.get("/models").status_code == 200
        assert client.post("/promote", json={"version": "1.1.0"}).status_code == 200
        assert client.post("/rollback").status_code == 200


def test_hash_mismatch_is_rejected(tmp_path):
    with TestClient(app) as client:
        item = registry.models["1.1.0"]
        original = item["hash"]
        item["hash"] = "0" * 64
        response = client.post("/promote", json={"version": "1.1.0"})
        item["hash"] = original
        assert response.status_code == 409
        assert registry.active_version == "1.0.0"


def test_100_predictions_survive_switching():
    with TestClient(app) as client:

        def send(_):
            response = client.post("/predict", json=VALID)
            return response.status_code

        def switch_loop():
            for _ in range(5):
                assert (
                    client.post("/promote", json={"version": "1.1.0"}).status_code
                    == 200
                )
                assert client.post("/rollback").status_code == 200

        with ThreadPoolExecutor(max_workers=16) as pool:
            switch_future = pool.submit(switch_loop)
            results = list(pool.map(send, range(100)))
            switch_future.result()
        assert len(results) == 100
        assert all(code == 200 for code in results)
