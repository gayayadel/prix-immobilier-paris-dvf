import joblib
import numpy as np
from fastapi.testclient import TestClient

from dvf_paris import api
from dvf_paris.features import add_basic_features
from dvf_paris.model import lgbm_pipeline


def test_estimation_endpoint(tmp_path, monkeypatch, synthetic_sales):
    df = add_basic_features(synthetic_sales)
    model = lgbm_pipeline(with_neighbors=True).fit(df, np.log(df["prix_m2"]))
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    monkeypatch.setenv("DVF_MODEL_PATH", str(path))
    api.load_model.cache_clear()

    client = TestClient(api.app)
    payload = {
        "latitude": 48.86,
        "longitude": 2.35,
        "arrondissement": 3,
        "surface": 40,
        "pieces": 2,
        "date_mutation": "2024-06-01",
    }
    resp = client.post("/estimation", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 5_000 < body["prix_m2_estime"] < 15_000
    assert body["fourchette_basse"] < body["prix_estime"] < body["fourchette_haute"]


def test_validation_rejects_out_of_paris(monkeypatch):
    client = TestClient(api.app)
    payload = {"latitude": 45.0, "longitude": 2.35, "arrondissement": 3, "surface": 40, "pieces": 2}
    assert client.post("/estimation", json=payload).status_code == 422
