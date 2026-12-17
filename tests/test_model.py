import numpy as np
import pytest

from dvf_paris.features import NeighborPriceEncoder, add_basic_features
from dvf_paris.model import ArrondissementMedianBaseline, lgbm_pipeline, regression_metrics


def test_neighbor_encoder_excludes_self_on_training_data():
    # Deux points éloignés : sans exclusion, chacun "verrait" sa propre cible.
    X = np.array([[48.85, 2.30], [48.88, 2.40]])
    y = np.array([1.0, 100.0])
    enc = NeighborPriceEncoder(n_neighbors=1)
    train_feat = enc.fit_transform(X, y)
    assert train_feat[:, 0].tolist() == [100.0, 1.0]
    # Sur de nouvelles données, le plus proche voisin est bien utilisé.
    new = enc.transform(np.array([[48.8501, 2.3001]]))
    assert new[0, 0] == 1.0
    assert new[0, 1] < 50  # distance en mètres


def test_neighbor_encoder_handles_duplicate_coordinates():
    X = np.array([[48.85, 2.30]] * 3 + [[48.88, 2.40]])
    y = np.array([1.0, 2.0, 3.0, 50.0])
    feat = NeighborPriceEncoder(n_neighbors=2).fit_transform(X, y)
    # Le 1er point ne doit voir que les points 2 et 3 (médiane 2.5), jamais lui-même.
    assert feat[0, 0] == pytest.approx(2.5)


def test_basic_features(synthetic_sales):
    df = add_basic_features(synthetic_sales)
    assert {"t", "mois", "surface_par_piece"} <= set(df.columns)
    assert df["t"].between(2021, 2025).all()


def test_lightgbm_learns_spatial_signal(synthetic_sales):
    df = add_basic_features(synthetic_sales)
    train, test = df.iloc[:300], df.iloc[300:]
    model = lgbm_pipeline(with_neighbors=True).fit(train, np.log(train["prix_m2"]))
    pred = np.exp(model.predict(test)) * test["surface"]
    baseline = ArrondissementMedianBaseline().fit(train, np.log(train["prix_m2"]))
    pred_base = np.exp(baseline.predict(test)) * test["surface"]
    assert (
        regression_metrics(test["prix"], pred)["mdape_pct"]
        < regression_metrics(test["prix"], pred_base)["mdape_pct"]
    )


def test_regression_metrics_perfect_prediction():
    y = np.array([100_000.0, 200_000.0, 300_000.0])
    m = regression_metrics(y, y)
    assert m["mae_eur"] == 0
    assert m["part_erreur_moins_10pct"] == 100
    assert m["r2_log_prix"] == pytest.approx(1.0)
