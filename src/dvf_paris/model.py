"""Définition des modèles comparés.

Tous les modèles prédisent ``log(prix au m²)`` ; le prix total s'obtient par
``exp(prédiction) * surface``. Travailler en log rend l'erreur relative (10 % d'erreur
pèse pareil sur un studio et sur un 5 pièces) et stabilise la variance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dvf_paris.config import N_NEIGHBORS, RANDOM_STATE
from dvf_paris.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, NeighborPriceEncoder

LGBM_PARAMS = dict(
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    verbose=-1,
)


class ArrondissementMedianBaseline:
    """Référence naïve : prix au m² médian de l'arrondissement sur les 12 derniers mois connus."""

    def fit(self, X: pd.DataFrame, y):
        recent = X["t"] >= X["t"].max() - 1.0
        self.medians_ = (
            pd.Series(np.asarray(y)[recent.to_numpy()])
            .groupby(X.loc[recent, "arrondissement"].to_numpy())
            .median()
        )
        self.global_ = float(np.median(np.asarray(y)[recent.to_numpy()]))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["arrondissement"].map(self.medians_).fillna(self.global_).to_numpy()


def ridge_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("pre", pre), ("model", Ridge(alpha=1.0))])


def lgbm_pipeline(with_neighbors: bool = True) -> Pipeline:
    transformers = [("num", "passthrough", NUMERIC_FEATURES + CATEGORICAL_FEATURES)]
    if with_neighbors:
        transformers.append(
            ("voisins", NeighborPriceEncoder(n_neighbors=N_NEIGHBORS), ["latitude", "longitude"])
        )
    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("model", LGBMRegressor(**LGBM_PARAMS))])


def build_models() -> dict:
    return {
        "baseline_mediane_arrondissement": ArrondissementMedianBaseline(),
        "ridge": ridge_pipeline(),
        "lightgbm_sans_voisins": lgbm_pipeline(with_neighbors=False),
        "lightgbm_avec_voisins": lgbm_pipeline(with_neighbors=True),
    }


def regression_metrics(prix_true: np.ndarray, prix_pred: np.ndarray) -> dict:
    """Métriques exprimées en euros et en pourcentage, lisibles par un métier."""
    prix_true = np.asarray(prix_true, dtype=float)
    prix_pred = np.asarray(prix_pred, dtype=float)
    ape = np.abs(prix_pred - prix_true) / prix_true
    log_err = np.log(prix_pred) - np.log(prix_true)
    ss_res = np.sum(log_err**2)
    ss_tot = np.sum((np.log(prix_true) - np.log(prix_true).mean()) ** 2)
    return {
        "mae_eur": float(np.mean(np.abs(prix_pred - prix_true))),
        "mediane_erreur_absolue_eur": float(np.median(np.abs(prix_pred - prix_true))),
        "mdape_pct": float(np.median(ape) * 100),
        "part_erreur_moins_10pct": float(np.mean(ape <= 0.10) * 100),
        "part_erreur_moins_20pct": float(np.mean(ape <= 0.20) * 100),
        "r2_log_prix": float(1 - ss_res / ss_tot),
    }
