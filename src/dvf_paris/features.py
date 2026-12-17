"""Feature engineering, sous forme de transformers scikit-learn pour éviter toute fuite de données."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import BallTree

EARTH_RADIUS_M = 6_371_000.0

NUMERIC_FEATURES = [
    "surface",
    "pieces",
    "surface_par_piece",
    "nb_dependances",
    "nombre_lots",
    "t",
    "mois",
    "latitude",
    "longitude",
]
CATEGORICAL_FEATURES = ["arrondissement"]


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features déterministes, calculables ligne à ligne (aucune fuite possible)."""
    out = df.copy()
    date = pd.to_datetime(out["date_mutation"])
    # Temps continu en années : permet au modèle de capter la tendance du marché.
    out["t"] = date.dt.year + (date.dt.day_of_year - 1) / 365.25
    out["mois"] = date.dt.month
    out["surface_par_piece"] = out["surface"] / out["pieces"].clip(lower=1)
    out["arrondissement"] = out["arrondissement"].astype(int)
    return out


class NeighborPriceEncoder(BaseEstimator, TransformerMixin):
    """Prix au m² (log) médian des k ventes les plus proches géographiquement.

    C'est l'équivalent "data" de l'estimation d'un agent immobilier : regarder les
    ventes récentes du quartier. Pour éviter la fuite de la cible :

    * ``fit_transform`` (données d'entraînement) exclut la vente elle-même de son voisinage ;
    * ``transform`` (nouvelles données) n'utilise que les ventes vues pendant ``fit``.

    Entrée : colonnes ``[latitude, longitude]``. ``y`` doit être le log du prix au m².
    Sorties : médiane des voisins et distance médiane (m), proxy de la densité de ventes.
    """

    def __init__(self, n_neighbors: int = 30):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        coords = np.radians(np.asarray(X, dtype=float))
        self.tree_ = BallTree(coords, metric="haversine")
        self.y_ = np.asarray(y, dtype=float)
        return self

    def _encode(self, X, exclude_self: bool) -> np.ndarray:
        coords = np.radians(np.asarray(X, dtype=float))
        k = self.n_neighbors + int(exclude_self)
        dist, idx = self.tree_.query(coords, k=k)
        if exclude_self:
            # Retire l'indice de la ligne elle-même (pas forcément en 1re position si
            # plusieurs ventes partagent les mêmes coordonnées, d'où le masque explicite).
            own = np.arange(len(coords))[:, None]
            keep = idx != own
            # Si la ligne n'apparaît pas parmi ses voisins, on retire le plus lointain.
            no_self = keep.all(axis=1)
            keep[no_self, -1] = False
            idx = idx[keep].reshape(len(coords), self.n_neighbors)
            dist = dist[keep].reshape(len(coords), self.n_neighbors)
        med_price = np.median(self.y_[idx], axis=1)
        med_dist = np.median(dist, axis=1) * EARTH_RADIUS_M
        return np.column_stack([med_price, med_dist])

    def transform(self, X):
        return self._encode(X, exclude_self=False)

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y)._encode(X, exclude_self=True)

    def get_feature_names_out(self, input_features=None):
        return np.array(["voisins_log_prix_m2", "voisins_distance_m"])
