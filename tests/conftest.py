import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_sales() -> pd.DataFrame:
    """Ventes synthétiques : le prix au m² dépend de la position et du temps."""
    rng = np.random.default_rng(0)
    n = 400
    lat = rng.uniform(48.82, 48.90, n)
    lon = rng.uniform(2.26, 2.42, n)
    dates = pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 4 * 365, n), unit="D")
    surface = rng.uniform(15, 120, n)
    prix_m2 = 9000 + 20000 * (lat - 48.82) - 8000 * (lon - 2.26) + rng.normal(0, 300, n)
    return pd.DataFrame(
        {
            "id_mutation": [f"m{i}" for i in range(n)],
            "date_mutation": dates,
            "arrondissement": rng.integers(1, 21, n),
            "surface": surface,
            "pieces": np.clip((surface // 20).astype(int), 1, 8),
            "nombre_lots": 1,
            "nb_dependances": rng.integers(0, 2, n),
            "latitude": lat,
            "longitude": lon,
            "prix_m2": prix_m2,
            "prix": prix_m2 * surface,
        }
    )
