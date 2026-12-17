"""Nettoyage des DVF : d'une table "une ligne par local" vers "une ligne par vente d'appartement".

Subtilité principale : dans DVF, une mutation (vente) est répartie sur plusieurs lignes
(une par local : appartement, cave, parking...) et la ``valeur_fonciere`` est répétée
sur chaque ligne. On ne garde donc que les mutations qui contiennent exactement un
appartement et aucun autre local "principal", sinon le prix ne peut pas être attribué.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from dvf_paris import config

log = logging.getLogger(__name__)

USECOLS = [
    "id_mutation",
    "date_mutation",
    "nature_mutation",
    "valeur_fonciere",
    "code_commune",
    "type_local",
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "nombre_lots",
    "longitude",
    "latitude",
]


def load_raw(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p, usecols=USECOLS, low_memory=False) for p in paths]
    return pd.concat(frames, ignore_index=True)


def to_sales(raw: pd.DataFrame) -> pd.DataFrame:
    """Agrège les lignes DVF en une ligne par vente d'appartement simple."""
    df = raw[raw["nature_mutation"] == "Vente"].copy()

    # Comptage des types de locaux par mutation.
    counts = pd.crosstab(df["id_mutation"], df["type_local"].fillna("Aucun"))
    for col in ["Appartement", "Dépendance", "Maison", "Local industriel. commercial ou assimilé"]:
        if col not in counts:
            counts[col] = 0
    simple = counts[
        (counts["Appartement"] == 1)
        & (counts["Maison"] == 0)
        & (counts["Local industriel. commercial ou assimilé"] == 0)
    ]

    apparts = df[(df["type_local"] == "Appartement") & df["id_mutation"].isin(simple.index)]
    apparts = apparts.drop_duplicates("id_mutation").set_index("id_mutation")
    apparts["nb_dependances"] = simple.loc[apparts.index, "Dépendance"]

    sales = apparts.reset_index()
    sales["date_mutation"] = pd.to_datetime(sales["date_mutation"])
    sales["arrondissement"] = (sales["code_commune"] - 75100).astype(int)
    sales = sales.rename(
        columns={
            "valeur_fonciere": "prix",
            "surface_reelle_bati": "surface",
            "nombre_pieces_principales": "pieces",
        }
    )
    sales["prix_m2"] = sales["prix"] / sales["surface"]
    return sales[
        [
            "id_mutation",
            "date_mutation",
            "arrondissement",
            "surface",
            "pieces",
            "nombre_lots",
            "nb_dependances",
            "longitude",
            "latitude",
            "prix",
            "prix_m2",
        ]
    ]


def filter_outliers(sales: pd.DataFrame) -> pd.DataFrame:
    c = config
    mask = (
        sales["surface"].between(c.MIN_SURFACE, c.MAX_SURFACE)
        & sales["pieces"].between(c.MIN_PIECES, c.MAX_PIECES)
        & sales["prix_m2"].between(c.MIN_PRIX_M2, c.MAX_PRIX_M2)
        & (sales["prix"] >= c.MIN_VALEUR)
        & sales["arrondissement"].between(1, 20)
        & sales["latitude"].notna()
        & sales["longitude"].notna()
    )
    return sales[mask].reset_index(drop=True)


def build_dataset(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    paths = sorted(raw_dir.glob("dvf_*.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"aucun fichier DVF dans {raw_dir} : lancer `make data` d'abord")
    raw = load_raw(paths)
    sales = to_sales(raw)
    clean = filter_outliers(sales)
    log.info(
        "%d lignes brutes -> %d ventes d'appartement -> %d après filtrage",
        len(raw),
        len(sales),
        len(clean),
    )
    return clean


def main() -> None:
    argparse.ArgumentParser(description="Construit le jeu de ventes nettoyé.").parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PROCESSED_DIR / "ventes_appartements.parquet"
    build_dataset().to_parquet(out, index=False)
    log.info("écrit : %s", out)


if __name__ == "__main__":
    main()
