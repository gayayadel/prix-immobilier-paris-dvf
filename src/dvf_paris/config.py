"""Paramètres centralisés du projet."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Fichiers DVF géolocalisés publiés par Etalab (5 dernières années disponibles).
DVF_URL = "https://files.data.gouv.fr/geo-dvf/latest/csv/{year}/departements/{dep}.csv.gz"
DEPARTEMENT = "75"
YEARS = [2021, 2022, 2023, 2024, 2025]

# Découpage temporel : on entraîne sur le passé et on évalue sur l'année la plus récente,
# exactement comme le modèle serait utilisé en production.
TEST_YEAR = 2025

# Règles de nettoyage (bornes volontairement larges, documentées dans le README).
MIN_SURFACE, MAX_SURFACE = 9.0, 250.0
MIN_PIECES, MAX_PIECES = 1, 8
MIN_PRIX_M2, MAX_PRIX_M2 = 4_000.0, 30_000.0
MIN_VALEUR = 50_000.0

# Nombre de voisins pour la feature "prix au m² du quartier".
N_NEIGHBORS = 30
RANDOM_STATE = 42
