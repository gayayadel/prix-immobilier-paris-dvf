"""Entraînement, évaluation temporelle et export du modèle + du rapport."""

from __future__ import annotations

import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd

from dvf_paris import config
from dvf_paris.features import add_basic_features
from dvf_paris.model import build_models, lgbm_pipeline, regression_metrics
from dvf_paris.report import make_figures

log = logging.getLogger(__name__)


def temporal_split(df: pd.DataFrame, test_year: int = config.TEST_YEAR):
    year = pd.to_datetime(df["date_mutation"]).dt.year
    return df[year < test_year].reset_index(drop=True), df[year == test_year].reset_index(drop=True)


def evaluate_models(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict]:
    y_train = np.log(train["prix_m2"])
    results, predictions = {}, {}
    for name, model in build_models().items():
        log.info("entraînement : %s", name)
        model.fit(train, y_train)
        prix_pred = np.exp(model.predict(test)) * test["surface"].to_numpy()
        results[name] = regression_metrics(test["prix"].to_numpy(), prix_pred)
        predictions[name] = prix_pred
        log.info("  %s", {k: round(v, 2) for k, v in results[name].items()})
    return results, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne et évalue les modèles.")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = pd.read_parquet(config.PROCESSED_DIR / "ventes_appartements.parquet")
    df = add_basic_features(df)
    train, test = temporal_split(df)
    log.info(
        "train : %d ventes (%s), test : %d ventes (%d)",
        len(train),
        "2021-2024",
        len(test),
        config.TEST_YEAR,
    )

    results, predictions = evaluate_models(train, test)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_train": len(train),
        "n_test": len(test),
        "annee_test": config.TEST_YEAR,
        "metriques": results,
    }
    (config.REPORTS_DIR / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )

    if not args.no_figures:
        best = lgbm_pipeline(with_neighbors=True).fit(train, np.log(train["prix_m2"]))
        make_figures(df, test, predictions["lightgbm_avec_voisins"], best)

    # Modèle de production : réentraîné sur toutes les données disponibles.
    log.info("réentraînement du modèle final sur %d ventes", len(df))
    final = lgbm_pipeline(with_neighbors=True).fit(df, np.log(df["prix_m2"]))
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, config.MODELS_DIR / "model.joblib")
    log.info("modèle écrit : %s", config.MODELS_DIR / "model.joblib")


if __name__ == "__main__":
    main()
