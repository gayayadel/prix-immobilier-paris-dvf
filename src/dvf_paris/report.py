"""Figures du rapport (enregistrées dans reports/figures)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dvf_paris.config import FIGURES_DIR  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def plot_market_trend(df: pd.DataFrame) -> None:
    monthly = (
        df.assign(mois=pd.to_datetime(df["date_mutation"]).dt.to_period("M").dt.to_timestamp())
        .groupby("mois")["prix_m2"]
        .agg(["median", "count"])
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(monthly.index, monthly["median"], color="#1f4e79", lw=2)
    ax.set_title("Prix médian au m² des appartements à Paris (ventes DVF, par mois)")
    ax.set_ylabel("€ / m²")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "tendance_marche.png")
    plt.close(fig)


def plot_pred_vs_true(test: pd.DataFrame, pred: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(test["prix"] / 1e3, pred / 1e3, s=3, alpha=0.25, color="#1f4e79")
    lim = [50, 3000]
    ax.plot(lim, lim, color="#c0392b", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Prix réel (k€)")
    ax.set_ylabel("Prix prédit (k€)")
    ax.set_title("Ventes 2025 : prédit vs réel")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predit_vs_reel.png")
    plt.close(fig)


def plot_error_by_arrondissement(test: pd.DataFrame, pred: np.ndarray) -> None:
    ape = (np.abs(pred - test["prix"]) / test["prix"] * 100).rename("ape")
    by_arr = ape.groupby(test["arrondissement"]).median()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(by_arr.index, by_arr.values, color="#1f4e79")
    ax.set_xticks(by_arr.index)
    ax.set_xlabel("Arrondissement")
    ax.set_ylabel("Erreur relative médiane (%)")
    ax.set_title("Erreur du modèle par arrondissement (test 2025)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "erreur_par_arrondissement.png")
    plt.close(fig)


def plot_feature_importance(model) -> None:
    names = model.named_steps["pre"].get_feature_names_out()
    gain = model.named_steps["model"].booster_.feature_importance(importance_type="gain")
    imp = pd.Series(gain / gain.sum() * 100, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(imp.index, imp.values, color="#1f4e79")
    ax.set_xlabel("Part du gain total (%)")
    ax.set_title("Importance des variables (LightGBM, gain)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "importance_variables.png")
    plt.close(fig)


def make_figures(df: pd.DataFrame, test: pd.DataFrame, pred: np.ndarray, model) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_market_trend(df)
    plot_pred_vs_true(test, pred)
    plot_error_by_arrondissement(test, pred)
    plot_feature_importance(model)
