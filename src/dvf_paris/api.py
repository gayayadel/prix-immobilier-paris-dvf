"""API d'estimation : ``uvicorn dvf_paris.api:app``.

Exemple :
    curl -X POST localhost:8000/estimation -H "Content-Type: application/json" \
         -d '{"latitude": 48.8566, "longitude": 2.3522, "arrondissement": 4, "surface": 45, "pieces": 2}'
"""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dvf_paris.config import MODELS_DIR
from dvf_paris.features import add_basic_features

app = FastAPI(
    title="Estimation de prix d'appartements à Paris",
    description="Modèle LightGBM entraîné sur les Demandes de Valeurs Foncières (DVF).",
    version="1.0.0",
)


class Appartement(BaseModel):
    latitude: float = Field(..., ge=48.80, le=48.91)
    longitude: float = Field(..., ge=2.22, le=2.47)
    arrondissement: int = Field(..., ge=1, le=20)
    surface: float = Field(..., gt=9, le=250, description="Surface réelle bâtie en m²")
    pieces: int = Field(..., ge=1, le=8)
    nb_dependances: int = Field(0, ge=0, le=5, description="Caves / parkings vendus avec le bien")
    date_mutation: date | None = Field(None, description="Date de la vente (défaut : aujourd'hui)")


class Estimation(BaseModel):
    prix_estime: float
    prix_m2_estime: float
    fourchette_basse: float
    fourchette_haute: float


@lru_cache(maxsize=1)
def load_model():
    path = Path(os.environ.get("DVF_MODEL_PATH", MODELS_DIR / "model.joblib"))
    if not path.exists():
        raise FileNotFoundError(f"modèle introuvable : {path} (lancer `make train`)")
    return joblib.load(path)


def predict_one(model, appart: Appartement) -> Estimation:
    row = appart.model_dump()
    row["date_mutation"] = row["date_mutation"] or date.today()
    row["nombre_lots"] = 1 + row["nb_dependances"]
    X = add_basic_features(pd.DataFrame([row]))
    prix_m2 = float(np.exp(model.predict(X)[0]))
    prix = prix_m2 * appart.surface
    # Fourchette empirique : ~50 % des ventes test tombent à ±12 % (erreur médiane observée).
    return Estimation(
        prix_estime=round(prix, -3),
        prix_m2_estime=round(prix_m2),
        fourchette_basse=round(prix * 0.88, -3),
        fourchette_haute=round(prix * 1.12, -3),
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/estimation", response_model=Estimation)
def estimation(appart: Appartement) -> Estimation:
    try:
        model = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return predict_one(model, appart)
