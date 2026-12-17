PY ?= python

.PHONY: install data clean-data train all serve test lint

install:
	$(PY) -m pip install -e ".[dev]"

data:            ## télécharge les DVF (Paris, 2021-2025)
	$(PY) -m dvf_paris.download

clean-data:      ## construit data/processed/ventes_appartements.parquet
	$(PY) -m dvf_paris.clean

train:           ## entraîne, évalue et écrit reports/ + models/
	$(PY) -m dvf_paris.train

all: data clean-data train

serve:
	uvicorn dvf_paris.api:app --reload

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests && ruff format --check src tests
