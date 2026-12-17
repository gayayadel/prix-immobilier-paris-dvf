FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Le modèle est produit par `make all` puis copié dans l'image.
COPY models/model.joblib /app/models/model.joblib
ENV DVF_MODEL_PATH=/app/models/model.joblib

EXPOSE 8000
CMD ["uvicorn", "dvf_paris.api:app", "--host", "0.0.0.0", "--port", "8000"]
