# Automated MLOps Pipeline — Credit Card Fraud Detection

End-to-end pipeline: data ingestion → feature engineering → model training with
**MLflow** experiment tracking → **FastAPI** serving → **Evidently AI** drift
monitoring → **automated retraining** via **GitHub Actions CI/CD**, all
containerized with **Docker**.

## Why this project

Most "ML resume projects" stop at a Jupyter notebook that trains a model on
MNIST or Titanic once. This one demonstrates what actually gets a resume
shortlisted for an ML Engineer role: a model that gets **built, served,
monitored, and re-trained automatically** without manual intervention.

## Architecture

```
                ┌─────────────────┐
                │  generate_data   │  (synthetic fraud data;
                │      .py         │   swap for real ingestion)
                └────────┬─────────┘
                         │
                         ▼
                ┌─────────────────┐        ┌───────────────┐
                │    train.py      │──────▶ │  MLflow        │
                │ (XGBoost, PR-AUC │        │  Tracking +    │
                │  eval, registry) │        │  Model Registry│
                └────────┬─────────┘        └───────────────┘
                         │  promotes if better than
                         │  current Production model
                         ▼
                ┌─────────────────┐
                │    app.py        │  FastAPI serving
                │  /predict        │  (Docker container)
                └─────────────────┘

        ┌─────────────────────────────────────────────┐
        │              Nightly (GitHub Actions cron)    │
        │                                               │
        │  drift_monitor.py  ──drift found?──▶  train.py │
        │  (Evidently AI:                    --register  │
        │   DataDriftPreset)                              │
        │       │ no drift                                │
        │       ▼                                          │
        │  pipeline exits, no wasted retraining            │
        └─────────────────────────────────────────────┘
```

## Project structure

```
fraud-mlops-pipeline/
├── src/
│   ├── generate_data.py     # synthetic data + controllable drift
│   ├── features.py          # shared feature engineering (train==serve)
│   ├── train.py              # XGBoost + MLflow tracking + registry promotion
│   ├── drift_monitor.py      # Evidently AI drift detection, exits non-zero if drift
│   ├── retrain_pipeline.py   # orchestrator: drift check -> conditional retrain
│   └── app.py                 # FastAPI serving layer
├── tests/test_api.py         # pytest + FastAPI TestClient
├── .github/workflows/ci-cd.yml  # test -> nightly drift check -> retrain -> build image
├── Dockerfile
├── docker-compose.yml         # API + local MLflow tracking server
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate a reference (training) dataset
python src/generate_data.py --mode reference --out data/reference.csv --rows 20000

# 2. Train + track in MLflow, register + promote to Production
python src/train.py --data data/reference.csv --register
mlflow ui   # inspect runs at http://localhost:5000

# 3. Serve
uvicorn src.app:app --reload --port 8000
# docs at http://localhost:8000/docs

# 4. Simulate a "new" production batch with drift, then test the gate
python src/generate_data.py --mode production --out data/production_batch2.csv --drift 0.6
python src/drift_monitor.py --current data/production_batch2.csv

# 5. Run the full automated loop (what the nightly GitHub Action calls)
python src/retrain_pipeline.py --current data/production_batch2.csv
```

## Run with Docker

```bash
docker compose up --build
# API: http://localhost:8000/docs
# MLflow UI: http://localhost:5000
```

## Key design decisions worth mentioning in an interview

- **Train/serve skew avoided**: `features.py` is imported by both `train.py`
  and `app.py`, so the exact same transformations run at training and
  inference time.
- **Safe auto-promotion**: `train.py` only promotes a newly trained model to
  the `Production` alias in the MLflow Model Registry if its PR-AUC beats the
  current production model — an unattended nightly job can never silently
  regress the live model.
- **PR-AUC over accuracy/ROC-AUC**: fraud is a ~1.5% positive-class problem;
  PR-AUC is far more informative than accuracy on imbalanced data.
- **Drift gate before retrain**: `drift_monitor.py` only triggers retraining
  when ≥50% of monitored features show statistically significant drift
  (Evidently's `DataDriftPreset`), avoiding wasted compute on noise.
- **CI/CD**: `.github/workflows/ci-cd.yml` runs unit tests on every push,
  runs the drift-gated retrain pipeline nightly via cron, and builds a Docker
  image on merges to `main`.

## Resume bullet

> Built an automated CI/CD ML pipeline using MLflow and GitHub Actions with
> automated drift detection (Evidently AI), reducing manual retraining
> overhead by auto-promoting models only when they outperform the current
> production version on PR-AUC.

## Extending this for a real deployment

- Swap `generate_data.py` for a real ingestion job (Kafka consumer, batch ETL, etc.)
- Point `MLFLOW_TRACKING_URI` at a remote MLflow server (RDS + S3 backend) instead of local `mlruns/`
- Add `docker/login-action` + `docker/build-push-action` to the CI/CD workflow to push images to ECR/GCR/Docker Hub
- Add a feature store (Feast) if features are shared across multiple models
- Add authentication (API key / OAuth) to the FastAPI service before exposing publicly
