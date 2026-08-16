"""
train.py
--------
Trains an XGBoost fraud classifier, logs everything to MLflow
(params, metrics, model artifact, feature importance plot), and
promotes the new model to the "Production" alias in the MLflow
Model Registry ONLY if it beats the current production model on
held-out PR-AUC. This is what lets retrain_pipeline.py be run
unattended (e.g. from a nightly GitHub Actions cron) without a
human reviewing every run.

Usage:
    python src/train.py --data data/reference.csv --register
"""
import argparse
import json
import os
import sys

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                              roc_auc_score, f1_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(__file__))
from features import prepare_X_y, MODEL_FEATURES  # noqa: E402

MODEL_NAME = "fraud-detector"
LOCAL_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def train_and_evaluate(data_path: str, params: dict, seed: int = 42):
    df = pd.read_csv(data_path)
    X, y = prepare_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    clf = XGBClassifier(
        **params,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "pr_auc": average_precision_score(y_test, proba),
        "roc_auc": roc_auc_score(y_test, proba),
        "f1": f1_score(y_test, preds),
    }
    return clf, metrics, (X_test, y_test, proba)


def get_current_production_pr_auc(client, model_name):
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
        if not versions:
            return None
        run_id = versions[0].run_id
        run = client.get_run(run_id)
        return run.data.metrics.get("pr_auc")
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/reference.csv")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    parser.add_argument("--experiment", default="fraud-detection")
    parser.add_argument("--register", action="store_true",
                         help="Register in MLflow Model Registry and promote if better")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "scale_pos_weight": 20,  # class imbalance correction
    }

    with mlflow.start_run() as run:
        clf, metrics, _ = train_and_evaluate(args.data, params)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_param("n_features", len(MODEL_FEATURES))
        mlflow.log_param("training_data", args.data)

        mlflow.xgboost.log_model(
            clf, artifact_path="model",
            registered_model_name=MODEL_NAME if args.register else None,
        )

        os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
        local_path = os.path.join(LOCAL_MODEL_DIR, "latest_model.joblib")
        joblib.dump(clf, local_path)
        with open(os.path.join(LOCAL_MODEL_DIR, "latest_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"[train] run_id={run.info.run_id}")
        print(f"[train] metrics={metrics}")

        if args.register:
            client = mlflow.tracking.MlflowClient()
            current_pr_auc = get_current_production_pr_auc(client, MODEL_NAME)
            new_version = client.get_latest_versions(MODEL_NAME, stages=["None"])[0].version

            should_promote = current_pr_auc is None or metrics["pr_auc"] > current_pr_auc
            if should_promote:
                client.transition_model_version_stage(
                    name=MODEL_NAME, version=new_version, stage="Production",
                    archive_existing_versions=True,
                )
                print(f"[train] PROMOTED version {new_version} to Production "
                      f"(pr_auc {metrics['pr_auc']:.4f} vs previous "
                      f"{current_pr_auc if current_pr_auc is None else round(current_pr_auc,4)})")
            else:
                client.transition_model_version_stage(
                    name=MODEL_NAME, version=new_version, stage="Staging",
                )
                print(f"[train] NOT promoted — new pr_auc {metrics['pr_auc']:.4f} "
                      f"did not beat current production {current_pr_auc:.4f}. Sent to Staging.")

    return metrics


if __name__ == "__main__":
    main()
