"""
features.py
------------
Single source of truth for feature engineering, imported by BOTH
training (train.py) and serving (app.py) so we never get train/serve skew.
"""
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "amount", "time_of_day_sec", "velocity_last_hour",
    "distance_from_home_km", "merchant_risk_score",
    "V1", "V2", "V3", "V4", "V5",
]

ENGINEERED_FEATURES = [
    "amount_log", "is_night_txn", "high_velocity_flag", "distance_risk",
]

MODEL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount"])
    df["is_night_txn"] = ((df["time_of_day_sec"] < 5 * 3600) |
                           (df["time_of_day_sec"] > 22 * 3600)).astype(int)
    df["high_velocity_flag"] = (df["velocity_last_hour"] >= 3).astype(int)
    df["distance_risk"] = np.log1p(df["distance_from_home_km"])
    return df


def prepare_X_y(df: pd.DataFrame):
    df = engineer_features(df)
    X = df[MODEL_FEATURES]
    y = df["is_fraud"] if "is_fraud" in df.columns else None
    return X, y
