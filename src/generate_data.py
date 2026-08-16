"""
generate_data.py
-----------------
Synthetic credit-card-fraud style dataset generator.

Why synthetic instead of downloading Kaggle's card fraud CSV?
- Keeps the repo self-contained (no external download / Kaggle API key needed)
- Lets us CONTROL the amount of drift between "reference" (training) data
  and "production" (incoming) data, which is exactly what we need to
  demonstrate automated drift detection + retraining.

Usage:
    python src/generate_data.py --mode reference --out data/reference.csv
    python src/generate_data.py --mode production --out data/production_batch1.csv --drift 0.0
    python src/generate_data.py --mode production --out data/production_batch2.csv --drift 0.6
"""
import argparse
import numpy as np
import pandas as pd


def make_dataset(n_rows: int, drift: float, seed: int) -> pd.DataFrame:
    """
    Generate a fraud-style tabular dataset.

    drift: 0.0 -> same distribution as reference data
           >0.0 -> shifts feature means/variances and raises fraud rate,
                   simulating real-world concept/data drift over time.
    """
    rng = np.random.default_rng(seed)

    n_fraud = int(n_rows * (0.015 + drift * 0.05))  # base 1.5% fraud rate, rises with drift
    n_legit = n_rows - n_fraud

    def block(n, fraud: bool):
        # transaction amount (log-normal), shifts upward under drift
        amount = rng.lognormal(mean=3.0 + (1.5 if fraud else 0.0) + drift * 0.8,
                                sigma=1.0, size=n)
        # time of day in seconds since midnight
        hour_center = 14 if not fraud else 2  # fraud skews toward odd hours
        time_of_day = (rng.normal(hour_center, 5, size=n) % 24) * 3600
        # customer transaction velocity (txns in last hour)
        velocity = rng.poisson(1.0 + (3 if fraud else 0) + drift * 2, size=n)
        # distance from home (km)
        distance = rng.exponential(scale=5 + (40 if fraud else 0) + drift * 15, size=n)
        # merchant risk score 0-1
        merchant_risk = np.clip(rng.beta(2, 5, size=n) + (0.3 if fraud else 0) + drift * 0.15, 0, 1)
        # PCA-style anonymized features (V1..V5), like the classic Kaggle schema
        v_feats = rng.normal(0 + (2 if fraud else 0) + drift * 0.5, 1.0, size=(n, 5))

        df = pd.DataFrame({
            "amount": amount,
            "time_of_day_sec": time_of_day,
            "velocity_last_hour": velocity,
            "distance_from_home_km": distance,
            "merchant_risk_score": merchant_risk,
            "V1": v_feats[:, 0], "V2": v_feats[:, 1], "V3": v_feats[:, 2],
            "V4": v_feats[:, 3], "V5": v_feats[:, 4],
        })
        df["is_fraud"] = int(fraud)
        return df

    df = pd.concat([block(n_legit, False), block(n_fraud, True)], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle
    df.insert(0, "transaction_id", [f"txn_{i:07d}" for i in range(len(df))])
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["reference", "production"], default="reference")
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--drift", type=float, default=0.0, help="0.0 = no drift, 1.0 = heavy drift")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    df = make_dataset(args.rows, args.drift, args.seed)
    df.to_csv(args.out, index=False)
    fraud_rate = df["is_fraud"].mean()
    print(f"[generate_data] wrote {len(df)} rows -> {args.out} "
          f"(drift={args.drift}, fraud_rate={fraud_rate:.3%})")


if __name__ == "__main__":
    main()
