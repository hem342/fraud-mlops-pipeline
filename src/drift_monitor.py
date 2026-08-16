"""
drift_monitor.py
-----------------
Compares a new production data batch against the reference (training)
distribution using Evidently AI's DataDriftPreset. If the share of
drifted columns crosses DRIFT_THRESHOLD, this script exits with a
non-zero status code AND writes a JSON summary + an HTML report.

This is designed to be the "gate" step in the automated pipeline:
    1. New data lands (data/production_batchN.csv)
    2. drift_monitor.py runs -> decides "drift" or "no drift"
    3. If drift -> retrain_pipeline.py kicks off train.py automatically
    4. If no drift -> pipeline exits quietly, no wasted compute

Usage:
    python src/drift_monitor.py --reference data/reference.csv \
                                 --current data/production_batch2.csv \
                                 --report-out reports/drift_report.html
"""
import argparse
import json
import os
import sys

import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

sys.path.append(os.path.dirname(__file__))
from features import RAW_FEATURES  # noqa: E402

DRIFT_THRESHOLD = 0.5  # if >=50% of monitored columns drift, trigger retrain


def run_drift_check(reference_path: str, current_path: str, report_out: str = None):
    ref = pd.read_csv(reference_path)[RAW_FEATURES]
    cur = pd.read_csv(current_path)[RAW_FEATURES]

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)
    result = report.as_dict()

    drift_metric = result["metrics"][0]["result"]
    n_drifted = drift_metric["number_of_drifted_columns"]
    n_total = drift_metric["number_of_columns"]
    share_drifted = drift_metric["share_of_drifted_columns"]
    dataset_drift = drift_metric["dataset_drift"]

    summary = {
        "reference": reference_path,
        "current": current_path,
        "n_drifted_columns": n_drifted,
        "n_total_columns": n_total,
        "share_of_drifted_columns": round(share_drifted, 4),
        "dataset_drift_detected": dataset_drift,
        "retrain_recommended": share_drifted >= DRIFT_THRESHOLD,
    }

    if report_out:
        os.makedirs(os.path.dirname(report_out), exist_ok=True)
        report.save_html(report_out)
        summary["html_report"] = report_out

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="data/reference.csv")
    parser.add_argument("--current", required=True)
    parser.add_argument("--report-out", default="reports/drift_report.html")
    parser.add_argument("--summary-out", default="reports/drift_summary.json")
    args = parser.parse_args()

    summary = run_drift_check(args.reference, args.current, args.report_out)

    os.makedirs(os.path.dirname(args.summary_out), exist_ok=True)
    with open(args.summary_out, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    # Non-zero exit signals "retrain needed" to the calling shell / CI step
    sys.exit(1 if summary["retrain_recommended"] else 0)


if __name__ == "__main__":
    main()
