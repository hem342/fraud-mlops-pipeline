"""
retrain_pipeline.py
--------------------
The "automation" glue: this is what a nightly cron job / GitHub Actions
scheduled workflow calls. It:

  1. Runs drift_monitor.py comparing reference data vs the latest
     production batch.
  2. If drift is detected -> calls train.py with --register, which
     retrains, logs to MLflow, and auto-promotes the new model to
     Production IF it beats the current model on PR-AUC.
  3. If no drift -> exits early, no retrain, no wasted GPU/CPU time.

This closes the loop described in the resume bullet:
"...with automated drift detection, reducing manual retraining overhead."

Usage:
    python src/retrain_pipeline.py --current data/production_batch2.csv
"""
import argparse
import os
import subprocess
import sys

from drift_monitor import run_drift_check

SRC_DIR = os.path.dirname(__file__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="data/reference.csv")
    parser.add_argument("--current", required=True)
    parser.add_argument("--force-retrain", action="store_true",
                         help="Skip drift check and retrain regardless")
    args = parser.parse_args()

    if not args.force_retrain:
        print("[retrain_pipeline] Step 1/2: checking for data drift...")
        summary = run_drift_check(args.reference, args.current,
                                   report_out="reports/drift_report.html")
        print(f"[retrain_pipeline] drift share = {summary['share_of_drifted_columns']:.1%} "
              f"(threshold to retrain: 50%)")

        if not summary["retrain_recommended"]:
            print("[retrain_pipeline] No significant drift. Skipping retrain. Pipeline exits cleanly.")
            return
        print("[retrain_pipeline] Drift threshold exceeded -> triggering retrain.")
    else:
        print("[retrain_pipeline] --force-retrain set, skipping drift check.")

    print("[retrain_pipeline] Step 2/2: retraining model on combined data...")
    # In a real system you'd merge/append the new batch into the training set first.
    # Here we retrain against the reference set for reproducibility of the demo.
    result = subprocess.run(
        [sys.executable, os.path.join(SRC_DIR, "train.py"),
         "--data", args.reference, "--register"],
        check=False,
    )
    if result.returncode != 0:
        print("[retrain_pipeline] Training step failed.", file=sys.stderr)
        sys.exit(1)

    print("[retrain_pipeline] Done. New candidate model evaluated and promoted if it improved PR-AUC.")


if __name__ == "__main__":
    main()
