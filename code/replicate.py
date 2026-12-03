"""Run the portable research pipeline or re-export saved paper exhibits.

Inputs: committed raw inputs and (for exports) saved numeric results.
Outputs: clean datasets, model results, paper exhibits and run logs.
Examples: uv run python code/replicate.py --exports
          uv run python code/replicate.py --analysis
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PREPARATION = ["00_inspect_source_data.py", "01_prepare_data.py", "02_check_reporting.py",
               "03_build_model_series.py", "03c_prepare_qlr_inputs.py"]
ANALYSIS = ["04_pre_model_checks.py", "05_compare_adjusted_models.py", "05b_check_linear_trend.py",
            "06_post2021_comparison.py", "07_controlled_benchmarks.py", "08_check_cumulative_gap.py"]
EXPORTS = ["03b_export_descriptive_table.py", "14_export_historical_exhibits.py", "09_export_model_tables.py",
           "10_export_forecast_and_annual_tables.py", "11_export_prediction_intervals.py", "13_export_forecast_uncertainty_table.py"]


def run_script(relative, environment):
    """Run one script in a fresh process and retain its console output as a log."""
    path = ROOT / "code" / relative
    logs = ROOT / "output" / "logs"
    logs.mkdir(exist_ok=True)
    started = time.monotonic()
    print(f"Running {relative} ...", flush=True)
    with (logs / f"{path.stem}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, str(path)], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{relative} failed. See output/logs/{path.stem}.log")
    print(f"  Finished in {time.monotonic()-started:.1f}s", flush=True)


def main():
    """Select replication stages without silently starting the expensive QLR bootstrap."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--exports", action="store_true", help="Recreate paper exhibits from saved results; no fitting")
    modes.add_argument("--data", action="store_true", help="Rebuild the three main data-preparation stages")
    modes.add_argument("--analysis", action="store_true", help="Rebuild data, fit models, test gaps and export exhibits")
    parser.add_argument("--dashboard", action="store_true", help="Render the dashboard after the requested stages")
    args = parser.parse_args()
    environment = os.environ.copy()
    environment.update(MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    scripts = PREPARATION if args.data else EXPORTS
    if args.analysis:
        scripts = PREPARATION + ["15_original_model_comparison.py"] + ANALYSIS + EXPORTS
    for relative in scripts:
        run_script(relative, environment)
    if args.dashboard:
        run_script("build_dashboard.py", environment)
    print("Requested replication stages completed. QLR bootstrap is a separate documented command.")


if __name__ == "__main__":
    main()
