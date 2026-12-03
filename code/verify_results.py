"""Verify the committed datasets, research tables and dashboard resources.

Inputs: data/clean, output/tables and the rendered docs directory.
Output: console checks; exits with an error if an identity does not reconcile.
Run: uv run python code/verify_results.py
This does not refit models or assert that model assumptions are true.
"""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output/tables"


def equal(actual, expected, name, atol=1e-7):
    """Compare aligned numeric results with an explicit floating-point tolerance."""
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-8, err_msg=name)


def main():
    """Reconcile published summary quantities against their underlying records."""
    data = pd.read_csv(ROOT / "data/clean/model_monthly.csv", parse_dates=["date"])
    expected = pd.date_range("2010-01-01", "2025-12-01", freq="MS")
    assert data.date.tolist() == expected.tolist(), "Monthly sample is incomplete."
    assert np.isfinite(data.select_dtypes("number")).all().all(), "Nonfinite clean data."
    print("PASS: 192 consecutive monthly observations, 2010–2025.")

    validation = pd.read_csv(TABLES / "controlled_benchmarks_validation_predictions.csv")
    scores = pd.read_csv(TABLES / "controlled_benchmarks_validation_scores.csv").set_index("model")
    assert len(scores) == 7 and not scores.index.has_duplicates
    for name, group in validation.groupby("model"):
        errors = group.actual - group.forecast
        assert len(group) == 24
        equal([np.abs(errors).mean(), np.sqrt(np.mean(errors**2)), errors.mean()],
            scores.loc[name, ["MAE", "RMSE", "mean_actual_minus_forecast"]].to_numpy(dtype=float), name)
    print("PASS: seven models' validation MAE, RMSE and mean error reproduce from 24 forecasts.")

    forecast = pd.read_csv(TABLES / "figure_6_monthly_intervals.csv", parse_dates=["date"])
    annual = pd.read_csv(TABLES / "controlled_benchmarks_annual_gaps.csv").set_index(["model", "year"])
    counts = pd.read_csv(TABLES / "figure_6_interval_counts.csv").set_index("model")
    tests = pd.read_csv(TABLES / "cumulative_gap_primary_checks.csv").set_index("model")
    assert set(forecast.model) == set(scores.index) == set(tests.index)
    truth = data.set_index("date").self_supplied_billion_gallons
    for name, group in forecast.groupby("model"):
        group = group.sort_values("date")
        assert group.date.tolist() == pd.date_range("2022-01-01", "2025-12-01", freq="MS").tolist()
        equal(group.actual, truth.loc[group.date].to_numpy(), f"{name} actuals")
        errors = group.actual - group.forecast
        equal(errors, group.actual_minus_forecast, f"{name} monthly errors")
        assert (group.lower_95 <= group.forecast).all() and (group.forecast <= group.upper_95).all()
        above = group.actual > group.upper_95
        below = group.actual < group.lower_95
        equal([above.sum(), (~(above | below)).sum(), below.sum()],
            counts.loc[name, ["above_upper_95", "within_95", "below_lower_95"]], f"{name} counts")
        by_year = group.assign(year=group.date.dt.year).groupby("year").actual_minus_forecast.sum()
        equal(by_year, annual.loc[name].sort_index().gap, f"{name} annual gaps")
        equal([errors.sum(), group.actual.sum(), group.forecast.sum()],
            tests.loc[name, ["gap", "observed_total", "predicted_total"]].to_numpy(dtype=float), f"{name} totals")
        row = tests.loc[name]
        z = row.gap / row.aggregate_forecast_error_sd
        equal([z, 2*norm.sf(abs(z))], [row.conditional_z, row.conditional_two_sided_p], f"{name} Gaussian check")
    print("PASS: 336 forecast records, annual gaps, monthly interval counts and cumulative p-values reconcile.")

    qlr_dir = TABLES / "monthly_qlr"
    qlr = pd.read_csv(qlr_dir / "monthly_qlr_summary.csv")
    for row in qlr.itertuples(index=False):
        simulated = pd.read_csv(qlr_dir / f"{row.case}_bootstrap.csv")
        candidates = pd.read_csv(qlr_dir / f"{row.case}_candidates.csv")
        assert len(simulated) == row.bootstrap_repetitions == 199
        assert sorted(simulated.replication.tolist()) == list(range(199))
        assert len(candidates) == row.candidate_count
        peak = candidates.loc[candidates.LR.idxmax()]
        assert peak.candidate_break == row.strongest_candidate
        equal(peak.LR, row.QLR, f"{row.case} peak")
        equal((1 + (simulated.bootstrap_QLR >= row.QLR).sum())/200, row.bootstrap_p, f"{row.case} p-value")
        metadata=json.loads((qlr_dir / f"{row.case}_settings.json").read_text(encoding="utf-8"))
        source_name = "consistent_reporting_monthly.csv" if row.case.startswith("consistent") else "monthly_intake_2010_2025.csv"
        digest=hashlib.sha256((ROOT / "data/clean/qlr_inputs" / source_name).read_bytes()).hexdigest()
        assert digest == metadata["source_sha256"], f"{row.case} input snapshot changed."
    print("PASS: all 597 QLR bootstrap records, monthly grids and input hashes reconcile.")

    missing_docstrings = []
    for source in (ROOT / "code").rglob("*.py"):
        tree=ast.parse(source.read_text(encoding="utf-8-sig"))
        for function in ast.walk(tree):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(function) is None:
                missing_docstrings.append(f"{source.name}:{function.name}")
    assert not missing_docstrings, f"Missing function documentation: {missing_docstrings}"
    for relative in ["paper/texas-water-intake.pdf", "docs/index.html", "docs/.nojekyll", "docs/paper.pdf", "docs/downloads/monthly_predictions.csv"]:
        assert (ROOT / relative).is_file(), f"Missing {relative}"
    equal(pd.read_csv(ROOT / "docs/downloads/model_monthly.csv").self_supplied_billion_gallons,
          data.self_supplied_billion_gallons, "Dashboard data")
    assert (ROOT / "paper/texas-water-intake.pdf").read_bytes() == (ROOT / "docs/paper.pdf").read_bytes(), "Rebuild dashboard to update its paper PDF."
    print("PASS: function documentation, dashboard resources and publication PDF.")


if __name__ == "__main__":
    main()
