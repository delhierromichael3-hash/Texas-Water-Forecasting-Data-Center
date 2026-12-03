# Purpose: Examine initial-training stationarity, trends and correlations.
# Inputs: data/clean/model_monthly.csv, 2010–2019 only.
# Outputs: output/tables/pre_model_* and output/figures/pre_model_*.
# Run from the repository root: uv run python code/04_pre_model_checks.py

"""Initial-training diagnostics only; no forecasts or automatic model choice.

Read model_monthly.csv from stage 03. ADF/KPSS tables for original monthly
inputs and the seasonally differenced water series are saved separately.
Constant versus constant-plus-trend describes the TEST EQUATION, not a data
transformation. Population has annual estimates and is reviewed annually.

Run: uv run python code/04_pre_model_checks.py
In Positron, run this file in the Python Console to also display plots.
"""
from __future__ import annotations

import importlib
import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.tsa.stattools import adfuller, kpss

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import config  # noqa: E402
config = importlib.reload(config)

ADF_MAX_LAGS = 24
ADF_SELECTION = "AIC"
KPSS_BANDWIDTH = "auto"
DIAGNOSTIC_LAGS = 12
PLOT_LAGS = 36


def require(condition: bool, message: str) -> None:
    """Raise ValueError when a required data or model condition fails."""
    if not condition:
        raise ValueError(message)


def read_training() -> pd.DataFrame:
    """Load only observations before the validation cutoff."""
    file = config.PROCESSED_DIR / "model_monthly.csv"
    require(file.is_file(), "Run code/03_build_model_series.py first.")
    data = pd.read_csv(file, parse_dates=["date"]).set_index("date").sort_index()
    require(not data.index.has_duplicates, "Duplicate monthly dates.")
    training = data.loc[(data.index >= pd.Timestamp(config.START_YEAR, 1, 1)) &
                        (data.index < pd.Timestamp(config.VALIDATION_START))].copy()
    expected = pd.date_range(f"{config.START_YEAR}-01-01",
                              pd.Timestamp(config.VALIDATION_START) - pd.offsets.MonthBegin(1), freq="MS")
    require(training.index.equals(expected), "Initial training has missing or unexpected months.")
    columns = ["self_supplied_billion_gallons", "temperature_pop_weighted",
               "precip_in_pop_weighted", "population"]
    require(set(columns) <= set(training.columns), "The model file lacks expected columns.")
    require(training[columns].notna().all().all() and
            np.isfinite(training[columns].to_numpy()).all(), "Missing/non-finite training inputs.")
    require(training.groupby(training.index.year)["population"].nunique().eq(1).all(),
            "Population no longer represents a single estimate per year.")
    require(len(training) > 2 * (PLOT_LAGS + 12), "Too few months for these diagnostic settings.")
    return training


def p_text(value: float, bounded: bool = False) -> str:
    """Format test p-values, preserving lookup-table bounds when requested."""
    if bounded and value >= 0.10:
        return ">=0.100"
    if bounded and value <= 0.01:
        return "<=0.010"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def run_tests(series: pd.Series, variable: str, version: str) -> pd.DataFrame:
    """Run ADF and KPSS specifications and check ADF residual dependence."""
    values = series.to_numpy(dtype=float)
    require(np.isfinite(values).all() and np.ptp(values) > 0,
            f"{variable}, {version}: a complete nonconstant series is required.")
    rows = []
    for regression, label in [("c", "Constant"), ("ct", "Constant + linear trend")]:
        adf = adfuller(values, maxlag=ADF_MAX_LAGS, regression=regression,
                      autolag=ADF_SELECTION, regresults=True, result_object=True)
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            stationary = kpss(values, regression=regression, nlags=KPSS_BANDWIDTH,
                               result_object=True)
        bg = acorr_breusch_godfrey(adf.resstore.resols, nlags=DIAGNOSTIC_LAGS,
                                  result_object=False)
        rows.append({
            "variable": variable, "data_tested": version, "test_equation_terms": label,
            "first_input_month": series.index[0].strftime("%Y-%m"),
            "last_input_month": series.index[-1].strftime("%Y-%m"), "input_months": len(values),
            "adf_statistic": float(adf.statistic), "adf_pvalue": float(adf.pvalue),
            "adf_p_display": p_text(adf.pvalue), "adf_lags": int(adf.lags),
            "adf_effective_observations": int(adf.nobs), "adf_max_lags": ADF_MAX_LAGS,
            "adf_lag_selection": ADF_SELECTION,
            "adf_critical_value_5pct": float(adf.critical_values["5%"]),
            "kpss_statistic": float(stationary.statistic), "kpss_pvalue_returned": float(stationary.pvalue),
            "kpss_p_display": p_text(stationary.pvalue, bounded=True),
            "kpss_bandwidth_lags": int(stationary.lags),
            "kpss_warning": " | ".join(str(item.message) for item in messages),
            "adf_regression_bg_lags": DIAGNOSTIC_LAGS,
            "adf_regression_bg_lm": float(bg[0]), "adf_regression_bg_pvalue": float(bg[1]),
            "adf_residual_correlation_flag_5pct": bool(bg[1] < .05),
            "adf_reject_unit_root_5pct": bool(adf.pvalue < .05),
            "kpss_reject_stationarity_5pct": bool(stationary.pvalue < .05),
        })
    return pd.DataFrame(rows)


def correlation_versions(training: pd.DataFrame) -> dict[str, pd.Series]:
    """Return original, month-adjusted and seasonally differenced series."""
    water = training["self_supplied_billion_gallons"]
    # Estimated month effects are used for DESCRIPTIVE plots only. Standard
    # unit-root p-values are not applied to these estimated regression residuals.
    month_effects = water.groupby(water.index.month).transform("mean")
    return {"Original intake": water,
            "Month effects removed; no differencing": water - month_effects,
            "Intake minus 12 months earlier": water.diff(12).dropna()}


def plot_correlations(training: pd.DataFrame) -> None:
    """Plot ACF and PACF for the alternative identification series."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for row, (label, values) in enumerate(correlation_versions(training).items()):
        plot_acf(values, lags=PLOT_LAGS, zero=False, alpha=.05, ax=axes[row, 0],
                  title=f"{label}: ACF")
        plot_pacf(values, lags=PLOT_LAGS, zero=False, method="ywm", alpha=.05,
                   ax=axes[row, 1], title=f"{label}: PACF")
        for axis in axes[row]:
            axis.set_xticks([1, 6, 12, 18, 24, 30, 36])
            axis.set_xlabel("Lag (months)")
            axis.set_ylim(-1, 1)
            axis.set_xlim(.4, PLOT_LAGS + .6)
            axis.set_title(axis.get_title(), fontsize=10)
            axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Water-intake identification plots: initial training, "
                 f"{training.index[0].year}–{training.index[-1].year}", fontsize=13)
    fig.tight_layout(rect=(0, .02, 1, .96), h_pad=2)
    fig.text(.5, .008, "Rows show alternative views of the same training series. "
             "The plots do not establish that differencing is required.", ha="center", fontsize=9)
    fig.savefig(config.FIGURE_DIR / "pre_model_water_acf_pacf.png", dpi=200)
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def describe_trends(training: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Summarize training trends and annual population estimates."""
    water = training["self_supplied_billion_gallons"]
    adjusted = correlation_versions(training)["Month effects removed; no differencing"] + water.mean()
    time = np.arange(len(training), dtype=float)
    water_coefficients = np.polyfit(time, adjusted, 1)
    annual = training.groupby(training.index.year)["population"].first()
    annual_time = annual.index.to_numpy(dtype=float) - annual.index.min()
    population_coefficients = np.polyfit(annual_time, annual.to_numpy(dtype=float), 1)
    fitted_population = np.polyval(population_coefficients, annual_time)
    total_variation = np.sum((annual.to_numpy() - annual.mean()) ** 2)
    population_r2 = float(1 - np.sum((annual - fitted_population) ** 2) / total_variation) if total_variation > 0 else None
    summary = {
        "annual_population_observations": len(annual),
        "population_first_year": int(annual.index.min()), "population_last_year": int(annual.index.max()),
        "population_first_estimate": int(annual.iloc[0]), "population_last_estimate": int(annual.iloc[-1]),
        "population_linear_slope_people_per_year_descriptive": float(population_coefficients[0]),
        "population_linear_fit_r_squared_descriptive": population_r2,
        "month_adjusted_water_linear_slope_billion_gallons_per_year_descriptive": float(water_coefficients[0] * 12),
        "formal_population_unit_root_test_run": False,
    }
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    axes[0].plot(training.index, adjusted, color="#26547C", linewidth=1.3, label="Calendar-month means removed; overall mean retained")
    axes[0].plot(training.index, np.polyval(water_coefficients, time), color="#966034", linestyle="--", label="Descriptive linear trend")
    axes[0].set_title("Water intake after removing the fixed calendar-month pattern", loc="left", fontsize=11)
    axes[0].set_ylabel("Billion gallons/month")
    dates = pd.to_datetime(annual.index.astype(str) + "-07-01")
    axes[1].plot(dates, annual / 1e6, "o-", color="#6B4E7D", label="Annual July 1 estimates")
    axes[1].plot(dates, fitted_population / 1e6, color="#966034", linestyle="--", label="Descriptive linear trend")
    axes[1].set_title(f"Population: {len(annual)} annual observations", loc="left", fontsize=11)
    axes[1].set_ylabel("Million residents")
    for axis in axes:
        axis.legend(loc="best", frameon=False, fontsize=9)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_locator(mdates.YearLocator(2))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axis.set_xlim(training.index[0], training.index[-1])
        axis.set_xlabel("Year")
    fig.suptitle(f"Descriptive trend checks: {training.index[0].year}–{training.index[-1].year}", fontsize=13)
    fig.tight_layout(rect=(0, .04, 1, .95), h_pad=2)
    fig.text(.5, .012, "A fitted straight line does not establish trend stationarity. "
             "No residual unit-root test is applied to these fitted adjustments.", ha="center", fontsize=9)
    fig.savefig(config.FIGURE_DIR / "pre_model_trends.png", dpi=200)
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)
    annual_table = pd.DataFrame({"year": annual.index, "population": annual.to_numpy(),
                                 "linear_fit_population_descriptive": fitted_population})
    return summary, annual_table


def compact(table: pd.DataFrame) -> pd.DataFrame:
    """Select and format the console's stationarity-test summary columns."""
    display = table[["variable", "test_equation_terms", "adf_lags", "adf_p_display", "kpss_p_display"]].copy()
    display["BG p"] = [f"{value:.4f}" + ("*" if flagged else "") for value, flagged in zip(
        table["adf_regression_bg_pvalue"], table["adf_residual_correlation_flag_5pct"])]
    display["test_equation_terms"] = display["test_equation_terms"].replace({"Constant + linear trend": "Constant + trend"})
    return display.rename(columns={"variable": "Series", "test_equation_terms": "Test terms",
                                   "adf_lags": "ADF lags", "adf_p_display": "ADF p", "kpss_p_display": "KPSS p"})


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    training = read_training()
    for directory in [config.TABLE_DIR, config.FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    variables = {"Water": "self_supplied_billion_gallons", "Temperature": "temperature_pop_weighted",
                 "Precipitation": "precip_in_pop_weighted"}
    levels = pd.concat([run_tests(training[column], label, "Original monthly values")
                        for label, column in variables.items()], ignore_index=True)
    seasonal = run_tests(training["self_supplied_billion_gallons"].diff(12).dropna(),
                         "Water", "After 12-month differencing: y[t] - y[t-12]")
    levels.to_csv(config.TABLE_DIR / "pre_model_tests_levels.csv", index=False)
    seasonal.to_csv(config.TABLE_DIR / "pre_model_tests_seasonal_difference.csv", index=False)
    plot_correlations(training)
    trend_summary, annual_population = describe_trends(training)
    annual_population.to_csv(config.TABLE_DIR / "pre_model_population_annual.csv", index=False)
    summary = {
        "training_start": training.index[0].strftime("%Y-%m"),
        "training_end": training.index[-1].strftime("%Y-%m"), "monthly_observations": len(training),
        "validation_or_comparison_observations_used": False,
        "adf_max_lags": ADF_MAX_LAGS, "adf_lag_selection": ADF_SELECTION,
        "kpss_bandwidth": KPSS_BANDWIDTH,
        "adf_rows_with_residual_correlation_flag": int(pd.concat([levels, seasonal])["adf_residual_correlation_flag_5pct"].sum()),
        "descriptive_trends": trend_summary,
        "interpretation": {
            "adf_null": "Unit root in the input series under the stated test equation.",
            "kpss_null": "Level stationarity with a constant, or trend stationarity with constant plus linear trend.",
            "terms": "Constant and constant-plus-trend are test-equation assumptions. Neither label means that the input was differenced.",
            "versions": "The levels table uses original monthly values. The separate seasonal-difference table tests an exploratory transformation, not a requirement to use it in a model.",
            "seasonal_difference": "Stationarity after a 12-month difference does not establish that seasonal differencing was necessary. ADF/KPSS are not dedicated seasonal-unit-root tests.",
            "adf_diagnostics": "Breusch-Godfrey checks the fitted ADF regression's residual autocorrelation through lag 12. These p-values are approximate diagnostics, not unit-root p-values. Flagged ADF results need caution.",
            "kpss_bounds": "The returned KPSS p-value is capped by its lookup table. Endpoints are displayed conservatively as >=0.100 or <=0.010, with original warnings retained.",
            "month_adjustment": "Calendar-month effects are estimated on initial training only and used for descriptive ACF/PACF and trend plots. Standard unit-root p-values are not applied to these estimated residuals.",
            "population": f"Annual population repeated within a year is not {len(training)} independent population estimates. With only {trend_summary['annual_population_observations']} annual training observations, population is reviewed descriptively. Repeating it monthly does not resolve stationarity or justify an ordinary unit-root test as if measured monthly.",
            "trend": "A high descriptive trend R-squared does not prove trend stationarity. Population and a separate time trend may overlap strongly; their joint use needs review.",
            "model_choice": "No differencing, detrending, seasonal dummy, AR, or MA specification is selected automatically. Dynamic-regression error diagnostics and pre-2022 validation still matter.",
            "comparison_with_draft": "These checks use 2010–2019 initial training, not the draft's longer 2010–2021 period. Different periods, lag settings, and deterministic terms can produce different p-values.",
        },
        "references": {
            "adf": "https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html",
            "kpss": "https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html",
            "regression_errors": "https://otexts.com/fpp3/dynamic-regression.html",
        },
    }
    (config.TABLE_DIR / "pre_model_checks_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nInitial-training checks only: {training.index[0]:%Y-%m} to {training.index[-1]:%Y-%m}, {len(training)} months.")
    print("\nORIGINAL MONTHLY VALUES: no external differencing applied")
    print(compact(levels).to_string(index=False))
    print("\nSEPARATE EXPLORATORY CHECK: intake minus intake 12 months earlier")
    print(compact(seasonal).to_string(index=False))
    print("\nConstant versus constant + trend changes the test equation, not the input data.")
    print("ADF null: unit root. KPSS null: level/trend stationarity, depending on the terms.")
    print(f"ADF-regression residual-correlation flags: {summary['adf_rows_with_residual_correlation_flag']} of {len(levels) + len(seasonal)} rows.")
    print("BG p checks ADF-regression residuals, not unit roots. * marks BG p < 0.05; interpret flagged ADF results cautiously.")
    print("Selected ADF lags, test statistics, residual diagnostics, and KPSS bounds are in the saved tables.")
    print(f"\nPopulation: {trend_summary['annual_population_observations']} annual estimates; descriptive trend review only.")
    print("Differences from the draft's tests are expected: this uses 2010–2019 rather than 2010–2021.")
    print("Saved two figures and test/trend tables. No model or transformation was selected.")


if __name__ == "__main__":
    main()
