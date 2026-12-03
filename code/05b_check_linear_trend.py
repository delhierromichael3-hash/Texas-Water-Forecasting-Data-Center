# Purpose: Assess sensitivity to an added linear time trend.
# Inputs: data/clean/model_monthly.csv and the model definitions in script 05.
# Outputs: output/tables/trend_* and output/figures/trend_*.
# Run from the repository root: uv run python code/05b_check_linear_trend.py

"""One exploratory deterministic-trend sensitivity check, without differencing.

Compare the existing month-dummy + AR(1) model with the same model plus a
linear time regressor. Both retain temperature, precipitation, and population.
Fit 2010–2019 for fixed-origin 2020–2021 validation, then refit both through
2021 for a separate 2022–2025 sensitivity comparison. No automatic model
selection or standard ADF test on fitted/detrended residuals is performed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
module_spec = importlib.util.spec_from_file_location(
    "trend_comparison_core", SCRIPT_DIR / "05_compare_adjusted_models.py")
core = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(core)
config, TARGET = core.config, core.TARGET
BASELINE = "Month dummies + AR1"
WITH_TREND = "Month dummies + AR1 + linear trend"
NAMES = (BASELINE, WITH_TREND)
core.SPECS[WITH_TREND] = {**core.SPECS[BASELINE], "color": "#7A4E9B", "line_style": "--"}


def make_designs(train: pd.DataFrame, later: pd.DataFrame) -> tuple[dict, dict]:
    """Create aligned regression designs using training-only centering."""
    shared, _ = core.make_designs(train, later)
    x_train, x_later = shared[BASELINE]
    # Use calendar months, not a separate zero-based index for each segment.
    origin = train.index[0]

    def time_years(index: pd.DatetimeIndex) -> np.ndarray:
        """Express elapsed time in years using the fixed analysis origin."""
        return ((index.year - origin.year) * 12 + index.month - origin.month).to_numpy() / 12

    center = float(time_years(train.index).mean())
    trend_train, trend_later = x_train.copy(), x_later.copy()
    trend_train["linear_time_years"] = time_years(train.index) - center
    trend_later["linear_time_years"] = time_years(later.index) - center
    for frame in [trend_train, trend_later]:
        core.require(np.isfinite(frame.to_numpy()).all(), "Non-finite trend design values.")
    core.require(np.linalg.matrix_rank(trend_train) == trend_train.shape[1],
                 "Trend and controls are exactly collinear; this specification cannot be estimated.")
    core.require(trend_train.columns.equals(trend_later.columns), "Trend design columns do not match.")
    return {BASELINE: (x_train, x_later), WITH_TREND: (trend_train, trend_later)}, {
        "origin": origin.strftime("%Y-%m"), "training_mean_elapsed_years": center,
        "coefficient_unit": "billion gallons per month per elapsed year",
        "training_months": len(train), "forecast_months": len(later)}


def collinearity(design: pd.DataFrame, stage: str) -> dict:
    """Measure overlap between the time trend and other regressors."""
    time = design.linear_time_years.to_numpy()
    other = design.drop(columns="linear_time_years").to_numpy()
    fitted = other @ np.linalg.lstsq(other, time, rcond=None)[0]
    r2 = 1 - np.sum((time - fitted) ** 2) / np.sum((time - time.mean()) ** 2)
    vif = 1 / max(1 - r2, np.finfo(float).eps)
    nonconstant = design.drop(columns="const")
    standardized = (nonconstant - nonconstant.mean()) / nonconstant.std(ddof=0)
    standardized.insert(0, "const", 1.0)
    correlation = float(design.linear_time_years.corr(design.population_million))
    return {"stage": stage, "time_population_correlation": correlation,
            "time_VIF_given_all_other_regressors": float(vif),
            "standardized_design_condition_number": float(np.linalg.cond(standardized)),
            "high_overlap_descriptive_flag": bool(vif > 10),
            "note": "VIF > 10 is a descriptive flag, not a significance test or automatic exclusion rule."}


def fit_with_trend(y: pd.Series, design: pd.DataFrame, baseline: object) -> tuple[object, list]:
    """Fit the unchanged AR(1) model with one added linear time regressor."""
    model = core.SARIMAX(y, exog=design, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
                         trend="n", enforce_stationarity=True, enforce_invertibility=True,
                         simple_differencing=False, missing="raise")
    # Adding a zero time coefficient reproduces the nested baseline model.
    start = baseline.params.reindex(model.param_names, fill_value=0.0)
    attempts = []
    for method in ["lbfgs", "powell"]:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                # Tight tolerances matter when time and population overlap;
                # do not mistake a small first likelihood change for a flat optimum.
                options = {"pgtol": 1e-8, "factr": 1e4} if method == "lbfgs" else {}
                result = model.fit(start_params=start, method=method, maxiter=2000,
                                    disp=False, cov_type="opg", **options)
            finite = bool(np.isfinite(result.params).all() and np.isfinite(result.llf))
            converged = bool(result.mle_retvals.get("converged", False))
            attempts.append({"optimizer": method, "converged": converged,
                "finite_fit": finite, "log_likelihood": float(result.llf) if finite else None,
                "warnings": [str(w.message) for w in caught]})
            if finite:
                start = result.params
            if finite and converged and result.llf >= baseline.llf - .001:
                return result, attempts
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            attempts.append({"optimizer": method, "error": str(error), "converged": False})
    core.require(False, "Trend fit did not converge to at least the nested baseline likelihood; inspect before reporting.")


def run_stage(train: pd.DataFrame, later: pd.DataFrame, stage: str) -> dict:
    """Fit models using the supplied training period and predict the later period."""
    designs, time_metadata = make_designs(train, later)
    print(f"\n{stage}: fit {train.index[0]:%Y-%m} to {train.index[-1]:%Y-%m}; "
          f"predict {later.index[0]:%Y-%m} to {later.index[-1]:%Y-%m}.", flush=True)
    baseline, baseline_attempts = core.fit_candidate(BASELINE, train[TARGET], designs[BASELINE][0])
    core.require(bool(baseline.mle_retvals.get("converged", False)), "Baseline did not converge.")
    print("Fitting the same model with one added linear time trend...", flush=True)
    trended, trend_attempts = fit_with_trend(train[TARGET], designs[WITH_TREND][0], baseline)
    results = {BASELINE: baseline, WITH_TREND: trended}
    predictions = pd.concat([core.prediction_table(name, result, later, designs[name][1])
                             for name, result in results.items()])
    residuals, ljung, burn = core.diagnostics(results, train)
    scores = core.score_predictions(predictions, results, designs)
    coefficient_frames = []
    for name, result in results.items():
        frame = core.coefficient_table(name, result)
        frame.loc[frame.parameter.eq("linear_time_years"), "coefficient_unit"] = time_metadata["coefficient_unit"]
        frame.insert(0, "stage", stage)
        coefficient_frames.append(frame)
        row = scores.model.eq(name)
        for parameter, label in [("linear_time_years", "time_trend"), ("population_million", "population")]:
            for source, suffix in [(result.params, "coefficient"), (result.bse, "standard_error"),
                                   (result.pvalues, "approximate_pvalue")]:
                scores.loc[row, f"{label}_{suffix}"] = source.get(parameter, np.nan)
    scores.insert(0, "stage", stage)
    residuals["stage"], ljung["stage"] = stage, stage
    return {"predictions": predictions, "results": results, "scores": scores,
            "residuals": residuals, "ljung": ljung, "coefficients": pd.concat(coefficient_frames, ignore_index=True),
            "time_metadata": time_metadata, "collinearity": collinearity(designs[WITH_TREND][0], stage),
            "common_residual_burn": burn,
            "optimizer_attempts": {BASELINE: baseline_attempts, WITH_TREND: trend_attempts}}


def read_comparison() -> pd.DataFrame:
    """Load saved forecasts for the post-2021 comparison."""
    raw = pd.read_csv(config.PROCESSED_DIR / "model_monthly.csv", parse_dates=["date"]).set_index("date").sort_index()
    comparison = raw.loc[config.COMPARISON_START:f"{config.END_YEAR}-12-01"].copy()
    expected = pd.date_range(config.COMPARISON_START, f"{config.END_YEAR}-12-01", freq="MS")
    core.require(comparison.index.equals(expected), "Comparison dates must be the 48 months of 2022–2025.")
    required = [TARGET, "temperature_pop_weighted", "precip_in_pop_weighted", "population"]
    core.require(np.isfinite(comparison[required]).all().all(), "Missing comparison intake or controls.")
    return comparison.asfreq("MS")


def gap_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate actual-minus-predicted intake by model and year."""
    annual, summary = [], []
    for name, frame in predictions.groupby("model", sort=False):
        summary.append({"model": name, "months": len(frame),
            "observed_total": frame.actual.sum(), "predicted_total": frame.forecast.sum(),
            "total_gap": frame.actual_minus_forecast.sum(),
            "gap_percent_of_prediction": 100 * frame.actual_minus_forecast.sum() / frame.forecast.sum(),
            "mean_monthly_gap": frame.actual_minus_forecast.mean(),
            "months_above_upper_95": int(frame.actual.gt(frame.upper_95).sum()),
            "descriptive_gap_slope_per_year": 12 * np.polyfit(np.arange(len(frame)), frame.actual_minus_forecast, 1)[0]})
        for year, part in frame.groupby(frame.index.year):
            core.require(len(part) == 12, "Incomplete year in trend comparison.")
            annual.append({"year": int(year), "model": name, "actual": part.actual.sum(),
                "predicted": part.forecast.sum(), "gap": part.actual_minus_forecast.sum(),
                "months_above_upper_95": int(part.actual.gt(part.upper_95).sum())})
    return pd.DataFrame(annual), pd.DataFrame(summary)


def save_show(fig: object, filename: str) -> None:
    """Save the figure and display it when the backend permits."""
    fig.savefig(config.FIGURE_DIR / filename, dpi=200, bbox_inches="tight")
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def forecast_figure(predictions: pd.DataFrame, title: str, filename: str) -> None:
    """Plot actual intake, conditional predictions and prediction bands."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True)
    for axis, name in zip(axes, NAMES):
        frame = predictions.loc[predictions.model.eq(name)]
        color = core.SPECS[name]["color"]
        axis.plot(frame.index, frame.actual, color="#222222", label="Actual intake", linewidth=1.6)
        axis.plot(frame.index, frame.forecast, color=color, label="Prediction", linewidth=1.5)
        axis.fill_between(frame.index, frame.lower_95, frame.upper_95, color=color, alpha=.15,
                          label="Pointwise 95% prediction interval")
        axis.set_title(name, loc="left", fontsize=10)
        axis.set_ylabel("Billion gallons/month")
        axis.legend(loc="upper left", fontsize=8, frameon=False)
        axis.set_xlim(frame.index[0], frame.index[-1])
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    fig.suptitle(title)
    fig.text(.5, .015, "Both models use month dummies, AR(1), temperature, precipitation and population; "
             "neither differences the data.\nPredictions condition on observed controls; bands exclude parameter and control uncertainty.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .96), h_pad=2)
    save_show(fig, filename)


def residual_figure(validation: dict) -> None:
    """Plot fitted-model innovations and their autocorrelations."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, name in enumerate(NAMES):
        frame = validation["residuals"].loc[validation["residuals"].model.eq(name)]
        axes[row, 0].plot(frame.index, frame.standardized_innovation, color=core.SPECS[name]["color"])
        axes[row, 0].axhline(0, color="#555555", linewidth=.7)
        axes[row, 0].set_title(name + ": standardized innovations", fontsize=9)
        plot_acf(frame.standardized_innovation, lags=36, zero=False, ax=axes[row, 1],
                 title="Innovation ACF")
        axes[row, 1].set_ylim(-1, 1)
        axes[row, 1].set_xlabel("Lag (months)")
        for axis in axes[row]:
            axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Trend sensitivity: 2010–2019 training diagnostics after common initialization")
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2)
    save_show(fig, "trend_training_residuals.png")


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    for directory in [config.TABLE_DIR, config.FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    initial, holdout = core.read_periods()
    validation = run_stage(initial, holdout, "2020–2021 validation")
    print("\nVALIDATION ERRORS AND TRAINING INFORMATION CRITERIA:")
    print(validation["scores"][["model", "MAE", "RMSE", "mean_actual_minus_forecast",
        "AIC_record_only", "BIC_record_only"]].rename(columns={"AIC_record_only": "AIC", "BIC_record_only": "BIC"})
        .to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    print("AIC/BIC here compare the same undifferenced outcome, sample, and AR(1) likelihood framework.")
    # Post-2021 values are first read after initial validation is completed.
    comparison = read_comparison()
    final_train = pd.concat([initial, holdout]).asfreq("MS")
    core.require(len(final_train) == 144 and len(comparison) == 48, "Unexpected final training/comparison lengths.")
    final = run_stage(final_train, comparison, "2022–2025 sensitivity")
    annual, gaps = gap_tables(final["predictions"])
    for stage, result in [("validation", validation), ("post2021", final)]:
        result["predictions"].to_csv(config.TABLE_DIR / f"trend_{stage}_predictions.csv", date_format="%Y-%m-%d")
    validation["scores"].to_csv(config.TABLE_DIR / "trend_validation_scores.csv", index=False)
    annual.to_csv(config.TABLE_DIR / "trend_annual_gaps.csv", index=False)
    gaps.to_csv(config.TABLE_DIR / "trend_post2021_gap_summary.csv", index=False)
    pd.concat([validation["coefficients"], final["coefficients"]], ignore_index=True).to_csv(
        config.TABLE_DIR / "trend_coefficients.csv", index=False)
    pd.concat([validation["ljung"], final["ljung"]], ignore_index=True).to_csv(
        config.TABLE_DIR / "trend_ljung_box.csv", index=False)
    pd.concat([validation["residuals"], final["residuals"]]).to_csv(
        config.TABLE_DIR / "trend_training_residuals.csv", date_format="%Y-%m-%d")
    overlap = pd.DataFrame([validation["collinearity"], final["collinearity"]])
    overlap.to_csv(config.TABLE_DIR / "trend_collinearity.csv", index=False)
    (config.TABLE_DIR / "trend_model_summaries.txt").write_text("\n\n".join(
        f"{label}: {name}\n{result.summary()}" for label, stage in [("validation", validation), ("final", final)]
        for name, result in stage["results"].items()), encoding="utf-8")
    notes = {
        "model_equation": "intake_t = constant + calendar-month effects + weather/population controls + beta*time_years + u_t; u_t = phi*u_(t-1) + innovation_t",
        "order": [1, 0, 0], "seasonal_order": [0, 0, 0, 0],
        "validation_time": validation["time_metadata"], "final_time": final["time_metadata"],
        "validation_optimizer_attempts": validation["optimizer_attempts"],
        "final_optimizer_attempts": final["optimizer_attempts"],
        "interpretation": {
            "detrending": "Linear time is an exogenous regressor jointly estimated with controls, month effects and AR(1) errors. Predictions are already in original intake units; no external trend subtraction or extra add-back is applied.",
            "stationarity": "This is a candidate deterministic-trend specification with stationary AR(1) errors, not proof that the observed series is trend-stationary. The earlier ADF/KPSS constant-plus-trend evidence is inconclusive; the ADF regression also had a residual-correlation flag.",
            "inference": "No off-the-shelf ADF/KPSS p-values are calculated on fitted/detrended regression residuals. Reported time-coefficient p-values are approximate model-based coefficient tests, not unit-root tests.",
            "population": "Population remains in both models. High time/population overlap weakens separate coefficient identification; neither coefficient is interpreted causally.",
            "leakage": "Validation fits and control/time centering use 2010–2019 only. Final fits and centering use 2010–2021 only. No later intake updates either forecast; county weather weights remain fixed from script 03.",
            "exploratory": "This single sensitivity was added in response to draft feedback after earlier post-2021 results had been viewed. It is exploratory, not an untouched confirmatory test or a new model-order search.",
            "selection": "No final model is automatically selected or chosen for producing a preferred 2022–2025 gap.",
            "intervals": "Pointwise 95% prediction intervals condition on observed weather/population and fixed fitted parameters; they exclude parameter/control uncertainty and are not simultaneous 48-month bands.",
            "gaps": "Annual gaps sum monthly actual-minus-predicted values. Exceedance counts and gap slopes are descriptive, not independent significance tests or causal data-center effects.",
            "likelihood": "AIC/BIC comparisons in this two-model sensitivity use identical undifferenced outcomes and likelihood setup; do not rank them directly against the seasonally differenced models.",
        },
        "references": {"regression_with_ARMA_errors": "https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_sarimax_faq.html"},
    }
    (config.TABLE_DIR / "trend_run_summary.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print("\nLINEAR TIME COEFFICIENT (billion gallons/month per elapsed year):")
    print(pd.concat([validation["coefficients"], final["coefficients"]]).loc[
        lambda df: df.parameter.eq("linear_time_years"),
        ["stage", "estimate", "standard_error", "pvalue", "lower_95", "upper_95"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTIME/POPULATION OVERLAP (training data only):")
    print(overlap[["stage", "time_population_correlation", "time_VIF_given_all_other_regressors"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    if overlap.high_overlap_descriptive_flag.any():
        print("Flag: time and population overlap strongly; separate trend/population coefficients are uncertain.")
    print("\nTRAINING LJUNG–BOX CHECKS (approximate):")
    print(pd.concat([validation["ljung"], final["ljung"]])[["stage", "model", "lag", "lb_pvalue_approximate"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n2022–2025 ANNUAL GAPS — billion gallons:")
    print(annual.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n2022–2025 TOTAL GAP AND BAND EXCEEDANCES:")
    print(gaps[["model", "total_gap", "mean_monthly_gap", "months_above_upper_95"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    print("A time trend is NOT ordinary differencing. This check does not prove trend stationarity.")
    print("Earlier raw-series stationarity tests remain inconclusive; no new unit-root p-values are inferred from fitted residuals.")
    print("Saved trend_* tables. Displaying and saving three figures...", flush=True)
    forecast_figure(validation["predictions"], "Trend sensitivity: fixed-origin 2020–2021 validation; fit through 2019",
                    "trend_validation.png")
    residual_figure(validation)
    forecast_figure(final["predictions"], "Trend sensitivity: 2022–2025 conditional predictions; fit through 2021",
                    "trend_post2021_predictions.png")


if __name__ == "__main__":
    main()
