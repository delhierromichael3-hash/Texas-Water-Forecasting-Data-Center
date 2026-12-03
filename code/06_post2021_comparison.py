# Purpose: Refit through 2021 and predict 2022–2025 without intake updates.
# Inputs: data/clean/model_monthly.csv and saved validation results.
# Outputs: output/tables/post2021_* and unadjusted ETS validation results.
# Run from the repository root: uv run python code/06_post2021_comparison.py

"""Fixed-origin 2022–2025 comparison, with specifications set before that period.

Refit through December 2021; never update using 2022–2025 intake. Adjusted
predictions condition on observed weather/population. ETS and seasonal naive
are unadjusted benchmarks with a different information set. No causal effect
or post-period model selection is estimated here.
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
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
module_spec = importlib.util.spec_from_file_location(
    "water_model_comparison", SCRIPT_DIR / "05_compare_adjusted_models.py")
core = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(core)
config = core.config
TARGET = core.TARGET
ADJUSTED_MODELS = ("Month dummies + AR1", "AR1 + seasonal AR1", "Adjusted SARIMA")
ETS_NAME = "ETS(A,A,A)"
COLORS = {**{name: spec["color"] for name, spec in core.SPECS.items()},
          ETS_NAME: "#7A4E9B", "Seasonal naive": "#777777"}


def read_periods() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the monthly data and split initial fitting from validation."""
    data = pd.read_csv(config.PROCESSED_DIR / "model_monthly.csv", parse_dates=["date"])
    data = data.set_index("date").sort_index()
    core.require(not data.index.has_duplicates, "Duplicate model-series dates.")
    data = data.loc[f"{config.START_YEAR}-01-01":f"{config.END_YEAR}-12-01"].copy()
    expected = pd.date_range(f"{config.START_YEAR}-01-01", f"{config.END_YEAR}-12-01", freq="MS")
    core.require(data.index.equals(expected), "Missing or unexpected study months; run script 03.")
    required = [TARGET, "temperature_pop_weighted", "precip_in_pop_weighted", "population"]
    core.require(np.isfinite(data[required].to_numpy()).all(), "Missing/non-finite intake or controls.")
    core.require(config.TEMPERATURE_UNIT == "F", "The temperature specification requires Fahrenheit.")
    data = data.asfreq("MS")
    train = data.loc[data.index < pd.Timestamp(config.COMPARISON_START)].copy()
    comparison = data.loc[data.index >= pd.Timestamp(config.COMPARISON_START)].copy()
    core.require(len(train) == 144 and len(comparison) == 48,
                 "Expected 144 months of 2010–2021 training and 48 months of 2022–2025 comparison.")
    return train, comparison


def fit_ets(y: pd.Series) -> tuple[object, dict]:
    # This is the draft's existing AAA benchmark, not another specification search.
    """Fit the existing unadjusted ETS(A,A,A) benchmark and record convergence."""
    model = ETSModel(y, error="add", trend="add", damped_trend=False,
                     seasonal="add", seasonal_periods=12, initialization_method="estimated")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit(maxiter=3000, disp=False)
    converged = bool(result.mle_retvals.get("converged", False))
    core.require(converged and np.isfinite(result.params).all(),
                 "ETS did not converge; inspect this benchmark before reporting its forecasts.")
    return result, {"converged": converged, "warnings": [str(w.message) for w in caught]}


def ets_predictions(result: object, later: pd.DataFrame) -> pd.DataFrame:
    # AAA has analytical prediction intervals; no simulation/random seed needed.
    """Produce additive ETS point predictions and analytical monthly intervals."""
    interval = result.get_prediction(start=later.index[0], end=later.index[-1],
                                     method="exact").summary_frame(alpha=.05)
    core.require(interval.index.equals(later.index), "ETS forecast dates do not match the comparison.")
    frame = pd.DataFrame({"model": ETS_NAME, "actual": later[TARGET],
                          "forecast": interval["mean"], "lower_95": interval["pi_lower"],
                          "upper_95": interval["pi_upper"]}, index=later.index)
    core.require(np.isfinite(frame.select_dtypes(include="number")).all().all(),
                 "Non-finite ETS predictions or bands.")
    core.require((frame.lower_95 <= frame.forecast).all() and
                 (frame.forecast <= frame.upper_95).all(), "Invalid ETS prediction intervals.")
    frame["actual_minus_forecast"] = frame.actual - frame.forecast
    frame.index.name = "date"
    return frame


def validate_ets() -> tuple[pd.DataFrame, dict]:
    """Evaluate the unchanged ETS benchmark over the fixed 2020–2021 holdout."""
    initial, holdout = core.read_periods()
    print("Checking the existing ETS(A,A,A) benchmark: fit 2010–2019, predict 2020–2021...", flush=True)
    result, info = fit_ets(initial[TARGET])
    predictions = ets_predictions(result, holdout)
    error = predictions.actual_minus_forecast
    score = pd.DataFrame([{"model": ETS_NAME, "MAE": error.abs().mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)), "mean_actual_minus_forecast": error.mean(),
        "converged": True, "AIC_record_only": result.aic, "BIC_record_only": result.bic,
        "validation_months": len(holdout), "information_set": "unadjusted intake-only benchmark"}])
    predictions.to_csv(config.TABLE_DIR / "ets_validation_predictions.csv", date_format="%Y-%m-%d")
    score.to_csv(config.TABLE_DIR / "ets_validation_scores.csv", index=False)
    # Combine only when script 05's saved forecasts match this validation dataset.
    path = config.TABLE_DIR / "adjusted_model_validation_predictions.csv"
    score_path = config.TABLE_DIR / "adjusted_model_validation_scores.csv"
    combined = score.copy()
    if path.is_file() and score_path.is_file():
        saved = pd.read_csv(path, parse_dates=["date"])
        models = set(ADJUSTED_MODELS) | {"Seasonal naive"}
        for name in models:
            check = saved.loc[saved.model.eq(name)].set_index("date").sort_index()
            core.require(check.index.equals(holdout.index) and
                         np.allclose(check.actual, holdout[TARGET], rtol=0, atol=1e-8),
                         "Saved validation forecasts are stale; rerun script 05 first.")
        prior = pd.read_csv(score_path)
        prior = prior.loc[prior.model.isin(models)].copy()
        core.require(set(prior.model) == models and not prior.model.duplicated().any(),
                     "Saved validation scores are incomplete; rerun script 05 first.")
        prior["information_set"] = np.where(prior.model.eq("Seasonal naive"),
            "unadjusted intake-only benchmark", "conditional on observed weather/population")
        combined = pd.concat([prior, score], ignore_index=True)
    else:
        print("Script 05's saved comparison is missing; showing the ETS validation row only.", flush=True)
    combined.to_csv(config.TABLE_DIR / "validation_scores_with_ets.csv", index=False)
    print("\n2020–2021 VALIDATION (not the 2022–2025 intake gap):")
    print(combined[["model", "MAE", "RMSE", "mean_actual_minus_forecast"]].to_string(
        index=False, float_format=lambda value: f"{value:.3f}"), flush=True)
    info.update({"specification": "ETS(A,A,A), retained from the rough draft; no new order search",
                 "training": ["2010-01", "2019-12"], "validation": ["2020-01", "2021-12"],
                 "selection_limitation": "The draft selected AAA using this same validation period; this is not independent confirmation."})
    return score, info


def forecast_models(train: pd.DataFrame, later: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    # make_designs centers using the supplied TRAINING data only. County weather
    # aggregation weights remain those frozen in script 03 (initial 2010–2019).
    """Fit through 2021 and generate aligned fixed-origin model and benchmark forecasts."""
    designs, centering = core.make_designs(train, later)
    results, attempts, frames = {}, {}, []
    for name in ADJUSTED_MODELS:
        print(f"Refitting {name} through {train.index[-1]:%Y-%m}...", flush=True)
        result, attempt = core.fit_candidate(name, train[TARGET], designs[name][0])
        core.require(bool(result.mle_retvals.get("converged", False)),
                     f"{name}: final fit did not converge. Resolve this before reporting results.")
        results[name], attempts[name] = result, attempt
        frames.append(core.prediction_table(name, result, later, designs[name][1]))
    print("Refitting the unadjusted ETS(A,A,A) benchmark through December 2021...", flush=True)
    ets, ets_info = fit_ets(train[TARGET])
    results[ETS_NAME], attempts[ETS_NAME] = ets, ets_info
    frames.extend([ets_predictions(ets, later), core.naive_predictions(train, later)])
    predictions = pd.concat(frames)
    predictions["information_set"] = np.where(predictions.model.isin(ADJUSTED_MODELS),
        "conditional on observed weather/population", "unadjusted intake-only benchmark")
    return predictions, results, centering, attempts


def summarize_gaps(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute annual gaps and descriptive monthly departures by model."""
    annual_rows, summary_rows = [], []
    for name, frame in predictions.groupby("model", sort=False):
        has_bands = bool(frame[["lower_95", "upper_95"]].notna().all().all())
        error = frame.actual_minus_forecast
        summary_rows.append({"model": name, "months": len(frame),
            "observed_total_billion_gallons": frame.actual.sum(),
            "predicted_total_billion_gallons": frame.forecast.sum(),
            "total_gap_billion_gallons": error.sum(),
            "gap_percent_of_prediction": 100 * error.sum() / frame.forecast.sum(),
            "mean_monthly_gap": error.mean(),
            "months_above_point_prediction": int(frame.actual.gt(frame.forecast).sum()),
            "months_above_upper_95": int(frame.actual.gt(frame.upper_95).sum()) if has_bands else pd.NA,
            "months_below_lower_95": int(frame.actual.lt(frame.lower_95).sum()) if has_bands else pd.NA,
            "descriptive_gap_slope_per_year": 12 * np.polyfit(np.arange(len(frame)), error, 1)[0],
            "prediction_intervals_available": has_bands})
        for year, part in frame.groupby(frame.index.year):
            core.require(len(part) == 12, f"{name}: incomplete annual total for {year}.")
            actual, predicted = part.actual.sum(), part.forecast.sum()
            annual_rows.append({"year": int(year), "model": name, "actual": actual,
                "predicted": predicted, "gap": actual - predicted,
                "gap_percent_of_prediction": 100 * (actual - predicted) / predicted,
                "months_above_upper_95": int(part.actual.gt(part.upper_95).sum()) if has_bands else pd.NA})
    annual, summary = pd.DataFrame(annual_rows), pd.DataFrame(summary_rows)
    for column in ["months_above_upper_95", "months_below_lower_95"]:
        summary[column] = summary[column].astype("Int64")
    annual["months_above_upper_95"] = annual["months_above_upper_95"].astype("Int64")
    return annual, summary


def save_show(fig: object, filename: str) -> None:
    """Save the figure and display it when the backend permits."""
    fig.savefig(config.FIGURE_DIR / filename, dpi=200, bbox_inches="tight")
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def plot_results(predictions: pd.DataFrame, annual: pd.DataFrame) -> None:
    # One model per panel avoids hiding predictions under overlapping bands.
    """Plot post-2021 predictions, monthly gaps and annual totals by model family."""
    for names, filename, title in [
        (ADJUSTED_MODELS, "post2021_adjusted_predictions.png", "2022–2025 conditional predictions"),
        ((ETS_NAME, "Seasonal naive"), "post2021_benchmarks.png", "2022–2025 unadjusted benchmarks")]:
        fig, axes = plt.subplots(len(names), 1, figsize=(11, 3.2 * len(names)), sharex=True, sharey=True)
        for axis, name in zip(np.atleast_1d(axes), names):
            frame = predictions.loc[predictions.model.eq(name)]
            axis.plot(frame.index, frame.actual, color="#222222", label="Actual intake", linewidth=1.5)
            axis.plot(frame.index, frame.forecast, color=COLORS[name], label="Prediction", linewidth=1.5)
            if frame.lower_95.notna().all():
                axis.fill_between(frame.index, frame.lower_95, frame.upper_95,
                                  color=COLORS[name], alpha=.15, label="Pointwise 95% prediction interval")
                above = frame.actual.gt(frame.upper_95)
                axis.scatter(frame.index[above], frame.actual[above], color="#B33A3A", s=15,
                             zorder=4, label="Above upper 95% band")
            axis.set_title(name, loc="left", fontsize=10)
            axis.set_ylabel("Billion gallons/month")
            axis.grid(axis="y", alpha=.2)
            axis.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlim(frame.index[0], frame.index[-1])
        axes[-1].xaxis.set_major_locator(mdates.YearLocator())
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        fig.suptitle(title + "; models fitted through December 2021", fontsize=12)
        fig.text(.5, .015, "Bands exclude parameter uncertainty and, for adjusted models, control uncertainty. "
                 "No seasonal-naive interval is estimated.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, .96), h_pad=2)
        save_show(fig, filename)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5))
    for name in [*ADJUSTED_MODELS, ETS_NAME, "Seasonal naive"]:
        frame = predictions.loc[predictions.model.eq(name)]
        part = annual.loc[annual.model.eq(name)]
        style = "--" if name in [ETS_NAME, "Seasonal naive"] else "-"
        axes[0].plot(frame.index, frame.actual_minus_forecast, label=name,
                     color=COLORS[name], linestyle=style, linewidth=1.2)
        axes[1].plot(part.year, part.gap, marker="o", color=COLORS[name], linestyle=style)
    axes[0].set_title("Monthly gap: actual intake minus prediction", loc="left")
    axes[0].set_ylabel("Billion gallons/month")
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    axes[0].xaxis.set_major_locator(mdates.YearLocator())
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_xlim(predictions.index.min(), predictions.index.max())
    axes[1].set_title("Annual gaps", loc="left")
    axes[1].set_ylabel("Billion gallons/year")
    axes[1].set_xticks(sorted(annual.year.unique()))
    for axis in axes:
        axis.axhline(0, color="#555555", linewidth=.8)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("2022–2025 intake gaps; positive values mean actual intake exceeded prediction")
    fig.tight_layout(rect=(0, 0, 1, .96), h_pad=2)
    save_show(fig, "post2021_intake_gaps.png")


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    for directory in [config.TABLE_DIR, config.FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    _, ets_validation_info = validate_ets()
    train, comparison = read_periods()
    predictions, results, centering, attempts = forecast_models(train, comparison)
    annual, summary = summarize_gaps(predictions)
    residuals, ljung, burn = core.diagnostics({name: results[name] for name in ADJUSTED_MODELS}, train)
    predictions.to_csv(config.TABLE_DIR / "post2021_monthly_predictions.csv", date_format="%Y-%m-%d")
    annual.to_csv(config.TABLE_DIR / "post2021_annual_gaps.csv", index=False)
    summary.to_csv(config.TABLE_DIR / "post2021_gap_summary.csv", index=False)
    centering.rename(columns={"validation_months_outside_training_range":
                             "comparison_months_outside_training_range"}).to_csv(
                                 config.TABLE_DIR / "post2021_control_centering.csv", index=False)
    residuals.to_csv(config.TABLE_DIR / "post2021_fit_training_residuals.csv", date_format="%Y-%m-%d")
    ljung.to_csv(config.TABLE_DIR / "post2021_fit_ljung_box.csv", index=False)
    pd.concat([core.coefficient_table(name, results[name]) for name in ADJUSTED_MODELS],
              ignore_index=True).to_csv(config.TABLE_DIR / "post2021_adjusted_coefficients.csv", index=False)
    (config.TABLE_DIR / "post2021_model_summaries.txt").write_text(
        "\n\n".join(f"{name}\n{'=' * len(name)}\n{result.summary()}" for name, result in results.items()), encoding="utf-8")
    wide = annual.pivot(index="year", columns="model", values=["predicted", "gap"])
    wide.columns = [f"{measure} | {name}" for measure, name in wide.columns]
    wide.insert(0, "actual", annual.groupby("year").actual.first())
    wide.to_csv(config.TABLE_DIR / "post2021_annual_totals.csv")
    metadata = {
        "training": ["2010-01", "2021-12"], "comparison": ["2022-01", "2025-12"],
        "forecast_origin": "2021-12", "training_months": len(train), "comparison_months": len(comparison),
        "post2021_intake_used_for_fitting_or_updating": False,
        "adjusted_models": {name: core.SPECS[name] for name in ADJUSTED_MODELS},
        "ETS_validation": ets_validation_info, "optimizer_attempts": attempts,
        "common_discarded_training_residual_months": burn,
        "interpretation": {
            "conditional": "Adjusted models receive observed post-2021 weather and population. These are retrospective conditional predictions, not forecasts with controls known in December 2021.",
            "benchmarks": "ETS(A,A,A) and seasonal naive use only pre-2022 intake; their information set differs from adjusted models. No seasonal-naive prediction interval is estimated.",
            "scaling": "Control centering uses 2010–2021 only. Geographic inclusion and weather aggregation weights remain frozen using initial 2010–2019 data from script 03.",
            "bands": "Pointwise two-sided 95% prediction intervals assume the fitted model and fixed estimated parameters; adjusted bands condition on supplied controls. They exclude parameter/control uncertainty and are not simultaneous 48-month bands.",
            "exceedances": "Counts of months above the upper band are descriptive. Serial dependence means they are not independent tests or a binomial significance test.",
            "annual_totals": "Annual gaps sum the twelve monthly actual-minus-predicted values. Monthly interval endpoints are NOT summed into an annual interval.",
            "trend": "Gap slope is a descriptive linear slope in billion gallons per month per elapsed year. It has no hypothesis-test p-value.",
            "selection": "No specifications are chosen or ranked using the 2022–2025 outcomes. The original adjusted seasonal-difference model is retained as a sensitivity reference; the extra ordinary-MA check is not carried forward.",
            "causality": "An unexplained intake gap does not establish a data-center effect. Reporting changes, geographic aggregation, omitted variables, and model misspecification remain possible explanations.",
            "remaining_work": "This file does not perform QLR, a county comparison, utility-exclusion robustness, or a separate detrended-model sensitivity check.",
        },
        "references": {"ETS_intervals": "https://www.statsmodels.org/stable/generated/statsmodels.tsa.exponential_smoothing.ets.ETSResults.get_prediction.html"},
    }
    (config.TABLE_DIR / "post2021_run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n2022–2025 ANNUAL TOTALS AND GAPS — billion gallons:")
    print(annual[["year", "model", "actual", "predicted", "gap"]].to_string(
        index=False, float_format=lambda value: f"{value:.3f}"))
    print("\n2022–2025 GAP SUMMARY (48 months per model):")
    print(summary[["model", "mean_monthly_gap", "total_gap_billion_gallons",
                   "months_above_upper_95", "descriptive_gap_slope_per_year"]].to_string(
                       index=False, float_format=lambda value: f"{value:.3f}"))
    print("<NA> means no prediction interval was estimated; it does not mean zero exceedances.")
    print("Positive gaps mean actual intake exceeded prediction. The slope is descriptive, not a significance test.")
    print("\nFinal-fit training Ljung–Box checks (approximate):")
    print(ljung[["model", "lag", "lb_pvalue_approximate"]].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"))
    for name in ADJUSTED_MODELS:
        result = results[name]
        if "ma.S.L12" in result.params and result.params["ma.S.L12"] <= -.98:
            print(f"Boundary flag: {name} seasonal MA = {result.params['ma.S.L12']:.4f}.")
    print("Adjusted predictions use observed weather/population; ETS and naive are unadjusted benchmarks.")
    print("Saved tables to output/tables. Displaying and saving three figures...", flush=True)
    plot_results(predictions, annual)


if __name__ == "__main__":
    main()
