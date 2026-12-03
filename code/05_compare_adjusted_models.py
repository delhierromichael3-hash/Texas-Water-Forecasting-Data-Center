# Purpose: Fit and validate controlled AR-based candidates.
# Inputs: data/clean/model_monthly.csv, initial fit 2010–2019.
# Outputs: output/tables/adjusted_model_*; 2020–2021 predictions and diagnostics.
# Run from the repository root: uv run python code/05_compare_adjusted_models.py

"""Compare adjusted candidates and bounded ordinary-MA/seasonal-AR checks.

Fit 2010–2019 and predict 2020–2021 given observed controls. This script never
uses 2022–2025 values for fitting, diagnostics, scaling, or model comparison.
It does not select a final specification or refit through 2021.

Run in Positron's Python Console for plots, or use:
uv run python code/05_compare_adjusted_models.py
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
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import config  # noqa: E402
config = importlib.reload(config)

TARGET = "self_supplied_billion_gallons"
CONTROL_UNITS = {"temperature_F": "billion gallons per degree Fahrenheit",
                 "precipitation_in": "billion gallons per inch of monthly precipitation",
                 "population_million": "billion gallons per million residents"}
SPECS = {
    "Month dummies + AR1": {"order": (1, 0, 0), "seasonal_order": (0, 0, 0, 0),
                             "month_dummies": True, "constant": True, "arma_df": 1, "color": "#26547C", "line_style": "-"},
    "Adjusted SARIMA": {"order": (1, 0, 0), "seasonal_order": (0, 1, 1, 12),
                         "month_dummies": False, "constant": False, "arma_df": 2, "color": "#C46B2C", "line_style": "--"},
    "SARIMA + ordinary MA1": {"order": (1, 0, 1), "seasonal_order": (0, 1, 1, 12),
                               "month_dummies": False, "constant": False, "arma_df": 3, "color": "#7A4E9B", "line_style": "-."},
    "AR1 + seasonal AR1": {"order": (1, 0, 0), "seasonal_order": (1, 0, 0, 12),
                            "month_dummies": False, "constant": True, "arma_df": 2, "color": "#42745F", "line_style": ":"},
}
LB_LAGS = [12, 24]
MA_BOUNDARY_FLAG = .98


def require(condition: bool, message: str) -> None:
    """Raise ValueError when a required data or model condition fails."""
    if not condition:
        raise ValueError(message)


def read_periods() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the monthly data and split initial fitting from validation."""
    path = config.PROCESSED_DIR / "model_monthly.csv"
    require(path.is_file(), "Run code/03_build_model_series.py first.")
    require(getattr(config, "TEMPERATURE_UNIT", None) == "F",
            "Confirm Fahrenheit units in config.py before using this specification.")
    raw = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    require(not raw.index.has_duplicates, "Duplicate dates in the model dataset.")
    # Slice first: post-2021 outcomes and controls cannot affect this comparison.
    data = raw.loc[(raw.index >= pd.Timestamp(config.START_YEAR, 1, 1)) &
                   (raw.index < pd.Timestamp(config.COMPARISON_START))].copy()
    expected = pd.date_range(f"{config.START_YEAR}-01-01",
                              pd.Timestamp(config.COMPARISON_START) - pd.offsets.MonthBegin(1), freq="MS")
    require(data.index.equals(expected), "Missing or unexpected pre-comparison months.")
    required = [TARGET, "temperature_pop_weighted", "precip_in_pop_weighted", "population"]
    require(set(required) <= set(data.columns), "The model dataset lacks required columns.")
    require(data[required].notna().all().all() and np.isfinite(data[required]).all().all(),
            "Missing/non-finite training or validation values.")
    data = data.asfreq("MS")
    train = data.loc[data.index < pd.Timestamp(config.VALIDATION_START)].copy()
    validation = data.loc[data.index >= pd.Timestamp(config.VALIDATION_START)].copy()
    require(len(train) >= 60 and len(validation) > 0, "Insufficient training or validation data.")
    require(train.index[-1] + pd.offsets.MonthBegin(1) == validation.index[0], "Validation is not contiguous.")
    return train, validation


def controls(data: pd.DataFrame) -> pd.DataFrame:
    """Express temperature, precipitation and population in model units."""
    return pd.DataFrame({"temperature_F": data["temperature_pop_weighted"],
                         "precipitation_in": data["precip_in_pop_weighted"],
                         "population_million": data["population"] / 1e6}, index=data.index)


def make_designs(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Create aligned regression designs using training-only centering."""
    initial, later = controls(train), controls(validation)
    center = initial.mean()
    require(initial.std().gt(0).all(), "A training control is constant and needs specification review.")
    metadata = pd.DataFrame({"control": center.index, "training_mean": center.to_numpy(),
                             "training_min": initial.min().to_numpy(), "training_max": initial.max().to_numpy()})
    metadata["validation_months_outside_training_range"] = [int((later[c].lt(initial[c].min()) |
        later[c].gt(initial[c].max())).sum()) for c in center.index]
    metadata["coefficient_unit"] = metadata["control"].map(CONTROL_UNITS)
    initial, later = initial - center, later - center
    designs = {}
    for name, spec in SPECS.items():
        x_train, x_validation = initial.copy(), later.copy()
        if spec["constant"]:
            x_train.insert(0, "const", 1.0)
            x_validation.insert(0, "const", 1.0)
        if spec["month_dummies"]:
            # January is the reference month. Generate all eleven columns even
            # if a future forecast segment contains only some calendar months.
            for month in range(2, 13):
                x_train[f"month_{month:02d}"] = (x_train.index.month == month).astype(float)
                x_validation[f"month_{month:02d}"] = (x_validation.index.month == month).astype(float)
        x_train, x_validation = x_train.astype(float), x_validation.astype(float)
        require(x_train.columns.equals(x_validation.columns), "Forecast exogenous columns changed.")
        require(np.linalg.matrix_rank(x_train.to_numpy()) == x_train.shape[1],
                f"{name}: training regressors are not full rank.")
        designs[name] = (x_train, x_validation)
    return designs, metadata


def fit_candidate(name: str, y: pd.Series, exog: pd.DataFrame) -> tuple[object, list[dict]]:
    """Fit a named SARIMAX candidate and record optimizer attempts."""
    spec = SPECS[name]
    model = SARIMAX(y, exog=exog, order=spec["order"], seasonal_order=spec["seasonal_order"],
                    trend="n", enforce_stationarity=True, enforce_invertibility=True,
                    simple_differencing=False, missing="raise")
    attempts, results = [], []
    # One bounded optimizer retry is numerical repair of the SAME model,
    # not a search over specifications or validation outcomes.
    start = None
    for method in ["lbfgs", "powell"]:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = model.fit(start_params=start, method=method, maxiter=1000,
                                    disp=False, cov_type="opg")
            finite = bool(np.isfinite(result.llf) and np.isfinite(result.params).all())
            converged = bool(result.mle_retvals.get("converged", False))
            attempts.append({"optimizer": method, "converged": converged,
                             "finite_fit": finite, "log_likelihood": float(result.llf) if finite else None,
                             "warnings": [str(w.message) for w in caught]})
            if finite:
                results.append(result)
                start = result.params
            if finite and converged:
                return result, attempts
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
            attempts.append({"optimizer": method, "converged": False, "error": str(error)})
    require(bool(results), f"{name}: both optimizer attempts failed. Check model specification.")
    return max(results, key=lambda result: result.llf), attempts


def prediction_table(name: str, result: object, validation: pd.DataFrame,
                     exog: pd.DataFrame) -> pd.DataFrame:
    # Every horizon is predicted from the end of initial training. There is no
    # updating/refitting using validation intake at intermediate months.
    """Return fixed-origin point predictions and conditional intervals."""
    forecast = result.get_forecast(steps=len(validation), exog=exog).summary_frame(alpha=.05)
    require(forecast.index.equals(validation.index), f"{name}: forecast dates do not match validation.")
    frame = pd.DataFrame({"model": name, "actual": validation[TARGET], "forecast": forecast["mean"],
                          "lower_95": forecast["mean_ci_lower"], "upper_95": forecast["mean_ci_upper"]})
    require(np.isfinite(frame.select_dtypes(include="number")).all().all(), f"{name}: non-finite forecasts.")
    require((frame["lower_95"] <= frame["forecast"]).all() and
            (frame["forecast"] <= frame["upper_95"]).all(), "Invalid prediction interval ordering.")
    frame["actual_minus_forecast"] = frame["actual"] - frame["forecast"]
    frame.index.name = "date"
    return frame


def naive_predictions(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Repeat the final training year's monthly intake values."""
    require(len(train) >= 12, "Seasonal naive requires twelve training months.")
    last_year = train[TARGET].iloc[-12:].to_numpy()
    forecast = np.resize(last_year, len(validation))
    frame = pd.DataFrame({"model": "Seasonal naive", "actual": validation[TARGET], "forecast": forecast,
                          "lower_95": np.nan, "upper_95": np.nan}, index=validation.index)
    frame["actual_minus_forecast"] = frame["actual"] - frame["forecast"]
    frame.index.name = "date"
    return frame


def coefficient_table(name: str, result: object) -> pd.DataFrame:
    """Collect fitted coefficients, standard errors and parameter units."""
    intervals = result.conf_int(alpha=.05)
    constant_unit = ("billion gallons: January reference at centered controls" if SPECS[name]["month_dummies"]
                     else "billion gallons at centered controls")
    units = {**CONTROL_UNITS, "const": constant_unit,
             "ar.L1": "unitless", "ar.S.L12": "unitless", "ma.L1": "unitless", "ma.S.L12": "unitless", "sigma2": "(billion gallons)^2"}
    rows = []
    for parameter in result.params.index:
        unit = units.get(parameter, "billion gallons relative to January" if parameter.startswith("month_") else "")
        rows.append({"model": name, "parameter": parameter, "estimate": float(result.params[parameter]),
                     "standard_error": float(result.bse[parameter]), "pvalue": float(result.pvalues[parameter]),
                     "lower_95": float(intervals.loc[parameter].iloc[0]),
                     "upper_95": float(intervals.loc[parameter].iloc[1]), "coefficient_unit": unit})
    return pd.DataFrame(rows)


def diagnostics(results: dict, train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    # Discard the same initialization period for both models. The seasonal
    # model's integrated states are not comparable to ordinary residuals at t=1.
    """Collect standardized training innovations and Ljung–Box checks."""
    burn = max([12] + [int(max(result.loglikelihood_burn, result.nobs_diffuse)) for result in results.values()])
    require(len(train) - burn > max(LB_LAGS) + 10, "Too few residuals after initialization.")
    residual_frames, ljung_rows = [], []
    for name, result in results.items():
        standardized = np.asarray(result.filter_results.standardized_forecasts_error[0], dtype=float)[burn:]
        raw = np.asarray(result.resid, dtype=float)[burn:]
        require(np.isfinite(standardized).all() and np.isfinite(raw).all(), "Non-finite fitted innovations.")
        frame = pd.DataFrame({"model": name, "actual": train[TARGET].iloc[burn:],
                              "fitted_one_step": np.asarray(result.fittedvalues)[burn:],
                              "innovation_billion_gallons": raw, "standardized_innovation": standardized},
                             index=train.index[burn:])
        frame.index.name = "date"
        residual_frames.append(frame)
        model_df = SPECS[name]["arma_df"]
        lb = acorr_ljungbox(standardized, lags=LB_LAGS, model_df=model_df, return_df=True)
        for lag, row in lb.iterrows():
            ljung_rows.append({"model": name, "lag": int(lag), "lb_statistic": float(row.lb_stat),
                               "lb_pvalue_approximate": float(row.lb_pvalue), "arma_df_adjustment": model_df,
                               "diagnostic_observations": len(standardized), "discarded_initial_months": burn})
    return pd.concat(residual_frames), pd.DataFrame(ljung_rows), burn


def score_predictions(predictions: pd.DataFrame, results: dict, designs: dict) -> pd.DataFrame:
    """Compute validation errors and record each model's own information criteria."""
    rows = []
    for name, frame in predictions.groupby("model", sort=False):
        error = frame["actual_minus_forecast"]
        row = {"model": name, "validation_months": len(frame), "MAE": float(error.abs().mean()),
               "RMSE": float(np.sqrt(np.mean(error ** 2))), "mean_actual_minus_forecast": float(error.mean())}
        if name in results:
            result = results[name]
            seasonal_ma = float(result.params["ma.S.L12"]) if "ma.S.L12" in result.params else np.nan
            roots = np.abs(result.maroots)
            ar_roots = np.abs(result.arroots)
            seasonal_ar = float(result.params["ar.S.L12"]) if "ar.S.L12" in result.params else np.nan
            row.update({"converged": bool(result.mle_retvals.get("converged", False)),
                        "AIC_record_only": float(result.aic), "BIC_record_only": float(result.bic),
                        "seasonal_MA_coefficient": seasonal_ma,
                        "seasonal_MA_standard_error": float(result.bse["ma.S.L12"]) if "ma.S.L12" in result.params else np.nan,
                        "ordinary_MA_coefficient": float(result.params["ma.L1"]) if "ma.L1" in result.params else np.nan,
                        "ordinary_MA_standard_error": float(result.bse["ma.L1"]) if "ma.L1" in result.params else np.nan,
                        "seasonal_AR_coefficient": seasonal_ar,
                        "seasonal_AR_standard_error": float(result.bse["ar.S.L12"]) if "ar.S.L12" in result.params else np.nan,
                        "seasonal_AR_near_boundary": bool(np.isfinite(seasonal_ar) and abs(seasonal_ar) >= MA_BOUNDARY_FLAG),
                        "minimum_AR_root_modulus": float(ar_roots.min()) if len(ar_roots) else np.nan,
                        "seasonal_MA_near_minus_one": bool(np.isfinite(seasonal_ma) and seasonal_ma <= -MA_BOUNDARY_FLAG),
                        "minimum_MA_root_modulus": float(roots.min()) if len(roots) else np.nan,
                        "exog_matrix_condition_number": float(np.linalg.cond(designs[name][0].to_numpy())),
                        "validation_95pct_coverage": float((frame.actual.ge(frame.lower_95) & frame.actual.le(frame.upper_95)).mean()),
                        "covariance_has_nonfinite_entries": not bool(np.isfinite(result.cov_params()).all().all())})
        else:
            row.update({"converged": None, "seasonal_MA_near_minus_one": None})
        rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(predictions: pd.DataFrame, residuals: pd.DataFrame) -> None:
    """Plot validation predictions and training residual diagnostics."""
    fig, axis = plt.subplots(figsize=(11, 5))
    first = predictions.loc[predictions["model"].eq(next(iter(SPECS)))]
    axis.plot(first.index, first.actual, color="#1C1C1C", linewidth=1.8, label="Actual intake")
    for name, spec in SPECS.items():
        frame = predictions.loc[predictions["model"].eq(name)]
        axis.plot(frame.index, frame.forecast, color=spec["color"],
                  linestyle=spec["line_style"], linewidth=1.5, label=name)
        axis.fill_between(frame.index, frame.lower_95, frame.upper_95, color=spec["color"], alpha=.10)
    naive = predictions.loc[predictions["model"].eq("Seasonal naive")]
    axis.plot(naive.index, naive.forecast, color="#777777", linestyle=":", label="Seasonal naive")
    axis.set_title("Fixed-origin validation given observed weather and population", loc="left", fontsize=12)
    axis.set_ylabel("Billion gallons/month")
    axis.set_xlim(first.index[0], first.index[-1])
    axis.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axis.grid(axis="y", alpha=.2)
    axis.legend(loc="best", frameon=False, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .015, "Models fitted through December 2019. Shading: conditional 95% prediction intervals; "
             "control and parameter uncertainty excluded.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(config.FIGURE_DIR / "adjusted_model_validation.png", dpi=200)
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)

    # Two readable rows per figure: primary candidates and additional checks.
    names = list(SPECS)
    groups = [(names[:2], "Main candidates", "adjusted_model_residuals.png"),
              (names[2:], "Additional checks", "adjusted_model_sensitivity_residuals.png")]
    for models, title, filename in groups:
        if not models:
            continue
        fig, axes = plt.subplots(len(models), 2, figsize=(11, 3.5 * len(models)), squeeze=False)
        for row, name in enumerate(models):
            frame = residuals.loc[residuals["model"].eq(name)]
            axes[row, 0].plot(frame.index, frame.standardized_innovation, color=SPECS[name]["color"], linewidth=1.2)
            axes[row, 0].axhline(0, color="#555555", linewidth=.7)
            axes[row, 0].set_title(f"{name}: standardized innovations", fontsize=10)
            axes[row, 0].xaxis.set_major_locator(mdates.YearLocator(2))
            axes[row, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            axes[row, 0].set_xlim(frame.index[0], frame.index[-1])
            plot_acf(frame.standardized_innovation, lags=36, zero=False, ax=axes[row, 1],
                      title=f"{name}: innovation ACF")
            axes[row, 1].set_ylim(-1, 1)
            axes[row, 1].set_xticks([1, 6, 12, 18, 24, 30, 36])
            axes[row, 1].set_xlim(.4, 36.6)
            axes[row, 1].set_xlabel("Lag (months)")
            axes[row, 1].set_title(axes[row, 1].get_title(), fontsize=10)
            for axis in axes[row]:
                axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{title}: training diagnostics after common initialization", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2)
        fig.savefig(config.FIGURE_DIR / filename, dpi=200)
        if "positron" in matplotlib.get_backend().lower():
            plt.show()
        plt.close(fig)


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    train, validation = read_periods()
    designs, centering = make_designs(train, validation)
    results, optimizer_attempts, frames, coefficients = {}, {}, [], []
    for name in SPECS:
        print(f"Fitting {name} on {train.index[0]:%Y-%m}–{train.index[-1]:%Y-%m}...", flush=True)
        result, attempts = fit_candidate(name, train[TARGET], designs[name][0])
        results[name], optimizer_attempts[name] = result, attempts
        frames.append(prediction_table(name, result, validation, designs[name][1]))
        coefficients.append(coefficient_table(name, result))
    frames.append(naive_predictions(train, validation))
    predictions = pd.concat(frames)
    scores = score_predictions(predictions, results, designs)
    residuals, ljung, burn = diagnostics(results, train)
    for directory in [config.TABLE_DIR, config.FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    scores.to_csv(config.TABLE_DIR / "adjusted_model_validation_scores.csv", index=False)
    predictions.to_csv(config.TABLE_DIR / "adjusted_model_validation_predictions.csv", date_format="%Y-%m-%d")
    pd.concat(coefficients, ignore_index=True).to_csv(config.TABLE_DIR / "adjusted_model_coefficients.csv", index=False)
    residuals.to_csv(config.TABLE_DIR / "adjusted_model_training_residuals.csv", date_format="%Y-%m-%d")
    ljung.to_csv(config.TABLE_DIR / "adjusted_model_ljung_box.csv", index=False)
    centering.to_csv(config.TABLE_DIR / "adjusted_model_control_centering.csv", index=False)
    summaries = [f"{name}\n{'=' * len(name)}\n{result.summary()}\n" for name, result in results.items()]
    (config.TABLE_DIR / "adjusted_model_summaries.txt").write_text("\n\n".join(summaries), encoding="utf-8")
    eligible = scores.loc[scores["model"].isin(SPECS) & scores["converged"].eq(True)]
    lowest = eligible.loc[eligible["RMSE"].idxmin(), "model"] if len(eligible) else None
    summary = {
        "training": [train.index[0].strftime("%Y-%m"), train.index[-1].strftime("%Y-%m")],
        "validation": [validation.index[0].strftime("%Y-%m"), validation.index[-1].strftime("%Y-%m")],
        "training_months": len(train), "validation_months": len(validation),
        "forecast_origin": train.index[-1].strftime("%Y-%m"), "post_2021_data_used": False,
        "lowest_validation_RMSE_converged_adjusted_model": lowest, "final_model_selected": False,
        "common_discarded_residual_months": burn, "optimizer_attempts": optimizer_attempts,
        "model_specifications": {name: {k: v for k, v in spec.items() if k not in {"color", "line_style"}} for name, spec in SPECS.items()},
        "definitions": {
            "evaluation": "Fixed-origin predictions for the entire validation window, without updating using validation intake. Both adjusted models receive observed validation weather and population. This is conditional retrospective evaluation, not a real-time forecast of unknown controls.",
            "controls": "Temperature in Fahrenheit, precipitation in inches, population in millions. Centering means use initial training only. Coefficients retain the stated per-unit interpretation.",
            "seasonality": "The month-dummy model includes a constant and eleven calendar-month indicators, with January omitted. The seasonal-difference models have no constant or month dummies, which seasonal differencing would remove. The no-difference seasonal-AR model includes a constant and no month dummies. All use the same three controls.",
            "trend": "No additional linear time trend is included alongside strongly trending population. This does not establish trend stationarity or identify a causal population effect. Levels-regression assumptions remain subject to diagnostics and sensitivity analysis.",
            "integration": "Seasonal differencing is handled inside SARIMAX; no controls or outcomes are manually differenced first. Predictions are returned in the original intake units.",
            "naive": "Repeats the last twelve TRAINING observations for all validation horizons. Validation intake is never used to update it. No baseline prediction intervals are computed.",
            "information_criteria": "AIC and BIC are recorded but not used to compare these different differencing orders/likelihood initializations. Use validation errors and adequacy checks for this comparison.",
            "residuals": "One-step training innovations, standardized by their forecast standard deviations, after discarding a common initialization period. These are not the fixed-origin validation errors.",
            "ljung_box": "Approximate Ljung-Box tests at lags 12 and 24, with an explicit adjustment for AR/MA terms including seasonal terms (1, 2, 3, and 2). Regression coefficients and variance are not subtracted. Degrees-of-freedom choices in seasonal regression models are heuristic; inspect innovation ACF as well.",
            "ordinary_MA_sensitivity": "SARIMA(1,0,1)(0,1,1)[12] adds one ordinary MA term to the original adjusted SARIMA candidate, as requested in the feedback. Training, controls, and fixed-origin validation are unchanged. It is a bounded specification check, not an automated order search.",
            "seasonal_AR_sensitivity": "SARIMAX(1,0,0)(1,0,0)[12] uses ordinary AR(1) and seasonal AR(1) errors, a regression constant, and the same controls. It contains no MA term, month dummies, ordinary differencing, or seasonal differencing. This is a separate seasonal treatment, not a term automatically added to the old seasonal-difference model.",
            "intervals": "Conditional 95% model-based prediction intervals include future innovation/state uncertainty with parameters fixed. They exclude parameter-estimation uncertainty and uncertainty in the supplied controls. Empirical validation coverage uses only 24 months.",
            "boundary_flag": "Seasonal MA <= -0.98 is a descriptive proximity-to-minus-one flag, not a formal hypothesis test or proof of over-differencing. Parameter standard errors near the boundary can be unreliable.",
            "selection": "Lowest validation RMSE is provisional and restricted to converged adjusted fits. It is not a significance test, final model selection, or a 2022–2025 effect estimate.",
        },
        "references": {
            "SARIMAX": "https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html",
            "Ljung_Box": "https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html",
            "degrees_of_freedom": "https://robjhyndman.com/hyndsight/ljung_box_df.html",
        },
    }
    (config.TABLE_DIR / "adjusted_model_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFixed-origin conditional validation: {validation.index[0]:%Y-%m}–{validation.index[-1]:%Y-%m}.")
    print("Errors: billion gallons per month. Positive mean error means underprediction.")
    display = scores[["model", "MAE", "RMSE", "mean_actual_minus_forecast", "converged"]].copy()
    display["converged"] = display["converged"].fillna("N/A")
    print(display.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nTraining AIC and BIC (compare within the same differencing specification):")
    criteria = scores.loc[scores["model"].ne("Seasonal naive"),
                          ["model", "AIC_record_only", "BIC_record_only"]].rename(
                              columns={"AIC_record_only": "AIC", "BIC_record_only": "BIC"})
    print(criteria.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("Seasonal naive has no fitted likelihood here, so AIC/BIC are not reported.")
    print("Do not rank all models together by AIC/BIC: seasonal differencing changes the likelihood basis.")
    print("\nTraining innovation Ljung-Box diagnostics (approximate):")
    print(ljung[["model", "lag", "lb_pvalue_approximate"]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nSeasonal-MA boundary check:")
    for row in scores.loc[scores["seasonal_MA_coefficient"].notna()].itertuples(index=False):
        print(f"{row.model}: seasonal MA = {row.seasonal_MA_coefficient:.4f}, SE = {row.seasonal_MA_standard_error:.4f}")
        if np.isfinite(row.ordinary_MA_coefficient):
            print(f"  Added ordinary MA = {row.ordinary_MA_coefficient:.4f}, SE = {row.ordinary_MA_standard_error:.4f}")
        if row.seasonal_MA_near_minus_one:
            print("  Flag: seasonal MA remains close to -1; interpret parameter inference cautiously.")
    print(f"Lowest RMSE among converged adjusted fits: {lowest or 'none'} (provisional).")
    for row in scores.loc[scores["seasonal_AR_coefficient"].notna()].itertuples(index=False):
        print(f"{row.model}: seasonal AR = {row.seasonal_AR_coefficient:.4f}, SE = {row.seasonal_AR_standard_error:.4f}")
        if row.seasonal_AR_near_boundary:
            print("  Flag: seasonal AR is close to a stationarity boundary; inspect robustness.")
    first_predictions = predictions.loc[predictions["model"].eq(next(iter(SPECS))), "forecast"].to_numpy()
    other_predictions = predictions.loc[predictions["model"].eq("Adjusted SARIMA"), "forecast"].to_numpy()
    if np.max(np.abs(first_predictions - other_predictions)) < .01:
        print("Month-dummy and original seasonal predictions nearly overlap. Unrounded errors are saved in the CSV.")
    print("AIC/BIC do not determine the choice across these different differencing specifications.")
    print("Saved forecasts, scores, coefficients, and fit summaries. No post-2021 analysis was run.")
    print("Displaying and saving comparison/residual figures...", flush=True)
    plot_comparison(predictions, residuals)


if __name__ == "__main__":
    main()
