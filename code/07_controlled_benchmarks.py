# Purpose: Fit controlled ETS and seasonal-naive benchmarks.
# Inputs: data/clean/model_monthly.csv and saved AR-based forecasts.
# Outputs: output/tables/controlled_benchmark*; all seven models' predictions and scores.
# Run from the repository root: uv run python code/07_controlled_benchmarks.py

"""Audit the paper with jointly fitted ETSX and a controlled seasonal-naive extension.

All substantive adjusted specifications receive the SAME three regressors.
ETSX is additive ETS(A,A,A) with static regression effects, fitted jointly by
Gaussian maximum likelihood, not OLS residualization followed by an unrelated
ETS fit. For fixed smoothing coefficients, initial states and regression
coefficients are linear parameters and are profiled out by least squares.
The resulting recursion and forecasts are checked against statsmodels ETS.

The controlled seasonal-naive extension is regression with seasonal random-
walk errors. Plain seasonal naive and plain ETS remain unadjusted benchmarks.
No new model orders or causes are selected using post-2021 intake.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
spec = importlib.util.spec_from_file_location("existing_forecasts", SCRIPT_DIR / "06_post2021_comparison.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
core, config = previous.core, previous.config
TARGET = core.TARGET
ETSX = "ETSX(A,A,A) + controls"
CONTROLLED_NAIVE = "Regression + seasonal-naive errors"
PLAIN_ETS = "ETS(A,A,A), unadjusted"
PLAIN_NAIVE = "Seasonal naive, unadjusted"
SAR_NAMES = ("Month dummies + AR1", "AR1 + seasonal AR1", "Adjusted SARIMA")
NEW_NAMES = (ETSX, CONTROLLED_NAIVE)
COLORS = {ETSX: "#7A4E9B", CONTROLLED_NAIVE: "#8B6635"}


def standardized_controls(train: pd.DataFrame, later: pd.DataFrame) -> tuple:
    """Standardize controls using training means and scales only."""
    initial, future = core.controls(train), core.controls(later)
    mean, scale = initial.mean(), initial.std(ddof=0)
    core.require(scale.gt(0).all(), "A training control is constant.")
    return (initial - mean) / scale, (future - mean) / scale, mean, scale


def innovations_block(data: np.ndarray, smoothing: np.ndarray, k_controls: int) -> np.ndarray:
    """AAA innovations for data/basis columns in parallel; last seasonal state fixed at zero."""
    alpha, beta_star, gamma_star = smoothing
    beta, gamma = alpha * beta_star, (1 - alpha) * gamma_star
    count = data.shape[1]
    level, slope, seasonal = np.zeros(count), np.zeros(count), np.zeros((12, count))
    offset = 1 + k_controls
    level[offset] = 1
    slope[offset + 1] = 1
    for month in range(11):
        seasonal[month, offset + 2 + month] = 1
    output = np.empty_like(data)
    for t, values in enumerate(data):
        month = t % 12
        error = values - level - slope - seasonal[month]
        output[t] = error
        level = level + slope + alpha * error
        slope = slope + beta * error
        seasonal[month] += gamma * error
    return output


def fit_etsx(y: pd.Series, x: pd.DataFrame, seed: object) -> dict:
    """Profile exact additive Gaussian innovations likelihood over smoothing parameters."""
    n, k = len(y), x.shape[1]
    block = np.column_stack([y.to_numpy(), x.to_numpy(), np.zeros((n, 13))])

    def profile(theta, full=False):
        """Profile linear coefficients and initial states for candidate smoothing parameters."""
        innovations = innovations_block(block, np.asarray(theta), k)
        design = np.column_stack([innovations[:, 1:1+k], -innovations[:, 1+k:]])
        coefficients, _, rank, singular_values = np.linalg.lstsq(design, innovations[:, 0], rcond=1e-12)
        error = innovations[:, 0] - design @ coefficients
        sse = float(error @ error)
        if rank != k + 13 or sse <= 0 or not np.isfinite(sse):
            return (np.inf, None) if full else np.inf
        objective = float(np.log(sse / n))
        details = {"coefficients": coefficients, "residuals": error, "sse": sse,
                   "profile_design_condition_number": float(singular_values[0] / singular_values[-1])}
        return (objective, details) if full else objective

    seed_theta = np.clip([seed.alpha, seed.beta / seed.alpha, seed.gamma / (1-seed.alpha)], 1e-4, 1-1e-4)
    attempts, candidates = [], []
    # Two starts for this ONE specification guard against a numerical local solution.
    for start in [seed_theta, np.array([.3, .03, .05])]:
        fitted = minimize(profile, start, method="L-BFGS-B", bounds=[(1e-4, 1-1e-4)] * 3,
                          options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7})
        attempts.append({"method": "L-BFGS-B", "start": start.tolist(), "success": bool(fitted.success),
                         "message": str(fitted.message), "objective": float(fitted.fun), "iterations": int(fitted.nit)})
        if fitted.success and np.isfinite(fitted.fun):
            candidates.append(fitted)
    if not candidates:
        fitted = minimize(profile, seed_theta, method="Powell", bounds=[(1e-4, 1-1e-4)] * 3,
                          options={"maxiter": 1000, "xtol": 1e-8, "ftol": 1e-10})
        attempts.append({"method": "Powell", "success": bool(fitted.success), "message": str(fitted.message)})
        if fitted.success and np.isfinite(fitted.fun):
            candidates.append(fitted)
    core.require(bool(candidates), "Joint ETSX optimization failed; do not report this fit.")
    optimum = min(candidates, key=lambda result: result.fun)
    _, details = profile(optimum.x, full=True)
    coefficients = details["coefficients"]
    beta_reg, states = coefficients[:k], coefficients[k:]
    alpha, beta_star, gamma_star = optimum.x
    alpha_beta_gamma = np.array([alpha, alpha * beta_star, (1-alpha) * gamma_star])
    adjusted = y - x @ beta_reg
    known_model = ETSModel(adjusted, error="add", trend="add", seasonal="add", seasonal_periods=12,
                          initialization_method="known", initial_level=states[0], initial_trend=states[1],
                          initial_seasonal=np.r_[states[2:], 0.0])
    canonical = known_model.smooth(alpha_beta_gamma)
    # This independent implementation check also verifies seasonal-state orientation.
    np.testing.assert_allclose(canonical.resid, details["residuals"], rtol=1e-8, atol=1e-7)
    core.require(details["sse"] <= float(np.sum(np.asarray(seed.resid)**2)) + .01,
                 "ETSX likelihood is worse than its nested unadjusted ETS; inspect optimization.")
    sigma2 = details["sse"] / n
    llf = -n/2 * (np.log(2*np.pi*sigma2) + 1)
    k_parameters = 3 + 13 + k + 1  # smoothing, initial states, regressors, variance
    return {"canonical": canonical, "regression": pd.Series(beta_reg, index=x.columns),
            "smoothing": alpha_beta_gamma, "initial_states": states, "residuals": details["residuals"],
            "sigma2": sigma2, "log_likelihood": float(llf), "AIC": float(-2*llf + 2*k_parameters),
            "BIC": float(-2*llf + np.log(n)*k_parameters), "k_parameters": k_parameters,
            "condition_number": details["profile_design_condition_number"], "optimizer_attempts": attempts,
            "converged": True, "nobs": n}


def frame(name: str, later: pd.DataFrame, predicted, lower, upper) -> pd.DataFrame:
    """Assemble an aligned monthly prediction and error DataFrame."""
    result = pd.DataFrame({"model": name, "actual": later[TARGET], "forecast": predicted,
                           "lower_95": lower, "upper_95": upper}, index=later.index)
    result["actual_minus_forecast"] = result.actual - result.forecast
    result.index.name = "date"
    core.require(np.isfinite(result[["actual", "forecast"]]).all().all(), "Non-finite predictions.")
    if result.lower_95.notna().all():
        core.require((result.lower_95 <= result.forecast).all() and (result.forecast <= result.upper_95).all(),
                     "Invalid prediction interval ordering.")
    return result


def predict_etsx(fitted: dict, later: pd.DataFrame, x_future: pd.DataFrame) -> pd.DataFrame:
    """Combine future control effects with the fitted ETS component forecast."""
    interval = fitted["canonical"].get_prediction(start=later.index[0], end=later.index[-1],
        method="exact").summary_frame(alpha=.05)
    core.require(interval.index.equals(later.index), "ETSX forecast dates do not match.")
    effect = x_future @ fitted["regression"]
    return frame(ETSX, later, interval["mean"] + effect, interval["pi_lower"] + effect,
                 interval["pi_upper"] + effect)


def fit_controlled_naive(y: pd.Series, x: pd.DataFrame) -> dict:
    """Estimate regression effects from seasonal differences on training data."""
    dy, dx = y.diff(12).iloc[12:], x.diff(12).iloc[12:]
    coefficients, _, rank, singular = np.linalg.lstsq(dx, dy, rcond=1e-12)
    core.require(rank == x.shape[1], "Controlled seasonal-naive regressors are rank deficient.")
    error = dy.to_numpy() - dx.to_numpy() @ coefficients
    return {"regression": pd.Series(coefficients, index=x.columns), "sigma2": float(error @ error / len(error)),
            "last_residual_year": (y - x @ coefficients).iloc[-12:].to_numpy(),
            "residuals": error, "converged": True, "nobs": len(y),
            "condition_number": float(singular[0] / singular[-1])}


def predict_controlled_naive(fitted: dict, later: pd.DataFrame, x_future: pd.DataFrame) -> pd.DataFrame:
    """Add future regression effects to the last training residual year."""
    h = len(later)
    predicted = np.resize(fitted["last_residual_year"], h) + x_future @ fitted["regression"]
    width = norm.ppf(.975) * np.sqrt(fitted["sigma2"] * np.ceil(np.arange(1, h+1) / 12))
    return frame(CONTROLLED_NAIVE, later, predicted, predicted - width, predicted + width)


def run_stage(train: pd.DataFrame, later: pd.DataFrame, label: str) -> dict:
    """Fit models using the supplied training period and predict the later period."""
    print(f"\n{label}: fit {train.index[0]:%Y-%m}–{train.index[-1]:%Y-%m}; "
          f"predict {later.index[0]:%Y-%m}–{later.index[-1]:%Y-%m}.", flush=True)
    x, future, mean, scale = standardized_controls(train, later)
    raw_ets, _ = previous.fit_ets(train[TARGET])
    print("Jointly fitting ETS(A,A,A) with the three controls...", flush=True)
    etsx = fit_etsx(train[TARGET], x, raw_ets)
    controlled_naive = fit_controlled_naive(train[TARGET], x)
    predictions = [predict_etsx(etsx, later, future), predict_controlled_naive(controlled_naive, later, future)]
    raw_ets_frame = previous.ets_predictions(raw_ets, later)
    raw_ets_frame["model"] = PLAIN_ETS
    raw_naive_frame = core.naive_predictions(train, later)
    raw_naive_frame["model"] = PLAIN_NAIVE
    predictions.extend([raw_ets_frame, raw_naive_frame])
    designs, _ = core.make_designs(train, later)
    existing, attempts = {}, {}
    for name in SAR_NAMES:
        print(f"Rechecking {name} on the identical sample...", flush=True)
        fitted, attempt = core.fit_candidate(name, train[TARGET], designs[name][0])
        core.require(bool(fitted.mle_retvals.get("converged", False)), f"{name} did not converge.")
        predictions.append(core.prediction_table(name, fitted, later, designs[name][1]))
        existing[name], attempts[name] = fitted, attempt
    predictions = pd.concat(predictions)
    predictions["information_set"] = np.where(predictions.model.isin([PLAIN_ETS, PLAIN_NAIVE]),
        "unadjusted intake-only benchmark", "conditional on observed weather/population")
    diagnostics, scores = [], []
    for name, part in predictions.groupby("model", sort=False):
        error = part.actual_minus_forecast
        row = {"stage": label, "model": name, "MAE": float(error.abs().mean()),
            "RMSE": float(np.sqrt(np.mean(error**2))), "mean_actual_minus_forecast": float(error.mean()),
            "months": len(part), "information_set": part.information_set.iloc[0],
            "converged": True if name != PLAIN_NAIVE else None}
        if name == ETSX:
            row.update({"AIC_record_only": etsx["AIC"], "BIC_record_only": etsx["BIC"]})
        elif name == PLAIN_ETS:
            row.update({"AIC_record_only": float(raw_ets.aic), "BIC_record_only": float(raw_ets.bic)})
        elif name in existing:
            row.update({"AIC_record_only": float(existing[name].aic), "BIC_record_only": float(existing[name].bic)})
        scores.append(row)
    residual_rows = []
    for name, fit in [(ETSX, etsx), (CONTROLLED_NAIVE, controlled_naive)]:
        errors = fit["residuals"][12:] if name == ETSX else fit["residuals"]
        index = train.index[12:]
        scaled = errors / np.sqrt(fit["sigma2"])
        residual_rows.append(pd.DataFrame({"model": name, "stage": label, "innovation": errors,
            "standardized_innovation": scaled}, index=index))
        # No universally accepted ETS-with-regression df correction is asserted.
        lb = acorr_ljungbox(scaled, lags=[12, 24], model_df=0, return_df=True)
        for lag, values in lb.iterrows():
            diagnostics.append({"stage": label, "model": name, "lag": int(lag),
                "lb_pvalue_uncorrected_approximate": float(values.lb_pvalue),
                "note": "No parameter df correction; descriptive residual check, not an exact calibrated test."})
    coefficients = []
    for name, fit in [(ETSX, etsx), (CONTROLLED_NAIVE, controlled_naive)]:
        for control, estimate in fit["regression"].items():
            coefficients.append({"stage": label, "model": name, "control": control,
                "coefficient_original_units": float(estimate / scale[control]),
                "unit": core.CONTROL_UNITS[control], "training_center": float(mean[control]),
                "training_scale": float(scale[control])})
    return {"predictions": predictions, "scores": pd.DataFrame(scores), "etsx": etsx,
            "controlled_naive": controlled_naive, "raw_ets": raw_ets, "existing": existing,
            "coefficients": pd.DataFrame(coefficients), "diagnostics": pd.DataFrame(diagnostics),
            "residuals": pd.concat(residual_rows).rename_axis("date"), "attempts": attempts,
            "centering": mean.to_dict(), "scales": scale.to_dict()}


def gap_summary(predictions: pd.DataFrame) -> tuple:
    """Calculate annual and cumulative actual-minus-predicted gaps."""
    annual, total = [], []
    for name, part in predictions.groupby("model", sort=False):
        has_bands = bool(part.upper_95.notna().all())
        total.append({"model": name, "total_gap_billion_gallons": part.actual_minus_forecast.sum(),
            "mean_monthly_gap": part.actual_minus_forecast.mean(),
            "gap_percent_of_prediction": 100 * part.actual_minus_forecast.sum() / part.forecast.sum(),
            "months_above_upper_95": int(part.actual.gt(part.upper_95).sum()) if has_bands else pd.NA,
            "mean_prediction_interval_width": (part.upper_95-part.lower_95).mean() if has_bands else np.nan,
            "information_set": part.information_set.iloc[0]})
        for year, values in part.groupby(part.index.year):
            core.require(len(values) == 12, "Incomplete year in annual gap table.")
            annual.append({"year": int(year), "model": name, "actual": values.actual.sum(),
                "predicted": values.forecast.sum(), "gap": values.actual_minus_forecast.sum()})
    total = pd.DataFrame(total)
    total["months_above_upper_95"] = total.months_above_upper_95.astype("Int64")
    return pd.DataFrame(annual), total


def save_show(fig: object, filename: str) -> None:
    """Save the figure and display it when the backend permits."""
    fig.savefig(config.FIGURE_DIR / filename, dpi=200, bbox_inches="tight")
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def plot_new_models(predictions: pd.DataFrame, title: str, filename: str) -> None:
    """Plot controlled benchmark predictions and their conditional bands."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for axis, name in zip(axes, NEW_NAMES):
        part = predictions.loc[predictions.model.eq(name)]
        axis.plot(part.index, part.actual, color="#222222", label="Actual intake", linewidth=1.5)
        axis.plot(part.index, part.forecast, color=COLORS[name], label="Conditional prediction", linewidth=1.5)
        axis.fill_between(part.index, part.lower_95, part.upper_95, color=COLORS[name], alpha=.15,
                          label="Pointwise 95% prediction interval")
        above = part.actual.gt(part.upper_95)
        axis.scatter(part.index[above], part.actual[above], color="#B33A3A", s=15, zorder=4)
        axis.set_title(name, loc="left", fontsize=10)
        axis.set_ylabel("Billion gallons/month")
        axis.set_xlim(part.index[0], part.index[-1])
        axis.legend(fontsize=8, frameon=False, loc="upper left")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    fig.suptitle(title)
    fig.text(.5, .015, "Observed weather and population supplied. Bands condition on fixed estimated parameters "
        "and exclude parameter/control uncertainty.\nRed dots identify observations above the upper band; counts are descriptive.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .96), h_pad=2)
    save_show(fig, filename)


def plot_residuals(stage: dict) -> None:
    """Plot controlled benchmark training innovations and ACFs."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, name in enumerate(NEW_NAMES):
        part = stage["residuals"].loc[stage["residuals"].model.eq(name)]
        axes[row, 0].plot(part.index, part.standardized_innovation, color=COLORS[name])
        axes[row, 0].axhline(0, color="#555555", linewidth=.7)
        axes[row, 0].set_title(name + ": standardized innovations", fontsize=9)
        plot_acf(part.standardized_innovation, lags=36, zero=False, ax=axes[row, 1], title="Innovation ACF")
        axes[row, 1].set_ylim(-1, 1)
    fig.suptitle("Controlled benchmark diagnostics: 2010–2019 training after the first year")
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2)
    save_show(fig, "controlled_benchmark_residuals.png")


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    for directory in [config.TABLE_DIR, config.FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    initial, holdout = core.read_periods()
    validation = run_stage(initial, holdout, "2020–2021 validation")
    print("\nFIXED-ORIGIN VALIDATION — billion gallons/month:")
    print(validation["scores"][["model", "MAE", "RMSE", "mean_actual_minus_forecast"]].to_string(
        index=False, float_format=lambda value: f"{value:.3f}"), flush=True)
    train, later = previous.read_periods()
    final = run_stage(train, later, "2022–2025 comparison")
    annual, gaps = gap_summary(final["predictions"])
    audit = validation["scores"][["model", "MAE", "RMSE"]].merge(gaps, on="model", validate="one_to_one")
    for label, stage in [("validation", validation), ("post2021", final)]:
        stage["predictions"].to_csv(config.TABLE_DIR / f"controlled_benchmarks_{label}_predictions.csv", date_format="%Y-%m-%d")
    validation["scores"].to_csv(config.TABLE_DIR / "controlled_benchmarks_validation_scores.csv", index=False)
    audit.to_csv(config.TABLE_DIR / "paper_evidence_audit.csv", index=False)
    annual.to_csv(config.TABLE_DIR / "controlled_benchmarks_annual_gaps.csv", index=False)
    pd.concat([validation["coefficients"], final["coefficients"]], ignore_index=True).to_csv(
        config.TABLE_DIR / "controlled_benchmark_coefficients.csv", index=False)
    pd.concat([validation["diagnostics"], final["diagnostics"]], ignore_index=True).to_csv(
        config.TABLE_DIR / "controlled_benchmark_diagnostics.csv", index=False)
    pd.concat([validation["residuals"], final["residuals"]]).to_csv(
        config.TABLE_DIR / "controlled_benchmark_training_residuals.csv", date_format="%Y-%m-%d")
    stages = {}
    for label, stage in [("validation", validation), ("final", final)]:
        fit = stage["etsx"]
        stages[label] = {"ETSX_smoothing": fit["smoothing"].tolist(), "ETSX_initial_states": fit["initial_states"].tolist(),
            "ETSX_log_likelihood": fit["log_likelihood"], "ETSX_AIC": fit["AIC"], "ETSX_BIC": fit["BIC"],
            "ETSX_parameter_count_including_variance": fit["k_parameters"],
            "ETSX_profile_condition_number": fit["condition_number"], "ETSX_optimizer_attempts": fit["optimizer_attempts"],
            "controls_center": stage["centering"], "controls_scale": stage["scales"],
            "controlled_naive_condition_number": stage["controlled_naive"]["condition_number"],
            "SAR_optimizer_attempts": stage["attempts"]}
    metadata = {"data_sha256": hashlib.sha256((config.PROCESSED_DIR / "model_monthly.csv").read_bytes()).hexdigest(),
        "initial_training": ["2010-01", "2019-12"], "validation": ["2020-01", "2021-12"],
        "final_training": ["2010-01", "2021-12"], "comparison": ["2022-01", "2025-12"], "stages": stages,
        "definitions": {
            "ETSX": "y_t=X_t*beta+z_t; z_t has additive ETS(A,A,A) innovations. Static regression coefficients, initial states and smoothing coefficients are fitted jointly by Gaussian likelihood. Linear parameters are profiled analytically for each smoothing vector. The final seasonal initial state is fixed at zero for identification. Recursion is independently checked against statsmodels ETS.",
            "controlled_naive": "y_t=X_t*beta+u_t; u_t=u_(t-12)+innovation_t. Coefficients are fitted from seasonal differences on the training sample. Fixed-origin forecasts repeat the last residual year and add supplied future regression effects. This is not plain seasonal naive.",
            "information": "All adjusted models receive the same observed temperature, precipitation and annual population estimates. Population is repeated within each year; weather weights are frozen in script 03. Plain ETS and seasonal naive are explicitly unadjusted benchmarks.",
            "no_leakage": "Training-only means and scales. No post-cutoff intake is used to estimate or update forecasts. There is no automatic specification selection using 2022–2025 outcomes.",
            "exploratory": "These controls and specifications respond to feedback after earlier validation/comparison outcomes were viewed. Results are exploratory; the reused validation period is not an untouched confirmatory test.",
            "intervals": "Pointwise two-sided 95% Gaussian prediction intervals conditional on fitted parameters and supplied controls. Parameter/control uncertainty is excluded; these are not simultaneous bands. Annual interval endpoints are not summed.",
            "diagnostics": "ETSX and controlled-naive Ljung–Box p-values use model_df=0 without a fitted-parameter correction. They are approximate descriptive checks; inspect residual ACF and do not treat them as exact calibrated tests.",
            "AIC": "ETSX parameter count includes all free initial states, smoothing parameters, three regression coefficients and variance. Its native known-initial-state ETS wrapper AIC must not be reported as the joint ETSX AIC. Information criteria are not ranked across different integration/initialization schemes.",
            "identification": "ETS trend/seasonal states can overlap with trending population and seasonal temperature; coefficients are predictive associations, not causal effects. All post-2021 population values exceed the pre-2022 training range. No univariate conditional coefficient p-values are substituted for a joint covariance analysis.",
            "QLR": "The earlier QLR tested a January level-shift search under the original unadjusted SARIMA. It does not establish a controlled structural break, identify a cause, or prove a data-center effect. It is not rerun or reinterpreted as such here.",
            "evidence": "Positive forecast gaps and band exceedances are distinct results. Exceedance counts are descriptive and serially dependent. A smaller adjusted gap is not a causal share explained by weather/population. Neither a remaining gap nor an observation within a band proves a data-center effect or no effect.",
        },
        "references": {"ETSX": "https://openforecast.org/adam/ADAMX.html",
            "ETS_recursion_and_intervals": "https://www.statsmodels.org/stable/generated/statsmodels.tsa.exponential_smoothing.ets.ETSModel.html"}}
    (config.TABLE_DIR / "controlled_benchmarks_run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nEVIDENCE AUDIT: validation accuracy and separate 2022–2025 gaps:")
    print(audit.drop(columns="information_set").to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\n2022–2025 ANNUAL GAPS — billion gallons:")
    print(annual.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nNEW MODEL TRAINING RESIDUAL CHECKS (uncorrected approximate p-values):")
    print(pd.concat([validation["diagnostics"], final["diagnostics"]]).drop(columns="note").to_string(
        index=False, float_format=lambda value: f"{value:.4f}"))
    for name in NEW_NAMES:
        flagged = final["diagnostics"].loc[lambda values: values.model.eq(name) &
            values.lb_pvalue_uncorrected_approximate.lt(.05), "lag"].tolist()
        if flagged:
            print(f"Residual warning for {name}: approximate uncorrected p < .05 at lags {flagged}.")
    print("\nETSX control coefficients in original units (predictive associations, not causal effects):")
    print(pd.concat([validation["coefficients"], final["coefficients"]]).loc[
        lambda values: values.model.eq(ETSX), ["stage", "control", "coefficient_original_units"]].to_string(
            index=False, float_format=lambda value: f"{value:.4f}"))
    print("Compare population estimates across model families; trend/population attribution is model dependent, not causal.")
    prior_population, future_population = core.controls(train).population_million, core.controls(later).population_million
    outside = int((future_population.lt(prior_population.min()) | future_population.gt(prior_population.max())).sum())
    print(f"Post-2021 population observations outside the training range: {outside}/{len(later)}. Bands exclude parameter/control uncertainty.")
    print("Plain seasonal naive remains unadjusted. Its controlled extension is a fitted regression model.")
    print("The raw-series QLR cannot identify a weather-adjusted break or establish its cause.")
    print("A positive gap and a statistically persuasive departure are different claims. No causal effects are estimated.")
    print("Saved paper_evidence_audit.csv and controlled_benchmark* outputs. Displaying three figures...", flush=True)
    plot_new_models(validation["predictions"], "Controlled benchmarks: fixed-origin 2020–2021 validation; fit through 2019",
                    "controlled_benchmarks_validation.png")
    plot_residuals(validation)
    plot_new_models(final["predictions"], "Controlled benchmarks: 2022–2025 conditional predictions; fit through 2021",
                    "controlled_benchmarks_post2021.png")


if __name__ == "__main__":
    main()
