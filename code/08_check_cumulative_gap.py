# Purpose: Test the cumulative forecast gap using joint forecast covariance.
# Inputs: data/clean/model_monthly.csv and model definitions from scripts 05–07.
# Outputs: output/tables/cumulative_gap_* and a joint-total interval plot.
# Run from the repository root: uv run python code/08_check_cumulative_gap.py

"""Conditional joint prediction checks for 2022–2025 cumulative intake.

Primary comparison: the observed 48-month total versus its joint Gaussian
predictive distribution under each pre-2022 fitted model. Forecast-error
covariances, including filtered terminal-state uncertainty for SARIMAX, are
retained. Estimated parameters and supplied controls are fixed. This is NOT
a DM test, an independent-error t-test, or a parameter-uncertainty bootstrap.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
spec = importlib.util.spec_from_file_location("controlled_models", SCRIPT_DIR / "07_controlled_benchmarks.py")
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)
config, core = models.config, models.core
Z975 = norm.ppf(.975)


def sar_covariance(result: object, horizon: int, future: pd.DataFrame) -> np.ndarray:
    """Propagate SARIMAX state and innovation uncertainty into the full forecast-error covariance matrix."""
    def matrix(name):
        """Extract a time-invariant state-space matrix and reject unsupported time variation."""
        values = np.asarray(result.model.ssm[name], dtype=float)
        if values.ndim == 3:
            core.require(values.shape[2] == 1, f"Time-varying {name} needs an explicit covariance extension.")
            values = values[:, :, 0]
        return values

    design, transition = matrix("design"), matrix("transition")
    selection, state_cov, obs_cov = matrix("selection"), matrix("state_cov"), matrix("obs_cov")
    innovation_cov = selection @ state_cov @ selection.T
    # Predicted state at nobs is the first out-of-sample state, not the last filtered state.
    state_variance = np.asarray(result.filter_results.predicted_state_cov[:, :, result.nobs], dtype=float)
    covariance = np.empty((horizon, horizon))
    for j in range(horizon):
        covariance[j, j] = (design @ state_variance @ design.T + obs_cov).item()
        cross = state_variance.copy()
        for i in range(j + 1, horizon):
            cross = transition @ cross
            covariance[i, j] = covariance[j, i] = (design @ cross @ design.T).item()
        state_variance = transition @ state_variance @ transition.T + innovation_cov
    marginal = np.asarray(result.get_forecast(horizon, exog=future).var_pred_mean)
    np.testing.assert_allclose(np.diag(covariance), marginal, rtol=1e-7, atol=1e-7)
    return covariance


def response_covariance(impulse: np.ndarray, sigma2: float) -> np.ndarray:
    """Construct joint forecast covariance from impulse responses and innovation variance."""
    horizon = len(impulse)
    response = np.zeros((horizon, horizon))
    for row in range(horizon):
        response[row, :row+1] = impulse[row::-1]
    return sigma2 * response @ response.T


def ets_covariance(alpha: float, beta: float, gamma: float, sigma2: float, horizon: int) -> np.ndarray:
    """Calculate additive ETS multi-horizon covariance from its innovation impulse responses."""
    lags = np.arange(1, horizon)
    impulse = np.r_[1.0, alpha + beta * lags + gamma * (lags % 12 == 0)]
    return response_covariance(impulse, sigma2)


def all_covariances(stage: dict, train: pd.DataFrame, later: pd.DataFrame) -> dict:
    """Construct the model-specific joint forecast-error covariance matrices."""
    horizon = len(later)
    designs, _ = core.make_designs(train, later)
    covariance = {name: sar_covariance(result, horizon, designs[name][1])
                  for name, result in stage["existing"].items()}
    fitted = stage["etsx"]
    covariance[models.ETSX] = ets_covariance(*fitted["smoothing"], fitted["sigma2"], horizon)
    raw = stage["raw_ets"]
    covariance[models.PLAIN_ETS] = ets_covariance(raw.alpha, raw.beta, raw.gamma, float(raw.scale), horizon)
    seasonal_impulse = (np.arange(horizon) % 12 == 0).astype(float)
    covariance[models.CONTROLLED_NAIVE] = response_covariance(seasonal_impulse, stage["controlled_naive"]["sigma2"])
    variance = float(np.mean(train[core.TARGET].diff(12).iloc[12:].to_numpy() ** 2))
    covariance[models.PLAIN_NAIVE] = response_covariance(seasonal_impulse, variance)
    for name, cov in covariance.items():
        np.testing.assert_allclose(cov, cov.T, atol=1e-8)
        core.require(np.linalg.eigvalsh(cov).min() >= -1e-7, f"{name}: invalid covariance matrix.")
        frame = stage["predictions"].loc[stage["predictions"].model.eq(name)]
        if frame.upper_95.notna().all():
            expected_variance = ((frame.upper_95-frame.forecast) / Z975).to_numpy() ** 2
            np.testing.assert_allclose(np.diag(cov), expected_variance, rtol=1e-6, atol=1e-6)
    return covariance


def total_check(name: str, frame: pd.DataFrame, covariance: np.ndarray, weights: np.ndarray, period: str) -> dict:
    """Evaluate a weighted cumulative forecast gap under its conditional Gaussian distribution."""
    observed = float(weights @ frame.actual.to_numpy())
    predicted = float(weights @ frame.forecast.to_numpy())
    variance = float(weights @ covariance @ weights)
    core.require(variance > 0, "Non-positive aggregate forecast variance.")
    sd = np.sqrt(variance)
    gap = observed - predicted
    z = gap / sd
    lower, upper = predicted - Z975 * sd, predicted + Z975 * sd
    return {"period": period, "model": name, "months": int(weights.sum()),
        "observed_total": observed, "predicted_total": predicted, "gap": gap,
        "aggregate_forecast_error_sd": sd, "predicted_total_lower_95": lower,
        "predicted_total_upper_95": upper, "observed_above_upper_95": bool(observed > upper),
        "conditional_z": z, "conditional_two_sided_p": float(2 * norm.sf(abs(z))),
        "conditional_upper_tail_probability": float(norm.sf(z)),
        "information_set": frame.information_set.iloc[0]}


def calculate(stage: dict, train: pd.DataFrame, later: pd.DataFrame) -> tuple:
    """Compute combined-period and annual Gaussian departure checks for every model."""
    covariance = all_covariances(stage, train, later)
    primary, annual = [], []
    for name, frame in stage["predictions"].groupby("model", sort=False):
        cov = covariance[name]
        primary.append(total_check(name, frame, cov, np.ones(len(later)), "2022–2025 primary"))
        for year in sorted(later.index.year.unique()):
            weights = (later.index.year == year).astype(float)
            annual.append(total_check(name, frame, cov, weights, str(year)))
    primary, annual = pd.DataFrame(primary), pd.DataFrame(annual)
    notes = {}
    for name in primary.model:
        if name in stage["existing"]:
            fit = stage["existing"][name]
            _, lb, _ = core.diagnostics({name: fit}, train)
            flagged = lb.loc[lb.lb_pvalue_approximate.lt(.05), "lag"].tolist()
            note = f"Approximate residual flags at lags {flagged}." if flagged else "No Ljung-Box flag at 12/24 lags; parameters still fixed."
            if "ma.S.L12" in fit.params and fit.params["ma.S.L12"] < -.98:
                note += " Seasonal MA is near -1; boundary sensitivity remains."
        elif name in models.NEW_NAMES:
            check = stage["diagnostics"].loc[lambda frame: frame.model.eq(name)]
            flagged = check.loc[check.lb_pvalue_uncorrected_approximate.lt(.05), "lag"].tolist()
            note = (f"Residual dependence flags at {flagged}; nominal Gaussian p-value may be poorly calibrated."
                    if flagged else "Approximate uncorrected residual checks have no flag; parameters still fixed.")
        else:
            note = "Unadjusted benchmark; Gaussian process assumptions and fixed parameters."
        notes[name] = note
    primary["diagnostic_note"] = primary.model.map(notes)
    annual["diagnostic_note"] = annual.model.map(notes)
    return primary, annual, covariance


def plot_totals(primary: pd.DataFrame) -> None:
    """Plot observed totals against model-conditional predictive intervals for the combined period."""
    fig, axis = plt.subplots(figsize=(12, 6))
    for position, row in enumerate(primary.itertuples(index=False)):
        color = "#26547C" if row.information_set.startswith("conditional") else "#777777"
        axis.errorbar(row.predicted_total, position,
            xerr=[[row.predicted_total-row.predicted_total_lower_95], [row.predicted_total_upper_95-row.predicted_total]],
            fmt="o", color=color, capsize=4)
    observed = primary.observed_total.iloc[0]
    axis.axvline(observed, color="#B33A3A", linewidth=1.5, label=f"Observed total: {observed:,.1f}")
    axis.set_yticks(np.arange(len(primary)), primary.model)
    axis.invert_yaxis()
    axis.set_xlabel("Total 2022–2025 intake — billion gallons")
    axis.set_title("Observed four-year intake versus joint 95% predictive intervals", loc="left")
    axis.legend(frameon=False, loc="best")
    axis.grid(axis="x", alpha=.2)
    axis.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .015, "Intervals retain dependence across months. Fitted parameters are treated as fixed; "
        "adjusted models condition on observed controls.\nThese are model-conditional checks, not tests adjusted for parameter or model selection uncertainty.",
        ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(config.FIGURE_DIR / "cumulative_gap_joint_intervals.png", dpi=200, bbox_inches="tight")
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    for directory in [config.TABLE_DIR, config.FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    train, later = models.previous.read_periods()
    stage = models.run_stage(train, later, "Joint cumulative prediction check")
    primary, annual, covariance = calculate(stage, train, later)
    primary.to_csv(config.TABLE_DIR / "cumulative_gap_primary_checks.csv", index=False)
    annual.to_csv(config.TABLE_DIR / "cumulative_gap_annual_supplement.csv", index=False)
    notes = {"primary_period": "2022–2025, all 48 months jointly", "final_estimation_period": "2010–2021",
        "models": primary.model.tolist(),
        "method": "Exact joint Gaussian forecast distribution. Each total variance is w'Cov(forecast errors)w; monthly covariance is retained. The two-sided p-value is 2*NormalSF(abs(gap/SD)). Upper-tail probability is supplementary, not the primary two-sided test.",
        "SARIMAX": "Covariance starts from the first out-of-sample predicted state covariance and propagates transition, innovation and measurement covariance. Its diagonal is checked against get_forecast().var_pred_mean.",
        "ETS": "Joint covariance is obtained from additive AAA innovation impulse responses: psi[0]=1; psi[j]=alpha+j*beta+gamma*I(j divisible by 12). Its diagonal is checked against the existing exact ETS/ETSX prediction intervals.",
        "seasonal_naive": "Seasonal random-walk impulse response is one at multiples of 12 and zero elsewhere. Plain-naive innovation variance is estimated from pre-2022 seasonal differences. These assumptions may be inadequate when residual dependence remains.",
        "limitations": ["Estimated parameters, including regression coefficients and initial ETS states, are fixed. No parameter-estimation uncertainty is included.",
            "Observed future controls are treated as given; uncertainty in them is not included.",
            "Normal innovations and each model's covariance structure are assumed. Residual dependence warnings in controlled ETS/naive models weaken calibration of nominal p-values.",
            "Specifications and the question were explored after observing post-2021 outcomes. P-values are exploratory model-conditional checks, not untouched confirmatory tests.",
            "The total-period check is primary. Annual rows are supplementary and unadjusted for multiple testing. Different model results are sensitivity analyses, not independent replications."],
        "references": {"aggregate_intervals": "https://otexts.com/fpp3/practical.html#prediction-intervals-for-aggregates",
            "ETS_prediction_variance": "https://otexts.com/fpp3/exponential-smoothing.html"}}
    (config.TABLE_DIR / "cumulative_gap_check_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print("\nPRIMARY: observed 2022–2025 total compared with each model's joint predictive distribution.")
    print("All intake amounts are billion gallons. Primary p-values are TWO-SIDED and model-conditional.")
    print(primary[["model", "gap", "aggregate_forecast_error_sd", "conditional_two_sided_p",
                   "observed_above_upper_95"]].to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    print("A value below .05 is evidence of an unusual total UNDER THAT FITTED MODEL, assuming its covariance/normality and fixed parameters.")
    print("Parameter uncertainty and model selection uncertainty are excluded. Residual warnings remain relevant.")
    print("Supplementary annual intervals are saved separately; the four-year total is the primary comparison.")
    print("Saved cumulative_gap_* tables. Displaying the joint-total interval figure...", flush=True)
    plot_totals(primary)


if __name__ == "__main__":
    main()
