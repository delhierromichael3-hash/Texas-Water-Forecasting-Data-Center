# Purpose: Reproduce the original unadjusted comparison used as a controls reference.
# Inputs: data/clean/model_monthly.csv.
# Outputs: output/tables/original_* and output/figures/original_three_model_forecasts.png.
# Run: uv run python code/15_original_model_comparison.py

# Purpose: Compare SARIMA, ETS, and seasonal-naive forecasts.
# Input: ORIGINAL 33-county monthly intake series.
# ETS selection: train 2010–2019, validate 2020–2021.
# Final forecasts: train 2010–2021, forecast 2022–2025.
# Earlier outputs are preserved.

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "output" / "tables"
folder.mkdir(parents=True, exist_ok=True)
FIGURES = ROOT / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(
    ROOT / "data" / "clean" / "model_monthly.csv",
    parse_dates=["date"],
).set_index("date").asfreq("MS")

series = (
    data["self_supplied_gallons"]
    .loc["2010-01-01":"2025-12-01"]
    / 1_000_000_000
)

if len(series) != 192 or not np.isfinite(series.to_numpy()).all():
    raise ValueError("Expected 192 complete monthly observations.")

ets_specs = {
    "ETS(A,N,A)": (None, False),
    "ETS(A,A,A)": ("add", False),
    "ETS(A,Ad,A)": ("add", True),
}


def fit_ets(values, name):
    """Fit a specified additive-error, additive-seasonal ETS model."""
    trend, damped = ets_specs[name]

    result = ETSModel(
        values,
        error="add",
        trend=trend,
        damped_trend=damped,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(disp=False, maxiter=2000)

    if not result.mle_retvals.get("converged", False):
        raise RuntimeError(f"{name} did not converge.")

    return result


def fit_sarima(values):
    """Fit the original selected SARIMA specification."""
    result = SARIMAX(
        values,
        order=(1, 0, 0),
        seasonal_order=(0, 1, 1, 12),
        trend="n",
    ).fit(disp=False, maxiter=1000)

    if not result.mle_retvals.get("converged", False):
        raise RuntimeError("SARIMA did not converge.")

    return result


def score(actual, forecast, name):
    """Calculate forecast errors in billion gallons per month."""
    errors = np.asarray(actual) - np.asarray(forecast)

    if not np.isfinite(errors).all():
        raise ValueError(f"Nonfinite forecast errors: {name}")

    return {
        "model": name,
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "mean_actual_minus_forecast": np.mean(errors),
    }


# 1. Compare models using the original validation split.
validation_training = series.loc[:"2019-12-01"]
validation_actual = series.loc["2020-01-01":"2021-12-01"]

scores = []

for name in ets_specs:
    print(f"Validating {name}...", flush=True)
    fitted = fit_ets(validation_training, name)
    prediction = fitted.forecast(steps=24)
    scores.append(score(validation_actual, prediction, name))

ets_scores = pd.DataFrame(scores)
best_ets = ets_scores.sort_values("RMSE").iloc[0]["model"]

sarima = fit_sarima(validation_training)
scores.append(score(
    validation_actual,
    sarima.forecast(steps=24),
    "SARIMA(1,0,0)(0,1,1)[12]",
))

naive_validation = np.tile(
    validation_training.iloc[-12:].to_numpy(), 2
)
scores.append(score(
    validation_actual,
    naive_validation,
    "Seasonal naive",
))

validation_table = pd.DataFrame(scores).sort_values("RMSE")

print("\nOriginal-sample validation: 2020–2021")
print(validation_table.round(3).to_string(index=False))
print(f"\nETS selected by validation RMSE: {best_ets}")

validation_table.to_csv(
    folder / "original_comparison_validation.csv",
    index=False,
)

# 2. Refit using all observations through December 2021.
training = series.loc[:"2021-12-01"]
actual = series.loc["2022-01-01":"2025-12-01"]

final_sarima = fit_sarima(training)
final_ets = fit_ets(training, best_ets)

comparison = pd.DataFrame({
    "actual": actual,
    "SARIMA": np.asarray(final_sarima.forecast(steps=48)),
    "ETS": np.asarray(final_ets.forecast(steps=48)),
    "seasonal_naive": np.tile(training.iloc[-12:].to_numpy(), 4),
})

if not np.isfinite(comparison.to_numpy()).all():
    raise ValueError("Nonfinite final comparison values.")

annual = comparison.resample("YS").sum()

for name in ["SARIMA", "ETS", "seasonal_naive"]:
    annual[f"gap_{name}"] = annual["actual"] - annual[name]

print("\n2022–2025 annual totals and gaps — billion gallons:")
print(annual.round(3).to_string())
print(
    "\nFinal SARIMA seasonal MA coefficient:",
    round(final_sarima.params["ma.S.L12"], 4),
)

comparison.to_csv(folder / "original_three_model_forecasts.csv")
annual.to_csv(folder / "original_three_model_annual.csv")

# 3. Plot fixed forecasts made at the end of 2021.
fig, ax = plt.subplots(figsize=(12, 6))

comparison["actual"].plot(
    ax=ax, color="black", linewidth=2, label="Actual intake"
)
comparison["SARIMA"].plot(
    ax=ax, color="blue", linestyle="--",
    label="SARIMA(1,0,0)(0,1,1)[12]"
)
comparison["ETS"].plot(
    ax=ax, color="darkorange", linestyle="-.",
    label=best_ets
)
comparison["seasonal_naive"].plot(
    ax=ax, color="green", linestyle=":",
    label="Seasonal naive"
)

ax.set_title(
    "Self-supplied intake: original 33-county sample\n"
    "Forecasts trained through December 2021"
)
ax.set_ylabel("Billion gallons per month")
ax.set_xlabel("")
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "original_three_model_forecasts.png", dpi=200)
plt.show()
