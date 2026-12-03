# Purpose: Export monthly prediction intervals for all seven models.
# Inputs: saved monthly predictions and training seasonal-naive errors.
# Outputs: output/tables/figure_6_* and output/figures/figure_6[a-b]_*.
# Run from the repository root: uv run python code/11_export_prediction_intervals.py

"""Export Figure 6a–6b with all seven models and pointwise 95% intervals.

Uses saved forecasts; no models are refitted. Run in Positron for plots.
The plain seasonal-naive intervals use the same seasonal random-walk
variance calculation as script 08, estimated from 2010–2021 only.
Use --check-only to validate inputs without creating figures or files.
"""
from pathlib import Path
import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"
TARGET = "self_supplied_billion_gallons"
MODELS = [
    "Month dummies + AR1", "AR1 + seasonal AR1", "Adjusted SARIMA",
    "ETSX(A,A,A) + controls", "ETS(A,A,A), unadjusted",
    "Regression + seasonal-naive errors", "Seasonal naive, unadjusted",
]
LABELS = [
    "Month dummies + AR(1)", "AR(1) + seasonal AR(1)",
    "Seasonally differenced SARIMAX", "ETSX(A,A,A), with controls",
    "ETS(A,A,A), unadjusted", "Regression + seasonal-naive errors",
    "Seasonal naive, unadjusted",
]
COLORS = ["#26547C", "#42745F", "#C46B2C", "#7A4E9B", "#777777", "#8B6635", "#777777"]


def load_results():
    """Load and validate the saved forecast or coefficient inputs needed by this exporter."""
    path = TABLES / "controlled_benchmarks_post2021_predictions.csv"
    data = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "model", "actual", "forecast", "lower_95", "upper_95"}
    if not required.issubset(data.columns) or set(data.model) != set(MODELS):
        raise ValueError("Expected saved predictions for all seven models from script 07.")
    if data.duplicated(["model", "date"]).any():
        raise ValueError("Duplicate model/date predictions.")
    expected = pd.date_range("2022-01-01", "2025-12-01", freq="MS")
    reference = None
    for name in MODELS:
        part = data.loc[data.model.eq(name)].sort_values("date")
        if not pd.DatetimeIndex(part.date).equals(expected):
            raise ValueError(f"{name}: expected 48 months from January 2022 to December 2025.")
        if not np.isfinite(part[["actual", "forecast"]].to_numpy()).all():
            raise ValueError(f"{name}: missing or nonfinite intake or forecast.")
        if reference is None:
            reference = part.actual.to_numpy()
        np.testing.assert_allclose(part.actual, reference, rtol=0, atol=1e-8)

    # Script 07 left plain-naive intervals blank. Apply script 08's existing
    # Gaussian seasonal random-walk assumptions, using pre-2022 intake only.
    history = pd.read_csv(ROOT / "data" / "clean" / "model_monthly.csv", parse_dates=["date"])
    train = history.set_index("date").sort_index().loc["2010-01-01":"2021-12-01", TARGET]
    if not train.index.equals(pd.date_range("2010-01-01", "2021-12-01", freq="MS")):
        raise ValueError("Expected all 144 pre-2022 observations for naive variance.")
    if not np.isfinite(train.to_numpy()).all():
        raise ValueError("Missing or nonfinite pre-2022 intake.")
    sigma2 = float(np.mean(train.diff(12).iloc[12:].to_numpy() ** 2))
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError("Invalid plain seasonal-naive innovation variance.")
    naive = data.loc[data.model.eq(MODELS[-1])].sort_values("date")
    np.testing.assert_allclose(naive.forecast, np.tile(train.iloc[-12:].to_numpy(), 4), rtol=0, atol=1e-8)
    width = norm.ppf(.975) * np.sqrt(sigma2 * (1 + np.arange(48) // 12))
    data.loc[naive.index, "lower_95"] = naive.forecast.to_numpy() - width
    data.loc[naive.index, "upper_95"] = naive.forecast.to_numpy() + width
    data["interval_source"] = "Saved script-07 pointwise interval"
    data.loc[naive.index, "interval_source"] = "Script-08 seasonal random-walk variance assumptions"

    if not np.isfinite(data[["lower_95", "upper_95"]].to_numpy()).all():
        raise ValueError("Missing or nonfinite prediction intervals.")
    if not ((data.lower_95 <= data.forecast) & (data.forecast <= data.upper_95)).all():
        raise ValueError("Prediction interval does not contain its point prediction.")

    # Check provenance against the saved four-year analysis, without fitting.
    primary = pd.read_csv(TABLES / "cumulative_gap_primary_checks.csv").set_index("model")
    response = np.zeros((48, 48))
    for row in range(48):
        response[row, :row + 1] = (np.arange(row, -1, -1) % 12 == 0)
    total_sd = np.sqrt(sigma2 * np.square(response.sum(axis=0)).sum())
    np.testing.assert_allclose(total_sd, primary.loc[MODELS[-1], "aggregate_forecast_error_sd"], rtol=1e-7)
    for name in MODELS:
        part = data.loc[data.model.eq(name)]
        np.testing.assert_allclose([part.actual.sum(), part.forecast.sum()],
            primary.loc[name, ["observed_total", "predicted_total"]].to_numpy(dtype=float), rtol=0, atol=1e-6)
    return data.sort_values(["model", "date"])


def interval_counts(data):
    """Count observations above, inside and below each pointwise monthly interval."""
    rows = []
    for name in MODELS:
        part = data.loc[data.model.eq(name)]
        above = int((part.actual > part.upper_95).sum())
        below = int((part.actual < part.lower_95).sum())
        rows.append({"model": name, "months": len(part), "above_upper_95": above,
                     "within_95": len(part) - above - below, "below_lower_95": below})
    return pd.DataFrame(rows)


def build_figure(data, counts, model_indices, number, grid, size):
    """Lay out the exported table without changing its underlying values."""
    fig = plt.figure(figsize=size, layout="none")
    # Give the title and legend their own row, outside every plotting panel.
    # This also survives global automatic-layout settings in Positron.
    fig.set_layout_engine("none")
    layout = fig.add_gridspec(grid[0] + 1, grid[1],
        height_ratios=[.42] + [1] * grid[0],
        left=.10, right=.98, bottom=.065, top=.98, hspace=.65, wspace=.24)
    header = fig.add_subplot(layout[0, :])
    header.axis("off")
    axes = []
    for row in range(grid[0]):
        for column in range(grid[1]):
            reference = axes[0] if axes else None
            axes.append(fig.add_subplot(layout[row + 1, column], sharex=reference, sharey=reference))
    low = np.floor(min(data.lower_95.min(), data.actual.min()) / 5) * 5 - 2
    high = np.ceil(max(data.upper_95.max(), data.actual.max()) / 5) * 5 + 2
    for axis, index in zip(axes, model_indices):
        name, label, color = MODELS[index], LABELS[index], COLORS[index]
        part = data.loc[data.model.eq(name)].sort_values("date")
        above = part.actual > part.upper_95
        axis.fill_between(part.date, part.lower_95, part.upper_95, color=color, alpha=.18)
        axis.plot(part.date, part.forecast, color=color, linewidth=1.6)
        axis.plot(part.date, part.actual, color="#222222", linewidth=1.6)
        axis.scatter(part.loc[above, "date"], part.loc[above, "actual"], color="#B33A3A", s=16, zorder=4)
        count = int(counts.loc[counts.model.eq(name), "above_upper_95"].iloc[0])
        axis.set_title(f"{label}\n{count} of 48 months above the upper bound", loc="left", fontsize=10, pad=8)
        axis.set_xlim(part.date.min(), part.date.max())
        axis.set_ylim(low, high)
        axis.set_ylabel("Billion gallons/month", fontsize=9)
        axis.xaxis.set_major_locator(mdates.YearLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axis.tick_params(axis="both", labelsize=9, labelbottom=True)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color="#222222", label="Actual intake"),
               Line2D([], [], color="#26547C", label="Prediction (panel color)"),
               Patch(facecolor="#26547C", alpha=.18, label="Pointwise 95% prediction interval"),
               Line2D([], [], linestyle="none", marker="o", color="#B33A3A", markersize=4, label="Above upper bound")]
    header.text(.5, 1, f"Figure {number}. Actual intake and prediction intervals, 2022–2025",
        transform=header.transAxes, ha="center", va="top", fontsize=12)
    header.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 0),
        ncol=2, frameon=False, fontsize=9, borderaxespad=0)
    return fig


def export_figure(data, counts, model_indices, number, filename, grid, size):
    """Lay out prediction-interval panels with nonoverlapping titles and a separate legend."""
    fig = build_figure(data, counts, model_indices, number, grid, size)
    path = FIGURES / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved: {path}", flush=True)
    plt.show()
    plt.close(fig)


def main():
    """Run this script's analysis and save its documented outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data = load_results()
    counts = interval_counts(data)
    print("\nMonthly pointwise 95% prediction interval counts:\n" + counts.to_string(index=False), flush=True)
    print("Parameters are fixed; controlled models receive observed weather/population.\n"
          "Plain-naive bands use script 08's seasonal random-walk assumptions.\n"
          "These monthly counts are separate from the four-year cumulative-gap test.", flush=True)
    if args.check_only:
        print("Input and interval checks passed. No figures or files created.")
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    data.to_csv(TABLES / "figure_6_monthly_intervals.csv", index=False)
    counts.to_csv(TABLES / "figure_6_interval_counts.csv", index=False)
    export_figure(data, counts, [0, 1, 2], "6a", "figure_6a_ar_prediction_intervals.png", (3, 1), (9, 9))
    export_figure(data, counts, [3, 4, 5, 6], "6b", "figure_6b_ets_naive_prediction_intervals.png", (2, 2), (11, 8))


if __name__ == "__main__":
    main()
