# Purpose: Export point forecasts and annual-gap tables.
# Inputs: output/tables/controlled_benchmarks_*.
# Outputs: output/figures/figure_5_forecast_comparison.png and Tables 4a–4c.
# Run from the repository root: uv run python code/10_export_forecast_and_annual_tables.py

"""Generate Figure 5 and Tables 4a–4c from saved script-07 results.

Run in Positron to create the images yourself. No models are fitted.
"""
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"

MONTH = "Month dummies + AR1"
SEASONAL_AR = "AR1 + seasonal AR1"
DIFFERENCED = "Adjusted SARIMA"
ETSX = "ETSX(A,A,A) + controls"
ETS = "ETS(A,A,A), unadjusted"
CONTROLLED_NAIVE = "Regression + seasonal-naive errors"
NAIVE = "Seasonal naive, unadjusted"
MODELS = [MONTH, SEASONAL_AR, DIFFERENCED, ETSX, ETS, CONTROLLED_NAIVE, NAIVE]
COLORS = {MONTH: "#26547C", SEASONAL_AR: "#42745F", DIFFERENCED: "#C46B2C",
          ETSX: "#7A4E9B", ETS: "#777777", CONTROLLED_NAIVE: "#8B6635", NAIVE: "#777777"}


def load_results():
    """Load and validate the saved forecast or coefficient inputs needed by this exporter."""
    monthly_path = TABLES / "controlled_benchmarks_post2021_predictions.csv"
    annual_path = TABLES / "controlled_benchmarks_annual_gaps.csv"
    if not monthly_path.is_file() or not annual_path.is_file():
        raise FileNotFoundError("Run script 07 first to save the final forecasts and annual gaps.")
    monthly = pd.read_csv(monthly_path, parse_dates=["date"])
    annual = pd.read_csv(annual_path)
    if set(monthly.model) != set(MODELS) or set(annual.model) != set(MODELS):
        raise ValueError("Expected all seven models from script 07.")
    if monthly.duplicated(["model", "date"]).any() or annual.duplicated(["model", "year"]).any():
        raise ValueError("Duplicate model/date or model/year results.")
    expected = pd.date_range("2022-01-01", "2025-12-01", freq="MS")
    reference = None
    for name in MODELS:
        part = monthly.loc[monthly.model.eq(name)].sort_values("date")
        if not pd.DatetimeIndex(part.date).equals(expected):
            raise ValueError(f"{name}: expected 48 monthly forecasts for 2022–2025.")
        if reference is None:
            reference = part.actual.to_numpy()
        np.testing.assert_allclose(part.actual, reference, atol=1e-8)
        saved = annual.loc[annual.model.eq(name)].set_index("year").sort_index()
        if saved.index.tolist() != [2022, 2023, 2024, 2025]:
            raise ValueError(f"{name}: expected four annual rows.")
        for year, group in part.groupby(part.date.dt.year):
            np.testing.assert_allclose(
                [group.actual.sum(), group.forecast.sum(), (group.actual-group.forecast).sum()],
                saved.loc[year, ["actual", "predicted", "gap"]].to_numpy(dtype=float), atol=1e-7)
    return monthly.sort_values(["model", "date"]), annual


def save_show(fig, path):
    """Save the figure and display it when the backend permits."""
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved: {path}", flush=True)
    plt.show()
    plt.close(fig)


def make_figure_5(monthly):
    """Draw the seven point-prediction paths in three model-family panels."""
    groups = [
        ("AR-based models with controls", [
            (DIFFERENCED, "Seasonally differenced SARIMAX", "--"),
            (MONTH, "Month dummies + AR(1)", ":"),
            (SEASONAL_AR, "AR(1) + seasonal AR(1)", "-")]),
        ("ETS models", [(ETSX, "ETSX(A,A,A), with controls", "-"),
                        (ETS, "ETS(A,A,A), unadjusted", "--")]),
        ("Seasonal-naive methods", [(CONTROLLED_NAIVE, "Regression + seasonal-naive errors", "-"),
                                    (NAIVE, "Seasonal naive, unadjusted", "--")])]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9.6), sharex=True, sharey=True)
    # Preserve the reserved footer even when automatic layout is enabled globally.
    fig.set_layout_engine("none")
    observed = monthly.loc[monthly.model.eq(MONTH)]
    for axis, (title, lines) in zip(axes, groups):
        axis.plot(observed.date, observed.actual, color="#222222", linewidth=1.7, label="Actual intake")
        for name, label, style in lines:
            part = monthly.loc[monthly.model.eq(name)]
            axis.plot(part.date, part.forecast, color=COLORS[name], linewidth=1.5, linestyle=style, label=label)
        # Legends sit above the plotting area so they do not hide the peaks.
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False,
                    fontsize=9, borderaxespad=0)
        axis.set_title(title, loc="left", fontsize=11, pad=39)
        axis.set_ylabel("Billion gallons/month", fontsize=10)
        axis.set_xlim(observed.date.min(), observed.date.max())
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=10)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Figure 5. Actual intake and predictions, 2022–2025", fontsize=13, y=.985)
    fig.subplots_adjust(left=.105, right=.98, bottom=.065, top=.86, hspace=.85)
    save_show(fig, FIGURES / "figure_5_forecast_comparison.png")


def annual_table_data(annual, models, labels):
    """Assemble annual observed totals, predictions and gaps for the requested models."""
    reference = annual.loc[annual.model.eq(models[0])].set_index("year").sort_index()
    result = pd.DataFrame({"Actual intake": reference.actual})
    for name, label in zip(models, labels):
        result[label] = annual.loc[annual.model.eq(name)].set_index("year").sort_index().gap
    result.index.name = "Year"
    return result


def export_annual_table(annual, stem, title, models, labels):
    """Save one model-family annual-gap table to CSV and PNG."""
    data = annual_table_data(annual, models, labels)
    data.rename(columns=lambda label: label.replace("\n", " ")).to_csv(TABLES / f"{stem}.csv")
    rows = [[str(year)] + [f"{value:.3f}" for value in values] for year, values in data.iterrows()]
    notes = [
        "Notes: Billion gallons annually. Each gap is actual annual intake minus predicted annual intake; positive values indicate underprediction.",
        "All predictions originate at the end of December 2021, using models fitted over 2010–2021. Controlled models receive observed temperature, precipitation, and population.",
        "Source: TWDB intake data and saved model predictions. Annual point gaps are reported here; this is not a table of validation errors or significance tests."]
    wrapped = [line for note in notes for line in textwrap.wrap(note, width=112)]
    footer = .17 * len(wrapped) + .2
    height = 3.25 + footer
    fig, ax = plt.subplots(figsize=(9, height))
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    widths = [.10] + [.90 / len(data.columns)] * len(data.columns)
    table = ax.table(cellText=rows, colLabels=["Year", "Actual\nintake"] + labels,
        cellLoc="center", colWidths=widths, bbox=[.035, footer/height, .93, 2.65/height])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(.6)
        if row == 0:
            cell.set_facecolor("#EAEAEA")
            cell.set_text_props(weight="bold", fontsize=10)
            cell.set_height(cell.get_height() * 1.6)
    fig.text(.035, 1-.15/height, title, fontsize=12.5, weight="bold", va="top")
    fig.text(.035, .06/height, "\n".join(wrapped), fontsize=8.5, va="bottom")
    print(f"\n{title}\n{data.to_string(float_format=lambda x: f'{x:.3f}')}", flush=True)
    save_show(fig, TABLES / f"{stem}.png")


def main():
    """Run this script's analysis and save its documented outputs."""
    monthly, annual = load_results()
    FIGURES.mkdir(parents=True, exist_ok=True)
    make_figure_5(monthly)
    export_annual_table(annual, "table_4a", "Table 4a. Annual intake and gaps: AR-based models",
        [MONTH, SEASONAL_AR, DIFFERENCED], ["Gap: month dummies\n+ AR(1)", "Gap: AR(1) +\nseasonal AR(1)",
                                          "Gap: seasonally\ndifferenced SARIMAX"])
    export_annual_table(annual, "table_4b", "Table 4b. Annual intake and gaps: ETS models",
        [ETSX, ETS], ["Gap: ETSX(A,A,A)\nwith controls", "Gap: ETS(A,A,A)\nunadjusted"])
    export_annual_table(annual, "table_4c", "Table 4c. Annual intake and gaps: seasonal-naive methods",
        [CONTROLLED_NAIVE, NAIVE], ["Gap: regression +\nseasonal-naive errors", "Gap: seasonal naive\nunadjusted"])


if __name__ == "__main__":
    main()
