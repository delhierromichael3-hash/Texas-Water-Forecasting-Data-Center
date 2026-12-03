# Purpose: Export descriptive statistics for the analysis periods.
# Inputs: data/clean/model_monthly.csv.
# Outputs: output/tables/table_1_descriptive_statistics.*.
# Run from the repository root: uv run python code/03b_export_descriptive_table.py

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# This file should be saved inside the project's scripts folder.
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "clean" / "model_monthly.csv"
OUTPUT = ROOT / "output" / "tables"
OUTPUT.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(INPUT, parse_dates=["date"])
data = data.set_index("date").sort_index()

intake = data["self_supplied_billion_gallons"].loc[
    "2010-01-01":"2025-12-01"
]

expected_dates = pd.date_range(
    "2010-01-01", "2025-12-01", freq="MS"
)

if not intake.index.equals(expected_dates):
    raise ValueError("Expected 192 unique, consecutive monthly observations.")

if not np.isfinite(intake.to_numpy()).all():
    raise ValueError("The intake series contains missing or invalid values.")


# These columns describe different stages of the analysis.
periods = {
    "Full sample\n2010–2025": intake,
    "Initial fitting\n2010–2019": intake.loc["2010":"2019"],
    "Validation\n2020–2021": intake.loc["2020":"2021"],
    "Final estimation\n2010–2021": intake.loc["2010":"2021"],
    "Comparison\n2022–2025": intake.loc["2022":"2025"],
}


# Calculate the statistics here; no values are entered manually.
def calculate_statistics(series):
    """Return counts and descriptive statistics in the intake series' units."""
    return {
        "Number of months": series.count(),
        "Mean": series.mean(),
        "Standard deviation": series.std(ddof=1),
        "Minimum": series.min(),
        "Median": series.median(),
        "Maximum": series.max(),
    }


summary = pd.DataFrame({
    name: calculate_statistics(series)
    for name, series in periods.items()
})

# Save numerical results.
csv_path = OUTPUT / "table_1_descriptive_statistics.csv"
summary.rename(
    columns=lambda name: name.replace("\n", ": ")
).to_csv(csv_path, index_label="Statistic")


# Format values for the Console and exported image.
formatted = summary.astype(object)

for statistic in summary.index:
    for period in summary.columns:
        value = summary.loc[statistic, period]
        formatted.loc[statistic, period] = (
            f"{int(value)}"
            if statistic == "Number of months"
            else f"{value:.3f}"
        )

console_table = formatted.rename(
    columns=lambda name: name.replace("\n", ": ")
)
print(console_table.to_string())


# Create the table image.
fig, ax = plt.subplots(figsize=(11, 4.7))
ax.axis("off")

rows = [
    [statistic] + formatted.loc[statistic].tolist()
    for statistic in formatted.index
]

table = ax.table(
    cellText=rows,
    colLabels=["Statistic"] + formatted.columns.tolist(),
    cellLoc="center",
    colWidths=[0.23, 0.15, 0.16, 0.14, 0.17, 0.15],
    bbox=[0, 0.25, 1, 0.62],
)

table.auto_set_font_size(False)
table.set_fontsize(11)

for (row, column), cell in table.get_celld().items():
    cell.set_edgecolor("#CCCCCC")
    cell.set_linewidth(0.6)

    if row == 0:
        cell.set_facecolor("#EAEAEA")
        cell.set_text_props(weight="bold")
        cell.set_height(cell.get_height() * 1.4)

    if column == 0:
        cell.set_text_props(ha="left")

fig.text(
    0.04, 0.95,
    "Table 1. Monthly self-supplied water intake",
    fontsize=14,
    weight="bold",
    va="top",
)

fig.text(
    0.04, 0.035,
    "Notes: Billion gallons per month, except observation counts. "
    "Standard deviations are sample standard deviations.\n"
    "Initial fitting and validation together form the final estimation "
    "period; these columns overlap.\n"
    "Source: TWDB. Selected-county self-supplied intake; "
    "purchased water and reuse excluded.",
    fontsize=9,
    va="bottom",
)

fig.subplots_adjust(left=0.04, right=0.98, top=0.91, bottom=0.05)

png_path = OUTPUT / "table_1_descriptive_statistics.png"
fig.savefig(png_path, dpi=300, bbox_inches="tight")

print(f"\nPNG saved to: {png_path}")
print(f"CSV saved to: {csv_path}")

plt.show()
