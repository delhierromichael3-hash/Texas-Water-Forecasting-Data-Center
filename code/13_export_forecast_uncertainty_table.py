# Purpose: Export the forecast-uncertainty summary, Table 5.
# Inputs: output/tables/figure_6_interval_counts.csv and cumulative_gap_primary_checks.csv.
# Outputs: output/tables/table_5_forecast_uncertainty.csv and .png.
# Run from the repository root: uv run python code/13_export_forecast_uncertainty_table.py

"""Create Table 5 in Positron using saved results from scripts 08 and 11.

Exports a PNG for Word and a CSV of the displayed values. No models or
statistical tests are rerun. Use --check-only to validate inputs without
creating figures or files.
"""
from pathlib import Path
import argparse
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"
MODELS = [
    ("Month dummies + AR1", "Month dummies + AR(1)"),
    ("AR1 + seasonal AR1", "AR(1) + seasonal AR(1)"),
    ("Adjusted SARIMA", "Seasonally differenced SARIMAX"),
    ("ETSX(A,A,A) + controls", "ETSX(A,A,A)"),
    ("ETS(A,A,A), unadjusted", "ETS(A,A,A), unadjusted"),
    ("Regression + seasonal-naive errors", "Regression + seasonal-naive errors"),
    ("Seasonal naive, unadjusted", "Seasonal naive, unadjusted"),
]


def load_table():
    """Merge and validate the interval counts and cumulative-gap test p-values for Table 5."""
    paths = [TABLES / "figure_6_interval_counts.csv", TABLES / "cumulative_gap_primary_checks.csv"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing saved results. Scripts 08 and 11 save these inputs:\n" + "\n".join(missing))
    counts = pd.read_csv(paths[0]).set_index("model")
    tests = pd.read_csv(paths[1]).set_index("model")
    expected = {name for name, label in MODELS}
    for name, frame in [("interval counts", counts), ("cumulative tests", tests)]:
        if frame.index.has_duplicates or set(frame.index) != expected:
            raise ValueError(f"Expected exactly one row for each of the seven models in {name}.")
        if not frame.months.eq(48).all():
            raise ValueError(f"Expected all 48 comparison months in {name}.")
    if not tests.period.eq("2022–2025 primary").all():
        raise ValueError("The p-values must describe the primary combined 2022–2025 total.")
    count_columns = ["above_upper_95", "within_95", "below_lower_95"]
    numbers = counts[count_columns].to_numpy(dtype=float)
    if not np.isfinite(numbers).all() or (numbers < 0).any() or (numbers % 1 != 0).any():
        raise ValueError("Invalid monthly interval counts.")
    if not counts[count_columns].sum(axis=1).eq(48).all():
        raise ValueError("Monthly interval counts do not sum to 48.")
    p = tests.conditional_two_sided_p.to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid cumulative-test p-values.")
    np.testing.assert_allclose(p, 2 * norm.sf(np.abs(tests.conditional_z)), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(tests.observed_total - tests.predicted_total, tests.gap, rtol=0, atol=1e-6)
    np.testing.assert_allclose(tests.observed_total, tests.observed_total.iloc[0], rtol=0, atol=1e-6)
    rows = []
    for name, label in MODELS:
        # Use the saved diagnostics; both ETSX and controlled naive have flags.
        warning = str(tests.loc[name, "diagnostic_note"]).startswith("Residual dependence flags")
        value = float(tests.loc[name, "conditional_two_sided_p"])
        display = "< .001" if value < .001 else f"{value:.3f}" if value >= .1 else f"{value:.4f}"
        rows.append({"model": label, "months_above_upper_95": int(counts.loc[name, "above_upper_95"]),
            "cumulative_gap_two_sided_p": value, "display_p": display + ("†" if warning else ""),
            "significant_5pct": bool(value < .05),
            "residual_dependence_warning": warning})
    return pd.DataFrame(rows)


def build_figure(data):
    """Lay out the exported table without changing its underlying values."""
    with plt.rc_context({"font.family": "DejaVu Sans", "figure.autolayout": False,
                         "figure.constrained_layout.use": False}):
        fig = plt.figure(figsize=(8, 7), layout="none")
        fig.set_layout_engine("none")
        # Separate title, table and notes so they cannot occupy the same space.
        layout = fig.add_gridspec(3, 1, height_ratios=[.45, 4.4, 1.65],
            left=.035, right=.985, bottom=.025, top=.98, hspace=.06)
        title_axis, table_axis, notes_axis = [fig.add_subplot(layout[row, 0]) for row in range(3)]
        for axis in [title_axis, table_axis, notes_axis]:
            axis.axis("off")
        title_axis.text(0, .5, "Table 5. Forecast uncertainty, 2022–2025",
            fontsize=13, weight="bold", va="center", transform=title_axis.transAxes)
        cells = [[row.model, str(row.months_above_upper_95), row.display_p] for row in data.itertuples(index=False)]
        headings = ["Model", "Months above upper\n95% prediction bound\n(out of 48)",
                    "Cumulative-gap test\np-value, 2022–2025"]
        table = table_axis.table(cellText=cells, colLabels=headings, cellLoc="center",
            colWidths=[.48, .26, .26], bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for (row, column), cell in table.get_celld().items():
            cell.set_edgecolor("#CCCCCC")
            cell.set_linewidth(.7)
            cell.PAD = .045
            cell.set_height(.16 if row == 0 else .12)
            cell.set_text_props(weight="normal")
            if row == 0:
                cell.set_facecolor("#EAEAEA")
                cell.set_text_props(weight="bold", fontsize=10.5)
            elif column == 2 and bool(data.iloc[row - 1].significant_5pct):
                cell.set_text_props(weight="bold")
            if column == 0:
                cell.set_text_props(ha="left")
        notes = [
            "Notes: Models fitted over 2010–2021. Counts refer to pointwise monthly 95% prediction intervals.",
            "Bold p-values indicate statistical significance at the 5% level (two-sided p < .05) under the fitted model. Monthly exceedance counts are descriptive, not separate significance tests.",
            "P-values are from two-sided Gaussian checks of the combined 2022–2025 forecast gap, accounting for correlations between monthly forecast errors. Estimated parameters are fixed; controlled models condition on observed weather and population. Parameter-estimation and model-selection uncertainty are excluded.",
            "† Residual-dependence flags remain for ETSX and regression + seasonal-naive errors; interpret their nominal p-values cautiously.",
        ]
        wrapped = "\n".join("\n".join(textwrap.wrap(note, width=104, break_long_words=False)) for note in notes)
        notes_axis.text(0, .99, wrapped, fontsize=9, va="top", linespacing=1.15,
                        transform=notes_axis.transAxes)
        return fig, table


def main():
    """Run this script's analysis and save its documented outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data = load_table()
    print("\nTable 5. Forecast uncertainty, 2022–2025\n", flush=True)
    print(data[["model", "months_above_upper_95", "display_p"]].to_string(index=False), flush=True)
    print("\n† marks saved residual-dependence warnings. No models or tests are rerun.", flush=True)
    if args.check_only:
        print("Saved-input checks passed. No images or files created.")
        return
    fig, table = build_figure(data)
    image_path = TABLES / "table_5_forecast_uncertainty.png"
    data.to_csv(TABLES / "table_5_forecast_uncertainty.csv", index=False)
    fig.savefig(image_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\nSaved PNG: {image_path}", flush=True)
    print(f"Saved CSV: {TABLES / 'table_5_forecast_uncertainty.csv'}", flush=True)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
