# Purpose: Export model-comparison Tables 3a–3c from saved estimates.
# Inputs: output/tables model coefficient, score and diagnostic CSVs.
# Outputs: output/tables/table_3[a-c].csv and .png.
# Run from the repository root: uv run python code/09_export_model_tables.py

"""Export Tables 3a–3c from saved 2010–2019 fits / 2020–2021 validation.

No models are fitted. Run this file in Positron to generate the PNGs yourself.
"""
from pathlib import Path
import json
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"

SAR_MODELS = ["Month dummies + AR1", "AR1 + seasonal AR1", "Adjusted SARIMA"]
ETS_MODELS = ["ETS(A,A,A), unadjusted", "ETSX(A,A,A) + controls"]
NAIVE_MODELS = ["Seasonal naive, unadjusted", "Regression + seasonal-naive errors"]


def number(value):
    """Format a numeric estimate for the exported table."""
    return "—" if pd.isna(value) else f"{float(value):.3f}"


def p_value(value):
    """Format a p-value without displaying a small positive value as zero."""
    if pd.isna(value):
        return "—"
    return "<0.001" if float(value) < .001 else f"{float(value):.4f}"


def build_tables():
    """Assemble paper table cells from the saved numeric results."""
    required = ["controlled_benchmarks_validation_scores.csv", "adjusted_model_validation_scores.csv",
                "adjusted_model_coefficients.csv", "adjusted_model_ljung_box.csv",
                "controlled_benchmark_coefficients.csv", "controlled_benchmark_diagnostics.csv",
                "controlled_benchmarks_run_summary.json"]
    missing = [name for name in required if not (TABLES / name).is_file()]
    if missing:
        raise FileNotFoundError("Saved results are missing. Run files 05 and 07 first.\n" + "\n".join(missing))

    metadata = json.loads((TABLES / required[-1]).read_text(encoding="utf-8"))
    if metadata["initial_training"] != ["2010-01", "2019-12"] or metadata["validation"] != ["2020-01", "2021-12"]:
        raise ValueError("These table labels require 2010–2019 fitting and 2020–2021 validation.")

    scores = pd.read_csv(TABLES / required[0]).set_index("model")
    if not scores["months"].eq(24).all() or scores.index.has_duplicates:
        raise ValueError("Expected one 24-month validation row per model.")

    # Check that the SAR coefficient/diagnostic export and the newer comparison
    # describe matching fits, instead of silently mixing two runs.
    earlier = pd.read_csv(TABLES / required[1]).set_index("model")
    for name in SAR_MODELS:
        for field in ["MAE", "RMSE", "AIC_record_only", "BIC_record_only"]:
            if not np.isclose(scores.loc[name, field], earlier.loc[name, field], rtol=1e-6, atol=1e-6):
                raise ValueError("Saved SAR results do not match. Rerun files 05 and 07 on the same data.")

    sar_coefs = pd.read_csv(TABLES / required[2]).set_index(["model", "parameter"])
    sar_lb = pd.read_csv(TABLES / required[3]).set_index(["model", "lag"])
    other_coefs = pd.read_csv(TABLES / required[4])
    other_coefs = other_coefs.loc[other_coefs.stage.str.contains("validation", case=False)].set_index(["model", "control"])
    other_lb = pd.read_csv(TABLES / required[5])
    other_lb = other_lb.loc[other_lb.stage.str.contains("validation", case=False)].set_index(["model", "lag"])

    def sar_coefficient(name, parameter, standard_error=True):
        """Format a SARIMAX parameter estimate with its standard error when available."""
        if (name, parameter) not in sar_coefs.index:
            return "—"
        row = sar_coefs.loc[(name, parameter)]
        value = number(row.estimate)
        if standard_error and pd.notna(row.standard_error):
            value += f"\n({row.standard_error:.3f})"
        return value

    def control(name, parameter):
        """Retrieve a named model's control coefficient for display."""
        if (name, parameter) not in other_coefs.index:
            return "—"
        return number(other_coefs.loc[(name, parameter), "coefficient_original_units"])

    def errors(names):
        """Collect validation MAE and RMSE for the requested models."""
        return [(label, [number(scores.loc[name, field]) for name in names])
                for label, field in [("Validation MAE", "MAE"), ("Validation RMSE", "RMSE"),
                                     ("Mean actual minus forecast", "mean_actual_minus_forecast")]]

    def information_criteria(names):
        """Collect each requested model's recorded AIC and BIC."""
        return [(label, [number(scores.loc[name, field]) for name in names])
                for label, field in [("AIC", "AIC_record_only"), ("BIC", "BIC_record_only")]]

    def diagnostic_rows(names, source, field, prefix):
        """Format the saved residual diagnostic rows for comparison."""
        rows = []
        for lag in [12, 24]:
            values = [p_value(source.loc[(name, lag), field]) if (name, lag) in source.index else "—" for name in names]
            rows.append((f"{prefix}, {lag} lags", values))
        return rows

    rows_a = []
    for label, parameter in [("Ordinary AR(1)", "ar.L1"), ("Seasonal AR(1)", "ar.S.L12"),
                             ("Seasonal MA(1)", "ma.S.L12"), ("Temperature (°F)", "temperature_F"),
                             ("Precipitation (inches)", "precipitation_in"),
                             ("Population (millions)", "population_million")]:
        rows_a.append((label, [sar_coefficient(name, parameter) for name in SAR_MODELS]))
    rows_a.append(("Innovation variance", [sar_coefficient(name, "sigma2", False) for name in SAR_MODELS]))
    rows_a += information_criteria(SAR_MODELS) + errors(SAR_MODELS)
    rows_a += diagnostic_rows(SAR_MODELS, sar_lb, "lb_pvalue_approximate", "Ljung–Box p")

    def benchmark_rows(names, include_ic):
        """Assemble coefficient, error and diagnostic rows for the benchmark family."""
        rows = [("Weather/population controls", ["No", "Yes"])]
        for label, parameter in [("Temperature (°F)", "temperature_F"), ("Precipitation (inches)", "precipitation_in"),
                                 ("Population (millions)", "population_million")]:
            rows.append((label, [control(name, parameter) for name in names]))
        if include_ic:
            rows += information_criteria(names)
        rows += errors(names)
        rows += diagnostic_rows(names, other_lb, "lb_pvalue_uncorrected_approximate", "Approx. Ljung–Box p")
        return rows

    common = "Estimation: 2010–2019. Fixed-origin validation: 2020–2021. MAE/RMSE are billion gallons per month; positive mean error means underprediction. Adjusted forecasts receive observed weather and population."
    return [
        ("table_3a", "Table 3a. Controlled AR-based specifications",
         ["Month dummies\n+ AR(1)", "AR(1) +\nseasonal AR(1)\n(1,0,0)(1,0,0)₁₂", "Seasonally\ndifferenced\n(1,0,0)(0,1,1)₁₂"], rows_a,
         [common, "Coefficient standard errors are in parentheses. Innovation variance is in squared intake units. Constants and individual month-dummy coefficients are omitted; month dummies are included only in the first model.",
          "AIC/BIC are reported for reference; do not directly rank different differencing specifications. The seasonal MA near −1 and its standard error require caution. Ljung–Box p-values use approximate AR/MA degrees-of-freedom adjustments."]),
        ("table_3b", "Table 3b. ETS models with and without controls",
         ["ETS(A,A,A)\nUnadjusted", "ETSX(A,A,A)\nWith controls"], benchmark_rows(ETS_MODELS, True),
         [common, "Control coefficients are jointly fitted ETSX estimates. Joint coefficient standard errors are not available in this export and are not supplied. Smoothing parameters are not displayed.",
          "ETSX Ljung–Box p-values have no parameter degrees-of-freedom correction and are approximate. A dash denotes an absent coefficient or a statistic not saved; it does not indicate a passed diagnostic."]),
        ("table_3c", "Table 3c. Seasonal-naive benchmarks",
         ["Plain seasonal naive\nUnadjusted", "Regression + seasonal-\nnaive errors"], benchmark_rows(NAIVE_MODELS, False),
         [common, "Plain seasonal naive repeats 2019 intake for both validation years. The controlled extension estimates a regression and repeats the final training year's residual seasonal pattern; it is not plain seasonal naive.",
          "Coefficient standard errors are not supplied. Approximate Ljung–Box p-values for the extension have no parameter correction; substantial residual dependence remains. Dashes denote absent coefficients or diagnostics not saved."])
    ]


def build_figure(title, headers, rows, notes):
    """Lay out the exported table without changing its underlying values."""
    wrapped_notes = [line for note in notes for line in textwrap.wrap(note, width=116)]
    footer_height = .18 * len(wrapped_notes) + .18
    header_lines = max(heading.count("\n") + 1 for heading in headers)
    header_height = max(.75, .27 * header_lines + .10)
    heights = [header_height] + [.64 if any("\n" in value for value in values) else .39 for _, values in rows]
    table_height = sum(heights)
    figure_height = table_height + footer_height + .65
    fig, ax = plt.subplots(figsize=(9, figure_height), layout="none")
    fig.set_layout_engine("none")
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    label_width = .38 if len(headers) == 3 else .45
    widths = [label_width] + [(1-label_width)/len(headers)] * len(headers)
    table = ax.table(cellText=[[label] + values for label, values in rows], colLabels=["Statistic"] + headers,
                     colWidths=widths, cellLoc="center", bbox=[.035, footer_height/figure_height, .93, table_height/figure_height])
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (row, column), cell in table.get_celld().items():
        cell.set_height(heights[row]/table_height)
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(.6)
        cell.PAD = .045
        if row == 0:
            cell.set_facecolor("#EAEAEA")
            cell.set_text_props(weight="bold", fontsize=10)
        if column == 0:
            cell.set_text_props(ha="left")
    fig.text(.035, 1-.12/figure_height, title, fontsize=13, weight="bold", va="top")
    fig.text(.035, .06/figure_height, "\n".join(wrapped_notes), fontsize=8.3, va="bottom")
    return fig, table


def export_table(stem, title, headers, rows, notes):
    """Save table values to CSV and the formatted table to PNG."""
    display = pd.DataFrame([values for _, values in rows], index=[label for label, _ in rows], columns=headers)
    display.index.name = "Statistic"
    display.to_csv(TABLES / f"{stem}.csv")
    fig, table = build_figure(title, headers, rows, notes)
    path = TABLES / f"{stem}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"\n{title}\n{display.to_string()}\nSaved: {path}", flush=True)
    plt.show()
    plt.close(fig)


def main():
    """Run this script's analysis and save its documented outputs."""
    tables = build_tables()
    for arguments in tables:
        export_table(*arguments)


if __name__ == "__main__":
    main()
