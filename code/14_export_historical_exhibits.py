"""Recreate the paper's historical descriptive and identification exhibits.

Inputs: data/clean/model_monthly.csv and data/clean/data_center_sites.csv.
Outputs: Figures 1–4, full-pre-2022 ADF/KPSS results and Table 2 in output/.
These are descriptive checks on 2010–2021; initial model-validation fitting
still uses 2010–2019. No QLR bootstrap is run by this exporter.
Run: uv run python code/14_export_historical_exhibits.py
"""
from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output/tables"
FIGURES = ROOT / "output/figures"


def save(fig, name):
    """Save one historical exhibit using the same numeric series as the paper."""
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    """Compute the full-pre-2022 tests and export historical plots and Table 2."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data/clean/model_monthly.csv", parse_dates=["date"]).set_index("date")
    intake = data.self_supplied_billion_gallons
    training = intake.loc["2010":"2021"].asfreq("MS")
    sites = pd.read_csv(ROOT / "data/clean/data_center_sites.csv", parse_dates=["certification_date"])
    counts = sites.loc[sites.certification_date.dt.year.between(2010, 2025)].certification_date.dt.year.value_counts().reindex(range(2010, 2026), fill_value=0).sort_index()
    counts.rename_axis("year").rename("newly_certified_sites").to_csv(TABLES / "data_center_sites_by_year.csv")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(counts.index, counts.values, color="steelblue")
    for year, count in counts.items():
        if count:
            ax.text(year, count + .4, str(count), ha="center", fontsize=9)
    ax.set(xlabel="Year", ylabel="Newly certified sites", title="Newly certified data-center sites in Texas, 2010–2025")
    ax.set_xticks(counts.index)
    save(fig, "figure_1_data_center_certifications.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    intake.plot(ax=ax, color="steelblue")
    ax.axvline(pd.Timestamp("2022-01-01"), color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="", ylabel="Billion gallons per month", title="Monthly self-supplied water intake, 2010–2025")
    save(fig, "figure_2_raw_intake.png")
    records = []
    for label, series, figure_number in [("Original levels", training, 3), ("Seasonal difference", training.diff(12).dropna(), 4)]:
        fig, axes = plt.subplots(3, 1, figsize=(11, 10))
        series.plot(ax=axes[0])
        axes[0].set(xlabel="", ylabel="Billion gallons" if figure_number == 3 else "Change in billion gallons",
            title="Self-supplied intake in 33 selected counties: 2010–2021" if figure_number == 3 else "Intake minus intake 12 months earlier")
        if figure_number == 4:
            axes[0].axhline(0, color="black", linewidth=.8)
        plot_acf(series, lags=36, ax=axes[1])
        plot_pacf(series, lags=36, method="ywm", ax=axes[2])
        for axis, statistic in zip(axes[1:], ["ACF", "PACF"]):
            axis.set(title=f"{statistic} — {label.lower()}, 2010–2021", xlabel="Lag in months")
        fig.tight_layout()
        save(fig, f"figure_{figure_number}_identification.png")
        for regression, terms in [("c", "Constant"), ("ct", "Constant + trend")]:
            # Match the original Table 2 settings; KPSS endpoints are bounds.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf = adfuller(series, maxlag=12, regression=regression, autolag="AIC")
                kp = kpss(series, regression=regression, nlags="auto")
            records.append(dict(series=label, terms=terms, ADF_statistic=adf[0], ADF_p=adf[1], ADF_lags=adf[2], KPSS_statistic=kp[0], KPSS_reported_p=kp[1], KPSS_lags=kp[2]))
    results = pd.DataFrame(records)
    results.to_csv(TABLES / "premodel_original_stationarity.csv", index=False)
    rows = []
    for _, row in results.iterrows():
        kp = "≥0.100" if row.KPSS_reported_p >= .1 else ("≤0.010" if row.KPSS_reported_p <= .01 else f"{row.KPSS_reported_p:.3f}")
        rows.append([row.series.replace(" ", "\n", 1), row.terms.replace(" + ", "\n+ "), f"{row.ADF_statistic:.3f}", f"{row.ADF_p:.3f}", f"{row.KPSS_statistic:.3f}", kp])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    fig.text(.04, .94, "Table 2. Stationarity tests, 2010–2021", fontsize=13, weight="bold")
    table = ax.table(cellText=rows, colLabels=["Series", "Specification", "ADF\nstatistic", "ADF\np-value", "KPSS\nstatistic", "KPSS\np-value"], cellLoc="center", bbox=[0, .23, 1, .62], colWidths=[.22, .22, .14, .14, .14, .14])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(.5)
        if row == 0:
            cell.set_facecolor("#EAEAEA")
            cell.set_text_props(weight="bold")
    fig.text(.04, .15, "Notes: ADF null = unit root; KPSS null = level/trend stationarity.\nADF: AIC lag selection, maximum 12; KPSS: automatic bandwidth.\nSeasonal difference: intake minus intake 12 months earlier. KPSS endpoints are bounds.", fontsize=9, va="top")
    save(fig, "table_2_stationarity.png")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
