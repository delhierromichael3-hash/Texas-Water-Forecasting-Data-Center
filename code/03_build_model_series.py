# Purpose: Build the monthly outcome and fixed-weight control series.
# Inputs: data/clean/county_monthly.csv.
# Outputs: data/clean/model_monthly.csv and aggregation audit tables.
# Run from the repository root: uv run python code/03_build_model_series.py

"""Build a monthly outcome/control dataset without fitting any models.

Water totals retain the original draft's definition. Weather and population
cover counties with qualifying intake during INITIAL training, before the
validation period. Weather weights use mean annual county population from
that same period, and stay fixed for every month, including 2022–2025.

Run: uv run python code/03_build_model_series.py
In Positron, run this file in the Python Console to also display plots.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import config  # noqa: E402

# Positron can retain imported modules between runs. Read the saved settings.
config = importlib.reload(config)

VALIDATION = pd.Timestamp(config.VALIDATION_START)
COMPARISON = pd.Timestamp(config.COMPARISON_START)
MONTHS = pd.date_range(f"{config.START_YEAR}-01-01", f"{config.END_YEAR}-12-01", freq="MS")


def require(condition: bool, message: str) -> None:
    """Raise ValueError when a required data or model condition fails."""
    if not condition:
        raise ValueError(message)


def read_panel() -> pd.DataFrame:
    """Load the complete county-month panel and enforce study identifiers."""
    source = config.PROCESSED_DIR / "county_monthly.csv"
    require(source.is_file(), "Run code/01_prepare_data.py first.")
    panel = pd.read_csv(source, dtype={"fips": "string"}, parse_dates=["date"])
    required = {"fips", "county", "date", "year", "month", "population", "tavg", "precip_in",
                "self_supplied_gallons", "self_supplied_reporting_utilities"}
    require(required <= set(panel.columns), "The prepared county file lacks required columns.")
    require(panel[["fips", "county", "date"]].notna().all().all(), "Missing county/date identifiers.")
    require(not panel.duplicated(["fips", "date"]).any(), "Duplicate county-months.")
    require(set(panel["county"]) == set(config.STUDY_COUNTIES), "The intended county sample changed.")
    require(panel.groupby("fips")["county"].nunique().eq(1).all() and
            panel.groupby("county")["fips"].nunique().eq(1).all(), "County names and FIPS are inconsistent.")
    require(panel["fips"].str.fullmatch(r"48\d{3}").all(), "Invalid Texas county FIPS.")
    expected = pd.MultiIndex.from_product([sorted(panel["fips"].unique()), MONTHS])
    actual = pd.MultiIndex.from_frame(panel[["fips", "date"]])
    require(len(actual) == len(expected) and expected.difference(actual).empty,
            "The panel does not contain every expected county-month.")
    require(panel["year"].eq(panel["date"].dt.year).all() and
            panel["month"].eq(panel["date"].dt.month).all(), "Date/year/month mismatch.")
    require(MONTHS[0] < VALIDATION < COMPARISON <= MONTHS[-1], "Invalid shared period settings.")
    require(VALIDATION.month == 1 and VALIDATION.day == 1,
            "This annual-population weighting rule requires a January validation start.")
    return panel.sort_values(["fips", "date"]).reset_index(drop=True)


def build_series(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate intake and controls using fixed initial-training population weights."""
    initial = panel.loc[panel["date"] < VALIDATION]
    require(not initial.empty, "There is no initial training period.")
    inclusion = initial.groupby(["fips", "county"], as_index=False).agg(
        initial_training_months_with_intake=("self_supplied_gallons", "count"))
    inclusion["included_in_controls"] = inclusion["initial_training_months_with_intake"].gt(0)
    inclusion["reason"] = np.where(inclusion["included_in_controls"],
        "Qualifying intake observed in initial training",
        "No qualifying intake observed in initial training")
    selected_fips = set(inclusion.loc[inclusion["included_in_controls"], "fips"])
    require(bool(selected_fips), "No counties have intake in initial training.")
    selected = panel.loc[panel["fips"].isin(selected_fips)].copy()
    # Never fill absent intake or redistribute weather weights over missing data.
    values = ["self_supplied_gallons", "population", "tavg", "precip_in",
              "self_supplied_reporting_utilities"]
    require(selected[values].notna().all().all(),
            "A contributing county has missing intake or controls. Review coverage before aggregating.")
    require(np.isfinite(selected[values].to_numpy()).all(), "Non-finite intake/control values.")
    require(selected["population"].gt(0).all() and selected["population"].mod(1).eq(0).all(),
            "Population must be positive whole-person counts.")
    require(selected["precip_in"].ge(0).all(), "Negative precipitation.")
    require(selected["self_supplied_reporting_utilities"].ge(0).all() and
            selected["self_supplied_reporting_utilities"].mod(1).eq(0).all(),
            "Reporting counts must be nonnegative whole numbers.")
    require(selected.groupby(["fips", "year"])["population"].nunique().eq(1).all(),
            "Population is not constant within a county-year. Revisit the annual input.")

    # Each county-year contributes once; repeating annual values across months
    # must not be interpreted as twelve independent population observations.
    annual_population = selected.loc[selected["date"] < VALIDATION,
                                      ["fips", "county", "year", "population"]].drop_duplicates()
    expected_years = set(range(config.START_YEAR, VALIDATION.year))
    require(annual_population.groupby("fips")["year"].agg(set).apply(
        lambda years: years == expected_years).all(), "Incomplete weighting-period population years.")
    weights = annual_population.groupby(["fips", "county"], as_index=False).agg(
        mean_annual_population=("population", "mean"))
    weights["fixed_population_weight"] = weights["mean_annual_population"] / weights["mean_annual_population"].sum()
    require(weights["fixed_population_weight"].gt(0).all() and
            np.isclose(weights["fixed_population_weight"].sum(), 1, rtol=0, atol=1e-12),
            "County weather weights do not sum to one.")
    selected = selected.merge(weights[["fips", "fixed_population_weight"]],
                              on="fips", how="left", validate="many_to_one")
    selected["weighted_temperature"] = selected["tavg"] * selected["fixed_population_weight"]
    selected["weighted_precipitation"] = selected["precip_in"] * selected["fixed_population_weight"]
    count = len(selected_fips)
    grouped = selected.groupby("date")
    series = pd.DataFrame(index=MONTHS)
    series.index.name = "date"
    series["self_supplied_gallons"] = grouped["self_supplied_gallons"].sum(min_count=count).reindex(MONTHS)
    original = panel.groupby("date")["self_supplied_gallons"].sum(min_count=1).reindex(MONTHS)
    require(np.allclose(series["self_supplied_gallons"], original, rtol=0, atol=0.001),
            "The contributing-county rule would change the original water totals. Review the sample.")
    series["self_supplied_billion_gallons"] = series["self_supplied_gallons"] / 1e9
    series["temperature_pop_weighted"] = grouped["weighted_temperature"].sum(min_count=count).reindex(MONTHS)
    series["precip_in_pop_weighted"] = grouped["weighted_precipitation"].sum(min_count=count).reindex(MONTHS)
    series["population"] = grouped["population"].sum(min_count=count).reindex(MONTHS).astype("int64")
    series["reporting_utility_county_pairs"] = grouped["self_supplied_reporting_utilities"].sum(
        min_count=count).reindex(MONTHS).astype("int64")
    series["county_count"] = count
    series["evaluation_role"] = np.select(
        [series.index < VALIDATION, series.index < COMPARISON],
        ["initial_training", "validation"], default="comparison")
    require(series.notna().all().all(), "The aggregate series contains missing values.")
    require(np.isfinite(series.select_dtypes(include="number").to_numpy()).all(),
            "The aggregate series contains non-finite values.")
    return (series, weights.sort_values("fixed_population_weight", ascending=False).reset_index(drop=True),
            inclusion.sort_values("county").reset_index(drop=True))


def temperature_label() -> str:
    # Optional metadata can be set in config once the download units are confirmed.
    """Return the temperature axis label corresponding to the confirmed units."""
    unit = getattr(config, "TEMPERATURE_UNIT", None)
    if unit == "F":
        return "Temperature (degrees F)"
    if unit == "C":
        return "Temperature (degrees C)"
    return "Temperature (input units)"


def plot_series(series: pd.DataFrame) -> None:
    """Plot the aggregate outcome, monthly weather and annual population controls."""
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    definitions = [
        ("self_supplied_billion_gallons", "Reported self-supplied intake", "Billion gallons/month", "#26547C", 1),
        ("temperature_pop_weighted", "Population-weighted monthly temperature", temperature_label(), "#A04F32", 1),
        ("precip_in_pop_weighted", "Population-weighted monthly precipitation", "Inches/month", "#42745F", 1),
        ("population", "Population in the contributing counties", "Million residents", "#6B4E7D", 1e6),
    ]
    lines = []
    for axis, (column, title, label, color, divisor) in zip(axes, definitions):
        if column == "population":
            axis.step(series.index, series[column] / divisor, where="post", color=color, linewidth=1.5)
        else:
            axis.plot(series.index, series[column] / divisor, color=color, linewidth=1.4)
        first = axis.axvline(VALIDATION, color="#777777", linestyle=":", linewidth=1)
        second = axis.axvline(COMPARISON, color="#333333", linestyle="--", linewidth=1)
        lines = [first, second]
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlim(MONTHS[0], MONTHS[-1])
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Month")
    fig.suptitle(f"Water intake and matched controls, {config.START_YEAR}–{config.END_YEAR}", fontsize=13, y=0.995)
    fig.legend(lines, [f"{VALIDATION.year}: validation starts", f"{COMPARISON.year}: comparison starts"],
               loc="upper center", bbox_to_anchor=(0.5, 0.974), ncols=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.947), h_pad=1.3)
    fig.savefig(config.FIGURE_DIR / "model_series_overview.png", dpi=200)
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    panel = read_panel()
    series, weights, inclusion = build_series(panel)
    for directory in [config.PROCESSED_DIR, config.TABLE_DIR, config.FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    series.to_csv(config.PROCESSED_DIR / "model_monthly.csv", date_format="%Y-%m-%d")
    weights.to_csv(config.TABLE_DIR / "model_county_weights.csv", index=False)
    inclusion.to_csv(config.TABLE_DIR / "model_county_inclusion.csv", index=False)
    plot_series(series)
    excluded = inclusion.loc[~inclusion["included_in_controls"], "county"].tolist()
    first_period_end = VALIDATION - pd.offsets.MonthBegin(1)
    final_fit_end = COMPARISON - pd.offsets.MonthBegin(1)
    summary = {
        "monthly_rows": len(series), "intended_counties": len(inclusion),
        "contributing_counties": len(weights), "excluded_from_control_aggregates": excluded,
        "water_totals_reconciled_to_preparation": True,
        "initial_training": [MONTHS[0].strftime("%Y-%m"), first_period_end.strftime("%Y-%m")],
        "validation": [VALIDATION.strftime("%Y-%m"), final_fit_end.strftime("%Y-%m")],
        "final_model_refit_period": [MONTHS[0].strftime("%Y-%m"), final_fit_end.strftime("%Y-%m")],
        "comparison": [COMPARISON.strftime("%Y-%m"), MONTHS[-1].strftime("%Y-%m")],
        "weather_weighting_years": [config.START_YEAR, VALIDATION.year - 1],
        "weight_sum": float(weights["fixed_population_weight"].sum()),
        "temperature_unit": getattr(config, "TEMPERATURE_UNIT", None) or "unconfirmed",
        "input": "data/clean/county_monthly.csv",
        "definitions": {
            "sample": "County inclusion uses any qualifying self-supplied intake in initial training only. No utilities are dropped. Original 33-county water totals must reconcile exactly within 0.001 gallon.",
            "outcome": "Observed self-supplied groundwater and surface-water intake by County Used. Purchased intake and reuse are excluded.",
            "weights": "A county's mean annual population in initial training divided by the sum of those means. Annual observations counted once. Weights remain fixed in all periods and sum to one.",
            "weather": "Weighted averages of county monthly values, not sums of county precipitation depths. No weather units are converted or monthly values imputed.",
            "temperature": "Original CSV scale retained. Confirm source units before interpreting coefficients or deriving cooling degree days. Monthly mean temperature is not a cooling-degree-day measure.",
            "population": "Sum of annual July 1 county estimates, repeated within each year. January steps reflect assignment of annual estimates, not measured January population jumps.",
            "population_vintages": "2010–2019 and 2020–2025 use different Census estimate series. Census-base/vintage changes may affect the 2019–2020 change.",
            "geography": "County population/weather are aggregate proxies, not the exact service areas or populations served by individual utilities.",
            "reporting": "Reporting_utility_county_pairs is the sum of county reporting counts. It is not a count of unique utilities across all counties. Original reporting-composition limitations remain.",
            "periods": "Initial training and validation are for model comparison. Final selected models are refit on both before examining the comparison period.",
            "post_2021_controls": "Observed weather and population support retrospective conditional predictions. They were not all known in December 2021. Standard conditional intervals do not include uncertainty in the supplied controls.",
            "model_status": "No model, stationarity test, transformation, or sensitivity exclusion has been fitted or selected by this script.",
        },
    }
    (config.TABLE_DIR / "model_series_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBuilt {len(series)} monthly rows using {len(weights)} contributing counties.")
    print("Excluded from control aggregates: " + ", ".join(excluded))
    print("Water totals match the prepared original series.")
    print(f"Weather weights: mean annual population, {config.START_YEAR}–{VALIDATION.year - 1}; "
          f"fixed over all months; sum = {weights['fixed_population_weight'].sum():.6f}.")
    print(f"Temperature unit: {summary['temperature_unit']}; original numeric values retained.")
    print("\nMonths by evaluation role:")
    print(series["evaluation_role"].value_counts(sort=False).to_string())
    print("\nSaved model_monthly.csv in Data/processed, weights and notes in output/tables,")
    print("and model_series_overview.png in output/figures. No models or stationarity tests were run.")


if __name__ == "__main__":
    main()
