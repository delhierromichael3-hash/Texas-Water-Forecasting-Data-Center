# Purpose: Audit reporting coverage and decompose the 2021–2022 change.
# Inputs: data/clean/utility_county_monthly.csv.
# Outputs: output/tables/reporting_* and output/figures/reporting_coverage.png.
# Run from the repository root: uv run python code/02_check_reporting.py

"""Describe reporting coverage without changing the sample or fitting models.

Inputs: the county and utility-county monthly files made by 01_prepare_data.py,
plus the original ZIP for organization names and the ten largest increases'
reported source categories. The source audit compares the listed water type,
source county/basin, aquifer, and surface-water source. It does not identify
individual wells or establish whether a physical source actually changed.
Outputs: reporting tables in output/tables and reporting_coverage.png in
output/figures. All counts refer to qualifying self-supplied records.

Run: uv run python code/02_check_reporting.py
In Positron, run this file in the Python Console to also display plots.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from config import (  # noqa: E402
    COMPARISON_START, END_YEAR, FIGURE_DIR, INPUT_FILES, PROCESSED_DIR,
    START_YEAR, STUDY_COUNTIES, TABLE_DIR,
)

PAIR = ["utility_id", "fips"]
BREAK = pd.Timestamp(COMPARISON_START)
MONTHS = pd.date_range(f"{START_YEAR}-01-01", f"{END_YEAR}-12-01", freq="MS")


def require(condition: bool, message: str) -> None:
    """Raise ValueError when a required data or model condition fails."""
    if not condition:
        raise ValueError(message)


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the clean county and utility panels needed for reporting checks."""
    for filename in ["county_monthly.csv", "utility_county_monthly.csv"]:
        require((PROCESSED_DIR / filename).is_file(),
                f"Missing {filename}. Run code/01_prepare_data.py first.")
    county = pd.read_csv(PROCESSED_DIR / "county_monthly.csv",
                         dtype={"fips": "string"}, parse_dates=["date"])
    utility = pd.read_csv(PROCESSED_DIR / "utility_county_monthly.csv",
                          dtype={"fips": "string", "utility_id": "string"})
    require(not county.duplicated(["fips", "date"]).any(),
            "County input has duplicate county-months.")
    require(set(county["county"]) == set(STUDY_COUNTIES), "Study counties changed.")
    utility = utility.loc[utility["supply"].eq("SS")].copy()
    utility["date"] = pd.to_datetime(dict(year=utility["year"], month=utility["month"], day=1))
    require(not utility.duplicated([*PAIR, "date"]).any(),
            "Self-supplied input has duplicate utility-county-months.")
    require(utility[PAIR].notna().all().all(), "Missing utility/county identifiers.")
    require(set(utility["fips"]) <= set(county["fips"]), "Unexpected water county.")
    require(utility["date"].isin(MONTHS).all(), "Unexpected water date.")
    require(utility["has_reported_intake"].eq(
        utility["intake_gallons"].notna().astype(int)).all(), "Reporting flags do not match values.")
    return county, utility


def monthly_coverage(county: pd.DataFrame, utility: pd.DataFrame) -> pd.DataFrame:
    """Summarize observed utility-county reporters and intake in each month."""
    valid = utility.loc[utility["has_reported_intake"].eq(1)]
    totals = county.groupby("date")["self_supplied_gallons"].sum(min_count=1).reindex(MONTHS)
    rebuilt = utility.groupby("date")["intake_gallons"].sum(min_count=1).reindex(MONTHS)
    require(np.allclose(totals, rebuilt, rtol=0, atol=0.001),
            "Utility totals do not reconcile to the prepared county totals.")
    result = pd.DataFrame(index=MONTHS)
    result.index.name = "date"
    result["self_supplied_billion_gallons"] = totals / 1e9
    result["reporting_utilities"] = valid.groupby("date")["utility_id"].nunique().reindex(MONTHS, fill_value=0)
    result["reporting_utility_county_pairs"] = valid.groupby("date").size().reindex(MONTHS, fill_value=0)
    result["reporting_counties"] = valid.groupby("date")["fips"].nunique().reindex(MONTHS, fill_value=0)
    result["qualifying_source_rows"] = utility.groupby("date")["source_rows"].sum().reindex(MONTHS, fill_value=0)
    result["blank_intake_rows"] = utility.groupby("date")["blank_intake_rows"].sum().reindex(MONTHS, fill_value=0)

    # Membership uses only pre-2022 reporting. Do not require future reporting
    # when defining a cohort intended for later forecasting sensitivity checks.
    training_months = MONTHS[MONTHS < BREAK]
    training = valid.loc[valid["date"] < BREAK]
    observed_months = training.groupby(PAIR)["date"].nunique()
    cohort = observed_months.loc[observed_months.eq(len(training_months))].index
    require(len(cohort) > 0, "No pairs report in every training month.")
    cohort_rows = valid.loc[pd.MultiIndex.from_frame(valid[PAIR]).isin(cohort)]
    cohort_count = cohort_rows.groupby("date").size().reindex(MONTHS, fill_value=0)
    result["training_cohort_expected_pairs"] = len(cohort)
    result["training_cohort_reporting_pairs"] = cohort_count
    result["training_cohort_missing_pairs"] = len(cohort) - cohort_count
    result["training_cohort_observed_billion_gallons"] = (
        cohort_rows.groupby("date")["intake_gallons"].sum(min_count=1).reindex(MONTHS) / 1e9)
    # Preserve unavailable full-cohort totals if any expected pair is missing.
    # The observed subtotal above must not be mistaken for a balanced total.
    result["training_cohort_complete_billion_gallons"] = result[
        "training_cohort_observed_billion_gallons"].where(cohort_count.eq(len(cohort)))
    return result


def county_coverage(county: pd.DataFrame) -> pd.DataFrame:
    """Summarize reporting coverage for each selected county."""
    rows = []
    for (fips, name), group in county.groupby(["fips", "county"], sort=True):
        present = group["self_supplied_gallons"].notna()
        training = group["date"] < BREAK
        rows.append({
            "fips": fips, "county": name,
            "expected_months": len(MONTHS), "months_with_intake": int(present.sum()),
            "training_months_with_intake": int((present & training).sum()),
            "comparison_months_with_intake": int((present & ~training).sum()),
            "first_observed_month": group.loc[present, "date"].min(),
            "last_observed_month": group.loc[present, "date"].max(),
            "reported_zero_months": int(group["self_supplied_gallons"].eq(0).sum()),
            "coverage_status": "No qualifying self-supplied intake" if not present.any()
            else ("Intake present every month" if present.all() else "Some months missing"),
        })
    return pd.DataFrame(rows)


def compare_adjacent_years(utility: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decompose the change between adjacent years into continuing, entering and exiting reporters."""
    before, after = BREAK.year - 1, BREAK.year
    valid = utility.loc[utility["has_reported_intake"].eq(1) &
                        utility["year"].isin([before, after])]
    annual = valid.groupby([*PAIR, "county", "year"]).agg(
        gallons=("intake_gallons", "sum"), months=("date", "nunique"),
        source_rows=("source_rows", "sum")).unstack("year")
    require(before in annual["months"] and after in annual["months"],
            "The adjacent years are not both present.")
    has_before, has_after = annual["months"][before].notna(), annual["months"][after].notna()
    detail = annual.index.to_frame(index=False)
    detail["reporting_group"] = np.select(
        [has_before & has_after, ~has_before & has_after, has_before & ~has_after],
        ["Observed in both years", "Newly observed in second year", "No longer observed in second year"],
        default="Unexpected")
    for year in [before, after]:
        detail[f"months_{year}"] = annual["months"][year].to_numpy()
        detail[f"gallons_{year}"] = annual["gallons"][year].to_numpy()
        detail[f"source_rows_{year}"] = annual["source_rows"][year].to_numpy()
    rows = []
    for label, group in detail.groupby("reporting_group", sort=False):
        # Zero here means no contribution to the OBSERVED aggregate in that year.
        # Missing raw intake is not imputed as actual zero water use.
        first = group[f"gallons_{before}"].sum() / 1e9
        second = group[f"gallons_{after}"].sum() / 1e9
        partial = ((group[f"months_{before}"].notna() & group[f"months_{before}"].ne(12)) |
                   (group[f"months_{after}"].notna() & group[f"months_{after}"].ne(12)))
        rows.append({"reporting_group": label, "utility_county_pairs": len(group),
                     f"observed_billion_gallons_{before}": first,
                     f"observed_billion_gallons_{after}": second,
                     "contribution_to_observed_change_billion_gallons": second - first,
                     "pairs_with_partial_year_reporting": int(partial.sum())})
    table = pd.DataFrame(rows)
    overall_first = valid.loc[valid["year"].eq(before), "intake_gallons"].sum() / 1e9
    overall_second = valid.loc[valid["year"].eq(after), "intake_gallons"].sum() / 1e9
    require(np.isclose(table["contribution_to_observed_change_billion_gallons"].sum(),
                       overall_second - overall_first, rtol=0, atol=1e-6),
            "Year-to-year reporting decomposition does not reconcile.")
    table = pd.concat([table, pd.DataFrame([{
        "reporting_group": "Total observed change", "utility_county_pairs": len(detail),
        f"observed_billion_gallons_{before}": overall_first,
        f"observed_billion_gallons_{after}": overall_second,
        "contribution_to_observed_change_billion_gallons": overall_second - overall_first,
        "pairs_with_partial_year_reporting": int(((detail[f"months_{before}"].notna() & detail[f"months_{before}"].ne(12)) |
            (detail[f"months_{after}"].notna() & detail[f"months_{after}"].ne(12))).sum()),
    }])], ignore_index=True)
    return table, detail


def rank_continuing_reporters(detail: pd.DataFrame, decomposition: pd.DataFrame) -> pd.DataFrame:
    """Rank all continuing pairs; preserve decreases as well as increases."""
    before, after = BREAK.year - 1, BREAK.year
    ranked = detail.loc[detail["reporting_group"].eq("Observed in both years")].copy()
    ranked[f"billion_gallons_{before}"] = ranked[f"gallons_{before}"] / 1e9
    ranked[f"billion_gallons_{after}"] = ranked[f"gallons_{after}"] / 1e9
    ranked["change_billion_gallons"] = (
        ranked[f"billion_gallons_{after}"] - ranked[f"billion_gallons_{before}"])
    baseline = ranked[f"gallons_{before}"]
    ranked["intake_change_pct"] = (
        (ranked[f"gallons_{after}"] - baseline) / baseline.where(baseline.ne(0)) * 100)
    ranked["source_rows_change"] = ranked[f"source_rows_{after}"] - ranked[f"source_rows_{before}"]
    ranked["source_rows_changed"] = ranked["source_rows_change"].ne(0)
    net_change = decomposition.loc[decomposition["reporting_group"].eq("Total observed change"),
                                   "contribution_to_observed_change_billion_gallons"].iloc[0]
    ranked["share_of_net_observed_change_pct"] = (
        ranked["change_billion_gallons"] / net_change * 100 if net_change != 0 else np.nan)
    ranked = ranked.sort_values(["change_billion_gallons", "utility_id", "fips"],
                                 ascending=[False, True, True]).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked


def audit_largest_reporters(ranked: pd.DataFrame, limit: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read names for continuing reporters and source detail for top increases."""
    before, after = BREAK.year - 1, BREAK.year
    require(INPUT_FILES["water"].is_file(), "The original water ZIP is needed for the source audit.")
    top = ranked.loc[ranked["change_billion_gallons"].gt(0)].head(limit)
    pair_keys = ["utility_id", "county"]
    all_pairs = pd.MultiIndex.from_frame(ranked[pair_keys])
    top_pairs = pd.MultiIndex.from_frame(top[pair_keys])
    source_columns = {
        "Water Type": "water_type", "County Source": "county_source",
        "Basin Source": "basin_source", "Aquifer Source": "aquifer_source",
        "Surface Water Source": "surface_water_source",
    }
    category = list(source_columns.values())
    columns = ["Year", "Month", "TWDB Survey No", "Organization", "County Used",
               "Purchased / Self-Supplied", "Monthly Intake", *source_columns]
    names, source_parts = [], []
    rows_read = 0
    print("\nChecking organization names and the largest increases' source records...", flush=True)
    with ZipFile(INPUT_FILES["water"]) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        require(len(members) == 1, "Water ZIP must contain exactly one CSV.")
        with archive.open(members[0]) as file:
            for chunk in pd.read_csv(file, usecols=columns, dtype="string", encoding="utf-8-sig",
                                     keep_default_na=False, chunksize=100_000):
                rows_read += len(chunk)
                if rows_read % 1_000_000 == 0:
                    print(f"  Read {rows_read:,} source rows...", flush=True)
                years = pd.to_numeric(chunk["Year"], errors="raise")
                counties = chunk["County Used"].str.strip().str.upper().str.replace(
                    r"\s+COUNTY$", "", regex=True)
                mask = (years.isin([before, after]) & counties.isin(STUDY_COUNTIES) &
                        chunk["Purchased / Self-Supplied"].str.strip().eq("SS") &
                        chunk["Water Type"].str.strip().isin(["Ground Water", "Surface Water"]))
                data = chunk.loc[mask].copy()
                if data.empty:
                    continue
                data["year"] = years.loc[mask].astype(int)
                data["county"] = counties.loc[mask]
                data["utility_id"] = data["TWDB Survey No"].str.strip().str.zfill(7)
                data = data.loc[pd.MultiIndex.from_frame(data[pair_keys]).isin(all_pairs)].copy()
                if data.empty:
                    continue
                data["organization"] = data["Organization"].str.strip()
                names.append(data[[*pair_keys, "year", "organization"]].drop_duplicates())
                data = data.loc[pd.MultiIndex.from_frame(data[pair_keys]).isin(top_pairs)].copy()
                if data.empty:
                    continue
                data = data.rename(columns=source_columns)
                for column in category:
                    # Normalize case/spacing only. Preserve blank and N/A labels.
                    data[column] = data[column].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
                values = data["Monthly Intake"].str.strip().str.replace(",", "", regex=False)
                data["intake_gallons"] = pd.to_numeric(values.mask(values.eq("")), errors="raise")
                require(np.isfinite(data["intake_gallons"].dropna()).all(), "Non-finite source intake.")
                months = pd.to_numeric(data["Month"], errors="raise")
                require(months.between(1, 12).all() and (months % 1 == 0).all(), "Invalid source month.")
                data["reported_month"] = months.where(data["intake_gallons"].notna())
                source_parts.append(data[[*pair_keys, "year", *category,
                                          "reported_month", "intake_gallons"]])

    require(bool(names), "No organization names matched the prepared continuing reporters.")
    name_rows = pd.concat(names, ignore_index=True).drop_duplicates()
    name_rows = name_rows.groupby([*pair_keys, "year"])["organization"].agg(
        lambda values: "; ".join(sorted({name for name in values if name}))).unstack("year")
    name_rows = name_rows.rename(columns={year: f"organization_{year}" for year in [before, after]}).reset_index()
    ranked = ranked.merge(name_rows, on=pair_keys, how="left", validate="one_to_one")
    require(ranked[[f"organization_{before}", f"organization_{after}"]].notna().all().all(),
            "Names did not match all prepared continuing reporters. Re-run preparation if the raw input changed.")
    ranked["source_audited"] = False
    if top.empty:
        return ranked, pd.DataFrame(columns=[*pair_keys, *category, "source_reporting_status"])
    require(bool(source_parts), "No source records matched the selected largest increases.")
    raw = pd.concat(source_parts, ignore_index=True)
    annual = raw.groupby([*pair_keys, *category, "year"], dropna=False).agg(
        gallons=("intake_gallons", lambda values: values.sum(min_count=1)),
        months=("reported_month", "nunique"), source_rows=("intake_gallons", "size"),
        valid_rows=("intake_gallons", "count")).unstack("year")
    for metric in ["gallons", "months", "source_rows", "valid_rows"]:
        for year in [before, after]:
            if (metric, year) not in annual.columns:
                annual[(metric, year)] = np.nan
    detail = annual.index.to_frame(index=False)
    present_before = annual[("valid_rows", before)].fillna(0).gt(0)
    present_after = annual[("valid_rows", after)].fillna(0).gt(0)
    detail["source_reporting_status"] = np.select(
        [present_before & present_after, ~present_before & present_after, present_before & ~present_after],
        ["Observed in both years", f"Observed only in {after}", f"Observed only in {before}"],
        default="No intake value reported")
    for year in [before, after]:
        for metric in ["gallons", "months", "source_rows", "valid_rows"]:
            detail[f"{metric}_{year}"] = annual[(metric, year)].to_numpy()
    # Missing source-year values contribute nothing to the OBSERVED accounting
    # change. They remain missing in the raw-year columns rather than actual zeros.
    detail["contribution_to_observed_change_billion_gallons"] = (
        detail[f"gallons_{after}"].fillna(0) - detail[f"gallons_{before}"].fillna(0)) / 1e9
    detail["source_rows_change"] = detail[f"source_rows_{after}"].fillna(0) - detail[f"source_rows_{before}"].fillna(0)
    detail = detail.merge(top[[*pair_keys, "rank", "fips"]], on=pair_keys, how="left", validate="many_to_one")
    for (utility_id, county), group in detail.groupby(pair_keys):
        position = ranked.index[ranked["utility_id"].eq(utility_id) & ranked["county"].eq(county)][0]
        ranked.loc[position, "source_audited"] = True
        old = group[f"valid_rows_{before}"].fillna(0).gt(0)
        new = group[f"valid_rows_{after}"].fillna(0).gt(0)
        ranked.loc[position, f"reported_source_categories_{before}"] = int(old.sum())
        ranked.loc[position, f"reported_source_categories_{after}"] = int(new.sum())
        ranked.loc[position, "newly_observed_source_categories"] = int((~old & new).sum())
        ranked.loc[position, "no_longer_observed_source_categories"] = int((old & ~new).sum())
        for year in [before, after]:
            require(np.isclose(group[f"gallons_{year}"].sum(), ranked.loc[position, f"gallons_{year}"],
                               rtol=0, atol=0.001), "Raw source amounts do not match prepared annual intake.")
            require(group[f"source_rows_{year}"].sum() == ranked.loc[position, f"source_rows_{year}"],
                    "Raw source-row counts do not match preparation.")
        components = {
            "change_continuing_source_categories_bg": old & new,
            "intake_new_source_categories_bg": ~old & new,
            "minus_intake_disappeared_source_categories_bg": old & ~new,
        }
        for name, mask in components.items():
            ranked.loc[position, name] = group.loc[mask, "contribution_to_observed_change_billion_gallons"].sum()
        require(np.isclose(group["contribution_to_observed_change_billion_gallons"].sum(),
                           ranked.loc[position, "change_billion_gallons"], rtol=0, atol=1e-6),
                "Source-category changes do not reconcile to the reporter's increase.")
    return ranked, detail.sort_values(["rank", *category]).reset_index(drop=True)


def plot_coverage(monthly: pd.DataFrame) -> None:
    """Plot reported intake and the number of observed reporting pairs."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    definitions = [
        ("self_supplied_billion_gallons", "Reported self-supplied intake", "Billion gallons/month", "#26547C"),
        ("reporting_utility_county_pairs", "Reporting utility-county pairs", "Number of pairs", "#42745F"),
        ("qualifying_source_rows", "Qualifying groundwater and surface-water source rows", "Number of source rows", "#966034"),
    ]
    for axis, (column, title, unit, color) in zip(axes, definitions):
        axis.plot(monthly.index, monthly[column], color=color, linewidth=1.5)
        axis.axvline(BREAK, color="#555555", linestyle="--", linewidth=1)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_ylabel(unit)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].text(0.99, 0.96, "Dashed line: January 2022", ha="right", va="top",
                 transform=axes[0].transAxes, fontsize=9)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Month")
    fig.suptitle("Water intake and reporting coverage in the original county sample", fontsize=13)
    fig.savefig(FIGURE_DIR / "reporting_coverage.png", dpi=200)
    if "positron" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    county, utility = read_inputs()
    monthly = monthly_coverage(county, utility)
    coverage = county_coverage(county)
    decomposition, pair_detail = compare_adjacent_years(utility)
    ranked = rank_continuing_reporters(pair_detail, decomposition)
    ranked, source_detail = audit_largest_reporters(ranked)
    for directory in [TABLE_DIR, FIGURE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(TABLE_DIR / "reporting_monthly.csv", date_format="%Y-%m-%d")
    coverage.to_csv(TABLE_DIR / "reporting_by_county.csv", index=False, date_format="%Y-%m-%d")
    years = f"{BREAK.year - 1}_{BREAK.year}"
    decomposition.to_csv(TABLE_DIR / f"reporting_change_{years}.csv", index=False)
    pair_detail.to_csv(TABLE_DIR / f"reporting_pairs_{years}.csv", index=False)
    ranked.to_csv(TABLE_DIR / f"reporting_continuing_reporters_{years}.csv", index=False)
    source_detail.to_csv(TABLE_DIR / f"reporting_source_changes_{years}.csv", index=False)
    plot_coverage(monthly)
    no_intake = coverage.loc[coverage["months_with_intake"].eq(0), "county"].tolist()
    comparison = monthly.loc[monthly.index >= BREAK]
    summary = {
        "sample_changed": False,
        "intended_counties": len(coverage),
        "counties_with_any_self_supplied_intake": int(coverage["months_with_intake"].gt(0).sum()),
        "counties_without_self_supplied_intake": no_intake,
        "training_cohort_pairs": int(monthly["training_cohort_expected_pairs"].iloc[0]),
        "comparison_months_with_incomplete_training_cohort": int(comparison["training_cohort_missing_pairs"].gt(0).sum()),
        "comparison_months": len(comparison),
        "continuing_reporters_ranked": len(ranked),
        "continuing_reporters_with_positive_increases": int(ranked["change_billion_gallons"].gt(0).sum()),
        "largest_increases_source_audited": int(ranked["source_audited"].sum()),
        "largest_increases_combined_billion_gallons": float(ranked.loc[ranked["source_audited"], "change_billion_gallons"].sum()),
        "largest_increases_with_source_row_count_changes": int((ranked["source_audited"] & ranked["source_rows_changed"]).sum()),
        "largest_increases_with_source_category_changes": int((ranked["source_audited"] & (
            ranked.get("newly_observed_source_categories", pd.Series(0, index=ranked.index)).fillna(0).gt(0) |
            ranked.get("no_longer_observed_source_categories", pd.Series(0, index=ranked.index)).fillna(0).gt(0))).sum()),
        "definitions": {
            "reporting": "At least one nonblank qualifying self-supplied intake value, including a genuine zero.",
            "pair": "One utility survey ID and County Used. A utility may appear in multiple counties.",
            "training_cohort": "Pairs with observed intake in every pre-2022 month. Membership does not use post-2021 reporting.",
            "cohort_total": "The complete-cohort total is missing whenever any expected pair is absent. The observed subtotal is not a balanced series.",
            "year_comparison": "An accounting decomposition of observed intake by reporting presence, not an estimate of the causal effect of reporting changes.",
            "limits": "Stable utility IDs and counts do not establish stable source coverage, measurement methods, service areas, or population served. Newly observed does not mean newly opened.",
            "county_controls": "No counties were dropped and no weather aggregation weights or model specification were selected.",
            "ranking": "All continuing utility-county pairs ranked by observed annual intake change. Names are taken from the original ZIP. Shares of net observed change may exceed 100% when other pairs decrease.",
            "source_audit_scope": "The ten largest positive increases are audited. Blank audit columns for other reporters mean not reviewed, not no change.",
            "source_categories": "Listed water type, source county, source basin, aquifer, and surface-water source, with case and spacing normalized. Not a count of individual wells. Different labels may refer to the same physical source.",
            "source_interpretation": "A newly observed category may reflect real supply changes or reporting/label changes. Unchanged categories do not establish stable measurement methods, estimation, service areas, or source completeness.",
        },
    }
    (TABLE_DIR / "reporting_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCoverage check complete: {len(coverage)} intended counties; "
          f"{summary['counties_with_any_self_supplied_intake']} with qualifying self-supplied intake.")
    print("No self-supplied intake: " + ", ".join(no_intake))
    print(f"\nObserved intake change, {BREAK.year - 1} to {BREAK.year} (billion gallons):")
    compact = decomposition[["reporting_group", "utility_county_pairs",
                              "contribution_to_observed_change_billion_gallons"]].rename(columns={
                                  "reporting_group": "Reporting group", "utility_county_pairs": "Pairs",
                                  "contribution_to_observed_change_billion_gallons": "Change (bn gal)"})
    print(compact.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
    top = ranked.loc[ranked["source_audited"]].copy()
    if not top.empty:
        top["Utility"] = top[f"organization_{BREAK.year}"].str.slice(0, 32)
        display = top[["rank", "Utility", "county", "change_billion_gallons", "source_rows_change"]].rename(
            columns={"rank": "Rank", "county": "County", "change_billion_gallons": "Change (bn gal)",
                     "source_rows_change": "Row change"})
        print("\nLargest increases among continuing reporters (full names and detail in the saved CSV):")
        print(display.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
        print(f"Combined increase for these {len(top)} pairs: {top['change_billion_gallons'].sum():,.3f} billion gallons.")
        net_change = decomposition.loc[decomposition["reporting_group"].eq("Total observed change"),
                                       "contribution_to_observed_change_billion_gallons"].iloc[0]
        if net_change > 0 and top["change_billion_gallons"].sum() > net_change:
            print("These increases exceed the net increase because other reporters' decreases partly offset them.")
        changed = top["newly_observed_source_categories"].fillna(0).gt(0) | top[
            "no_longer_observed_source_categories"].fillna(0).gt(0)
        print(f"Reported source-category changes flagged for {int(changed.sum())} of these {len(top)} pairs.")
        print(f"Source-row count changes flagged for {int(top['source_rows_changed'].sum())} of these {len(top)} pairs.")
        print("Source-category changes may reflect supply changes or reporting/label changes; they do not establish a reporting error.")
    print(f"\nTraining-only cohort: {summary['training_cohort_pairs']} utility-county pairs.")
    print(f"Incomplete cohort reporting in {summary['comparison_months_with_incomplete_training_cohort']} "
          f"of {len(comparison)} comparison months. Missing reporters were not filled with zero.")
    print("\nSaved reporting tables in output/tables and reporting_coverage.png in output/figures.")
    print("Sample and model settings are unchanged. These checks do not rule out reporting-related changes.")


if __name__ == "__main__":
    main()
