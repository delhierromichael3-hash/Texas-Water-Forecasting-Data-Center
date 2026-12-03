# Purpose: Validate and combine the five source inputs.
# Inputs: data/raw.
# Outputs: data/clean and preparation audit tables.
# Run from the repository root: uv run python code/01_prepare_data.py

"""Prepare the five inputs. Does not fit models or choose transformations.

Outputs:
  data/clean/county_monthly.csv: 33 counties x 192 months.
  data/clean/utility_county_monthly.csv: reporting detail for coverage checks.
  data/clean/data_center_sites.csv: explicitly deduplicated certification sites.
  output/tables/data_preparation_summary.json: definitions and validation counts.

Run from the project Terminal: uv run python code/01_prepare_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

# Supports both a fresh Terminal run and Positron's Run File in Console.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from config import (  # noqa: E402
    COMPARISON_START, END_YEAR, INPUT_FILES, PROCESSED_DIR,
    START_YEAR, STUDY_COUNTIES, TABLE_DIR, VALIDATION_START,
)

KEYS = ["fips", "year", "month"]
MONTHS = pd.date_range(f"{START_YEAR}-01-01", f"{END_YEAR}-12-01", freq="MS")


def require(condition: bool, message: str) -> None:
    """Raise ValueError when a required data or model condition fails."""
    if not condition:
        raise ValueError(message)


def county_key(series: pd.Series) -> pd.Series:
    """Normalize county names for reliable joins across the source datasets."""
    return series.astype("string").str.strip().str.upper().str.replace(
        r"\s+COUNTY$", "", regex=True
    )


def require_keys(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    """Reject missing or duplicated join keys in a named input table."""
    require(not frame[keys].isna().any().any(), f"{label}: missing identifiers.")
    require(not frame.duplicated(keys).any(), f"{label}: duplicate {keys}.")


def numeric(series: pd.Series, label: str) -> pd.Series:
    """Convert an input column to finite numeric values or reject invalid entries."""
    result = pd.to_numeric(series, errors="raise")
    require(result.notna().all() and np.isfinite(result).all(),
            f"{label}: missing or non-finite values.")
    return result


def load_population() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read annual county estimates and expand them to the study's monthly panel."""
    raw = pd.read_csv(INPUT_FILES["population"], dtype={"FIPS": "string"},
                      encoding="utf-8-sig")
    years = [str(y) for y in range(START_YEAR, END_YEAR + 1)]
    require(set(["FIPS", "County", *years]) <= set(raw.columns),
            "Population file lacks expected FIPS, County, or year columns.")
    raw = raw[["FIPS", "County", *years]].copy()
    raw["fips"] = raw["FIPS"].str.strip().str.zfill(5)
    raw["county"] = county_key(raw["County"])
    require_keys(raw, ["fips"], "Population")
    require_keys(raw, ["county"], "Population county names")
    require(len(raw) == 254 and raw["fips"].str.fullmatch(r"48\d{3}").all(),
            "Population should contain 254 Texas counties.")
    for year in years:
        values = raw[year].astype("string").str.replace(",", "", regex=False)
        raw[year] = numeric(values, f"Population {year}")
        require((raw[year] > 0).all() and (raw[year] % 1 == 0).all(),
                f"Population {year}: expected positive whole-person estimates.")
    directory = raw[["fips", "county"]].copy()
    selected = raw.loc[raw["county"].isin(STUDY_COUNTIES)].copy()
    require(set(selected["county"]) == set(STUDY_COUNTIES),
            "Population does not match every study county.")
    long = selected.melt(id_vars=["fips", "county"], value_vars=years,
                         var_name="year", value_name="population")
    long["year"] = long["year"].astype(int)
    long["population"] = long["population"].astype("int64")
    return directory, long


def load_weather(kind: str, fips: set[str]) -> pd.DataFrame:
    """Validate county-month weather values and map them to the study counties."""
    if kind == "temperature":
        frame = pd.read_csv(INPUT_FILES[kind], dtype={"fips": "string"},
                            encoding="utf-8-sig")
        value = "tavg"
    else:
        frame = pd.read_csv(INPUT_FILES[kind], dtype={"FIPS": "string"},
                            encoding="utf-8-sig").rename(columns={
                                "FIPS": "fips", "Year": "year", "Month": "month",
                                "Precip_in": "precip_in"})
        value = "precip_in"
    require(set([*KEYS, value]) <= set(frame.columns),
            f"{kind}: unexpected column names.")
    frame = frame[[*KEYS, value]].copy()
    frame["fips"] = frame["fips"].str.strip().str.zfill(5)
    for col in ["year", "month"]:
        parsed = numeric(frame[col], f"{kind} {col}")
        require((parsed % 1 == 0).all(), f"{kind}: noninteger {col}.")
        frame[col] = parsed.astype(int)
    frame[value] = numeric(frame[value], kind)
    require(frame["month"].between(1, 12).all(), f"{kind}: invalid month.")
    require_keys(frame, KEYS, kind)
    frame = frame.loc[frame["fips"].isin(fips) &
                      frame["year"].between(START_YEAR, END_YEAR)].copy()
    expected = {(f, date.year, date.month) for f in fips for date in MONTHS}
    require(set(frame[KEYS].itertuples(index=False, name=None)) == expected,
            f"{kind}: missing study county-months.")
    if kind == "precipitation":
        require((frame[value] >= 0).all(), "Precipitation contains negative values.")
    return frame


def load_water() -> tuple[pd.DataFrame, dict]:
    """Read qualifying self-supplied water records directly from the source ZIP."""
    columns = ["Year", "Month", "TWDB Survey No", "County Used", "Water Type",
               "Purchased / Self-Supplied", "Monthly Intake"]
    group_keys = ["county", "year", "month", "supply", "utility_id"]
    parts = []
    read_count = 0
    negative_count = 0
    with ZipFile(INPUT_FILES["water"]) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        require(len(members) == 1, "Water ZIP must contain exactly one CSV.")
        with archive.open(members[0]) as source:
            chunks = pd.read_csv(source, usecols=columns, dtype="string",
                                 encoding="utf-8-sig", chunksize=100_000,
                                 keep_default_na=False)
            for chunk in chunks:
                read_count += len(chunk)
                if read_count % 1_000_000 == 0:
                    print(f"  Read {read_count:,} source rows...", flush=True)
                year = pd.to_numeric(chunk["Year"], errors="raise")
                county = county_key(chunk["County Used"])
                supply = chunk["Purchased / Self-Supplied"].str.strip()
                mask = (year.between(START_YEAR, END_YEAR) &
                        county.isin(STUDY_COUNTIES) &
                        chunk["Water Type"].str.strip().isin(
                            ["Ground Water", "Surface Water"]) &
                        supply.isin(["SS", "Pur"]))
                data = chunk.loc[mask].copy()
                if data.empty:
                    continue
                data["county"] = county.loc[mask]
                data["year"] = numeric(year.loc[mask], "Water year").astype(int)
                month = numeric(data["Month"], "Water month")
                require(month.between(1, 12).all() and (month % 1 == 0).all(),
                        "Water contains an invalid month.")
                data["month"] = month.astype(int)
                data["supply"] = supply.loc[mask]
                ids = data["TWDB Survey No"].str.strip()
                require(ids.ne("").all(), "Water contains a missing utility ID.")
                data["utility_id"] = ids.str.zfill(7)
                amounts = data["Monthly Intake"].str.strip().str.replace(
                    ",", "", regex=False)
                # Blank amounts remain unavailable. A reported zero remains zero.
                data["intake_gallons"] = pd.to_numeric(
                    amounts.mask(amounts.eq("")), errors="raise")
                require(np.isfinite(data["intake_gallons"].dropna()).all(),
                        "Water contains non-finite intake amounts.")
                negative_count += int(data["intake_gallons"].lt(0).sum())
                data["source_rows"] = 1
                data["valid_intake_rows"] = data["intake_gallons"].notna().astype(int)
                grouped = data.groupby(group_keys, as_index=False).agg(
                    intake_gallons=("intake_gallons", lambda s: s.sum(min_count=1)),
                    source_rows=("source_rows", "sum"),
                    valid_intake_rows=("valid_intake_rows", "sum"))
                parts.append(grouped)
    require(bool(parts), "No qualifying water records were found.")
    water = pd.concat(parts, ignore_index=True).groupby(group_keys, as_index=False).agg(
        intake_gallons=("intake_gallons", lambda s: s.sum(min_count=1)),
        source_rows=("source_rows", "sum"),
        valid_intake_rows=("valid_intake_rows", "sum"))
    water["blank_intake_rows"] = water["source_rows"] - water["valid_intake_rows"]
    water["has_reported_intake"] = water["valid_intake_rows"].gt(0).astype(int)
    # These are distinct utility-county-month-supply records, not deduplicated
    # raw source rows: multiple water sources can legitimately belong together.
    summary = {"raw_water_rows_read": read_count,
               "qualifying_water_rows": int(water["source_rows"].sum()),
               "blank_qualifying_intake_rows": int(water["blank_intake_rows"].sum()),
               "negative_qualifying_intake_rows": negative_count}
    return water, summary


def load_sites(directory: pd.DataFrame) -> pd.DataFrame:
    """Normalize certification records and combine explicitly linked duplicate sites."""
    data = pd.read_excel(INPUT_FILES["data_centers"], sheet_name="Data centers",
                         engine="openpyxl")
    data = data.loc[data["Record ID"].notna()].copy()
    require_keys(data, ["Record ID"], "Data-center records")
    data["certification_date"] = pd.to_datetime(data["Tax exemption date"], errors="raise")
    require(data["certification_date"].notna().all(), "Missing certification dates.")
    data["county_key"] = county_key(data["County"])
    mapping = directory.set_index("county")["fips"].to_dict()
    data["fips"] = data["county_key"].map(mapping)
    references = data["Note"].fillna("").str.extract(
        r"(?i)same site as\s+(TXR-\d+)", expand=False)
    links = dict(zip(data.loc[references.notna(), "Record ID"], references.dropna()))
    ids = set(data["Record ID"])

    def site_id(record_id: str) -> str:
        """Resolve explicitly documented same-site links to a unique site identifier."""
        seen = set()
        while record_id in links:
            require(record_id not in seen, "Circular duplicate-site reference.")
            seen.add(record_id)
            record_id = links[record_id]
        require(record_id in ids, f"Missing referenced site: {record_id}")
        return record_id

    data["site_id"] = data["Record ID"].map(site_id)
    sites = []
    for identifier, group in data.groupby("site_id", sort=True):
        root = group.loc[group["Record ID"].eq(identifier)].iloc[0]
        known = set(group["fips"].dropna())
        resolved = root["fips"] if len(known) <= 1 else pd.NA
        county = root["county_key"] if pd.notna(resolved) else pd.NA
        date = group["certification_date"].min()
        sites.append({"site_id": identifier,
                      "registry_name": root["Data center (registry name)"],
                      "source_record_ids": ";".join(sorted(group["Record ID"])),
                      "county_as_listed": root["County"],
                      "county": county, "fips": resolved,
                      "county_status": "matched" if pd.notna(resolved) else "unresolved",
                      "certification_date": date,
                      "in_study_counties": county in STUDY_COUNTIES if pd.notna(county) else False,
                      "in_study_period": START_YEAR <= date.year <= END_YEAR,
                      "operational_as_listed": root["Operational?"],
                      "source": root["Source"], "note": root["Note"]})
    return pd.DataFrame(sites)


def main() -> None:
    """Run this script's analysis and save its documented outputs."""
    for label, file in INPUT_FILES.items():
        require(file.is_file(), f"Missing {label} input: {file}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    print("Checking population, temperature, and precipitation...", flush=True)
    directory, population = load_population()
    selected = directory.loc[directory["county"].isin(STUDY_COUNTIES)]
    fips = set(selected["fips"])
    temperature = load_weather("temperature", fips)
    precipitation = load_weather("precipitation", fips)
    grid = pd.MultiIndex.from_product([sorted(fips), MONTHS],
                                      names=["fips", "date"]).to_frame(index=False)
    grid["year"] = grid["date"].dt.year
    grid["month"] = grid["date"].dt.month
    grid = grid.merge(population, on=["fips", "year"], how="left", validate="many_to_one")
    grid = grid.merge(temperature, on=KEYS, how="left", validate="one_to_one")
    grid = grid.merge(precipitation, on=KEYS, how="left", validate="one_to_one")
    print("Reading water ZIP in chunks; this may take a minute...", flush=True)
    water, summary = load_water()
    water = water.merge(selected, on="county", how="left", validate="many_to_one")
    require(water["fips"].notna().all(), "Water county mapping failed.")
    for supply, prefix in [("SS", "self_supplied"), ("Pur", "purchased")]:
        totals = water.loc[water["supply"].eq(supply)].groupby(KEYS, as_index=False).agg(
            gallons=("intake_gallons", lambda s: s.sum(min_count=1)),
            reporting_utilities=("has_reported_intake", "sum"),
            blank_intake_rows=("blank_intake_rows", "sum"))
        totals = totals.rename(columns={c: f"{prefix}_{c}" for c in
                                       ["gallons", "reporting_utilities", "blank_intake_rows"]})
        grid = grid.merge(totals, on=KEYS, how="left", validate="one_to_one")
        for count in ["reporting_utilities", "blank_intake_rows"]:
            col = f"{prefix}_{count}"
            grid[col] = grid[col].fillna(0).astype(int)
    grid["self_supplied_billion_gallons"] = grid["self_supplied_gallons"] / 1e9
    print("Preparing data-center certification records...", flush=True)
    sites = load_sites(directory)
    qualifying_sites = sites.loc[sites["in_study_counties"]].copy()
    qualifying_sites["date"] = qualifying_sites["certification_date"].dt.to_period("M").dt.to_timestamp()
    events = qualifying_sites.groupby(["fips", "date"]).size().rename("newly_certified_sites")
    grid = grid.merge(events.reset_index(), on=["fips", "date"], how="left", validate="one_to_one")
    grid["newly_certified_sites"] = grid["newly_certified_sites"].fillna(0).astype(int)
    grid = grid.sort_values(["fips", "date"]).reset_index(drop=True)
    earlier = qualifying_sites.loc[qualifying_sites["date"] < MONTHS[0]].groupby("fips").size()
    grid["cumulative_certified_sites"] = (
        grid.groupby("fips")["newly_certified_sites"].cumsum() +
        grid["fips"].map(earlier).fillna(0).astype(int))
    require_keys(grid, KEYS, "Prepared panel")
    require(len(grid) == len(STUDY_COUNTIES) * len(MONTHS), "Panel length mismatch.")
    require(grid[["population", "tavg", "precip_in"]].notna().all().all(),
            "Prepared panel has missing controls.")
    missing_by_county = grid.groupby("county")["self_supplied_gallons"].apply(
        lambda values: int(values.isna().sum()))
    summary.update({
        "study_counties": list(STUDY_COUNTIES), "number_of_counties": len(fips),
        "months": len(MONTHS), "county_month_rows": len(grid),
        "validation_start": VALIDATION_START, "comparison_start": COMPARISON_START,
        "county_months_without_self_supplied_intake": int(grid["self_supplied_gallons"].isna().sum()),
        "missing_self_supplied_months_by_county": missing_by_county.loc[
            missing_by_county.gt(0)].to_dict(),
        "certification_sites_all_dates": len(sites),
        "sites_with_unresolved_county_all_dates": int(sites["county_status"].eq("unresolved").sum()),
        "sites_certified_after_study_end": int(sites["certification_date"].dt.year.gt(END_YEAR).sum()),
        "sites_in_study_counties_and_period": int((sites["in_study_counties"] & sites["in_study_period"]).sum()),
        "input_files": {name: f"data/raw/{file.name}" for name, file in INPUT_FILES.items()},
        "definitions": {
            "water": "Groundwater and surface water by County Used. Self-supplied and purchased remain separate. Reuse excluded.",
            "water_missingness": "Blank intake remains missing; true reported zeros are retained. Reporting counts do not establish complete source reporting.",
            "population": "Annual July 1 estimate repeated within each year; no monthly population observations are created.",
            "population_join": "2010–2019 from the older Census file; 2020–2025 from Vintage 2025. Census-base/vintage differences may affect the 2019–2020 change.",
            "precip_in": "County monthly precipitation in inches.",
            "tavg": "Original temperature CSV values, unchanged. Confirm the source unit before interpreting temperature coefficients.",
            "certifications": "Earliest listed date per explicitly linked site. Certification does not establish operation. Ambiguous county labels remain unresolved.",
            "sample": "Original draft's 33 counties. No restriction to utilities reporting throughout the period has been imposed.",
            "post_2021_controls": "Observed values retained for retrospective conditional predictions, not information available in December 2021.",
        },
    })
    grid.to_csv(PROCESSED_DIR / "county_monthly.csv", index=False, date_format="%Y-%m-%d")
    water.sort_values(["fips", "utility_id", "supply", "year", "month"]).to_csv(
        PROCESSED_DIR / "utility_county_monthly.csv", index=False)
    sites.to_csv(PROCESSED_DIR / "data_center_sites.csv", index=False, date_format="%Y-%m-%d")
    (TABLE_DIR / "data_preparation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPrepared {len(grid):,} county-months: {len(fips)} counties x {len(MONTHS)} months.")
    print(f"Missing self-supplied county-months: {summary['county_months_without_self_supplied_intake']}")
    for county, count in summary["missing_self_supplied_months_by_county"].items():
        print(f"  {county}: no qualifying self-supplied amount in {count} months.")
    print(f"Blank qualifying water rows: {summary['blank_qualifying_intake_rows']:,}")
    print(f"Negative qualifying water rows: {summary['negative_qualifying_intake_rows']:,}")
    print("Saved three CSVs in Data/processed and a preparation summary in output/tables.")
    print("Preparation only: no stationarity tests, model selection, or forecasts were run.")


if __name__ == "__main__":
    main()
