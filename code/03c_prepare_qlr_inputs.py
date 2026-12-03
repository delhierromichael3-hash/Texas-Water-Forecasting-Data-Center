"""Rebuild the historical inputs used by the saved monthly-grid QLR tests.

Inputs: data/raw/HistoricalMunicipal_A-P_monthly_combined.zip.
Outputs: data/clean/qlr_inputs/*.csv and an input-hash verification file.
Run after data preparation: uv run python code/03c_prepare_qlr_inputs.py

The consistent-reporting series reproduces the ORIGINAL sensitivity check:
retain utility-county pairs observed in all 192 months, 2010–2025. It is not
the training-only reporting cohort and is not used to train forecast models.
Saved QLR input hashes are verified before replacing either historical CSV.
No models or QLR tests are rerun by this file.
"""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from zipfile import ZipFile
import csv
import io
import json
import hashlib
import tempfile
import shutil
import numpy as np
import pandas as pd
from config import PROJECT_ROOT, RAW_DIR, PROCESSED_DIR, TABLE_DIR, STUDY_COUNTIES


def build_original(folder, zip_path):
    """Rebuild the original monthly decimal totals and record counts from the ZIP."""
    counties = set(STUDY_COUNTIES)
    totals = defaultdict(Decimal)
    record_counts = defaultdict(int)

    with ZipFile(zip_path) as archive:
        csv_name = next(
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        )

        with archive.open(csv_name) as file:
            reader = csv.DictReader(
                io.TextIOWrapper(file, encoding="utf-8-sig")
            )

            for row in reader:
                year = int(row["Year"])
                county = row["County Used"].strip().upper()
                water_type = row["Water Type"].strip()
                supply = row["Purchased / Self-Supplied"].strip()

                if not (
                    2010 <= year <= 2025
                    and county in counties
                    and water_type in {"Ground Water", "Surface Water"}
                    and supply in {"SS", "Pur"}
                ):
                    continue

                value = row["Monthly Intake"].strip().replace(",", "")
                if not value:
                    continue

                month = int(row["Month"])
                if not 1 <= month <= 12:
                    raise ValueError(f"Unexpected month: {month}")

                key = (year, month, supply)
                totals[key] += Decimal(value)
                record_counts[key] += 1

    # Save beside this script, regardless of the Console's working folder.
    output_path = folder / "monthly_intake_2010_2025.csv"

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "date",
            "self_supplied_gallons",
            "purchased_gallons",
            "self_supplied_records",
            "purchased_records",
        ])

        for year in range(2010, 2026):
            for month in range(1, 13):
                ss = (year, month, "SS")
                pur = (year, month, "Pur")

                # Leave absent observations blank, rather than inventing zeros.
                writer.writerow([
                    f"{year}-{month:02d}-01",
                    totals[ss] if record_counts[ss] else "",
                    totals[pur] if record_counts[pur] else "",
                    record_counts[ss],
                    record_counts[pur],
                ])



def build_consistent(folder, zip_path):
    """Rebuild the exact all-192-month reporting sensitivity series and its audits."""
    counties = set(STUDY_COUNTIES)
    expected_months = {
        (year, month)
        for year in range(2010, 2026)
        for month in range(1, 13)
    }

    # Each pair contains a utility ID and a county.
    pair_months = defaultdict(set)
    intake = defaultdict(float)
    names = {}

    print("Reading the original water data...", flush=True)

    with ZipFile(zip_path) as archive:
        csv_name = next(
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        )

        with archive.open(csv_name) as file:
            reader = csv.DictReader(
                io.TextIOWrapper(file, encoding="utf-8-sig")
            )

            for row in reader:
                year = int(row["Year"])
                county = row["County Used"].strip().upper()

                if not (
                    2010 <= year <= 2025
                    and county in counties
                    and row["Water Type"].strip()
                    in {"Ground Water", "Surface Water"}
                    and row["Purchased / Self-Supplied"].strip() == "SS"
                ):
                    continue

                value = row["Monthly Intake"].strip().replace(",", "")
                if not value:
                    continue

                month = int(row["Month"])
                if not 1 <= month <= 12:
                    raise ValueError(f"Unexpected month: {month}")

                utility = row["TWDB Survey No"].strip().zfill(7)
                pair = (utility, county)
                period = (year, month)

                pair_months[pair].add(period)
                intake[(pair, period)] += float(value)
                names[utility] = row["Organization"]

    retained_pairs = {
        pair
        for pair, observed_months in pair_months.items()
        if expected_months <= observed_months
    }

    if not retained_pairs:
        raise ValueError("No utility–county pairs meet the coverage rule.")

    all_totals = defaultdict(float)
    consistent_totals = defaultdict(float)

    for (pair, period), volume in intake.items():
        all_totals[period] += volume

        if pair in retained_pairs:
            consistent_totals[period] += volume

    records = []

    for year, month in sorted(expected_months):
        period = (year, month)

        records.append({
            "date": pd.Timestamp(year=year, month=month, day=1),
            "all_self_supplied_gallons": all_totals[period],
            "consistent_self_supplied_gallons": consistent_totals[period],
        })

    monthly = pd.DataFrame(records).set_index("date")

    # Confirm that the unrestricted reconstruction matches our existing series.
    original = pd.read_csv(
        folder / "monthly_intake_2010_2025.csv",
        parse_dates=["date"],
    ).set_index("date")

    original_values = original["self_supplied_gallons"].reindex(monthly.index)

    if original_values.isna().any() or not np.allclose(
        original_values.to_numpy(),
        monthly["all_self_supplied_gallons"].to_numpy(),
        rtol=1e-9,
        atol=1.0,
    ):
        raise ValueError(
            "Rebuilt totals do not match the original series. "
            "Investigate before continuing."
        )

    monthly["excluded_self_supplied_gallons"] = (
        monthly["all_self_supplied_gallons"]
        - monthly["consistent_self_supplied_gallons"]
    )

    monthly.to_csv(folder / "consistent_reporting_monthly.csv")

    retained = pd.DataFrame([
        {
            "utility": utility,
            "organization": names[utility],
            "county": county,
        }
        for utility, county in sorted(retained_pairs)
    ])

    retained.to_csv(
        folder / "consistent_reporting_retained_pairs.csv",
        index=False,
    )

    annual = monthly.resample("YS").sum() / 1_000_000_000
    annual.columns = ["all_utilities", "consistent_sample", "excluded"]

    annual["retained_percent"] = (
        100 * annual["consistent_sample"] / annual["all_utilities"]
    )

    annual.to_csv(folder / "consistent_reporting_annual.csv")



def main():
    """Rebuild in a temporary directory and verify saved QLR input identities."""
    destination = PROCESSED_DIR / "qlr_inputs"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=PROCESSED_DIR) as temporary:
        folder = Path(temporary)
        zip_path = RAW_DIR / "HistoricalMunicipal_A-P_monthly_combined.zip"
        build_original(folder, zip_path)
        build_consistent(folder, zip_path)
        for filename, case in [("monthly_intake_2010_2025.csv", "original_full"),
                               ("consistent_reporting_monthly.csv", "consistent_training")]:
            digest = hashlib.sha256((folder / filename).read_bytes()).hexdigest()
            setting = TABLE_DIR / "monthly_qlr" / f"{case}_settings.json"
            if setting.is_file():
                expected = json.loads(setting.read_text(encoding="utf-8"))["source_sha256"]
                if digest != expected:
                    raise ValueError(f"{filename}: differs from the saved QLR input. No files replaced.")
            hashes[filename] = digest
        destination.mkdir(exist_ok=True)
        for file in folder.glob("*.csv"):
            shutil.copyfile(file, destination / file.name)
    (destination / "input_hashes.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    print("Historical QLR inputs rebuilt and checked; no original project folder required.")


if __name__ == "__main__":
    main()
