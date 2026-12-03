"""Reproduce the source-data coverage facts used in the paper's Data section.

Input: data/raw/HistoricalMunicipal_A-P_monthly_combined.zip, all source years.
Outputs: output/tables/source_data_coverage_by_year.csv,
         source_data_water_type_counts.csv, source_data_audit_summary.json,
         and utility_directory.csv.
Run in Positron or: uv run python code/00_inspect_source_data.py

Coverage counts are distinct survey numbers with groundwater/surface-water
records, irrespective of reported volume or purchased/self-supplied status.
Water-type shares describe RECORD COUNTS, not shares of water volume.
This is a source inventory; it does not change the forecasting sample.
"""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import json
import pandas as pd
from config import INPUT_FILES, TABLE_DIR


def main():
    """Scan the ZIP once and export source coverage and record-count metadata."""
    utilities_by_year=defaultdict(set)
    directory=set()
    types=Counter()
    study_types=Counter()
    supply_types=Counter()
    total=0
    columns=["Year","TWDB Survey No","Organization","County Used","Water Type","Purchased / Self-Supplied"]
    with ZipFile(INPUT_FILES["water"]) as archive:
        members=[name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members)!=1:
            raise ValueError("Expected one source CSV in the water ZIP.")
        with archive.open(members[0]) as source:
            for chunk in pd.read_csv(source,usecols=columns,dtype="string",encoding="utf-8-sig",keep_default_na=False,chunksize=100_000):
                years=pd.to_numeric(chunk["Year"],errors="raise").astype(int)
                types.update(chunk["Water Type"].value_counts().to_dict())
                study_types.update(chunk.loc[years.between(2010,2025),"Water Type"].value_counts().to_dict())
                supply_types.update(chunk["Purchased / Self-Supplied"].value_counts().to_dict())
                directory.update(chunk[["TWDB Survey No","Organization","County Used"]].drop_duplicates().itertuples(index=False,name=None))
                nonreuse=chunk.loc[chunk["Water Type"].isin(["Ground Water","Surface Water"]),["Year","TWDB Survey No"]].drop_duplicates()
                for year, values in nonreuse.groupby("Year"):
                    utilities_by_year[int(year)].update(values["TWDB Survey No"])
                total+=len(chunk)
    TABLE_DIR.mkdir(parents=True,exist_ok=True)
    coverage=pd.DataFrame([{"year":year,"utilities_with_nonreuse_records":len(utilities_by_year[year])} for year in sorted(utilities_by_year)])
    coverage.to_csv(TABLE_DIR / "source_data_coverage_by_year.csv",index=False)
    shares=pd.DataFrame([{"water_type":kind,"source_rows":count,"percent_of_all_source_rows":100*count/total,
        "rows_2010_2025":study_types[kind],"percent_of_2010_2025_rows":100*study_types[kind]/sum(study_types.values())} for kind,count in sorted(types.items())])
    shares.to_csv(TABLE_DIR / "source_data_water_type_counts.csv",index=False)
    pd.DataFrame(sorted(directory),columns=["Survey Number","Organization","County Used"]).to_csv(TABLE_DIR / "utility_directory.csv",index=False)
    summary={"input":INPUT_FILES["water"].name,"all_source_rows":total,"first_year":int(coverage.year.min()),"last_year":int(coverage.year.max()),
        "utility_count_definition":"Distinct TWDB survey numbers with Ground Water or Surface Water records; not restricted to the 33-county sample or to nonblank intake.",
        "water_type_share_definition":"Percent of source records, not percent of water volume.","supply_type_record_counts":dict(supply_types),
        "paper_coverage_years":coverage.loc[coverage.year.isin([2001,2006,2010])].to_dict("records")}
    (TABLE_DIR / "source_data_audit_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Utilities with non-reuse records (all counties in the source):")
    print(coverage.loc[coverage.year.isin([2001,2006,2010])].to_string(index=False))
    print("\nSource rows by water type (record counts, not water volumes):")
    print(shares.to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("\nSaved source-data audit tables. No model settings or forecast results changed.")


if __name__=="__main__":
    main()
