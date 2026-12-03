# Purpose: Define portable paths, sample counties and period cutoffs.
# Inputs: fixed study definitions.
# Outputs: settings imported by the numbered scripts.
# Run from the repository root: uv run python code/config.py

"""Shared paths and study settings. Run numbered scripts in order."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "clean"
TABLE_DIR = PROJECT_ROOT / "output" / "tables"
FIGURE_DIR = PROJECT_ROOT / "output" / "figures"

START_YEAR = 2010
END_YEAR = 2025
VALIDATION_START = "2020-01-01"
COMPARISON_START = "2022-01-01"

# Keep the original draft's sample. Do not add counties using later results.
STUDY_COUNTIES = (
    "ARMSTRONG", "BASTROP", "BELL", "BEXAR", "BORDEN", "BRAZOS",
    "CARSON", "CHILDRESS", "COLLIN", "DALLAS", "DENTON", "DICKENS",
    "ECTOR", "EL PASO", "ELLIS", "HARRIS", "HILL", "MEDINA",
    "MILAM", "MITCHELL", "NAVARRO", "NOLAN", "NUECES", "OLDHAM",
    "PECOS", "REEVES", "SHACKELFORD", "TARRANT", "TAYLOR",
    "TRAVIS", "WARD", "WILLIAMSON", "WINKLER",
)

INPUT_FILES = {
    "water": RAW_DIR / "HistoricalMunicipal_A-P_monthly_combined.zip",
    "population": RAW_DIR / "Texas_county_population_2010_2025_Real.csv",
    "temperature": RAW_DIR / "texas_county_tavg_2010_2025.csv",
    "precipitation": RAW_DIR / "texas_county_precip_2010_2025.csv",
    "data_centers": RAW_DIR / "Texas_data_centers_simple.xlsx",
}

# Confirmed by the user: NOAA monthly average temperature is in Fahrenheit.
TEMPERATURE_UNIT = 'F'
