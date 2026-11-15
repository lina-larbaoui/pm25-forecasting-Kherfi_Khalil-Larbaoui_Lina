"""Absolute project paths and reproducibility settings."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
FOLDS_DIR = ROOT_DIR / "folds"
SEED = 42

COMBINED_DATA = PROCESSED_DIR / "combined_gee_pm25.csv"
CLEANED_DATA = PROCESSED_DIR / "pm25_cleaned.csv"
DAILY_TIMELINE = PROCESSED_DIR / "selected_daily_timeline.csv"
