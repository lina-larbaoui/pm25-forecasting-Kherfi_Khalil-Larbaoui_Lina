"""Run the EDA cleaning and export the teacher's Exploratory_Data.csv."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.config import COMBINED_DATA, CLEANED_DATA, RESULTS_DIR
from src.preprocessing import clean_pm25
from src.eda import create_eda_summary


def main():
    if not COMBINED_DATA.exists():
        raise FileNotFoundError(f"Missing local dataset: {COMBINED_DATA}. See README.md.")
    df_raw = pd.read_csv(COMBINED_DATA, parse_dates=["date"])
    df_clean = clean_pm25(df_raw)
    CLEANED_DATA.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(CLEANED_DATA, index=False)
    report = create_eda_summary(df_raw,df_clean)
    path = RESULTS_DIR / "Exploratory_Data.csv"
    report.to_csv(path,index=False)
    print(f"Raw rows: {len(df_raw):,}; cleaned rows: {len(df_clean):,}")
    print(f"Created: {path}")
    print(f"Created: {CLEANED_DATA}")

if __name__ == '__main__': main()
