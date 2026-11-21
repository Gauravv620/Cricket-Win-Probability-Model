from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "ipl" / "all_matches.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Rows:", len(df))
print("Matches:", df["match_id"].nunique())
print("Seasons:", sorted(df["season"].dropna().astype(str).unique()))

print("\nAvailable columns:")
for column in df.columns:
    print("-", column)

print("\nSample batting statistics:")
batting = (
    df.groupby("striker")["runs_off_bat"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
print(batting.to_string())