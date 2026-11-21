
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/ipl")
files = list(DATA_DIR.rglob("*.csv"))

matches = []
for path in files:
    try:
        df = pd.read_csv(path, low_memory=False)

        if not {
            "match_id", "innings", "batting_team",
            "runs_off_bat", "extras"
        }.issubset(df.columns):
            continue

        matches.append(df)
    except Exception:
        pass

data = pd.concat(matches, ignore_index=True)

print("Delivery rows:", len(data))
print("Unique matches:", data["match_id"].nunique())

print("\nInnings distribution:")
print(data["innings"].value_counts().sort_index())

print("\nSample match IDs and innings:")
print(
    data.groupby("match_id")["innings"]
    .agg(["min", "max", "nunique", "count"])
    .head(15)
)

print("\nRows per innings number:")
print(
    data.groupby("innings")
    .size()
    .sort_index()
)

print("\nSample match, innings 1:")
match_id = data["match_id"].iloc[0]
sample = data[data["match_id"] == match_id]

print(
    sample.groupby(["innings", "batting_team"])
    .agg(
        deliveries=("match_id", "size"),
        runs=("runs_off_bat", "sum"),
        extras=("extras", "sum"),
    )
    .to_string()
)
