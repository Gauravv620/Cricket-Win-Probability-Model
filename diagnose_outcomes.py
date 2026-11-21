
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/ipl")
files = list(DATA_DIR.rglob("*.csv"))

count = 0
reasons = {}

for path in files:
    if path.stem.endswith("_info"):
        continue
    try:
        df = pd.read_csv(path, low_memory=False)
        required = {
            "match_id", "innings", "batting_team",
            "runs_off_bat", "extras", "player_dismissed",
            "wides", "noballs"
        }

        if not required.issubset(df.columns):
            continue

        count += 1

        if count <= 5:
            print(f"\nFILE: {path.name}")

            for col in [
                "innings", "batting_team", "bowling_team",
                "runs_off_bat", "extras", "wides", "noballs",
                "player_dismissed"
            ]:
                if col in df.columns:
                    print(f"{col}: {df[col].notna().sum()} non-null")

            print("Innings:", sorted(df["innings"].dropna().unique()))

    except Exception as e:
        print("Error:", path.name, e)

print("\nCompatible delivery files:", count)
