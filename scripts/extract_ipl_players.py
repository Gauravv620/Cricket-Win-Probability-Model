from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/ipl")
OUT_DIR = Path("data_out")
OUT_DIR.mkdir(exist_ok=True)

# Common player-name columns found in cricket datasets
PLAYER_COLUMNS = {
    "batter", "batsman", "bowler", "non_striker",
    "player", "player_name", "striker", "dismissed_player",
    "batter_name", "bowler_name", "non_striker_name",
    "player_dismissed", "captain", "player of match"
}

names = set()
files_scanned = 0

for csv_file in DATA_DIR.glob("*.csv"):
    try:
        # Read column headers first; large files are processed in chunks.
        header = pd.read_csv(csv_file, nrows=0)
        matching = [
            col for col in header.columns
            if col.strip().lower() in PLAYER_COLUMNS
        ]

        if not matching:
            continue

        files_scanned += 1
        for chunk in pd.read_csv(
            csv_file, usecols=matching, chunksize=100000,
            low_memory=False
        ):
            for col in matching:
                values = chunk[col].dropna().astype(str).str.strip()
                names.update(
                    value for value in values
                    if value and value.lower() not in {"nan", "none"}
                )

        print(f"Scanned: {csv_file.name}")

    except Exception as exc:
        print(f"Skipped {csv_file.name}: {exc}")

sorted_names = sorted(names, key=str.casefold)

pd.DataFrame({"player_name": sorted_names}).to_csv(
    OUT_DIR / "players.csv", index=False
)
(OUT_DIR / "players.txt").write_text(
    "\n".join(sorted_names) + ("\n" if sorted_names else ""),
    encoding="utf-8"
)

print()
print(f"CSV files scanned: {files_scanned}")
print(f"Unique names found: {len(sorted_names)}")
print(f"Saved: {OUT_DIR / 'players.csv'}")
print(f"Saved: {OUT_DIR / 'players.txt'}")

if not sorted_names:
    print("No names found. We need to inspect your CSV column headers.")
