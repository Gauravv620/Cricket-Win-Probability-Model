
from pathlib import Path

DATA_DIR = Path("data/ipl")
path = DATA_DIR / "1082591_info.csv"

if not path.exists():
    files = list(DATA_DIR.rglob("*_info.csv"))
    if not files:
        raise FileNotFoundError("No match-info CSV files found.")
    path = files[0]

print("Inspecting:", path)
print("=" * 60)

with path.open("r", encoding="utf-8-sig") as file:
    for number, line in enumerate(file, start=1):
        print(f"{number:02}: {line.rstrip()}")

        if number >= 45:
            break
