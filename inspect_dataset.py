from pathlib import Path
import pandas as pd

data_dir = Path("data/ipl")
files = list(data_dir.rglob("*.csv"))

print("CSV files found:", len(files))

for file in files[:3]:
    print("\n" + "=" * 60)
    print("FILE:", file.name)

    try:
        df = pd.read_csv(file, nrows=5)
        print("COLUMNS:")
        print(df.columns.tolist())

        print("\nSAMPLE DATA:")
        print(df.head(2).to_string(index=False))
    except Exception as e:
        print("Could not read file:", e)