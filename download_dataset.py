from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

DATA_DIR = Path("data")
ZIP_PATH = DATA_DIR / "ipl_csv2.zip"
EXTRACT_DIR = DATA_DIR / "ipl"

DATA_DIR.mkdir(exist_ok=True)

URL = "https://cricsheet.org/downloads/ipl_csv2.zip"

try:
    if not ZIP_PATH.exists():
        print("Downloading IPL dataset...")
        urlretrieve(URL, ZIP_PATH)

    print("Extracting dataset...")

    EXTRACT_DIR.mkdir(exist_ok=True)

    with ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(EXTRACT_DIR)

    csv_files = list(EXTRACT_DIR.rglob("*.csv"))

    print("Dataset downloaded successfully!")
    print("CSV files found:", len(csv_files))
    print("Dataset folder:", EXTRACT_DIR.resolve())

except Exception as error:
    print("Download failed:", error)
    print("Check your internet connection and try again.")