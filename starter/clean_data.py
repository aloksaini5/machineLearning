"""Remove the stray spaces from the raw census data.

Every field in data/census.csv, header included, is preceded by a space
("39, State-gov, ..."). This script strips them and writes
data/census_clean.csv. Column names and values are otherwise unchanged.

Run from the project root:

    python -m starter.clean_data
"""
import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_PATH = DATA_DIR / "census.csv"
CLEAN_PATH = DATA_DIR / "census_clean.csv"


def clean_census(raw_path=RAW_PATH, clean_path=CLEAN_PATH):
    """Strip surrounding whitespace from every field of a CSV file.

    Inputs
    ------
    raw_path : pathlib.Path
        CSV file to clean.
    clean_path : pathlib.Path
        Where the cleaned CSV is written.
    Returns
    -------
    rows : int
        Number of data rows written (header excluded).
    """
    with open(raw_path, newline="") as src, \
            open(clean_path, "w", newline="") as dst:
        writer = csv.writer(dst)
        rows = -1
        for row in csv.reader(src):
            if not row:
                continue
            writer.writerow(field.strip() for field in row)
            rows += 1
    return rows


if __name__ == "__main__":
    n_rows = clean_census()
    print(f"Wrote {n_rows} rows to {CLEAN_PATH}")
