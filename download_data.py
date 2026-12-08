"""Download the Sample Superstore dataset used by this project.

Source (verified 2026-12-08, no login required):
    https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv
    Public mirror of the Tableau "Sample - Superstore" dataset, a fictional
    e-commerce company sample distributed with Tableau.

The file is ~2.3 MB, 10,800 rows as downloaded (9,994 usable rows after
cleaning — see src/forecast.py). It is saved to data/raw/superstore.csv.

Usage:
    python download_data.py
"""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv"
OUT = Path(__file__).resolve().parent / "data" / "raw" / "superstore.csv"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    size_mb = OUT.stat().st_size / 1e6
    print(f"Saved {OUT} ({size_mb:.2f} MB)")
    with open(OUT, encoding="utf-8", errors="replace") as f:
        n_lines = sum(1 for _ in f)
    print(f"Lines (including header): {n_lines:,}")


if __name__ == "__main__":
    main()
