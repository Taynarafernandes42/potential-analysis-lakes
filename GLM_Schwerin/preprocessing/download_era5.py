#!/usr/bin/env python3
"""
Download hourly ERA5 radiation for Lake Schwerin, one file per year (inputs/raw/meteo/era5/).

Needs an account at the Copernicus Climate Data Store and the package cdsapi, with the key in ~/.cdsapirc.

  python preprocessing/download_era5.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cdsapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import settings as S  # noqa: E402

OUT = S.ERA5_DIR
DATASET = "reanalysis-era5-single-levels"
VARIABLES = ["surface_solar_radiation_downwards", "surface_thermal_radiation_downwards"]
AREA = [53.75, 11.30, 53.55, 11.55]
YEARS = range(1995, 2024)   # 1995-2023, the years of the paper's forcing (step 1 checks its checksum)
HOURS = [f"{h:02d}:00" for h in range(24)]
DAYS = [f"{d:02d}" for d in range(1, 32)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]


def request_year(client: cdsapi.Client, year: int, months: list[str]) -> Path:
    target = OUT / f"era5_solar_{'test' if months != MONTHS else year}.nc"
    if target.exists():
        print(f"  skip {target.name} (exists)")
        return target
    print(f"  requesting ERA5 {year} -> {target.name}")
    client.retrieve(DATASET, {"product_type": "reanalysis", "variable": VARIABLES, "year": str(year),
                              "month": months, "day": DAYS, "time": HOURS, "area": AREA,
                              "data_format": "netcdf", "download_format": "unarchived"}, str(target))
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", action="store_true", help="only January 1995 (checks credentials and format)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    if a.test:
        request_year(client, YEARS[0], ["01"])
        return
    for year in YEARS:
        request_year(client, year, MONTHS)


if __name__ == "__main__":
    main()
