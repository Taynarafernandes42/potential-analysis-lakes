"""Step 1: GLM forcing (inputs/met_final.csv, inflow.csv, outflow.csv) from the DWD and ERA5 files in
inputs/raw/meteo/.

  python scripts/1_build_forcing.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import build_forcing  # noqa: E402

if __name__ == "__main__":
    i = build_forcing.build()
    print(json.dumps({k: v for k, v in i.items() if k != "rain_filled_spans"}, indent=1))
