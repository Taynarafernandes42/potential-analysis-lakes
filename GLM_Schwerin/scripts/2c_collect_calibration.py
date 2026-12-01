"""Step 2c: copy best_parameters.csv and evaluations.csv of the calibration to results/calibration/ (this replaces
the files of the paper there). Use the new set with 3a_run_without_heat_pump.py --from-calibration.

  python scripts/2c_collect_calibration.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import calibrate  # noqa: E402

if __name__ == "__main__":
    calibrate.collect()
