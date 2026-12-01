"""Step 2a: prepare the calibration run in runs/calibration/case/

  python scripts/2a_prepare_calibration.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import calibrate  # noqa: E402

if __name__ == "__main__":
    calibrate.prepare()
