"""Step 3b: first pass of the case study (schwerin_case_study.py in the repository root) with the series of step 3a.
It gives the hourly heat taken from the lake, the input of the coupled runs of step 3c.

  python scripts/3b_case_study_without_heat_pump.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import case_study  # noqa: E402

if __name__ == "__main__":
    case_study.main(["uncoupled"])
