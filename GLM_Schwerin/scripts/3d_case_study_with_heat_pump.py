"""Step 3d: final pass of the case study with the series without (step 3a) and with the heat pump (step 3c). This
gives the case-study results of the paper in results/case_study/.

  python scripts/3d_case_study_with_heat_pump.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import case_study  # noqa: E402

if __name__ == "__main__":
    case_study.main(["coupled"])
