"""Step 3a: GLM run 1994-2020 without the heat pump. Writes the hourly temperature at the intake depth (16.5 m) and
at 5-40 m, the daily profiles and, if observations are available, the skill scores to results/final/.

  python scripts/3a_run_without_heat_pump.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_final  # noqa: E402

if __name__ == "__main__":
    run_final.main()
