"""Step 3c: coupled lake-heat pump runs for T_min = 3 and 2 degC. Water is taken out and returned 16.5 m below the
full level, with the heat flux of step 3b. Results in results/heatpump/.

  python scripts/3c_run_with_heat_pump.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_heatpump_coupled  # noqa: E402

if __name__ == "__main__":
    run_heatpump_coupled.main()
