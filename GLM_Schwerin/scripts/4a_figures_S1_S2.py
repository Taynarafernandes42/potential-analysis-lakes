"""Step 4a: Figures S1 (forcing) and S2 (simulated and observed temperature) as PNG in results/figures/. Figure S2
needs the observations and is skipped without them.

  python scripts/4a_figures_S1_S2.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_figures as MF  # noqa: E402

if __name__ == "__main__":
    MF.SAVE_PDF = False
    MF.figure_s1()
    print("written", MF.FIG / "FigureS1_forcing.png")
    if (MF.FINAL / "pairs_ref.csv").exists():
        MF.figure_s2()
        print("written", MF.FIG / "FigureS2_validation.png")
    else:
        print("Figure S2 skipped: no observations (results/final/pairs_ref.csv)")
