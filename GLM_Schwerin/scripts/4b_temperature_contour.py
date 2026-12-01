"""Step 4b: simulated temperature against depth and time, 1994-2020, with the intake depth marked (daily profiles
of step 3a).

  python scripts/4b_temperature_contour.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_figures as MF  # noqa: E402  (rcParams and helpers of Figure S2)
import settings as S  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = MF.FIG / "Temperature_contour_1994_2020.png"


def main():
    t, Z, T, NS = MF.load_daily()
    zmax = json.loads(S.HYPSOGRAPH_INFO.read_text())["max_depth_m"]           # 44 m (inner basin)
    depths = np.arange(0.0, zmax + 0.25, 0.25)
    G = MF.depth_grid(Z, T, NS, depths)                                      # days x depths, layer containing each depth
    levels = np.arange(0.0, MF.TEMP_MAX + 1.0, 1.0)

    fig, ax = plt.subplots(figsize=(10.0, 3.6))
    cs = ax.contourf(t, depths, G.T, levels=levels, cmap=MF.TEMP_CMAP)
    cs.set_rasterized(True)
    ax.axhline(S.INTAKE_DEPTH, color=MF.INK, lw=0.6, ls=":", zorder=3)
    ax.text(t[-1], S.INTAKE_DEPTH, f" intake\n {S.INTAKE_DEPTH:g} m", va="center", ha="left", fontsize=6.5,
            color=MF.INK2, clip_on=False)
    ax.set_ylim(zmax, 0); ax.set_xlim(t[0], t[-1]); ax.grid(False)
    ax.set_ylabel("Depth below surface (m)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.set_title("Simulated water temperature, inner basin of Lake Schwerin, 5 May 1994 – 31 Dec 2020 "
                 "(final run; 1994 is spin-up)", loc="left", fontsize=8)
    cb = fig.colorbar(cs, ax=ax, pad=0.075, fraction=0.03, ticks=np.arange(0, MF.TEMP_MAX + 1, 5))
    cb.set_label("Temperature (°C)"); cb.outline.set_visible(False)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"written {OUT}: {len(t)} days, {t[0].date()} .. {t[-1].date()}, "
          f"temperature {np.nanmin(G):.1f} .. {np.nanmax(G):.1f} degC")


if __name__ == "__main__":
    main()
