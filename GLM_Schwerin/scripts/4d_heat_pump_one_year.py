"""Step 4d: one year, hour by hour, of the temperature at the intake depth without and with the heat pump, the
difference, and the heat taken out of the lake.

  python scripts/4d_heat_pump_one_year.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_figures as MF  # noqa: E402  (rcParams and colours of the other figures)
import run_heatpump_coupled as HP  # noqa: E402  (coupled series and heat-pump input)
import settings as S  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WITHOUT = MF.FINAL / S.series_name()
C_WITHOUT, C_WITH = "#2a78d6", "#eb6834"      # as in step 4c
C_DIFF = MF.INK2


def hourly(path: Path) -> pd.Series:
    s = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")["temp_C"]
    return s.set_axis(s.index - pd.Timedelta(hours=1))          # hour-ending -> hour-beginning


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--tmin", type=float, default=S.T_MIN_SCENARIOS[0], help="T_min of the coupled run (degC)")
    ap.add_argument("--depth", type=float, default=S.INTAKE_DEPTH, help="intake depth for the labels (m)")
    ap.add_argument("--without", type=Path, default=WITHOUT)
    ap.add_argument("--with", dest="with_hp", type=Path, default=None)
    ap.add_argument("--heat", type=Path, default=None)
    ap.add_argument("--with-label", default=None)
    ap.add_argument("--limit", type=float, default=None, help="degC, lowest intake temperature (default: --tmin)")
    ap.add_argument("--out", type=Path, default=None)
    a_ = ap.parse_args()
    tmin = a_.tmin
    a_.with_hp = a_.with_hp or HP.OUT / S.coupled_name(tmin)
    a_.heat = a_.heat or HP.outflow_file(tmin)       # daily flow (m3/s) and heat_flux (W) of the coupled run
    a_.with_label = a_.with_label or f"with heat pump (coupled run, T_min = {tmin:g} °C)"
    year, depth, limit = a_.year, a_.depth, (a_.limit if a_.limit is not None else tmin)
    for p in (a_.without, a_.with_hp, a_.heat):
        if not p.exists():
            sys.exit(f"{p} not found: run steps 3a and 3c first")
    yr = slice(f"{year}-01-01", f"{year}-12-31 23:00")
    a, b = hourly(a_.without)[yr], hourly(a_.with_hp)[yr]
    if a.empty or not a.index.equals(b.index):
        sys.exit(f"no common hourly values for {year}")
    d = b - a
    dday = d.resample("D").mean()
    ext = pd.read_csv(a_.heat, parse_dates=["time"]).set_index("time")["heat_flux"][yr] / 1e6     # MW
    out = a_.out or MF.FIG / f"Temperature_{depth:g}m_heat_pump_difference_{year}_Tmin{tmin:g}C.png"

    fig, (axA, axB, axC) = plt.subplots(3, 1, figsize=(10.0, 7.4), sharex=True,
                                        gridspec_kw=dict(height_ratios=[1.35, 1.0, 0.65], hspace=0.32))
    x0, x1 = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")

    # (a) both runs, hourly
    axA.axhline(limit, color=MF.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    axA.text(x1 - pd.Timedelta(days=3), limit, f"{limit:g} °C", ha="right", va="bottom", fontsize=7, color=MF.INK2)
    axA.plot(a.index, a, color=C_WITHOUT, lw=1.1, label="without heat pump (final run)", zorder=2)
    axA.plot(b.index, b, color=C_WITH, lw=0.7, label=a_.with_label, zorder=3)
    axA.set_ylabel("Temperature (°C)")
    axA.set_ylim(0, None)
    axA.legend(loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0), fontsize=7.5, handlelength=1.6,
               borderaxespad=0.2)
    axA.set_title(f"(a) Temperature {depth:g} m below the surface, hourly, {year}", loc="left", fontsize=8)

    # (b) difference with - without
    lim = max(0.5, float(np.ceil(np.nanmax(np.abs(d.to_numpy())) * 2) / 2))
    axB.axhline(0, color=MF.MUTED, lw=0.6, zorder=1)
    axB.fill_between(d.index, 0, d, color=C_DIFF, lw=0, alpha=0.25, zorder=2, label="hourly")
    axB.plot(dday.index + pd.Timedelta(hours=12), dday, color=C_DIFF, lw=1.2, zorder=3, label="daily mean")
    axB.set_ylim(-lim, lim)
    axB.set_ylabel("With − without (°C)")
    axB.legend(loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0), fontsize=7.5, handlelength=1.6,
               borderaxespad=0.2)
    axB.set_title(f"(b) Difference with − without heat pump", loc="left", fontsize=8)
    axB.text(0.995, 0.04, f"{year}: mean {d.mean():+.2f} °C, hourly values {d.min():+.2f} to {d.max():+.2f} °C"
             .replace("-", "−"), transform=axB.transAxes, ha="right", va="bottom", fontsize=7, color=MF.INK2)

    # (c) heat taken out of the lake in the coupled run
    axC.fill_between(ext.index + pd.Timedelta(hours=12), 0, ext.to_numpy(), step="mid", color=MF.MUTED, lw=0,
                     alpha=0.7)
    axC.set_ylim(0, None)
    axC.set_ylabel("Heat (MW)")
    axC.set_title(f"(c) Heat taken out of the lake in the coupled run, daily mean ({ext.sum() * 24 / 1000:.1f} GWh "
                  f"in {year})", loc="left", fontsize=8)

    axC.set_xlim(x0, x1)
    axC.xaxis.set_major_locator(mdates.MonthLocator()); axC.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.suptitle(f"Lake Schwerin, inner basin: effect of the heat pump on the temperature at the intake depth "
                 f"({depth:g} m), {year}", x=0.07, y=0.965, ha="left", fontsize=9)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    h = lambda s: int((s <= limit).sum())                                         # noqa: E731
    print(f"written {out}\n  {year}: mean difference {d.mean():+.3f} degC; hourly {d.min():+.2f} .. {d.max():+.2f} "
          f"degC; hours <= {limit:g} degC: {h(a)} without, {h(b)} with; heat taken out {ext.sum() * 24 / 1000:.2f} GWh")
    print("  monthly mean difference (degC):", " ".join(f"{v:+.2f}" for v in d.groupby(d.index.month).mean()))


if __name__ == "__main__":
    main()
