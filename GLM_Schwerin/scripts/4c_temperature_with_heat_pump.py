"""Step 4c: temperature at the intake depth (16.5 m) without and with the heat pump (steps 3a and 3c): daily means,
their difference, the mean annual cycle and the monthly mean difference, 1995-2020.

  python scripts/4c_temperature_with_heat_pump.py [--tmin 3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_figures as MF  # noqa: E402  (rcParams and colours of the other figures)
import run_heatpump_coupled as HP  # noqa: E402  (folder of the coupled series)
import settings as S  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DEPTH = S.INTAKE_DEPTH
WITHOUT = MF.FINAL / S.series_name()
C_WITHOUT, C_WITH = "#2a78d6", "#eb6834"      # without / with the heat pump
C_DIFF = MF.INK2
PERIOD = slice("1995-01-01", "2020-12-31")    # without the spin-up year 1994


def hourly(path: Path) -> pd.Series:
    s = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")["temp_C"]
    return s.set_axis(s.index - pd.Timedelta(hours=1))          # hour-ending -> hour-beginning


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tmin", type=float, default=S.T_MIN_SCENARIOS[0], help="T_min of the coupled run (degC)")
    tmin = ap.parse_args().tmin
    WITH = HP.OUT / S.coupled_name(tmin)
    OUT = MF.FIG / f"Temperature_{DEPTH:g}m_with_without_heat_pump_Tmin{tmin:g}C.png"
    for p in (WITHOUT, WITH):
        if not p.exists():
            sys.exit(f"{p} not found: run steps 3a and 3c first")
    a, b = hourly(WITHOUT), hourly(WITH)
    if not a.index.equals(b.index):
        sys.exit("the two series do not have the same time steps")
    da, db = a.resample("D").mean(), b.resample("D").mean()
    dd = db - da
    pa, pb, pd_ = da[PERIOD], db[PERIOD], dd[PERIOD]

    fig = plt.figure(figsize=(10.0, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.95, 1.15], width_ratios=[1.35, 1.0], hspace=0.55, wspace=0.22)
    axA, axB = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    axC, axD = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])

    # (a) both series, whole run
    for ax in (axA, axB):
        ax.axvspan(da.index[0], pd.Timestamp("1995-01-01"), color=MF.GRID, alpha=0.6, lw=0, zorder=0)
        ax.set_xlim(da.index[0], da.index[-1])
        ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    axA.plot(da.index, da, color=C_WITHOUT, lw=0.9, label="without heat pump (final run)")
    axA.plot(db.index, db, color=C_WITH, lw=0.55, label=f"with heat pump (coupled run, T_min = {tmin:g} °C)")
    axA.text(da.index[0] + pd.Timedelta(days=20), 0.97, "spin-up", transform=axA.get_xaxis_transform(),
             va="top", fontsize=6.5, color=MF.INK2)
    axA.set_ylabel("Temperature (°C)")
    axA.set_ylim(0, None)
    axA.legend(loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0), fontsize=7.5, handlelength=1.6,
               borderaxespad=0.2)
    axA.set_title(f"(a) Temperature {DEPTH:g} m below the surface, daily means", loc="left", fontsize=8)

    # (b) difference, whole run
    lim = float(np.ceil(np.nanmax(np.abs(dd.to_numpy()))))
    axB.axhline(0, color=MF.MUTED, lw=0.6, zorder=1)
    axB.fill_between(dd.index, 0, dd, color=C_DIFF, lw=0, alpha=0.30, zorder=2)
    axB.plot(dd.index, dd, color=C_DIFF, lw=0.4, zorder=3)
    axB.set_ylim(-lim, lim)
    axB.set_ylabel("With − without (°C)")
    axB.set_title("(b) Difference with − without heat pump, daily means", loc="left", fontsize=8)
    axB.text(0.995, 0.04, f"1995–2020: mean {(b - a)[PERIOD].mean():+.2f} °C, daily values {pd_.min():+.1f} to "
             f"{pd_.max():+.1f} °C".replace("-", "−"), transform=axB.transAxes, ha="right", va="bottom",
             fontsize=7, color=MF.INK2)

    # (c) mean annual cycle 1995-2020
    ca = pa.groupby(pa.index.dayofyear).mean().drop(366, errors="ignore")
    cb = pb.groupby(pb.index.dayofyear).mean().drop(366, errors="ignore")
    x = pd.Timestamp("2001-01-01") + pd.to_timedelta(ca.index - 1, unit="D")
    axC.plot(x, ca.to_numpy(), color=C_WITHOUT, lw=1.4, label="without heat pump")
    axC.plot(x, cb.to_numpy(), color=C_WITH, lw=1.0, label="with heat pump")
    axC.set_xlim(x[0], x[-1])
    axC.xaxis.set_major_locator(mdates.MonthLocator()); axC.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axC.set_ylabel("Temperature (°C)")
    axC.legend(loc="upper left", fontsize=7)
    axC.set_title("(c) Mean annual cycle 1995–2020", loc="left", fontsize=8)

    # (d) monthly mean difference: mean of all years and single years
    my = pd_.groupby([pd_.index.year, pd_.index.month]).mean().unstack()          # years x months
    m = np.arange(1, 13)
    axD.axhline(0, color=MF.MUTED, lw=0.6, zorder=1)
    axD.bar(m, pd_.groupby(pd_.index.month).mean().reindex(m), width=0.62, color=C_DIFF, zorder=2,
            label="mean of 1995–2020")
    rng, ylim_d, edge = np.random.default_rng(0), 1.0, 0.94
    beyond = 0
    for k in m:
        v = my[k].dropna().to_numpy()
        x = k + rng.uniform(-0.22, 0.22, len(v))
        inside = np.abs(v) <= ylim_d
        axD.scatter(x[inside], v[inside], s=7, color=MF.MUTED, alpha=0.8, edgecolors="none", zorder=3,
                    label="single years" if k == 1 else None)
        for sign, mk in ((1, "^"), (-1, "v")):
            out = sign * v > ylim_d
            if out.any():                     # (an empty scatter with clip_on=False draws a marker at the origin)
                beyond += int(out.sum())
                axD.scatter(x[out], np.full(out.sum(), sign * edge), s=12, marker=mk, color=MF.MUTED,
                            edgecolors="none", zorder=3, clip_on=False)
    axD.scatter([], [], s=12, marker="^", color=MF.MUTED, edgecolors="none", label=f"beyond ±{ylim_d:.0f} °C")
    axD.set_ylim(-ylim_d, ylim_d)
    axD.set_xticks(m, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    axD.set_xlim(0.4, 12.6)
    axD.set_ylabel("With − without (°C)")
    axD.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=6.5, markerscale=1.5,
               handletextpad=0.3, columnspacing=1.2)
    axD.set_title(f"(d) Monthly mean difference ({beyond} of 312 months beyond the axis)", loc="left", fontsize=8)

    fig.suptitle(f"Lake Schwerin, inner basin: simulated temperature at the intake depth ({DEPTH:g} m) without and "
                 f"with the heat pump (T_min = {tmin:g} °C)", x=0.07, y=0.955, ha="left", fontsize=9)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    h = lambda s: float((s[PERIOD] <= tmin).sum() / 26)                            # noqa: E731
    print(f"written {OUT}\n  {WITHOUT.relative_to(MF.S.ROOT)}  vs  {WITH.relative_to(MF.S.ROOT)}\n"
          f"  1995-2020: mean difference {(b - a)[PERIOD].mean():+.3f} degC; daily {pd_.min():+.2f} .. {pd_.max():+.2f}"
          f" degC; hours <= {tmin:g} degC per year {h(a):.0f} without, {h(b):.0f} with")
    print("  monthly mean difference (degC):", " ".join(f"{v:+.2f}" for v in pd_.groupby(pd_.index.month).mean()))


if __name__ == "__main__":
    main()
