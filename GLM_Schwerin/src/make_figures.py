#!/usr/bin/env python3
"""
Figures S1 and S2 of the paper (step 4a), and the plot style and helpers of the other figure scripts.

  Figure S1: monthly means of the forcing, May 1994 - Dec 2020.
  Figure S2: simulated and observed temperature 2016-2020: (a) depth-time map with the observed profiles,
             (b) 1 m and 30 m below the surface, (c) simulated against observed by period.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as S  # noqa: E402

FINAL = S.RESULTS / "final"                  # step 3a
FIG = S.RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SAVE_PDF = True                              # step 4a sets False (PNG only)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
PERIOD_STYLE = {
    "calibration": dict(color="#2a78d6", marker="o", label="Calibration 2016–2019"),
    "validation": dict(color="#eb6834", marker="^", label="Validation 2020"),
    "independent_1995_2015": dict(color="#1baf7a", marker="s", label="Validation 1995–2015"),
}
plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def load_daily():
    d = np.load(FINAL / "daily_profiles.npz")
    t = pd.to_datetime(d["times"])
    return t, d["Z"].astype(float), d["T"].astype(float), d["NS"]


def depth_grid(Z, T, NS, depths):
    """Temperature on a depth-below-surface grid (layer containing each depth)."""
    out = np.full((len(NS), len(depths)), np.nan)
    for i in range(len(NS)):
        n = int(NS[i])
        z, tt = Z[i, :n], T[i, :n]
        h = z[-1] - depths
        k = np.searchsorted(z, h, side="left")
        ok = (h >= 0)
        out[i, ok] = tt[np.minimum(k[ok], n - 1)]
    return out


def series_daily(path: Path) -> pd.Series:
    s = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")["temp_C"]
    return s.resample("D").mean()


# colours of Figure S2
TEMP_CMAP, TEMP_MAX = "RdYlBu_r", 30.0                    # depth-time temperature map
DEPTH_CMAP = "viridis_r"                                 # scatter: sampling depth
DEPTH_STYLE = {1.0: dict(line="#4682b4", obs="#b22222"),  # 1 m: blue line, red observations
               30.0: dict(line="#2e8b57", obs="#006400")}  # 30 m: green line, dark-green observations
PERIOD_MARKER = {"calibration": "o", "validation": "^"}


def _stats_text(m) -> str:
    return (f"RMSE {m.rmse:.2f} °C, bias {m.bias:+.2f} °C\nR² {m.r2:.2f}, n = {int(m.n):,}").replace("bias -", "bias −")


def figure_s2():
    from matplotlib.lines import Line2D
    t, Z, T, NS = load_daily()
    pairs = pd.read_csv(FINAL / "pairs_ref.csv", parse_dates=["date"])
    pairs = pairs[pairs.status == "ok"].copy()
    metr = pd.read_csv(FINAL / "metrics_ref.csv")
    t0, t1 = pd.Timestamp("2016-04-19"), pd.Timestamp("2020-12-31")
    zmax = json.loads(S.HYPSOGRAPH_INFO.read_text())["max_depth_m"]   # 44 m (inner lake)

    fig = plt.figure(figsize=(7.2, 9.4))
    # rows: (a), spacer, (b), spacer for the legend of (b) and the headings of (c), (c)
    outer = fig.add_gridspec(5, 1, height_ratios=[1.25, 0.31, 1.0, 0.95, 0.9], hspace=0.0)
    top = outer[0].subgridspec(1, 2, width_ratios=[1, 0.018], wspace=0.02)
    mid = outer[2].subgridspec(1, 2, width_ratios=[1, 0.018], wspace=0.02)

    # (a) depth-time diagram
    ax = fig.add_subplot(top[0])
    sel = (t >= t0) & (t <= t1)
    depths = np.arange(0.0, zmax + 0.25, 0.25)
    G = depth_grid(Z[sel], T[sel], NS[sel], depths)
    pc = ax.pcolormesh(t[sel], depths, G.T, cmap=TEMP_CMAP, vmin=0, vmax=TEMP_MAX, shading="auto", rasterized=True)
    od = pairs[(pairs.date >= t0) & (pairs.date <= t1)]
    ax.scatter(od.date, od.depth, s=4, facecolor="white", edgecolor=INK2, linewidths=0.3, zorder=3)
    ax.set_ylim(zmax, 0); ax.set_xlim(t0, t1); ax.set_ylabel("Depth below surface (m)"); ax.grid(False)
    ax.set_title("(a) Simulated water temperature, final run (inner basin); circles = observed profiles (station 1700101)",
                 loc="left", fontsize=8)
    cb = fig.colorbar(pc, cax=fig.add_subplot(top[1])); cb.set_label("Temperature (°C)"); cb.outline.set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # (b) 1 m and 30 m below the surface in one panel
    ax = fig.add_subplot(mid[0])
    for dep, st in DEPTH_STYLE.items():
        k = np.argmin(np.abs(depths - dep))
        ax.plot(t[sel], G[:, k], color=st["line"], lw=1.0, zorder=2)
        q = pairs[pairs.period.isin(PERIOD_MARKER) & (np.abs(pairs.depth - dep) <= 0.5)].copy()
        q["dz"] = np.abs(q.depth - dep)
        q = q.sort_values("dz").drop_duplicates("date")                # one observation per profile, nearest to dep
        for per, mk in PERIOD_MARKER.items():
            r = q[q.period == per]
            ax.scatter(r.date, r.obs, s=16, marker=mk, facecolor=st["obs"], edgecolor="white", linewidths=0.4, zorder=3)
    ax.set_xlim(t0, t1); ax.set_ylim(-0.5, 28); ax.set_ylabel("Temperature (°C)")
    ax.axvline(pd.Timestamp("2020-01-01"), color=MUTED, lw=0.6, ls=":")
    ax.text(pd.Timestamp("2019-12-14"), 27.3, "calibration", ha="right", va="top", color=INK2, fontsize=6.5)
    ax.text(pd.Timestamp("2020-01-19"), 27.3, "validation", ha="left", va="top", color=INK2, fontsize=6.5)
    ax.text(pd.Timestamp("2016-07-25"), 23.6, "1 m", ha="center", va="bottom", color=INK2, fontsize=7)
    ax.text(pd.Timestamp("2016-07-25"), 5.2, "30 m", ha="center", va="top", color=INK2, fontsize=7)
    ax.set_title("(b) Simulated and observed temperature 1 m and 30 m below the surface", loc="left", fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles = [Line2D([], [], color=DEPTH_STYLE[1.0]["line"], lw=1.0, label="Simulated, 1 m"),
               Line2D([], [], color=DEPTH_STYLE[30.0]["line"], lw=1.0, label="Simulated, 30 m"),
               Line2D([], [], ls="", marker="o", ms=4.5, mfc=DEPTH_STYLE[1.0]["obs"], mec="white", mew=0.4, label="Observed, 1 m"),
               Line2D([], [], ls="", marker="o", ms=4.5, mfc=DEPTH_STYLE[30.0]["obs"], mec="white", mew=0.4, label="Observed, 30 m"),
               Line2D([], [], ls="", marker="o", ms=4.5, mfc=MUTED, mec="white", mew=0.4, label="Calibration 2016–2019"),
               Line2D([], [], ls="", marker="^", ms=4.5, mfc=MUTED, mec="white", mew=0.4, label="Validation 2020")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=6.5, columnspacing=1.6,
              handletextpad=0.5)

    # (c) simulated vs observed by period, coloured by depth. Panels of the same kind share one group
    # heading ("Calibration", "Validation") with a thin line over their width; each panel names its period.
    panels = [("calibration", "Calibration", "2016–2019", pairs, metr),
              ("validation", "Validation", "2020 (year after calibration)", pairs, metr),
              ("independent_1995_2015", "Validation", "1995–2015 (earlier years)", pairs, metr)]
    bot = outer[4].subgridspec(1, len(panels) + 1, width_ratios=[1] * len(panels) + [0.07], wspace=0.14)
    lim = 27.0
    axes_c = []
    for j, (per, _group, title, pr, mt) in enumerate(panels):
        ax = fig.add_subplot(bot[j])
        q = pr[pr.period == per].sample(frac=1.0, random_state=0)       # random drawing order
        m = mt[(mt.period == per) & (mt.subset == "all")].iloc[0]
        sc = ax.scatter(q.obs, q.model, c=q.depth, cmap=DEPTH_CMAP, vmin=0, vmax=zmax, s=5, alpha=0.6, linewidths=0,
                        rasterized=True)
        ax.plot([0, lim], [0, lim], color=INK, lw=0.8, ls="--")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20])
        ax.set_xlabel("Observed (°C)")
        if j == 0:
            ax.set_ylabel("Simulated (°C)")
            ax.annotate("(c) Simulated versus observed temperature by period, coloured by depth", xy=(0, 1.0),
                        xycoords="axes fraction", xytext=(0, 58), textcoords="offset points", fontsize=8,
                        ha="left", va="bottom")
        else:
            ax.tick_params(labelleft=False)
        # period name and its statistics above the panel, so that no data point is covered
        # (offsets in points, so that the headings do not move with the panel size)
        ax.annotate(title, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 24), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=INK)
        ax.annotate(_stats_text(m), xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6, color=INK2)
        axes_c.append(ax)
    # group headings: one per run of consecutive panels of the same kind, over a thin line of their width
    # (positions after the equal-aspect adjustment; offsets converted from points to figure fraction)
    for a in axes_c:
        a.apply_aspect()
    pt = 1.0 / 72.0 / fig.get_figheight()
    j = 0
    while j < len(panels):
        k = j
        while k + 1 < len(panels) and panels[k + 1][1] == panels[j][1]:
            k += 1
        x0, x1 = axes_c[j].get_position().x0, axes_c[k].get_position().x1
        y = axes_c[j].get_position().y1 + 37 * pt
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=MUTED, lw=0.6))
        fig.text((x0 + x1) / 2, y + 2 * pt, panels[j][1], ha="center", va="bottom", fontsize=7.5, color=INK,
                 fontweight="bold")
        j = k + 1
    cb = fig.colorbar(sc, cax=fig.add_subplot(bot[-1])); cb.set_label("Depth (m)"); cb.outline.set_visible(False)
    cb.solids.set_alpha(1.0)
    fig.savefig(FIG / "FigureS2_validation.png", dpi=300, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(FIG / "FigureS2_validation.pdf", bbox_inches="tight", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)


def figure_s1():
    met = pd.read_csv(S.FORCING, parse_dates=["time"]).set_index("time")
    met = met["1994-05-05":"2020-12-31"]
    mon = met.resample("MS").mean()
    rain = (met["Rain"] * 1000 / 24).resample("MS").sum()          # m/day per hour -> mm per month
    panels = [("AirTemp", "Air temperature (°C)"), ("ShortWave", "Short-wave radiation, ERA5 (W m⁻²)"),
              ("LongWave", "Long-wave radiation, ERA5 (W m⁻²)"), ("RelHum", "Relative humidity (%)"),
              ("WindSpeed", "Wind speed (m s⁻¹)"), (None, "Precipitation (mm per month)")]
    fig, axes = plt.subplots(6, 1, figsize=(7.2, 8.4), sharex=True)
    for ax, (col, lab) in zip(axes, panels):
        y = rain if col is None else mon[col]
        if col is None:
            ax.axvspan(pd.Timestamp("1994-05-05"), pd.Timestamp("1995-09-01"), color=GRID, lw=0, zorder=0)
            ax.bar(y.index, y.values, width=25, color="#2a78d6", lw=0, zorder=2)
        else:
            if col in ("ShortWave", "LongWave"):
                ax.axvspan(pd.Timestamp("1994-05-05"), pd.Timestamp("1995-01-01"), color=GRID, lw=0, zorder=0)
            ax.plot(y.index, y.values, color="#2a78d6", lw=0.8, zorder=2)
        ax.set_title(lab, loc="left", fontsize=8)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2)); axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Hourly forcing of the revised run, monthly means (DWD station 4625; radiation ERA5)." + chr(10) +
                 "Grey: 1994 spin-up radiation from the ERA5 day-of-year climatology; precipitation May 1994 – Aug 1995 "
                 "filled from the DWD climatology.", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "FigureS1_forcing.png", dpi=300, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(FIG / "FigureS1_forcing.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    figure_s1()
    figure_s2()
    print("figures written to", FIG)
