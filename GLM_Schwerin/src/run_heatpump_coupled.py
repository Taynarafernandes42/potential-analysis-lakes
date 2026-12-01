#!/usr/bin/env python3
"""
Coupled lake-heat pump runs (step 3c) with the heat-pump module of GLM 4.0.0 in mode 2 (heat flux).

Results in results/heatpump/: the coupled 16.5 m series (input of step 3d), summary.csv, monthly_dT.csv,
deficit_1April_by_year.csv and the namelists glm4_heatpump_Tmin{T}C.nml.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as S  # noqa: E402
import glm_setup as G  # noqa: E402
import score_glm as sg  # noqa: E402
import case_study as CS  # noqa: E402
import run_final as RF  # noqa: E402

OUT = S.RESULTS / "heatpump"
REF_RUN = S.RUNS / "final" / "final"   # the run without the heat pump (step 3a)
RUNS = S.RUNS / "heatpump"
RHOCP, GWH = 1000.0 * 4186.0, 3.6e12
INFO = json.loads(S.HYPSOGRAPH_INFO.read_text())
LAKE_VOLUME = INFO["volume_Mm3"] * 1e6          # m3, inner basin
LAKE_AREA = INFO["surface_km2"] * 1e6           # m2
POINT_FILE = f"WaterTemp{int(S.INTAKE_DEPTH)}.csv"   # GLM names point outputs by the integer part of the depth


def tag(t_min: float) -> str:
    return f"Tmin{t_min:g}C"


def input_dir(t_min: float) -> Path:
    return S.INPUTS / "heatpump" / tag(t_min)


def outflow_file(t_min: float) -> Path:
    return input_dir(t_min) / "outflow_heatpump.csv"


def inflow_file(t_min: float) -> Path:
    return input_dir(t_min) / "inflow_heatpump_zero.csv"


def run_dir(t_min: float) -> Path:
    return RUNS / f"hp_{tag(t_min)}"


def make_inputs(t_min: float) -> dict:
    """Daily flow and heat flux of the coupled run from the STEP 8b export of step 3b. 1994 and 31 Dec of leap
    years have no extraction, as in the case study."""
    exp = CS.export(t_min)
    if not exp.exists():
        sys.exit(f"{exp} not found: run step 3b first")
    h = pd.read_csv(exp, parse_dates=["datetime"]).set_index("datetime")
    d = pd.DataFrame({"flow": h["water_flow_operation_m3s"].resample("D").mean(),
                      "heat_flux": (1000.0 * h["lake_heat_extracted_kW"]).resample("D").mean()})
    days = pd.date_range("1994-05-05", "2023-12-31", freq="D")
    d = d.reindex(days).fillna(0.0)
    input_dir(t_min).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": days.strftime("%Y-%m-%d"), "flow": d["flow"].map(lambda v: f"{v:.6f}"),
                  "heat_flux": d["heat_flux"].map(lambda v: f"{v:.1f}")}).to_csv(
        outflow_file(t_min), index=False, lineterminator="\n")
    pd.DataFrame({"time": days.strftime("%Y-%m-%d"), "flow": "0.0", "temp": "0.0", "salt": "0.0"}).to_csv(
        inflow_file(t_min), index=False, lineterminator="\n")
    e = (d["heat_flux"] * 86400 / GWH).groupby(d.index.year).sum()
    res = {"t_min_C": t_min, "export": exp.relative_to(S.ROOT).as_posix(),
           "heat_GWh_per_yr_1995_2020": float(e.loc[1995:2020].mean()),
           "max_heat_MW_hourly": float(h["lake_heat_extracted_kW"].max() / 1000),
           "max_flow_m3s_hourly": float(h["water_flow_operation_m3s"].max())}
    (input_dir(t_min) / "inputs.json").write_text(json.dumps(res, indent=1), newline="\n")
    return res


def _replace_block(t, block, new):
    m = re.search(rf"&{block}\b.*?\n\s*/", t, flags=re.S | re.I)
    return t[:m.start()] + new + t[m.end():]


def namelist(rd: Path, t_min: float) -> str:
    t = G.paper_namelist(rd, S.LONGRUN_START, S.LONGRUN_STOP, 1, init="observed_1994")
    h = S.INTAKE_HEIGHT
    river_in, river_out = G.nml_get(t, "inflow", "inflow_fl"), G.nml_get(t, "outflow", "outflow_fl")
    t = _replace_block(t, "inflow", "\n".join([
        "&inflow", "   num_inflows    = 2", "   names_of_strms = 'river', 'heatpump'",
        "   subm_flag      = .false., .true.", f"   subm_height    = 0.0, {h:.1f}",
        "   strm_hf_angle  = 80, 80", "   strmbd_slope   = 0.5, 0.5", "   strmbd_drag    = 0.016, 0.016",
        "   inflow_factor  = 1, 1", f"   inflow_fl      = {river_in}, '{G._rel(inflow_file(t_min), rd)}'",
        "   inflow_varnum  = 3", "   inflow_vars    = 'flow', 'temp', 'salt'", "   coef_inf_entrain = 0.0", "/"]))
    t = _replace_block(t, "outflow", "\n".join([
        "&outflow", "   num_outlet        = 2", "   outlet_type       = 1, 1",
        f"   outl_elvs         = 41.0, {h:.1f}", "   bsn_len_outl      = 4347, 4347",
        "   bsn_wid_outl      = 520, 520", f"   outflow_fl        = {river_out}, '{G._rel(outflow_file(t_min), rd)}'",
        "   outflow_factor    = 1, 1", "/"]))
    return t.rstrip() + ("\n\n&heat_pump\n   heat_pump_switch = 2\n   heat_pump_inflow_idx = 1\n"
                         "   heat_pump_outflow_idx = 1\n   heat_pump_temp_change = 0.0\n   heat_pump_heat_flux = 0.0\n/\n")


def run(t_min: float) -> dict:
    rd = run_dir(t_min)
    code, secs = G.run_glm(rd, namelist(rd, t_min))
    res = {"run": rd.name, "t_min_C": t_min, "intake_and_return_height_m": S.INTAKE_HEIGHT,
           "intake_depth_m": S.INTAKE_DEPTH, "glm_exit": code, "glm_seconds": round(secs)}
    nc = rd / "output/output.nc"
    if code != 0:
        return res
    try:
        with sg.GLMOutput(str(nc)) as g:
            n_rec, start = len(g), g.start
            idx = np.where(g.times.hour == 0)[0]
            Z, T, NS = g.read(idx)
            np.savez_compressed(rd / "daily_profiles.npz", times=g.times[idx].astype("int64"),
                                Z=Z.astype("float32"), T=T.astype("float32"), NS=NS)
        s = G.read_point_csv(rd / "output" / POINT_FILE, start, n_rec)
        RF.write_depth_series(s, S.INTAKE_DEPTH, rd / S.coupled_name(t_min))
        G.lake_summary(rd / "output/lake.csv").to_csv(rd / "lake_by_year.csv", lineterminator="\n")
    finally:
        if nc.exists():
            nc.unlink()                                               # about 5 GB
    (rd / "result.json").write_text(json.dumps(res, indent=1), newline="\n")
    return res


# ------------------------------------------------------------------------------------------------ analysis
def _series(path: Path) -> pd.Series:
    s = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")["temp_C"]
    return s[(s.index >= "1995-01-01 01:00") & (s.index <= "2020-12-31 00:00")]


def _h_le(s: pd.Series, limit: float) -> float:
    return float((s <= limit).groupby((s.index - pd.Timedelta(seconds=1)).year).sum().mean())


_H = pd.read_csv(S.HYPSOGRAPH).sort_values("H_m")
_GRID = np.linspace(0, _H.H_m.max(), 4401)
_CUM = np.r_[0, np.cumsum(np.diff(_GRID) * (np.interp(_GRID[1:], _H.H_m, _H.A_m2) + np.interp(_GRID[:-1], _H.H_m, _H.A_m2)) / 2)]


def _heat(d: Path) -> pd.DataFrame:
    """Lake heat content (J, relative to 0 degC) and the temperature of the intake layer at 00:00 of each day."""
    with np.load(d / "daily_profiles.npz") as z:
        t = pd.to_datetime(z["times"]); NS = z["NS"].astype(int).ravel(); Z = z["Z"].astype(float); TT = z["T"].astype(float)
    hc, t_in = np.empty(len(t)), np.empty(len(t))
    for i in range(len(t)):
        n = NS[i]; top = Z[i, :n]; T = TT[i, :n]
        V = np.diff(np.r_[0.0, np.interp(top, _GRID, _CUM)])
        hc[i] = RHOCP * np.sum(T * V)
        t_in[i] = T[min(int(np.searchsorted(top, S.INTAKE_HEIGHT, side="left")), n - 1)]
    return pd.DataFrame({"hc": hc, "T_intake_layer": t_in}, index=t)


def _budget(rd: Path, ref_dir: Path, outflow: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Heat deficit of the coupled run (uncoupled - coupled heat content, GWh), corrected for the water taken out
    but not yet returned: GLM writes the daily state after the withdrawal and before the return."""
    pc, pr = _heat(rd), _heat(ref_dir)
    o = pd.read_csv(outflow, parse_dates=["time"]).set_index("time")
    q, w = o["flow"].astype(float), o["heat_flux"].astype(float)
    qavg = (q.shift(1).fillna(0.0) + q) / 2.0                  # GLM averages yesterday's and today's flow
    dd = pd.DataFrame({"qavg": qavg, "w": w}).reindex((pc.index - pd.Timedelta(days=1)).normalize()).fillna(0.0)
    transit = RHOCP * dd["qavg"].to_numpy() * 86400.0 * pc["T_intake_layer"].to_numpy() / GWH
    w_day = dd["w"].to_numpy() * 86400.0 / GWH
    deficit_out = (pr["hc"].reindex(pc.index).to_numpy() - pc["hc"].to_numpy()) / GWH
    return pd.DataFrame({"deficit_out": deficit_out, "transit": transit, "deficit": deficit_out - transit + w_day,
                         "cum_extracted": np.cumsum(w_day)}, index=pc.index), w


def analyse() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, monthly, apr_rows = [], {}, []
    sr = _series(REF_RUN / S.series_name())
    lr = pd.read_csv(REF_RUN / "lake_by_year.csv", index_col=0)
    for t_min in S.T_MIN_SCENARIOS:
        rd = run_dir(t_min)
        shutil.copyfile(rd / S.coupled_name(t_min), OUT / S.coupled_name(t_min))
        sc = _series(rd / S.coupled_name(t_min))
        d = sc - sr
        monthly[tag(t_min)] = d.groupby(d.index.month).mean()
        lc = pd.read_csv(rd / "lake_by_year.csv", index_col=0)
        b, w = _budget(rd, REF_RUN, outflow_file(t_min))
        apr = b[(b.index.month == 4) & (b.index.day == 1) & (b.index.year >= 1996)]
        apr_rows += [{"run": rd.name, "year": y.year, "deficit_out_GWh": r.deficit_out, "transit_GWh": r.transit,
                      "deficit_GWh": r.deficit} for y, r in apr.iterrows()]
        inp = json.loads((input_dir(t_min) / "inputs.json").read_text())
        ext = float(w.loc["1995":"2020"].sum() * 86400 / GWH / 26)
        rows.append({"run": rd.name, "t_min_C": t_min, "intake_depth_m": S.INTAKE_DEPTH,
                     "extraction_GWh_per_a": ext,
                     "extraction_W_per_m2": ext * 1e9 / (365.25 * 24) / LAKE_AREA,
                     "max_heat_MW_hourly": inp["max_heat_MW_hourly"], "max_flow_m3s_hourly": inp["max_flow_m3s_hourly"],
                     "dT_mean_C": float(d.mean()),
                     "dT_DecMar_C": float(d[d.index.month.isin([12, 1, 2, 3])].mean()),
                     "dT_Jan_C": float(d[d.index.month == 1].mean()),
                     "dT_JunSep_C": float(d[d.index.month.isin([6, 7, 8, 9])].mean()),
                     "h_le_Tmin_uncoupled": _h_le(sr, t_min), "h_le_Tmin_coupled": _h_le(sc, t_min),
                     "ice_days_per_yr_uncoupled": float(lr.loc[1995:2020, "ice_days"].mean()),
                     "ice_days_per_yr_coupled": float(lc.loc[1995:2020, "ice_days"].mean()),
                     "level_min_diff_mm": 1000 * float(lc.level_min.min() - lr.level_min.min()),
                     "deficit_1April_median_GWh": float(apr.deficit.median()),
                     "mean_cooling_1April_K": float(apr.deficit.median() * GWH / (RHOCP * LAKE_VOLUME)),
                     "replaced_pct_end": float(100 * (1 - b.deficit.iloc[-1] / b.cum_extracted.iloc[-1]))
                     if b.cum_extracted.iloc[-1] > 0 else np.nan})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "summary.csv", index=False, float_format="%.5g", lineterminator="\n")
    pd.DataFrame(monthly).to_csv(OUT / "monthly_dT.csv", float_format="%.4f", lineterminator="\n")
    pd.DataFrame(apr_rows).to_csv(OUT / "deficit_1April_by_year.csv", index=False, float_format="%.4f",
                                  lineterminator="\n")
    return tab


def write_plain_namelist(t_min: float) -> Path:
    """The coupled run as a plain namelist with paths relative to the folder root, so it can be run directly:
    .\\glm_4.0.0\\glm.exe --nml results/heatpump/glm4_heatpump_Tmin3C.nml  (from the root; output in
    output_heatpump_Tmin3C/, needs inputs/heatpump/Tmin3C/ written by this step)."""
    t = namelist(S.ROOT, t_min).replace("out_dir = './output'", f"out_dir = './output_heatpump_{tag(t_min)}'")
    hdr = ("!-------------------------------------------------------------------------------\n"
           f"! Lake Schwerin (inner basin), GLM 4.0.0 - coupled lake-heat pump run hp_{tag(t_min)} (paper setup + heat pump)\n"
           f"! Intake = 2nd outflow, {S.INTAKE_HEIGHT:g} m above the bed ({S.INTAKE_DEPTH:g} m below the full level); "
           "return = 2nd inflow\n"
           f"! 'heatpump' at the same height; &heat_pump mode 2 (daily flow and heat of T_min = {t_min:g} degC from\n"
           f"! inputs/heatpump/{tag(t_min)}/outflow_heatpump.csv). Written by scripts/3c_run_with_heat_pump.py;\n"
           "! run from the folder root.\n"
           "!-------------------------------------------------------------------------------\n")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"glm4_heatpump_{tag(t_min)}.nml"
    out.write_text(hdr + t[t.index("&glm_setup"):], newline="\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=len(S.T_MIN_SCENARIOS))
    ap.add_argument("--no-run", action="store_true", help="only rebuild the results from existing runs")
    a = ap.parse_args()
    if not (REF_RUN / S.series_name()).exists():
        sys.exit(f"{REF_RUN / S.series_name()} not found: run step 3a first")
    if not a.no_run:
        for t_min in S.T_MIN_SCENARIOS:
            print("inputs:", json.dumps(make_inputs(t_min)), flush=True)
        with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(S.T_MIN_SCENARIOS)))) as ex:
            res = list(ex.map(run, S.T_MIN_SCENARIOS))
        print(json.dumps(res, indent=1), flush=True)
        if any(r["glm_exit"] != 0 for r in res):
            sys.exit("GLM failed, see runs/heatpump/*/glm_stdout.txt")
    tab = analyse()
    pd.set_option("display.width", 200)
    print(tab.round(3).T.to_string(header=False))
    for t_min in S.T_MIN_SCENARIOS:
        print("plain namelist with the heat-pump module:", write_plain_namelist(t_min).relative_to(S.ROOT).as_posix())


if __name__ == "__main__":
    main()
