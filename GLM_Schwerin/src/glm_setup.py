"""
Builds the GLM namelists, runs GLM and reads its output.

"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import settings as S

INERT_SETUP_KEYS = ["Kw", "coef_mix_conv", "coef_wind_stir", "coef_mix_shear", "coef_mix_turb",
                    "coef_mix_KH", "coef_mix_hyp", "deep_mixing"]


# ---------------------------------------------------------------------------
# namelist editing
# ---------------------------------------------------------------------------
def nml_set(text: str, block: str, key: str, value: str) -> str:
    m = re.search(rf"(&{block}\b.*?\n)(\s*/)", text, flags=re.S | re.I)
    if not m:
        raise KeyError(f"block &{block} not found")
    body = m.group(1)
    pat = re.compile(rf"^(\s*){key}\s*=.*$", flags=re.M | re.I)
    if pat.search(body):
        body = pat.sub(lambda mm: f"{mm.group(1)}{key} = {value}", body, count=1)
    else:
        body = body + f"   {key} = {value}\n"
    return text[:m.start(1)] + body + text[m.end(1):]


def nml_drop(text: str, block: str, key: str) -> str:
    m = re.search(rf"(&{block}\b.*?\n)(\s*/)", text, flags=re.S | re.I)
    body = re.sub(rf"^\s*{key}\s*=.*\n", "", m.group(1), flags=re.M | re.I)
    return text[:m.start(1)] + body + text[m.end(1):]


def nml_get(text: str, block: str, key: str) -> str:
    m = re.search(rf"&{block}\b(.*?)\n\s*/", text, flags=re.S | re.I)
    k = re.search(rf"^\s*{key}\s*=\s*(.*)$", m.group(1), flags=re.M | re.I)
    return k.group(1).strip()


def _rel(target: Path, run_dir: Path) -> str:
    return Path(os.path.relpath(target, run_dir)).as_posix()


def final_namelist(run_dir: Path, start: str, stop: str, nsave: int, init: str = "observed_1994") -> str:
    """Namelist of the final setup (parameters not yet applied), with paths relative to run_dir."""
    t = S.BASE_NML.read_text().replace("\r\n", "\n")
    t = ("!-------------------------------------------------------------------------------\n"
         "! Lake Schwerin (inner basin), GLM 4.0.0\n"
         "! Written by src/glm_setup.py. cloud_mode is not used\n"
         "! (lw_type = LW_IN: incoming long-wave radiation is read from the forcing file).\n"
         "!-------------------------------------------------------------------------------\n"
         + t[t.index("&glm_setup"):])
    for k in INERT_SETUP_KEYS:
        t = nml_drop(t, "glm_setup", k)
    t = nml_set(t, "glm_setup", "sim_name", "'Schweriner See'")
    t = nml_set(t, "glm_setup", "max_layers", "200")
    t = nml_set(t, "time", "start", f"'{start}'")
    t = nml_set(t, "time", "stop", f"'{stop}'")
    t = nml_set(t, "time", "timezone", "0.0")
    t = nml_set(t, "output", "out_dir", "'./output'")
    t = nml_set(t, "output", "nsave", str(nsave))
    t = nml_set(t, "output", "csv_point_nlevs", "2")
    t = nml_set(t, "output", "csv_point_at", "35.0, 13.5")
    t = nml_set(t, "output", "csv_point_frombot", ".true., .false.")
    t = nml_set(t, "output", "csv_point_nvars", "1")
    t = nml_set(t, "output", "csv_point_vars", "'temp'")
    t = nml_set(t, "meteorology", "lw_type", "'LW_IN'")
    t = nml_set(t, "meteorology", "meteo_fl", f"'{_rel(S.FORCING, run_dir)}'")
    t = nml_set(t, "inflow", "inflow_fl", f"'{_rel(S.INFLOW, run_dir)}'")
    t = nml_set(t, "outflow", "outflow_fl", f"'{_rel(S.OUTFLOW, run_dir)}'")
    t = nml_set(t, "init_profiles", "lake_depth", "51.0")   # whole-lake value; inner_geometry() sets 44.0
    if init == "observed_2016":          # profile observed on 18 Apr 2016 (start of the calibration)
        g = S.INIT_2016_NML.read_text()
        for k in ("num_depths", "the_depths", "the_temps"):
            t = nml_set(t, "init_profiles", k, nml_get(g, "init_profiles", k))
    nd = int(nml_get(t, "init_profiles", "num_depths"))
    t = nml_set(t, "init_profiles", "the_sals", ", ".join(["0.01"] * nd))
    return inner_geometry(t)


# ---------------------------------------------------------------------------
# inner-basin geometry
# ---------------------------------------------------------------------------
LAKE_NAME = "Schweriner Innensee"
OUTLET_BELOW_CREST = 3.0      # m below the top of the hypsograph
POINT_FROM_BED = 28.0         # m above the bed (replaced by settings.POINT_DEPTHS below)


def hypsograph():
    h = pd.read_csv(S.HYPSOGRAPH).sort_values("H_m")
    return h["H_m"].to_numpy(float), h["A_m2"].to_numpy(float)


def _arr(vals, fmt) -> str:
    rows = [", ".join(fmt(v) for v in vals[i:i + 10]) for i in range(0, len(vals), 10)]
    return ",\n       ".join(rows)


def set_morphometry(t: str, H, A, bsn_len: float, bsn_wid: float) -> str:
    """Replace H, A, bsn_len, bsn_wid, bsn_vals of &morphometry (other keys kept)."""
    m = re.search(r"&morphometry\b.*?\n\s*/", t, flags=re.S | re.I)
    lines = m.group(0).split("\n")
    keep, in_arr = [], False
    for ln in lines[1:-1]:
        s = ln.strip()
        if re.match(r"^(H|A)\s*=", s, flags=re.I):
            in_arr = True
            continue
        if in_arr and re.fullmatch(r"[0-9eE.+\-,\s]*", s):
            continue
        in_arr = False
        if re.match(r"^(bsn_len|bsn_wid|bsn_vals)\s*=", s, flags=re.I):
            continue
        keep.append(ln)
    new = (["&morphometry"] + keep +
           [f"   bsn_len = {bsn_len:.0f}", f"   bsn_wid = {bsn_wid:.0f}", f"   bsn_vals = {len(H)}",
            "   H = " + _arr(H, lambda v: f"{v:.2f}"), "   A = " + _arr(A, lambda v: f"{v:.0f}"), "/"])
    return t[:m.start()] + "\n".join(new) + t[m.end():]


def fit_init(t: str, lake_depth: float) -> str:
    """Initial water level = top of the hypsograph; drop initial depths below the bed."""
    t = nml_set(t, "init_profiles", "lake_depth", f"{lake_depth:.1f}")
    d = [float(x) for x in nml_get(t, "init_profiles", "the_depths").split(",") if x.strip()]
    T = [x.strip() for x in nml_get(t, "init_profiles", "the_temps").split(",") if x.strip()]
    keep = [i for i, x in enumerate(d) if x <= lake_depth]
    if len(keep) == len(d):
        return t
    t = nml_set(t, "init_profiles", "num_depths", str(len(keep)))
    t = nml_set(t, "init_profiles", "the_depths", ", ".join(f"{d[i]:.1f}" for i in keep))
    t = nml_set(t, "init_profiles", "the_temps", ", ".join(T[i] for i in keep))
    t = nml_set(t, "init_profiles", "the_sals", ", ".join(["0.01"] * len(keep)))
    return t


def inner_geometry(t: str) -> str:
    import json
    info = json.loads(S.HYPSOGRAPH_INFO.read_text())
    H, A = hypsograph()
    top = float(H.max())
    t = set_morphometry(t, H, A, float(info["bsn_len_m"]), float(info["bsn_wid_m"]))
    t = nml_set(t, "morphometry", "lake_name", f"'{LAKE_NAME}'")
    t = nml_set(t, "glm_setup", "sim_name", f"'{LAKE_NAME}'")
    t = fit_init(t, top)
    t = nml_set(t, "outflow", "outl_elvs", f"{top - OUTLET_BELOW_CREST:.1f}")
    t = nml_set(t, "output", "csv_point_at", f"{POINT_FROM_BED:.1f}, 13.5")
    # point outputs (depth below the surface)
    t = nml_set(t, "output", "csv_point_nlevs", str(len(S.POINT_DEPTHS)))
    t = nml_set(t, "output", "csv_point_at", ", ".join(f"{d:.1f}" for d in S.POINT_DEPTHS))
    t = nml_set(t, "output", "csv_point_frombot", ", ".join([".false."] * len(S.POINT_DEPTHS)))
    return t


def apply_params(t: str, vals: dict) -> str:
    """Set the calibrated parameters (settings.CALIB_PARAMS, in this order) with '%.10g'."""
    for name in S.CALIB_PARAMS:
        t = nml_set(t, S.CALIB_BLOCK[name], name, f"{vals[name]:.10g}")
    return t


# Lake Schwerin only, for another lake, set RUN_BLOCKS = "" or values for that lake.
RUN_BLOCKS = """
&snowice
   avg_surf_temp_thres = 0.5
/

&sediment
   benthic_mode = 1
   n_zones = 1
   zone_heights = 44.0
   sed_heat_Ksoil = 2.5
   sed_temp_depth = 0.5
   sed_temp_mean = 8.0
   sed_temp_amplitude = 3.0
   sed_temp_peak_doy = 250
/
"""


def paper_namelist(run_dir: Path, start: str, stop: str, nsave: int, init: str = "observed_1994") -> str:
    """Namelist of the model runs: the template with the inner-basin geometry, the parameters of settings.CALIBRATED
    and RUN_BLOCKS."""
    t = apply_params(final_namelist(run_dir, start, stop, nsave, init=init), S.CALIBRATED)
    return t.rstrip() + "\n" + RUN_BLOCKS


# ---------------------------------------------------------------------------
# running GLM
# ---------------------------------------------------------------------------
def run_glm(run_dir: Path, namelist: str) -> tuple[int, float]:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "output").mkdir(parents=True)
    (run_dir / "glm4.nml").write_text(namelist, newline="\n")
    t0 = time.time()
    with open(run_dir / "glm_stdout.txt", "w") as fo:
        p = subprocess.run([S.GLM_EXE, "--nml", "glm4.nml"], cwd=run_dir, stdout=fo, stderr=subprocess.STDOUT)
    return p.returncode, time.time() - t0


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
def read_point_csv(path: Path, start: pd.Timestamp, n_expected: int) -> pd.Series:
    """GLM point output -> hourly series. GLM labels the 00:00 record 'previous day 25:00', so the
    stamps are rebuilt as start + (i+1) h and checked against the record count of output.nc."""
    df = pd.read_csv(path, skipinitialspace=True)
    if len(df) != n_expected:
        raise RuntimeError(f"{path.name}: {len(df)} rows, output.nc has {n_expected} records")
    idx = start + pd.to_timedelta(np.arange(1, len(df) + 1), unit="h")
    return pd.Series(df["temp"].to_numpy(dtype=float), index=idx, name="temp_C")


def write_series(s: pd.Series, path: Path, end: str = "2020-12-31 00:00:00") -> None:
    """Case-study format of the parent repository: datetime,depth_m,temp_C (hourly, UTC)."""
    s = s[s.index <= pd.Timestamp(end)]
    pd.DataFrame({"datetime": s.index.strftime("%Y-%m-%d %H:%M:%S"), "depth_m": 13.5,
                  "temp_C": s.to_numpy()}).to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def series_stats(s: pd.Series, limit: float = 3.0) -> dict:
    """Mean, minimum and hours <= limit (degC) per year of an hourly series, 1995-2020."""
    s = s[(s.index >= "1995-01-01 01:00") & (s.index <= "2020-12-31 00:00")]
    yr = (s.index - pd.Timedelta(seconds=1)).year
    below = (s <= limit).groupby(yr).sum()
    return {"T_mean": float(s.mean()), "T_min": float(s.min()),
            f"hours_le{limit:g}_per_yr": float(below.mean()), f"years_with_le{limit:g}": int((below > 0).sum())}


def lake_summary(lake_csv: Path) -> pd.DataFrame:
    d = pd.read_csv(lake_csv, skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    ts = d["time"].astype(str).str.strip()
    d["t"] = pd.to_datetime(ts.str.slice(0, 10)) + pd.to_timedelta(ts.str.slice(11, 13).astype(int), unit="h")
    d["year"] = (d["t"] - pd.Timedelta(seconds=1)).dt.year
    d["ice"] = (d.get("Blue Ice Thickness", 0) + d.get("White Ice Thickness", 0)) > 0
    g = d.groupby("year")
    return pd.DataFrame({"level_min": g["Lake Level"].min(), "level_max": g["Lake Level"].max(),
                         "rain_Mm3": g["Rain"].sum() / 1e6, "evap_Mm3": g["Evaporation"].sum() / 1e6,
                         "overflow_Mm3": g["Overflow Vol"].sum() / 1e6, "ice_days": g["ice"].sum()})
