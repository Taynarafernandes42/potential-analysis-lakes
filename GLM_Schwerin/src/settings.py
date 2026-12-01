"""
Settings of the Lake Schwerin model runs: paths, model setup, heat pump and case study.

"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                    # the GLM_Schwerin folder

# --- inputs ------------------------------------------------------------------------------
INPUTS = ROOT / "inputs"
RAW = INPUTS / "raw"
METEO_RAW = RAW / "meteo"
DWD_GLM = METEO_RAW / "dwd_04625_submission_glm_units.csv"   # DWD 4625, hourly, UTC, GLM units (rain in mm/h)
DWD_UTC = METEO_RAW / "dwd_04625_hourly.csv"                 # DWD 4625 via wetterdienst (flags missing precipitation)
ERA5_DIR = METEO_RAW / "era5"                                # ERA5 ssrd/strd, grid cell 53.75 N 11.50 E, 1995-2023
OBS = ROOT / "observations" / "Temp.csv"                     # observed profiles (Lake Schwerin: LUNG M-V, on request)
# columns date (mm/dd/yyyy), depth (m below the surface), Water_temperature (degC); one row per measurement

BATHY = RAW / "bathymetry" / "sg_tf_dl.gpkg"                 # LUNG M-V depth contours (on request; not in this folder)

# --- generated -----------------------------------------------------------------------------
PROCESSED = INPUTS                                           # model inputs (forcing, flows, hypsograph, heat pump)
HYPSOGRAPH = PROCESSED / "hypsograph_innensee.csv"           # preprocessing/build_hypsograph.py
HYPSOGRAPH_INFO = PROCESSED / "hypsograph_innensee.json"     # surface, volume, bsn_len_m, bsn_wid_m
FORCING = PROCESSED / "met_final.csv"
INFLOW = PROCESSED / "inflow.csv"
OUTFLOW = PROCESSED / "outflow.csv"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"                                          # GLM run directories (large)

# --- namelist templates -------------------------------------------------------------------------
TEMPLATES = ROOT / "templates"
BASE_NML = TEMPLATES / "glm4_template.nml"                    # template of all runs (initial profile of 5 May 1994)
INIT_2016_NML = TEMPLATES / "glm4_heat_pump.nml"              # only its initial profile (18 Apr 2016) is used,
                                                             # for the calibration

# --- executables -------------------------------------------------------------------------------
GLM_EXE = os.environ.get("GLM_EXEC", str(ROOT / "glm_4.0.0" / "glm.exe"))
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")

# --- heat pump and case study ---------------------------------------------------------------------
FULL_LEVEL = 44.0                                             # m above the bed (top of the inner-basin hypsograph)
INTAKE_DEPTH = 16.5                                           # m below the full level: intake and return
INTAKE_HEIGHT = FULL_LEVEL - INTAKE_DEPTH                     # 27.5 m above the bed (GLM heights)
T_MIN_SCENARIOS = (3.0, 2.0)                                  # degC, minimum lake temperature for extraction
# case study: schwerin_case_study.py of the repository, never changed (run in a copy, src/case_study.py)
CASE_REPO = Path(os.environ.get("CASE_REPO", ROOT.parent)).resolve()   # repository root (this folder is in it)
CASE_SCRIPT = "schwerin_case_study.py"
CASE_PYTHON = os.environ.get("CASE_PYTHON", sys.executable)   # needs geopandas, demandlib, holidays, ...


def series_name(depth: float = INTAKE_DEPTH) -> str:
    """Series without the heat pump; the name schwerin_case_study.py reads from Data/Raw/."""
    return f"schwerin_temperature_{depth:g}m_hourly.csv"


def coupled_name(t_min: float, depth: float = INTAKE_DEPTH) -> str:
    """Coupled series (heat pump on, heat flux of T_min); the name schwerin_case_study.py reads from Data/Raw/."""
    return f"schwerin_temperature_{depth:g}m_hourly_heat_pump_coupled_Tmin{t_min:g}C.csv"


def content_sha256(path) -> str:
    """SHA-256 of a text file with CRLF normalised to LF."""
    import hashlib
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()

# --- calibration ----------------------------------------------------------------------------------------
# Step 2b (2b_calibrate_glmtools.R)
CALIB_PARAMS = ["wind_factor", "lw_factor", "coef_mix_hyp", "Kw"]
CALIB_BLOCK = {"wind_factor": "meteorology", "lw_factor": "meteorology", "coef_mix_hyp": "mixing", "Kw": "light"}
CALIB_X0 = {"wind_factor": 1.0, "lw_factor": 1.0, "coef_mix_hyp": 0.4, "Kw": 0.8}
CALIB_BOUNDS = {"wind_factor": (0.3, 1.7), "lw_factor": (0.3, 1.7), "coef_mix_hyp": (0.12, 0.68),
                "Kw": (0.01, 2.0)}       # start value x 0.3 .. x 1.7, Kw 0.01-2.0
CALIB_START, CALIB_STOP = "2016-04-18 00:00:00", "2019-12-31 23:00:00"
CALIB_NSAVE = 12                                             # output at 00:00 and 12:00

# The paper's set (results/calibration/best_parameters.csv in the data archive; NRMSE 0.0518), with lw_factor
# 1.00 instead of the calibrated 0.982 (ERA5 long-wave radiation unscaled). Namelists use '%.10g'.
CALIBRATED = {"wind_factor": 0.939704758647397, "lw_factor": 1.00,
              "coef_mix_hyp": 0.55173851659877, "Kw": 0.263416858379346}

# --- point output (hourly temperature of the layer containing each depth below the moving surface) ----
# 16.5 m = intake and return (GLM file WaterTemp16.csv: GLM names the files by the integer part of the depth);
# 13.5 m was the intake depth of an earlier version of the case study. Point outputs do not change the simulation.
POINT_DEPTHS = [5.0, 10.0, 13.5, 16.5, 20.0, 25.0, 30.0, 35.0, 40.0]

# --- periods (inclusive dates) -----------------------------------------------------------------
EVAL_PERIODS = [("calibration", "2016-04-19", "2019-12-31"), ("validation", "2020-01-01", "2021-03-31"),
                ("independent_1995_2015", "1995-01-01", "2015-12-31"), ("pooled_2016_2021", "2016-04-19", "2021-03-31")]
LONGRUN_START, LONGRUN_STOP = "1994-05-05 00:00:00", "2020-12-31 00:00:00"
