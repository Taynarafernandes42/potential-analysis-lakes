#!/usr/bin/env python3
"""
Calibration with glmtools (steps 2a-2c).

"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as S  # noqa: E402
import glm_setup as G  # noqa: E402

CASE = S.RUNS / "calibration" / "case"
OUT = S.RESULTS / "calibration"


def prepare() -> None:
    if not S.OBS.exists():
        sys.exit(f"{S.OBS} not found: the calibration needs observed profiles (Lake Schwerin: LUNG, on request)")
    CASE.mkdir(parents=True, exist_ok=True)
    (CASE / "output").mkdir(exist_ok=True)
    t = G.apply_params(G.final_namelist(CASE, S.CALIB_START, S.CALIB_STOP, S.CALIB_NSAVE, init="observed_2016"),
                       S.CALIB_X0)
    (CASE / "glm4.nml").write_text(t, newline="\n")
    o = pd.read_csv(S.OBS)
    pd.DataFrame({"datetime": pd.to_datetime(o["date"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d %H:%M:%S"),
                  "depth": o["depth"], "temp": o["Water_temperature"]}).to_csv(
        CASE / "observed.txt", index=False, lineterminator="\n")       # LUNG data: never publish
    print("case written to", CASE)


def collect() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CASE / "best_parameters.csv", OUT / "best_parameters.csv")
    shutil.copyfile(CASE / "evaluations.csv", OUT / "evaluations.csv")
    b = pd.read_csv(OUT / "best_parameters.csv").iloc[0]
    print("best set:", {k: float(b[k]) for k in S.CALIB_PARAMS}, "RMSE", float(b["RMSE"]))
    print("settings.CALIBRATED (paper):", S.CALIBRATED)
    print("use your own set with:  python scripts/3a_run_without_heat_pump.py --from-calibration")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "collect"])
    {"prepare": prepare, "collect": collect}[ap.parse_args().step]()
