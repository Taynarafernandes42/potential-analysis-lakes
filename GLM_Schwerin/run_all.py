#!/usr/bin/env python3
"""Run the steps in scripts/ in order, from this folder.

  python run_all.py                 all steps of the paper (10-20 min)
  python run_all.py --calibrate     also the calibration first (steps 2a-2c; R with glmtools and the observations)
  python run_all.py --only 3a 4a    only these steps;  --from 3c  from this step on

The output of each step goes to results/logs/.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P = ROOT / "scripts"
LOGS = ROOT / "results" / "logs"


def steps(a) -> list[tuple[str, str, list[str], str]]:
    """(id, script, arguments, description) in the order of the steps."""
    cal = ["--from-calibration"] if a.calibrate else []
    s = [("1", "1_build_forcing.py", [], "forcing from DWD 4625 and ERA5")]
    if a.calibrate:
        s += [("2a", "2a_prepare_calibration.py", [], "calibration case 2016-2019"),
              ("2b", "2b_calibrate_glmtools.R", [], "calibration with glmtools (R, CMA-ES)"),
              ("2c", "2c_collect_calibration.py", [], "collect the calibrated parameters")]
    s += [("3a", "3a_run_without_heat_pump.py", cal, "GLM 1994-2020 without heat pump"),
          ("3b", "3b_case_study_without_heat_pump.py", [], "case study pass 1: heat flux (T_min 3, 2 degC)"),
          ("3c", "3c_run_with_heat_pump.py", [], "coupled GLM runs, heat pump at 16.5 m (T_min 3, 2)"),
          ("3d", "3d_case_study_with_heat_pump.py", [], "case study final pass (results of the paper)"),
          ("4a", "4a_figures_S1_S2.py", [], "Figures S1 (forcing) and S2 (validation)"),
          ("4b", "4b_temperature_contour.py", [], "temperature contour map 1994-2020"),
          ("4c", "4c_temperature_with_heat_pump.py", ["--tmin", "3"],
           "16.5 m without and with the heat pump (T_min 3)"),
          ("4d", "4d_heat_pump_one_year.py", ["--year", "2017", "--tmin", "3"],
           "16.5 m with - without the heat pump, 2017 (T_min 3)")]
    return s


def rscript() -> str:
    found = [os.environ.get("RSCRIPT"), shutil.which("Rscript")]
    found += sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"), reverse=True)   # Windows default
    for c in found:
        if c and (Path(c).exists() or shutil.which(c)):
            return c
    sys.exit("Rscript not found: set RSCRIPT to the Rscript executable")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--only", nargs="+", metavar="STEP")
    ap.add_argument("--from", dest="start", metavar="STEP")
    a = ap.parse_args()

    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    env.setdefault("GLM_EXEC", str(ROOT / "glm_4.0.0" / "glm.exe"))
    todo = steps(a)
    if a.only:
        todo = [s for s in todo if s[0] in a.only]
    if a.start:
        ids = [s[0] for s in todo]
        if a.start not in ids:
            sys.exit(f"--from {a.start}: not one of {ids}")
        todo = todo[ids.index(a.start):]

    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"Lake Schwerin - {len(todo)} steps; GLM: {env['GLM_EXEC']}; logs in {LOGS.relative_to(ROOT)}\n")
    report, t_all = [], time.time()
    for sid, script, args, desc in todo:
        path = P / script
        cmd = ([rscript(), str(path)] if path.suffix == ".R" else [sys.executable, str(path)]) + args
        print(f"[{sid}] {desc} ...", flush=True)
        t0 = time.time()
        with open(LOGS / f"{sid}_{path.stem}.log", "w", encoding="utf-8") as log:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        minutes = (time.time() - t0) / 60
        status = "ok" if rc == 0 else "FAILED"
        report.append((sid, desc, minutes, status))
        print(f"[{sid}] {status} ({minutes:.1f} min)", flush=True)
        if rc != 0:
            print(f"\nStopped: see {(LOGS / f'{sid}_{path.stem}.log').relative_to(ROOT)}")
            break
    print(f"\n{'step':5s} {'status':10s} {'min':>6s}  description")
    for sid, desc, minutes, status in report:
        print(f"{sid:5s} {status:10s} {minutes:6.1f}  {desc}")
    print(f"total {(time.time() - t_all) / 60:.1f} min")
    ok = all(r[3] == "ok" for r in report) and len(report) == len(todo)
    print("\nMain results: results/case_study/scenario_comparison.csv (case study), results/heatpump/summary.csv"
          "\n(coupled runs), results/final/ (GLM without heat pump, skill), results/figures/"
          if ok else "\nNot all steps succeeded.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
