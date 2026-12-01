#!/usr/bin/env python3
"""
GLM run 1994-2020 without the heat pump (step 3a):
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as S  # noqa: E402
import glm_setup as G  # noqa: E402
import score_glm as sg  # noqa: E402

OUT = S.RESULTS / "final"


def write_depth_series(s: pd.Series, depth: float, path: Path, end: str = "2020-12-31 00:00:00") -> None:
    s = s[s.index <= pd.Timestamp(end)]
    pd.DataFrame({"datetime": s.index.strftime("%Y-%m-%d %H:%M:%S"), "depth_m": depth,
                  "temp_C": s.to_numpy()}).to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def longrun(name: str = "final") -> dict:
    rd = S.RUNS / "final" / name
    t = G.paper_namelist(rd, S.LONGRUN_START, S.LONGRUN_STOP, 1, init="observed_1994")
    code, secs = G.run_glm(rd, t)
    res = {"run": name, "params": dict(S.CALIBRATED), "glm_exit": code, "glm_seconds": round(secs)}
    if code != 0:
        return res
    nc = rd / "output/output.nc"
    try:
        with sg.GLMOutput(str(nc)) as g:
            n_rec, start = len(g), g.start
            res["glm_history"] = g.history
            idx = np.where(g.times.hour == 0)[0]
            Z, T, NS = g.read(idx)
            np.savez_compressed(rd / "daily_profiles.npz", times=g.times[idx].astype("int64"),
                                Z=Z.astype("float32"), T=T.astype("float32"), NS=NS)
        # the intake series, the depth series and the lake summary need no observations
        s13 = G.read_point_csv(rd / "output/WaterTemp13.csv", start, n_rec)
        G.write_series(s13, rd / "schwerin_temperature_13.5m_hourly.csv")
        res["series_13p5"] = G.series_stats(s13)
        (rd / "depths").mkdir(exist_ok=True)
        for d in S.POINT_DEPTHS:
            s = G.read_point_csv(rd / f"output/WaterTemp{int(d)}.csv", start, n_rec)
            write_depth_series(s, d, rd / "depths" / f"T_{d:04.1f}m.csv")
            if d == S.INTAKE_DEPTH:                       # the intake series (16.5 m)
                write_depth_series(s, d, rd / S.series_name())
                res["series_intake"] = {k: v for t_min in S.T_MIN_SCENARIOS
                                        for k, v in G.series_stats(s, limit=t_min).items()}
        lk = G.lake_summary(rd / "output/lake.csv")
        lk.to_csv(rd / "lake_by_year.csv", lineterminator="\n")
        res["ice_days_1995_2020"] = int(lk.loc[1995:2020, "ice_days"].sum())
        # skill scores need the observed profiles (settings.OBS; Lake Schwerin: LUNG data, on request)
        if S.OBS.exists():
            for label, kw in {"ref": dict(method="midpoint", time_match="midnight")}.items():
                sr = sg.score(str(nc), str(S.OBS), periods=S.EVAL_PERIODS, **kw)
                sr.metrics.to_csv(rd / f"metrics_{label}.csv", index=False, float_format="%.10g",
                                  lineterminator="\n")
                if label == "ref":   # contains the observations (Lake Schwerin: LUNG data, do not publish)
                    sr.pairs.to_csv(rd / "pairs_ref.csv", index=False, float_format="%.10g",
                                    lineterminator="\n")
                m = sr.metrics[sr.metrics.subset == "all"].set_index("period")
                res[f"{label}_rmse"] = m["rmse"].round(4).to_dict()
                res[f"{label}_bias"] = m["bias"].round(4).to_dict()
        else:
            res["scored"] = f"no - {S.OBS.name} not found (LUNG data, on request)"
    finally:
        if nc.exists():
            nc.unlink()                                           # about 5 GB
    (rd / "result.json").write_text(json.dumps(res, indent=1, default=str), newline="\n")
    return res


def calibrated_from_results() -> dict:
    b = pd.read_csv(S.RESULTS / "calibration" / "best_parameters.csv").iloc[0]
    return {k: float(b[k]) for k in S.CALIB_PARAMS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-calibration", action="store_true",
                    help="use results/calibration/best_parameters.csv instead of settings.CALIBRATED")
    a = ap.parse_args()
    if a.from_calibration:
        S.CALIBRATED.update(calibrated_from_results())
    result = longrun("final")
    if result["glm_exit"] != 0:
        sys.exit("GLM failed, see runs/final/final/glm_stdout.txt")
    OUT.mkdir(parents=True, exist_ok=True)
    fin = S.RUNS / "final" / "final"
    for f in (S.series_name(), "schwerin_temperature_13.5m_hourly.csv", "metrics_ref.csv",
              "pairs_ref.csv", "daily_profiles.npz", "lake_by_year.csv", "result.json"):
        if (fin / f).exists():
            shutil.copyfile(fin / f, OUT / (f if f != "result.json" else "summary.json"))
    if (fin / "depths").exists():
        shutil.copytree(fin / "depths", OUT / "depths", dirs_exist_ok=True)
    # the same run as a plain namelist (paths relative to the folder root; run from the root)
    t = G.paper_namelist(S.ROOT, S.LONGRUN_START, S.LONGRUN_STOP, 1, init="observed_1994")
    (OUT / "glm4.nml").write_text(t, newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "params"}, indent=1, default=str))


if __name__ == "__main__":
    main()
