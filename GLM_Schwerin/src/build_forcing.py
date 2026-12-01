#!/usr/bin/env python3
"""
Hourly GLM forcing (inputs/met_final.csv) and the inflow and outflow files.

Inputs in inputs/raw/meteo/:
  dwd_04625_submission_glm_units.csv  DWD station 4625, hourly, UTC, in GLM units: the download of
                                      preprocessing/download_dwd.R
  dwd_04625_hourly.csv                the same station, downloaded with the Python package wetterdienst 0.129
                                      (29 Jul 2026); only used to find the hours without rain data
  era5/era5_solar_YYYY.nc             ERA5 solar and thermal radiation 1995-2023 (preprocessing/download_era5.py)

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as S  # noqa: E402


def load_era5() -> pd.DataFrame:
    parts = []
    for f in sorted(S.ERA5_DIR.glob("era5_solar_[0-9][0-9][0-9][0-9].nc")):
        with Dataset(f) as ds:
            t = pd.to_datetime(np.asarray(ds.variables["valid_time"][:]).astype("int64"), unit="s")
            parts.append(pd.DataFrame({
                "ShortWave": np.asarray(ds.variables["ssrd"][:, 0, 0], dtype=float) / 3600.0,
                "LongWave": np.asarray(ds.variables["strd"][:, 0, 0], dtype=float) / 3600.0}, index=t))
    if not parts:
        sys.exit(f"No ERA5 files in {S.ERA5_DIR}")
    era5 = pd.concat(parts).sort_index()
    era5 = era5[~era5.index.duplicated()]
    era5.index = era5.index - pd.Timedelta(hours=1)
    era5["ShortWave"] = era5["ShortWave"].clip(lower=0.0)
    return era5


def _spans(idx: pd.DatetimeIndex) -> list:
    if len(idx) == 0:
        return []
    step_s = np.diff(idx.values).astype("timedelta64[s]").astype(np.int64)
    brk = step_s != 3600
    starts = np.r_[0, np.where(brk)[0] + 1]
    ends = np.r_[np.where(brk)[0], len(idx) - 1]
    return sorted([(str(idx[a]), str(idx[b]), int(b - a + 1)) for a, b in zip(starts, ends)], key=lambda x: -x[2])


def build() -> dict:
    S.PROCESSED.mkdir(parents=True, exist_ok=True)
    met = pd.read_csv(S.DWD_GLM, parse_dates=["time"]).set_index("time")
    info = {"base": S.DWD_GLM.name, "rows": len(met), "first": str(met.index[0]), "last": str(met.index[-1])}
    # precipitation: which hours have no DWD value?
    dwd = pd.read_csv(S.DWD_UTC)
    dwd.index = pd.DatetimeIndex(pd.to_datetime(dwd.pop("datetime_utc"), utc=True)).tz_localize(None)
    dwd = dwd[~dwd.index.duplicated()].sort_index()
    p = dwd["precipitation_height"].reindex(met.index)
    ok = p.notna()
    match = float(np.isclose(p[ok].to_numpy(), met.loc[ok, "Rain"].to_numpy(), atol=1e-6).mean())
    if match < 0.999:
        sys.exit(f"precipitation of {S.DWD_GLM.name} does not match {S.DWD_UTC.name} ({match:.4f})")
    missing = p.isna() | (met.index < dwd.index[0])
    rain = met["Rain"].copy()
    valid = rain[~missing]
    clim = valid.groupby([valid.index.month, valid.index.day, valid.index.hour]).mean()
    keys = pd.MultiIndex.from_arrays([met.index[missing].month, met.index[missing].day, met.index[missing].hour])
    rain.loc[missing] = clim.reindex(keys).to_numpy()
    if rain.isna().any():
        mh = valid.groupby([valid.index.month, valid.index.hour]).mean()
        r = rain[rain.isna()]
        rain.loc[r.index] = mh.reindex(pd.MultiIndex.from_arrays([r.index.month, r.index.hour])).to_numpy()
    info.update(rain_match_share=round(match, 6), rain_filled_hours=int(missing.sum()),
                rain_filled_spans=_spans(met.index[missing])[:12])
    met["Rain"] = rain * 24.0 / 1000.0
    # radiation from ERA5
    era5 = load_era5()
    climr = era5.groupby([era5.index.month, era5.index.day, era5.index.hour]).mean()
    for col in ("ShortWave", "LongWave"):
        s = era5[col].reindex(met.index)
        miss = s.isna()
        k = pd.MultiIndex.from_arrays([met.index[miss].month, met.index[miss].day, met.index[miss].hour])
        s.loc[miss] = climr[col].reindex(k).to_numpy()
        info[f"{col}_era5_hours"] = int((~miss).sum())
        info[f"{col}_climatology_span"] = [str(met.index[miss][0]), str(met.index[miss][-1])] if miss.any() else None
        met[col] = s
    if met.isna().any().any():
        sys.exit("NaN left in the forcing")
    out = met.reset_index()
    out["time"] = out["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(S.FORCING, index=False, float_format="%.10g", lineterminator="\n")
    S.FORCING.with_suffix(".json").write_text(json.dumps(info, indent=1), newline="\n")
    # inflow / outflow (constant)
    days = pd.date_range("1994-05-05", "2023-12-31", freq="D").strftime("%Y-%m-%d")
    pd.DataFrame({"time": days, "flow": "1.0", "temp": "10.0", "salt": "0.01"}).to_csv(S.INFLOW, index=False, lineterminator="\n")
    pd.DataFrame({"time": days, "flow": "1.0"}).to_csv(S.OUTFLOW, index=False, lineterminator="\n")
    return info


if __name__ == "__main__":
    i = build()
    print(json.dumps({k: v for k, v in i.items() if k != "rain_filled_spans"}, indent=1))
