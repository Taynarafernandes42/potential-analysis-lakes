#!/usr/bin/env python3
"""
Skill of GLM water temperatures against observed profiles, and depth series from GLM output.

score() pairs each observation (date, depth, temperature) with the simulated temperature at that depth below the
simulated surface and gives n, RMSE, bias (model - obs), MAE, R2 and NSE per period and depth layer.
extract_depth_series() gives the temperature at a fixed depth below the surface from output.nc.

  python score_glm.py --nc output.nc --obs Temp.csv --out DIR      (-h for all options)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import netCDF4
import numpy as np
import pandas as pd

__version__ = "1.0.0"

# ----------------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------------
#: Periods of the paper (dates inclusive). The pooled period is listed last so that
#: the ``period`` label of each pair is the split period.
DEFAULT_PERIODS: list[tuple[str, str, str]] = [
    ("calibration", "2016-04-18", "2019-12-31"),
    ("validation", "2020-01-01", "2021-03-31"),
    ("independent_1995_2015", "1995-01-01", "2015-12-31"),
    ("pooled_2016-04-18_2021-03-31", "2016-04-18", "2021-03-31"),
]
#: Added by ``--periods all``.
EXTRA_PERIODS: list[tuple[str, str, str]] = [
    ("spinup_1994", "1994-01-01", "1994-12-31"),
    ("after_2021-03-31", "2021-04-01", "2023-12-31"),
]
DEFAULT_LAYERS: list[tuple[str, float, float]] = [
    ("0-5m", 0.0, 5.0),
    ("5-15m", 5.0, 15.0),
    (">15m", 15.0, math.inf),
]
#: Intake window 13.5 +- 1 m (both ends inclusive).
DEFAULT_WINDOW: tuple[str, float, float] = ("12.5-14.5m", 12.5, 14.5)

TIME_MATCH_MODES = ("midnight", "daily_mean", "nearest")
METHODS = ("midpoint", "tops", "tops_clamp", "contain")
_FILL_THRESHOLD = 1e30  # GLM/NetCDF default fill is 9.97e36


# ----------------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------------
def _pick(df: pd.DataFrame, names: Sequence[str], what: str) -> str:
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(f"no {what} column found (tried {list(names)}); columns: {list(df.columns)}")


def read_observations(path_or_df, dedupe: str = "none") -> pd.DataFrame:
    """Read observations in Temp.csv format (or a compatible table).

    Accepted columns: date | datetime | DateTime; depth | depth_m | Depth;
    Water_temperature | temp_C | temp | obs. Dates in Temp.csv are mm/dd/yyyy;
    ISO dates are accepted too.

    Returns a DataFrame with columns ``date`` (midnight Timestamp),
    ``obs_time`` (full Timestamp), ``depth`` (m below surface), ``obs`` (degC),
    in file order. Rows without depth or temperature are dropped.
    ``dedupe="mean"`` averages duplicated (date, depth) rows.
    """
    if isinstance(path_or_df, pd.DataFrame):
        df = path_or_df.copy()
    else:
        df = pd.read_csv(path_or_df)
    dcol = _pick(df, ["date", "datetime", "DateTime", "obs_time"], "date")
    zcol = _pick(df, ["depth", "depth_m", "Depth"], "depth")
    tcol = _pick(df, ["Water_temperature", "temp_C", "temp", "obs"], "temperature")
    raw = df[dcol]
    if pd.api.types.is_datetime64_any_dtype(raw):
        t = pd.to_datetime(raw)
    else:
        raw = raw.astype(str).str.strip()
        try:
            t = pd.to_datetime(raw, format="%m/%d/%Y")
        except (ValueError, TypeError):
            t = pd.to_datetime(raw, format="ISO8601")
    t = pd.to_datetime(t).dt.as_unit("ns")
    out = pd.DataFrame({
        "date": t.dt.normalize(),
        "obs_time": t,
        "depth": pd.to_numeric(df[zcol], errors="coerce").astype(float),
        "obs": pd.to_numeric(df[tcol], errors="coerce").astype(float),
    })
    out = out.dropna(subset=["date", "depth", "obs"]).reset_index(drop=True)
    if dedupe == "mean":
        out = (out.groupby(["date", "depth"], as_index=False, sort=False)
               .agg(obs_time=("obs_time", "first"), obs=("obs", "mean")))
        out = out[["date", "obs_time", "depth", "obs"]]
    elif dedupe != "none":
        raise ValueError("dedupe must be 'none' or 'mean'")
    return out


# ----------------------------------------------------------------------------
# GLM output
# ----------------------------------------------------------------------------
class GLMOutput:
    """Lazy reader for a GLM ``output.nc`` (daily or hourly records).

    Reads ``time`` and ``NS`` at open; ``z`` and ``temp`` only for the records
    and the active layers that are asked for.
    """

    def __init__(self, path: str):
        self.path = str(path)
        self.ds = netCDF4.Dataset(self.path, "r")
        self.ds.set_auto_mask(False)
        tv = self.ds.variables["time"]
        units = tv.units.strip()
        unit_word, _, ref = units.partition(" since ")
        unit_word = unit_word.strip().lower()
        scale = {"hours": 3600.0, "hour": 3600.0, "days": 86400.0, "day": 86400.0,
                 "seconds": 1.0, "second": 1.0, "minutes": 60.0, "minute": 60.0}[unit_word]
        self.origin = pd.Timestamp(ref.strip())
        secs = np.round(np.asarray(tv[:], dtype=float) * scale).astype("int64")
        self.times = pd.DatetimeIndex(self.origin + pd.to_timedelta(secs, unit="s")).as_unit("ns")
        self.NS = np.asarray(self.ds.variables["NS"][:]).astype(int).ravel()
        self._z = self.ds.variables["z"]
        self._t = self.ds.variables["temp"]
        self.history = str(getattr(self.ds, "history", ""))
        self.start_time = str(getattr(self.ds, "start_time", str(self.origin)))
        self.time_units = units
        if len(self.times) > 1:
            self.step_seconds = float(np.median(np.diff(self.times.asi8)) / 1e9)
        else:
            self.step_seconds = float("nan")

    # -- context manager ---------------------------------------------------
    def close(self):
        try:
            self.ds.close()
        except Exception:  # pragma: no cover
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __len__(self):
        return len(self.times)

    @property
    def start(self) -> pd.Timestamp:
        """Start time of the run (time origin)."""
        return self.origin

    # -- reading -----------------------------------------------------------
    def _slab(self, var, rec, nlay):
        if var.ndim == 4:
            a = var[rec, :nlay, 0, 0]
        elif var.ndim == 2:
            a = var[rec, :nlay]
        else:  # pragma: no cover
            raise ValueError(f"unexpected shape {var.shape} for {var.name}")
        a = np.asarray(a, dtype=float)
        a[~np.isfinite(a) | (np.abs(a) > _FILL_THRESHOLD)] = np.nan
        return a

    def read(self, rec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Z, T, NS) for the records ``rec`` (slice or int sequence).

        Z and T have shape (n_records, max NS among them); entries at or above
        NS are NaN.
        """
        if isinstance(rec, slice):
            idx = np.arange(len(self))[rec]
            sel = rec
        else:
            idx = np.asarray(rec, dtype=int).ravel()
            if idx.size == 0:
                return np.empty((0, 0)), np.empty((0, 0)), np.empty(0, int)
            if np.any(np.diff(idx) <= 0):
                raise ValueError("record indices must be strictly increasing")
            # contiguous runs are read as slices (fast), otherwise as a list
            sel = slice(int(idx[0]), int(idx[-1]) + 1) if idx[-1] - idx[0] + 1 == idx.size else idx.tolist()
        ns = self.NS[idx]
        nlay = int(max(ns.max(), 1)) if ns.size else 1
        Z = self._slab(self._z, sel, nlay)
        T = self._slab(self._t, sel, nlay)
        if Z.ndim == 1:  # single record
            Z, T = Z[None, :], T[None, :]
        lay = np.arange(nlay)[None, :]
        inactive = lay >= ns[:, None]
        Z[inactive] = np.nan
        T[inactive] = np.nan
        return Z, T, ns


# ----------------------------------------------------------------------------
# Vertical interpolation
# ----------------------------------------------------------------------------
def interp_profile(z_top: np.ndarray, temp: np.ndarray, depths, method: str = "midpoint",
                   height_above_bottom=None) -> np.ndarray:
    """Model temperature of ONE record at the given depths below the surface.

    ``z_top``/``temp``: active layers only (bottom to top). With
    ``height_above_bottom`` the target is that fixed height above the bed
    instead (``depths`` is then ignored except for its shape).
    Returns an array like ``depths`` (NaN below the bed or above the surface).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    d = np.atleast_1d(np.asarray(depths, dtype=float))
    z = np.asarray(z_top, dtype=float)
    t = np.asarray(temp, dtype=float)
    ok = np.isfinite(z) & np.isfinite(t)
    z, t = z[ok], t[ok]
    out = np.full(d.shape, np.nan)
    if z.size == 0:
        return out
    level = z[-1]
    if height_above_bottom is not None:
        h = np.full(d.shape, float(height_above_bottom))
    else:
        h = level - d
    valid = np.isfinite(h) & (h >= 0.0) & (h <= level)
    if not valid.any():
        return out
    hv = h[valid]
    if method == "midpoint":
        zb = np.concatenate(([0.0], z[:-1]))
        mid = 0.5 * (z + zb)
        # np.interp clamps to the end values: surface layer above the top
        # mid-point, bottom layer below the bottom mid-point (inside that layer)
        out[valid] = np.interp(hv, mid, t)
    elif method == "tops":
        res = np.interp(hv, z, t)
        res[hv < z[0]] = np.nan          # deeper than the top of the bottom layer
        out[valid] = res
    elif method == "tops_clamp":
        out[valid] = np.interp(hv, z, t)  # clamps to the bottom layer
    elif method == "contain":
        k = np.searchsorted(z, hv, side="left")
        out[valid] = t[np.minimum(k, z.size - 1)]
    return out


def interp_batch(Z: np.ndarray, T: np.ndarray, NS: np.ndarray, depth: float = 13.5,
                 method: str = "midpoint", height_above_bottom=None) -> np.ndarray:
    """Vectorised version of :func:`interp_profile` for ONE target and many records.

    ``Z``, ``T``: (n, L) arrays from :meth:`GLMOutput.read` (NaN above NS).
    Returns an (n,) array. Gives the same numbers as calling
    :func:`interp_profile` record by record (checked by ``selftest``).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    n, L = Z.shape
    if n == 0:
        return np.empty(0)
    rows = np.arange(n)
    ns = np.clip(NS.astype(int), 1, L)
    level = Z[rows, ns - 1]
    if height_above_bottom is not None:
        h = np.full(n, float(height_above_bottom))
    else:
        h = level - float(depth)
    valid = np.isfinite(level) & (h >= 0.0) & (h <= level)
    out = np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "midpoint":
            Zb = np.concatenate([np.zeros((n, 1)), Z[:, :-1]], axis=1)
            M = 0.5 * (Z + Zb)                                  # NaN above NS
            k = np.sum(M <= h[:, None], axis=1)                 # mid-points at or below h
            lo = np.clip(k - 1, 0, L - 1)
            hi = np.clip(k, 0, L - 1)
            m_lo, m_hi = M[rows, lo], M[rows, hi]
            t_lo, t_hi = T[rows, lo], T[rows, hi]
            w = np.where(m_hi > m_lo, (h - m_lo) / (m_hi - m_lo), 0.0)
            val = t_lo + w * (t_hi - t_lo)
            val = np.where(k <= 0, T[:, 0], val)                # below bottom mid-point
            val = np.where(k >= ns, T[rows, ns - 1], val)       # above surface mid-point
        elif method in ("tops", "tops_clamp"):
            k = np.sum(Z <= h[:, None], axis=1)                 # tops at or below h
            lo = np.clip(k - 1, 0, L - 1)
            hi = np.clip(k, 0, L - 1)
            z_lo, z_hi = Z[rows, lo], Z[rows, hi]
            t_lo, t_hi = T[rows, lo], T[rows, hi]
            w = np.where(z_hi > z_lo, (h - z_lo) / (z_hi - z_lo), 0.0)
            val = t_lo + w * (t_hi - t_lo)
            val = np.where(k >= ns, T[rows, ns - 1], val)       # h == level
            below = k <= 0                                      # below top of bottom layer
            val = np.where(below, np.nan if method == "tops" else T[:, 0], val)
        else:  # contain
            k = np.sum(Z < h[:, None], axis=1)                  # searchsorted 'left'
            k = np.minimum(k, ns - 1)
            val = T[rows, k]
    out[valid] = val[valid]
    return out


# ----------------------------------------------------------------------------
# Time matching
# ----------------------------------------------------------------------------
def match_records(times: pd.DatetimeIndex, dates: Iterable, mode: str = "midnight",
                  tol_hours: float = 12.0, obs_hour: float = 0.0) -> dict:
    """Map each observation date to a list of record indices (empty = no match)."""
    if mode not in TIME_MATCH_MODES:
        raise ValueError(f"time_match must be one of {TIME_MATCH_MODES}")
    tv = pd.DatetimeIndex(times).as_unit("ns").asi8
    out = {}
    one_day = pd.Timedelta(days=1).value
    for d in dates:
        d = pd.Timestamp(d).normalize()
        if mode == "midnight":
            i = np.searchsorted(tv, d.value)
            out[d] = [int(i)] if i < len(tv) and tv[i] == d.value else []
        elif mode == "daily_mean":
            a = np.searchsorted(tv, d.value, side="left")
            b = np.searchsorted(tv, d.value + one_day, side="left")
            out[d] = list(range(int(a), int(b)))
        else:  # nearest
            target = (d + pd.Timedelta(hours=obs_hour)).value
            i = np.searchsorted(tv, target)
            cand = [j for j in (i - 1, i) if 0 <= j < len(tv)]
            if not cand:
                out[d] = []
                continue
            j = min(cand, key=lambda c: (abs(tv[c] - target), c))
            ok = abs(tv[j] - target) <= tol_hours * 3600e9
            out[d] = [int(j)] if ok else []
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def skill(obs, mod) -> dict:
    """n, RMSE, bias (mod - obs), MAE, R2 (squared Pearson) and NSE of finite pairs."""
    o = np.asarray(obs, dtype=float)
    m = np.asarray(mod, dtype=float)
    ok = np.isfinite(o) & np.isfinite(m)
    o, m = o[ok], m[ok]
    n = int(o.size)
    res = dict(n=n, rmse=np.nan, bias=np.nan, mae=np.nan, r2=np.nan, nse=np.nan,
               obs_mean=np.nan, mod_mean=np.nan)
    if n == 0:
        return res
    e = m - o
    res.update(rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)),
               mae=float(np.mean(np.abs(e))), obs_mean=float(o.mean()), mod_mean=float(m.mean()))
    if n >= 2 and o.std() > 0 and m.std() > 0:
        res["r2"] = float(np.corrcoef(o, m)[0, 1] ** 2)
    sst = float(np.sum((o - o.mean()) ** 2))
    if sst > 0:
        res["nse"] = float(1.0 - np.sum(e ** 2) / sst)
    return res


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
@dataclass
class ScoreResult:
    metrics: pd.DataFrame
    pairs: pd.DataFrame
    info: dict = field(default_factory=dict)


def _norm_periods(periods) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    out = []
    for name, a, b in periods:
        out.append((str(name), pd.Timestamp(a).normalize(), pd.Timestamp(b).normalize()))
    return out


def _layer_of(depth: np.ndarray, layers) -> np.ndarray:
    lab = np.full(depth.shape, "", dtype=object)
    for name, a, b in layers:
        lab[(depth >= a) & (depth < b)] = name
    return lab


def score(nc_path, obs, periods=None, exclude_dates: Iterable = (), exclude_start_date: bool = True,
          layers=None, window=DEFAULT_WINDOW, time_match: str = "midnight",
          method: str = "midpoint", tol_hours: float = 12.0, obs_hour: float = 0.0,
          dedupe: str = "none", label: str | None = None) -> ScoreResult:
    """Score a GLM ``output.nc`` against observations.

    Parameters
    ----------
    nc_path : path of the GLM output.nc (daily or hourly records).
    obs : path of a Temp.csv-format file or a DataFrame from :func:`read_observations`.
    periods : list of (name, start, end), inclusive dates. Default DEFAULT_PERIODS.
    exclude_dates : dates (str/Timestamp) not to score (e.g. an initial-profile date).
    exclude_start_date : also exclude the start date of the run (default True).
    layers : list of (name, top, bottom) in m, half-open [top, bottom). Default DEFAULT_LAYERS.
    window : (name, top, bottom), closed interval; None to skip.
    time_match : "midnight" (state at 00:00 of the observation day, default), "daily_mean" (mean of the
        records of that day) or "nearest" (nearest record to obs_hour within tol_hours).
    method : "midpoint" (linear between layer mid-points, default), "contain" (value of the layer that contains
        the depth), "tops" (each value at the depth of its layer top; NaN below the top of the bottom layer) or
        "tops_clamp" (as "tops", but the bottom-layer value down to the bed).

    Returns
    -------
    ScoreResult with ``metrics`` (one row per period x subset), ``pairs`` (one row
    per observation, with status) and ``info`` (settings and run metadata).
    """
    periods = _norm_periods(DEFAULT_PERIODS if periods is None else periods)
    layers = DEFAULT_LAYERS if layers is None else layers
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not isinstance(obs, pd.DataFrame) or "obs" not in obs.columns:
        obs = read_observations(obs, dedupe=dedupe)
    pairs = obs.copy().reset_index(drop=True)
    excl = {pd.Timestamp(x).normalize() for x in exclude_dates}

    with GLMOutput(nc_path) as g:
        if exclude_start_date:
            start_day = g.start.normalize()
        else:
            start_day = None
        sub_daily = np.isfinite(g.step_seconds) and g.step_seconds < 86400
        if time_match == "daily_mean" and not sub_daily:
            warnings.warn("time_match='daily_mean' on daily records: each day has one "
                          "record, which is the 00:00 state (same as 'midnight').")
        dates = pd.DatetimeIndex(pairs["date"].unique())
        rec_map = match_records(g.times, dates, time_match, tol_hours, obs_hour)
        needed = sorted({i for d in dates for i in rec_map[d]})
        prof = {}
        if needed:
            Z, T, NS = g.read(needed)
            for k, i in enumerate(needed):
                ns = int(NS[k])
                prof[i] = (Z[k, :ns], T[k, :ns])
        model = np.full(len(pairs), np.nan)
        level = np.full(len(pairs), np.nan)
        nrec = np.zeros(len(pairs), dtype=int)
        rec_time = np.full(len(pairs), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        status = np.full(len(pairs), "ok", dtype=object)
        dvals = pairs["date"].values.astype("datetime64[ns]")
        for d in dates:
            rows = np.flatnonzero(dvals == np.datetime64(pd.Timestamp(d).as_unit("ns").value, "ns"))
            if d in excl:
                status[rows] = "excluded_date"
                continue
            if start_day is not None and d == start_day:
                status[rows] = "excluded_start_date"
                continue
            recs = rec_map[d]
            if not recs:
                status[rows] = "no_model_record"
                continue
            depths = pairs["depth"].values[rows]
            vals = np.vstack([interp_profile(prof[i][0], prof[i][1], depths, method) for i in recs])
            levs = np.array([prof[i][0][-1] if prof[i][0].size and np.isfinite(prof[i][0]).any()
                             else np.nan for i in recs])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                model[rows] = np.nanmean(vals, axis=0) if len(recs) > 1 else vals[0]
                level[rows] = np.nanmean(levs) if np.isfinite(levs).any() else np.nan
            if time_match == "daily_mean":
                # a day counts only if every record gives a value
                model[rows[np.isnan(vals).any(axis=0)]] = np.nan
            nrec[rows] = len(recs)
            rec_time[rows] = g.times[recs[0]].to_datetime64()
            bad = rows[np.isnan(model[rows])]
            for r in bad:
                if not np.isfinite(level[r]):
                    status[r] = "model_nan"
                elif pairs.at[r, "depth"] > level[r]:
                    status[r] = "below_bottom"
                elif pairs.at[r, "depth"] < 0:
                    status[r] = "above_surface"
                else:
                    status[r] = "model_nan" if method == "midpoint" else f"undefined_{method}"
        info = dict(
            score_glm_version=__version__, nc=os.path.abspath(str(nc_path)), label=label,
            glm_history=g.history, start_time=g.start_time, time_units=g.time_units,
            n_records=len(g), first_record=str(g.times[0]) if len(g) else None,
            last_record=str(g.times[-1]) if len(g) else None, record_step_hours=g.step_seconds / 3600.0,
            water_column_min_m=float(np.nanmin(level)) if np.isfinite(level).any() else None,
            water_column_max_m=float(np.nanmax(level)) if np.isfinite(level).any() else None,
        )

    pairs["model"] = model
    pairs["error"] = model - pairs["obs"].values
    pairs["level_m"] = level
    pairs["n_records"] = nrec
    pairs["record_time"] = rec_time
    pairs["status"] = status
    pairs["layer"] = _layer_of(pairs["depth"].values, layers)
    if window is not None:
        wname, wa, wb = window
        pairs["in_window"] = (pairs["depth"] >= wa) & (pairs["depth"] <= wb)
    else:
        pairs["in_window"] = False
    plabel = np.full(len(pairs), "", dtype=object)
    for name, a, b in reversed(periods):  # first period in the list wins
        plabel[(pairs["date"] >= a).values & (pairs["date"] <= b).values] = name
    pairs["period"] = plabel
    pairs.loc[pairs["status"] == "ok", "status"] = np.where(
        np.isfinite(pairs.loc[pairs["status"] == "ok", "model"]), "ok", "model_nan")

    # ---- metrics -------------------------------------------------------------
    rows = []
    subsets = [("all", None)] + [(n, (a, b, "layer")) for n, a, b in layers]
    if window is not None:
        subsets.append((window[0], (window[1], window[2], "window")))
    for pname, a, b in periods:
        inp = (pairs["date"] >= a) & (pairs["date"] <= b)
        for sname, spec in subsets:
            if spec is None:
                sel = inp
            elif spec[2] == "layer":
                sel = inp & (pairs["depth"] >= spec[0]) & (pairs["depth"] < spec[1])
            else:
                sel = inp & (pairs["depth"] >= spec[0]) & (pairs["depth"] <= spec[1])
            sub = pairs[sel]
            okp = sub[sub["status"] == "ok"]
            s = skill(okp["obs"], okp["model"])
            rows.append(dict(
                label=label, period=pname, start=a.date().isoformat(), end=b.date().isoformat(),
                subset=sname, n=s["n"], profiles=int(okp["date"].nunique()),
                rmse=s["rmse"], bias=s["bias"], mae=s["mae"], r2=s["r2"], nse=s["nse"],
                obs_mean=s["obs_mean"], mod_mean=s["mod_mean"],
                n_obs_in_period=int(len(sub)), profiles_in_period=int(sub["date"].nunique()),
                n_excluded=int(sub["status"].str.startswith("excluded").sum()),
                n_unmatched=int((~sub["status"].isin(["ok"]) &
                                 ~sub["status"].str.startswith("excluded")).sum()),
            ))
    metrics = pd.DataFrame(rows)
    info.update(time_match=time_match, method=method, tol_hours=tol_hours, obs_hour=obs_hour,
                dedupe=dedupe, exclude_dates=sorted(str(x.date()) for x in excl),
                exclude_start_date=bool(exclude_start_date),
                start_date_excluded=str(start_day.date()) if start_day is not None else None,
                periods=[(n, str(a.date()), str(b.date())) for n, a, b in periods],
                layers=[(n, a, (None if math.isinf(b) else b)) for n, a, b in layers],
                window=list(window) if window is not None else None,
                n_obs=int(len(pairs)), n_ok=int((pairs["status"] == "ok").sum()),
                status_counts={k: int(v) for k, v in pairs["status"].value_counts().items()})
    cols = ["date", "depth", "obs", "model", "error", "period", "layer", "in_window", "status",
            "record_time", "n_records", "level_m", "obs_time"]
    pairs = pairs[cols]
    return ScoreResult(metrics=metrics, pairs=pairs, info=info)


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}"


def metrics_markdown(res: ScoreResult, title: str | None = None) -> str:
    """Markdown report of a ScoreResult."""
    i = res.info
    lines = []
    lines.append(f"# {title or 'GLM scoring'}" + (f" - {i.get('label')}" if i.get("label") else ""))
    lines.append("")
    lines.append(f"- output.nc: `{i['nc']}`")
    lines.append(f"- GLM: {i.get('glm_history') or '?'}; start_time {i.get('start_time')}; "
                 f"{i.get('n_records')} records {i.get('first_record')} .. {i.get('last_record')} "
                 f"(step {i.get('record_step_hours'):.3g} h)")
    lines.append(f"- matching: time = `{i['time_match']}`, depth = `{i['method']}` "
                 f"(depth below the simulated surface), dedupe = `{i['dedupe']}`")
    ex = list(i.get("exclude_dates") or [])
    if i.get("start_date_excluded"):
        ex.append(f"{i['start_date_excluded']} (run start)")
    lines.append(f"- excluded dates: {', '.join(ex) if ex else 'none'}")
    if i.get("water_column_min_m") is not None:
        lines.append(f"- simulated water column at matched records: "
                     f"{i['water_column_min_m']:.2f} - {i['water_column_max_m']:.2f} m")
    lines.append(f"- status counts (all observations in the file): {i.get('status_counts')}")
    lines.append("")
    lines.append("| period | dates | subset | n | profiles | RMSE | bias | MAE | R2 | NSE | n in period | unmatched |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in res.metrics.iterrows():
        lines.append(
            f"| {r.period} | {r.start} .. {r.end} | {r.subset} | {r.n} | {r.profiles} | "
            f"{_fmt(r.rmse)} | {_fmt(r.bias, 2) if np.isfinite(r.bias) else '-'} | {_fmt(r.mae)} | "
            f"{_fmt(r.r2, 3)} | {_fmt(r.nse, 3)} | {r.n_obs_in_period} | {r.n_unmatched} |")
    lines.append("")
    lines.append("RMSE, bias (model - obs) and MAE in degC; R2 = squared Pearson correlation; "
                 "NSE = 1 - SSE/SST. 'unmatched' = observations in the period without a model "
                 "value (no record, outside the run, below the bed, NaN), excluded dates not counted.")
    return "\n".join(lines) + "\n"


def write_results(res: ScoreResult, out_dir: str, prefix: str | None = None,
                  title: str | None = None) -> dict:
    """Write metrics.csv, metrics.md, pairs.csv and run_info.json to ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    p = f"{prefix}_" if prefix else ""
    paths = dict(metrics_csv=os.path.join(out_dir, f"{p}metrics.csv"),
                 metrics_md=os.path.join(out_dir, f"{p}metrics.md"),
                 pairs_csv=os.path.join(out_dir, f"{p}pairs.csv"),
                 info_json=os.path.join(out_dir, f"{p}run_info.json"))
    res.metrics.to_csv(paths["metrics_csv"], index=False, float_format="%.6g")
    pr = res.pairs.copy()
    pr["date"] = pr["date"].dt.strftime("%Y-%m-%d")
    pr["record_time"] = pr["record_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    pr["obs_time"] = pr["obs_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    pr.to_csv(paths["pairs_csv"], index=False, float_format="%.6f")
    with open(paths["metrics_md"], "w", encoding="utf-8") as f:
        f.write(metrics_markdown(res, title))
    with open(paths["info_json"], "w", encoding="utf-8") as f:
        json.dump(res.info, f, indent=2, default=str)
    return paths


# ----------------------------------------------------------------------------
# Fixed-depth time series
# ----------------------------------------------------------------------------
def extract_depth_series(nc_path, depth: float = 13.5, method: str = "midpoint",
                         height_above_bottom: float | None = None, start=None, end=None,
                         out_csv: str | None = None, chunk: int = 4000,
                         depth_label: float | None = None) -> pd.DataFrame:
    """Temperature time series at ``depth`` m below the simulated surface.

    Uses the same vertical rule as :func:`score` (``method``, default
    "midpoint"). ``height_above_bottom`` switches to a fixed height above the
    bed. ``start``/``end`` (inclusive)
    limit the records. Reads ``chunk`` records at a time, active layers only.

    Returns DataFrame(datetime, depth_m, temp_C); if ``out_csv`` is given the
    table is written as ``datetime,depth_m,temp_C`` with 6 decimals and
    "%Y-%m-%d %H:%M:%S" time stamps (record stamps of the run, i.e. the
    namelist time zone).
    """
    with GLMOutput(nc_path) as g:
        tv = g.times
        a = 0 if start is None else int(np.searchsorted(tv.asi8, pd.Timestamp(start).value, "left"))
        b = len(tv) if end is None else int(np.searchsorted(tv.asi8, pd.Timestamp(end).value, "right"))
        vals = np.full(max(b - a, 0), np.nan)
        for c0 in range(a, b, chunk):
            c1 = min(c0 + chunk, b)
            Z, T, NS = g.read(slice(c0, c1))
            vals[c0 - a:c1 - a] = interp_batch(Z, T, NS, depth, method, height_above_bottom)
        times = tv[a:b]
    lab = float(depth if depth_label is None else depth_label)
    df = pd.DataFrame({"datetime": times, "depth_m": lab, "temp_C": vals})
    if out_csv:
        write_series_csv(df, out_csv)
    return df


def write_series_csv(df: pd.DataFrame, path: str) -> None:
    """Write a series in the format of schwerin_temperature_13.5m_hourly.csv."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    out = pd.DataFrame({
        "datetime": pd.to_datetime(df["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "depth_m": df["depth_m"].astype(float),
        "temp_C": df["temp_C"].astype(float),
    })
    out.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def read_series_csv(path: str) -> pd.DataFrame:
    """Read a 'datetime,depth_m,temp_C' (or 'date,depth_m,temp_C') series."""
    s = pd.read_csv(path)
    tcol = "datetime" if "datetime" in s.columns else "date"
    s["datetime"] = pd.to_datetime(s[tcol])
    return s[["datetime", "depth_m", "temp_C"]]


def compare_series(a, b, hour: int | None = None) -> dict:
    """Compare two fixed-depth series on their common time stamps.

    ``a``/``b``: DataFrames (datetime, temp_C) or CSV paths. ``hour`` restricts
    the comparison to stamps at that hour (e.g. 0 for 00:00 records).
    """
    if isinstance(a, str):
        a = read_series_csv(a)
    if isinstance(b, str):
        b = read_series_csv(b)
    m = pd.merge(a[["datetime", "temp_C"]], b[["datetime", "temp_C"]], on="datetime",
                 suffixes=("_a", "_b"))
    if hour is not None:
        m = m[m["datetime"].dt.hour == hour]
    d = m["temp_C_a"] - m["temp_C_b"]
    ok = d.notna()
    return {"n_common": int(len(m)), "n_both_finite": int(ok.sum()),
            "max_abs_diff": float(d[ok].abs().max()) if ok.any() else float("nan"),
            "mean_diff_a_minus_b": float(d[ok].mean()) if ok.any() else float("nan"),
            "n_absdiff_gt_1e-5": int((d[ok].abs() > 1e-5).sum())}


# ----------------------------------------------------------------------------
# Self-test (no files needed)
# ----------------------------------------------------------------------------
def selftest(verbose: bool = True) -> bool:
    """Check the interpolation and metric formulas on synthetic profiles."""
    rng = np.random.default_rng(1)
    ok = True
    # metrics
    o = np.array([1.0, 2.0, 3.0, 4.0]); m = np.array([1.5, 2.5, 2.5, 5.0])
    s = skill(o, m)
    e = m - o
    ok &= np.isclose(s["rmse"], np.sqrt(np.mean(e ** 2))) and np.isclose(s["bias"], e.mean())
    ok &= np.isclose(s["nse"], 1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2))
    ok &= np.isclose(s["r2"], np.corrcoef(o, m)[0, 1] ** 2)
    # a two-layer column: bottom layer 0-10 m height (T=4), surface 10-20 (T=20)
    z = np.array([10.0, 20.0]); t = np.array([4.0, 20.0])
    # mid-points at heights 5 and 15 -> depths 15 and 5
    v = interp_profile(z, t, [0.0, 5.0, 10.0, 15.0, 19.9, 20.0, 20.1, -1.0])
    exp = np.array([20.0, 20.0, 12.0, 4.0, 4.0, 4.0, np.nan, np.nan])
    ok &= np.allclose(v, exp, equal_nan=True)
    v = interp_profile(z, t, [0.0, 5.0, 10.0, 15.0], method="tops")      # tops at depths 0 and 10
    ok &= np.allclose(v, [20.0, 12.0, 4.0, np.nan], equal_nan=True)
    v = interp_profile(z, t, [0.0, 5.0, 10.0, 15.0, 20.0, 21.0], method="tops_clamp")
    ok &= np.allclose(v, [20.0, 12.0, 4.0, 4.0, 4.0, np.nan], equal_nan=True)
    v = interp_profile(z, t, [0.0, 9.9, 10.1, 20.0], method="contain")
    ok &= np.allclose(v, [20.0, 20.0, 4.0, 4.0], equal_nan=True)
    # batch == per-record on random columns
    n, L = 300, 60
    NS = rng.integers(2, L + 1, n)
    Z = np.full((n, L), np.nan); T = np.full((n, L), np.nan)
    for i in range(n):
        th = rng.uniform(0.15, 1.5, NS[i]); Z[i, :NS[i]] = np.cumsum(th)
        T[i, :NS[i]] = np.sort(rng.uniform(2, 25, NS[i]))
    for meth in METHODS:
        for depth in (0.0, 0.05, 13.5, 30.0, 80.0):
            vb = interp_batch(Z, T, NS, depth, meth)
            vr = np.array([interp_profile(Z[i, :NS[i]], T[i, :NS[i]], [depth], meth)[0] for i in range(n)])
            same = np.allclose(vb, vr, equal_nan=True, rtol=0, atol=1e-12)
            ok &= same
            if verbose and not same:
                print("batch/record mismatch", meth, depth)
        vb = interp_batch(Z, T, NS, 0, meth, height_above_bottom=7.3)
        vr = np.array([interp_profile(Z[i, :NS[i]], T[i, :NS[i]], [0], meth, 7.3)[0] for i in range(n)])
        ok &= np.allclose(vb, vr, equal_nan=True, rtol=0, atol=1e-12)
    if verbose:
        print("selftest", "PASSED" if ok else "FAILED")
    return bool(ok)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _parse_periods(spec: str | None):
    if spec is None or spec == "default":
        return DEFAULT_PERIODS
    if spec == "all":
        return DEFAULT_PERIODS[:3] + EXTRA_PERIODS + DEFAULT_PERIODS[3:]
    out = []
    for item in spec.split(","):
        item = item.strip()
        if item in ("default", "all"):
            out += list(_parse_periods(item))
            continue
        name, a, b = item.split(":")
        out.append((name, a, b))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nc", required=False, help="GLM output.nc")
    ap.add_argument("--obs", help="observations, Temp.csv format")
    ap.add_argument("--out", help="output directory for the scoring tables")
    ap.add_argument("--periods", default="default",
                    help="'default', 'all' or NAME:YYYY-MM-DD:YYYY-MM-DD,... (inclusive)")
    ap.add_argument("--exclude-dates", nargs="*", default=[], help="dates not to score")
    ap.add_argument("--keep-start-date", action="store_true",
                    help="score observations on the run's start date (default: excluded)")
    ap.add_argument("--time-match", default="midnight", choices=TIME_MATCH_MODES)
    ap.add_argument("--method", default="midpoint", choices=METHODS)
    ap.add_argument("--tol-hours", type=float, default=12.0, help="tolerance for --time-match nearest")
    ap.add_argument("--obs-hour", type=float, default=0.0, help="observation hour for --time-match nearest")
    ap.add_argument("--dedupe", default="none", choices=("none", "mean"))
    ap.add_argument("--window", default="12.5:14.5", help="depth window TOP:BOTTOM (m), 'none' to skip")
    ap.add_argument("--label", default=None, help="label (also used as file prefix)")
    ap.add_argument("--extract-depth", type=float, default=None,
                    help="also extract the series at this depth below the surface")
    ap.add_argument("--extract-csv", default=None, help="CSV for the extracted series")
    ap.add_argument("--extract-method", default="midpoint", choices=METHODS)
    ap.add_argument("--extract-height-above-bottom", type=float, default=None,
                    help="fixed height above the bed instead of depth below the surface")
    ap.add_argument("--extract-start", default=None)
    ap.add_argument("--extract-end", default=None)
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks and exit")
    a = ap.parse_args(argv)

    if a.selftest:
        return 0 if selftest() else 1
    if not a.nc:
        ap.error("--nc is required")
    if a.obs:
        if not a.out:
            ap.error("--out is required with --obs")
        if a.window.lower() == "none":
            window = None
        else:
            w0, w1 = (float(x) for x in a.window.split(":"))
            window = (f"{w0:g}-{w1:g}m", w0, w1)
        res = score(a.nc, a.obs, periods=_parse_periods(a.periods), exclude_dates=a.exclude_dates,
                    exclude_start_date=not a.keep_start_date, window=window,
                    time_match=a.time_match, method=a.method, tol_hours=a.tol_hours,
                    obs_hour=a.obs_hour, dedupe=a.dedupe, label=a.label)
        paths = write_results(res, a.out, prefix=a.label)
        show = res.metrics[res.metrics["subset"] == "all"][
            ["period", "n", "profiles", "rmse", "bias", "mae", "r2", "nse"]]
        print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("written:", ", ".join(paths.values()))
    if a.extract_depth is not None or a.extract_height_above_bottom is not None:
        depth = 13.5 if a.extract_depth is None else a.extract_depth
        csv = a.extract_csv or (os.path.join(a.out, f"temperature_{depth:g}m.csv") if a.out else None)
        df = extract_depth_series(a.nc, depth=depth, method=a.extract_method,
                                  height_above_bottom=a.extract_height_above_bottom,
                                  start=a.extract_start, end=a.extract_end, out_csv=csv)
        print(f"extracted {len(df)} records at {depth:g} m ({a.extract_method})"
              + (f" -> {csv}" if csv else ""))
    if not a.obs and a.extract_depth is None and a.extract_height_above_bottom is None:
        ap.error("nothing to do: give --obs/--out and/or --extract-depth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
