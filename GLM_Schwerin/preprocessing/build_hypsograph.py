#!/usr/bin/env python3
"""
Hypsograph (depth-area table) for GLM from depth contour lines.

  python preprocessing/build_hypsograph.py
  -> inputs/hypsograph_innensee.csv (depth_m, H_m, A_m2) and .json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import settings as S  # noqa: E402

# --- settings: change these for another lake --------------------------------------------------------------------
BATHYMETRY = S.BATHY                                     # inputs/raw/bathymetry/sg_tf_dl.gpkg (LUNG M-V)
LAYER = "sg_tl"                                          # layer with the contour lines
LAKE_COLUMN, LAKE_NAME = "SEE_GN", "Schweriner See"      # column with the lake name, and the lake
DEPTH_COLUMN = "TIEFE"                                   # depth of each contour line (m)
BASINS = HERE / "hydrolakes_schwerin_13463_13454.geojson"   # basin polygons, or None
BASIN_ID_COLUMN, BASIN_ID = "Hylak_id", 13463            # the basin to keep (inner lake)
SURFACE_FACTOR = 1.05                                    # surface area / area of the shallowest contour
OUT_CSV, OUT_JSON = S.HYPSOGRAPH.name, S.HYPSOGRAPH_INFO.name
PUBLISHED = {"area_km2": 26.4, "volume_Mm3": 356.0, "max_depth_m": 44.6, "mean_depth_m": 13.5}  # for comparison

warnings.filterwarnings("ignore")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bathymetry", type=Path, default=BATHYMETRY, help="contour lines (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=S.PROCESSED, help="output folder (default: %(default)s)")
    a = ap.parse_args()
    if not a.bathymetry.exists():
        sys.exit(f"{a.bathymetry} not found (Lake Schwerin: the LUNG M-V contours are available on request)")
    lines = gpd.read_file(a.bathymetry, layer=LAYER)
    lake = lines[lines[LAKE_COLUMN] == LAKE_NAME]
    if lake.empty:
        sys.exit(f"no contour lines with {LAKE_COLUMN} = {LAKE_NAME!r}")
    poly = None
    if BASINS is not None:
        b = gpd.read_file(BASINS).to_crs(lines.crs)
        poly = dict(zip(b[BASIN_ID_COLUMN].astype(int), b.geometry))

    def keep(face) -> bool:
        if poly is None:
            return True
        overlap = {k: face.intersection(p).area for k, p in poly.items()}
        if max(overlap.values()) > 0:
            return max(overlap, key=overlap.get) == BASIN_ID
        return min(poly, key=lambda k: face.distance(poly[k])) == BASIN_ID

    area = {}
    for d in sorted(lake[DEPTH_COLUMN].unique()):
        faces = list(polygonize(unary_union(lake[lake[DEPTH_COLUMN] == d].geometry)))
        shells = [Polygon(f.exterior) for f in faces]
        a_d = 0.0
        for i, f in enumerate(faces):
            pt = f.representative_point()
            level = sum(1 for j, s in enumerate(shells) if j != i and s.contains(pt) and s.area > shells[i].area)
            if level % 2 == 0 and keep(f):
                a_d += f.area
        if a_d > 0:
            area[float(d)] = a_d
    depths = sorted(area)
    max_d = max(depths)
    depth = np.r_[0.0, depths]
    A = np.r_[area[depths[0]] * SURFACE_FACTOR, [area[d] for d in depths]]
    H = max_d - depth
    order = np.argsort(H)
    H, A = H[order], A[order]
    vol = float(np.trapezoid(A, H))

    d0 = lake[DEPTH_COLUMN].min()                          # shallowest contour (1 m)
    faces0 = [f for f in polygonize(unary_union(lake[lake[DEPTH_COLUMN] == d0].geometry)) if keep(f)]
    pts = np.array(unary_union(faces0).convex_hull.exterior.coords)
    L = max(float(np.hypot(*(p - q))) for p, q in itertools.combinations(pts, 2))
    W = 4 * A[-1] / (np.pi * L)

    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"depth_m": max_d - H, "H_m": H, "A_m2": np.round(A).astype(int)}).to_csv(
        a.out / OUT_CSV, index=False, lineterminator="\n")
    info = {"surface_km2": round(float(A[-1]) / 1e6, 3), "volume_Mm3": round(vol / 1e6, 1),
            "max_depth_m": float(max_d), "mean_depth_m": round(vol / A[-1], 2),
            "bsn_len_m": round(L), "bsn_wid_m": round(W), "published_LUNG": PUBLISHED}
    (a.out / OUT_JSON).write_text(json.dumps(info, indent=1), newline="\n")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
