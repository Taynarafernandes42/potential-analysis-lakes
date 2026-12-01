#!/usr/bin/env python3
"""
Runs schwerin_case_study.py (repository root, not changed) on the GLM series of this folder.

"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as S  # noqa: E402

WORK = S.RUNS / "case_study" / "repo"                       # working copy of the repository
PASS1 = S.RUNS / "case_study" / "pass1_uncoupled"
FINAL = S.RESULTS / "case_study"
OUT_REL = Path("Data") / "Results" / "CaseStudy_Schwerin"
SERIES_WITHOUT = S.RESULTS / "final" / S.series_name()
COUPLED = {t: S.RESULTS / "heatpump" / S.coupled_name(t) for t in S.T_MIN_SCENARIOS}


def export(t_min: float, base: Path = PASS1) -> Path:
    """STEP 8b export of the case study: hourly flow and lake heat of the scenario without heat-pump feedback."""
    return base / f"no_hp_feedback_Tmin{t_min:g}C" / "hourly_lake_interaction.csv"


def check_script() -> None:
    """The settings must match what the case-study script reads (file names, T_min values, intake depth)."""
    script = S.CASE_REPO / S.CASE_SCRIPT
    if not script.exists():
        sys.exit(f"{script} not found: this folder must be GLM_Schwerin/ in the repository potential-analysis-lakes "
                 "(or set CASE_REPO to the repository folder)")
    src = script.read_text(encoding="utf-8")
    m = re.search(r"^T_MIN_SCENARIOS\s*=\s*\[([^\]]*)\]", src, flags=re.M)
    if not m or sorted(float(x) for x in m.group(1).split(",")) != sorted(S.T_MIN_SCENARIOS):
        sys.exit(f"T_MIN_SCENARIOS of {S.CASE_SCRIPT} ({m and m.group(1)}) differs from settings {S.T_MIN_SCENARIOS}")
    need = [f"Data/Raw/{S.series_name()}",
            f"Data/Raw/{S.coupled_name(0).split('Tmin')[0]}Tmin{{t:g}}C.csv"]
    missing = [n for n in need if n not in src]
    if missing:
        sys.exit(f"{S.CASE_SCRIPT} does not read {missing}: not the version of the paper (commit d2993c9)?")


def _skip(folder: str, names: list[str]) -> set[str]:
    """Not copied into the working copy: this folder (with runs/, so the copy never contains itself), .git, the
    published results (Data/Results) and caches."""
    here = Path(folder).resolve()
    return {n for n in names if n in (".git", "Results", "__pycache__") or here / n == S.ROOT}


def prepare() -> None:
    check_script()
    if not (WORK / S.CASE_SCRIPT).exists():
        shutil.copytree(S.CASE_REPO, WORK, ignore=_skip)
    elif S.content_sha256(WORK / S.CASE_SCRIPT) != S.content_sha256(S.CASE_REPO / S.CASE_SCRIPT):
        sys.exit(f"{WORK / S.CASE_SCRIPT} differs from {S.CASE_REPO / S.CASE_SCRIPT}: delete {WORK} and run again")


def run(without: Path, coupled: dict[float, Path] | None, dst: Path) -> None:
    """The case study on `without` and the coupled series `coupled` (None: placeholders) -> dst (its output folder)."""
    prepare()
    raw = WORK / "Data" / "Raw"
    shutil.copyfile(without, raw / S.series_name())
    for t in S.T_MIN_SCENARIOS:
        shutil.copyfile(coupled[t] if coupled else without, raw / S.coupled_name(t))
    out = WORK / OUT_REL
    if out.exists():
        shutil.rmtree(out)
    t0 = time.time()
    p = subprocess.run([S.CASE_PYTHON, S.CASE_SCRIPT], cwd=WORK, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"})
    if dst.exists():
        shutil.rmtree(dst)
    if out.exists():
        shutil.copytree(out, dst)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "stdout.txt").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8", newline="\n")
    lines = [f"{S.CASE_SCRIPT} of {S.CASE_REPO.name} (unchanged), run in {WORK.relative_to(S.ROOT).as_posix()}",
             f"no_hp_feedback: {without.relative_to(S.ROOT).as_posix()}  (content SHA-256 {S.content_sha256(without)})"]
    for t in S.T_MIN_SCENARIOS:
        f = coupled[t] if coupled else without
        lines.append(f"hp_feedback Tmin{t:g}C: {f.relative_to(S.ROOT).as_posix()}"
                     + ("" if coupled else "  (placeholder: pass 1 uses only the no_hp_feedback results)")
                     + f"  (content SHA-256 {S.content_sha256(f)})")
    (dst / "series_used.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"exit {p.returncode}, {time.time() - t0:.0f} s -> {dst.relative_to(S.ROOT).as_posix()}", flush=True)
    if p.returncode != 0:
        sys.exit(p.stderr[-3000:])


def main(argv=None) -> None:
    which = (argv or sys.argv[1:] or ["?"])[0]
    if which == "uncoupled":
        if not SERIES_WITHOUT.exists():
            sys.exit(f"{SERIES_WITHOUT} not found: run step 3a first")
        run(SERIES_WITHOUT, None, PASS1)
        for t in S.T_MIN_SCENARIOS:
            print(f"heat flux for the coupled run Tmin{t:g}C: {export(t).relative_to(S.ROOT).as_posix()}",
                  "ok" if export(t).exists() else "MISSING")
            if not export(t).exists():
                sys.exit(1)
    elif which == "coupled":
        missing = [p for p in [SERIES_WITHOUT, *COUPLED.values()] if not p.exists()]
        if missing:
            sys.exit(f"not found: {missing} (run steps 3a and 3c first)")
        run(SERIES_WITHOUT, COUPLED, FINAL)
        sc = FINAL / "scenario_comparison.csv"
        print(sc.read_text(encoding="utf-8") if sc.exists() else "scenario_comparison.csv missing")
    else:
        sys.exit("usage: case_study.py uncoupled | coupled")


if __name__ == "__main__":
    main()
