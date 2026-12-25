#!/usr/bin/env python3
"""REF-V4: put the errors against the rebuilt reference into the archived L = 100 curves.

    uv run python ref/refv4_curves.py <archive_dir> <rerun_dir> <out_dir>

For every curve CSV (header tau,time,chi,E,err) of <archive_dir> it writes a copy to
<out_dir> in which `err` comes from <rerun_dir> for tau <= T, where T is tau_max in the
compare_meta.csv of <rerun_dir> (4 or 16).  All other columns, all rows with tau > T and
the remaining CSVs (compare_meta, Heun thresholds, *_diag_*) are taken from the archive
unchanged.  Neither input directory is modified.

Checks (ticket REF-V4, agent-bridge thread t-206c5bbf):
  1. rerun and archive have the same tau grid up to tau = T, |dE| <= 1e-8 and equal chi:
     the states are the same and only the reference changed;
  2. no point moves by more than 1.7e-4 + 2e-5 (error of v3 plus that of the new one);
  3. the panel ends of two arms match the table EXPECTED within 2e-5 (L = 100 only).
Heun rows from the first archived err > 0.1 on (blow-up) may miss checks 1 and 2 and are
listed; their err comes from the rerun and must be finite.  An archived row without a
rerun partner there keeps its archived err and is listed too.
If a check fails, nothing is written and the exit status is 1.

Besides the curves, <out_dir> gets refv4_points.csv (old and new err of every replaced
point) and manifest.txt (source jobs per tau range, exceptions).
"""

from __future__ import annotations

import csv
import math
import shutil
import sys
from pathlib import Path

TAU_ATOL = 1e-9
TOL_E = 1e-8
MAX_SHIFT = 1.7e-4 + 2e-5
BLOWUP_ERR = 0.1
TOL_EXPECTED = 2e-5
CURVE_HEADER = ["tau", "time", "chi", "E", "err"]
PANEL_ENDS = [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0]
_P6_HW_AUTO = [2.1e-5, 1.4e-4, 1.6e-4, 1.9e-4, 4.5e-4, 5.3e-4, 4.9e-4, 7.1e-4]
EXPECTED = {
    "compare_spectral_p6-hw-auto_p6.csv": _P6_HW_AUTO,
    "compare_spectral_gl-p6-hw-auto_p6.csv": _P6_HW_AUTO,
    "compare_tdvp_log_n2.csv": [1.9e-5, 1.5e-4, 1.7e-4, 1.5e-4, 1.6e-4, 1.6e-4, 1.4e-4, 1.2e-4],
}

Row = dict[str, str]


def read_curve(path: Path) -> list[Row] | None:
    """Rows of a curve CSV as strings, or None if the file has another header."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != CURVE_HEADER:
            return None
        return list(reader)


def partner(rows: list[Row], tau: float) -> Row | None:
    return next((r for r in rows if abs(float(r["tau"]) - tau) <= TAU_ATOL), None)


def splice(
    name: str, archive: list[Row], rerun: list[Row], expected: list[float], tau_split: float
) -> tuple[list[Row], list[Row], list[str], list[str]]:
    """Return (new rows, point records, failures, exceptions) for one curve.

    `expected` holds the acceptance values of err at PANEL_ENDS, or is empty; err is
    replaced up to `tau_split`.
    """
    failures: list[str] = []
    exceptions: list[str] = []
    points: list[Row] = []
    out: list[Row] = []
    blowup_tau = math.inf  # set from the archive only: a bad rerun must not exempt itself
    early = [r for r in archive if float(r["tau"]) <= tau_split + TAU_ATOL]
    for old in archive:
        tau = float(old["tau"])
        if tau > tau_split + TAU_ATOL:
            out.append(dict(old))
            continue
        new = partner(rerun, tau)
        if name.startswith("compare_heun_") and float(old["err"]) > BLOWUP_ERR:
            blowup_tau = min(blowup_tau, tau)
        report = exceptions if tau >= blowup_tau else failures
        if new is None:
            report.append(f"{name} tau={tau:.6g}: no rerun row, archived err kept")
            out.append(dict(old))
            continue
        d_e = float(new["E"]) - float(old["E"])
        if not abs(d_e) <= TOL_E or new["chi"] != old["chi"]:
            report.append(f"{name} tau={tau:.6g}: dE={d_e:.2e}, chi {old['chi']} -> {new['chi']}")
        shift = float(new["err"]) - float(old["err"])
        if not math.isfinite(float(new["err"])):
            failures.append(f"{name} tau={tau:.6g}: rerun err is {new['err']}")
        elif not abs(shift) <= MAX_SHIFT:
            report.append(f"{name} tau={tau:.6g}: err {old['err']} -> {new['err']}, shift above {MAX_SHIFT:.1e}")
        out.append({**old, "err": new["err"]})
        points.append({"file": name, "tau": old["tau"], "err_v3": old["err"], "err_v4": new["err"],
                       "shift": f"{shift:.3e}", "dE": f"{d_e:.2e}"})
    for new in rerun:
        tau = float(new["tau"])
        if partner(early, tau) is None:
            exempt = blowup_tau <= tau <= tau_split + TAU_ATOL
            (exceptions if exempt else failures).append(f"{name} tau={tau:.6g}: rerun row not in the archive")
    for tau, ref in zip(PANEL_ENDS, expected, strict=False):
        row = partner(out, tau)
        if row is None or not abs(float(row["err"]) - ref) <= TOL_EXPECTED:
            got = "missing" if row is None else row["err"]
            failures.append(f"{name} tau={tau:.6g}: err {got}, expected {ref:.1e} +- {TOL_EXPECTED:.0e}")
    return out, points, failures, exceptions


def read_manifest(directory: Path) -> dict[str, str]:
    """key=value fields of <directory>/manifest.txt, empty if there is none."""
    path = directory / "manifest.txt"
    if not path.is_file():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
    return {k: v for k, v in pairs}


def chain_and_range(directory: Path) -> tuple[int | None, float]:
    """N and tau_max of <directory>/compare_meta.csv, (None, nan) if the file is missing."""
    path = directory / "compare_meta.csv"
    if not path.is_file():
        return None, math.nan
    with path.open(newline="", encoding="utf-8") as fh:
        meta = next(csv.DictReader(fh))
    return int(meta["N"]), float(meta["tau_max"])


def write_csv(path: Path, header: list[str], rows: list[Row]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(archive_dir: Path, rerun_dir: Path, out_dir: Path) -> int:
    if out_dir.exists():
        print(f"ERROR: {out_dir} exists; give a new directory", file=sys.stderr)
        return 1
    curves: dict[str, list[Row]] = {}
    copies: list[Path] = []
    points: list[Row] = []
    failures: list[str] = []
    exceptions: list[str] = []
    (n_old, tau_end), (n_new, tau_split) = chain_and_range(archive_dir), chain_and_range(rerun_dir)
    if n_old is None or n_old != n_new:
        failures.append(f"compare_meta.csv: N = {n_old} in the archive, {n_new} in the rerun")
    if not tau_split <= tau_end:
        failures.append(f"compare_meta.csv: tau_max = {tau_end:g} in the archive, {tau_split:g} in the rerun")
    if n_old != 100:
        print(f"N = {n_old}: no EXPECTED table, check 3 skipped")
    for path in sorted(archive_dir.glob("compare_*.csv")):
        archive = read_curve(path)
        if archive is None:
            copies.append(path)
            continue
        rerun_path = rerun_dir / path.name
        rerun = read_curve(rerun_path) if rerun_path.is_file() else None
        if rerun is None:
            failures.append(f"{path.name}: no rerun curve in {rerun_dir}")
            continue
        curves[path.name], pts, fails, exc = splice(
            path.name, archive, rerun, EXPECTED.get(path.name, []) if n_old == 100 else [], tau_split
        )
        points += pts
        failures += fails
        exceptions += exc
    if not curves:
        failures.append(f"no curve CSV in {archive_dir}")

    for name in curves:
        mine = [p for p in points if p["file"] == name]
        largest = max((abs(float(p["shift"])) for p in mine), default=0.0)
        d_e = max((abs(float(p["dE"])) for p in mine), default=0.0)
        print(f"{name}: {len(mine)} points, max |shift| {largest:.2e}, max |dE| {d_e:.1e}")
    for line in exceptions:
        print(f"after blow-up: {line}")
    if failures:
        print(f"CHECKS FAILED ({len(failures)}), nothing written:", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        return 1

    old, new = read_manifest(archive_dir), read_manifest(rerun_dir)

    def source(directory: Path, fields: dict[str, str]) -> str:
        job, commit, dirty = (fields.get(k, "unknown") for k in ("job", "commit", "dirty"))
        # The arms load their reference; manifest-ref.txt (hpc/refv4_submit.sh) names it.
        note = directory / "manifest-ref.txt"
        ref = note.read_text(encoding="utf-8").strip() if note.is_file() else f"ref={fields.get('ref', 'unknown')}"
        return f"{directory.name}, job {job}, commit={commit} dirty={dirty}, {ref}"

    out_dir.mkdir(parents=True)
    for name, rows in curves.items():
        write_csv(out_dir / name, CURVE_HEADER, rows)
    for path in copies:
        shutil.copyfile(path, out_dir / path.name)
    write_csv(out_dir / "refv4_points.csv", ["file", "tau", "err_v3", "err_v4", "shift", "dE"], points)
    lines = [
        "derived=ref/refv4_curves.py (no new evolution in this directory)",
        f"err tau<={tau_split:g}: {source(rerun_dir, new)}",
        f"err tau>{tau_split:g}: {source(archive_dir, old)}",
        f"tau,time,chi,E at every tau and all other CSVs: {archive_dir.name}, host={old.get('host', 'unknown')}",
        f"checks: |dE|<={TOL_E:g} and equal chi for tau<={tau_split:g}, |shift of err|<={MAX_SHIFT:g}: passed",
        f"rows after the Heun blow-up outside these checks: {len(exceptions)}",
        *(f"  {line}" for line in exceptions),
    ]
    (out_dir / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir}: {len(curves)} curves, {len(copies)} copied CSVs, {len(points)} points replaced")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    archive_dir, rerun_dir, out_dir = map(Path, argv)
    return build(archive_dir, rerun_dir, out_dir)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
