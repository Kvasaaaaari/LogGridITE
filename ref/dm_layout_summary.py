"""Tables of the pre-M8 layout probe (ref/dm_layout_probe.jl).

usage:
  uv run python ref/dm_layout_summary.py merge <out.csv> <panels.csv>...
      concatenate dm_layout_panels.csv files and empty the timing columns (counts CSV)
  uv run python ref/dm_layout_summary.py tables [<counts.csv>]
      Markdown table per L and the operation counts at equal error
  uv run python ref/dm_layout_summary.py timing <panels.csv>...
      min / median walltime over the reps of every point (kng, dmlayout stage), the
      minimum walltime at equal error, and the largest change of err against the counts CSV;
      the matvec and expansion shares are those of the fastest rep; "ns / op" = minimum
      walltime over the weighted count of the same point in the counts CSV.  Exits if the points
      come from more than one host (manifest-m7.txt next to each CSV)
options of tables and timing:
  --panels <k>   totals over the first k panels (default 4).  A trajectory with taumax = 4 and
                 P = 6 has the panel edges 1/8, 1/4, 1/2, 1, 2, 4, so k = 4, 5, 6 give beta = 2, 4, 8
  --counts <csv> counts that timing compares with (default ref/dm_layout_counts_mac.csv)

"weighted" = products + 4.5 eigen + 10 svd/qr in multiply-adds: 9 n^3 flops for a Hermitian
eigen decomposition and 20 m n min(m, n) for an SVD, textbook upper values.  The svd weight is
also applied to QR, and the svd/qr inside the BUG expansion is part of its share only if the
CSV has the column svd_n3_expand.
"""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

COUNTS = Path(__file__).with_name("dm_layout_counts_mac.csv")
TIMING = ["wall_s", "t_matvec", "t_krylov_other", "t_factor", "t_env", "t_expand", "t_basis", "t_trunc"]
EIG, SVD = 4.5, 10.0
SKIP = ("bug0", "bugF")  # shown in the table, not used as the BUG arm at equal error


def read(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def merge(out, paths):
    rows = read(paths)
    fields = [c for c in dict.fromkeys(c for r in rows for c in r) if c != "rep"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({**r, **dict.fromkeys(TIMING, "")})


def complete(rows, name, npanels):
    """The first npanels rows of one trajectory in panel order, or None if one is missing."""
    rows = sorted((r for r in rows if int(r["panel"]) <= npanels), key=lambda r: int(r["panel"]))
    panels = [int(r["panel"]) for r in rows]
    if len(set(panels)) != len(panels):
        sys.exit(f"{name}: a panel appears twice, two runs share one rep number")
    return rows if panels == list(range(1, npanels + 1)) else None


def points(rows, npanels=4):
    """{(L, layout, method, n, cutoff): totals over the panels}; unfinished runs are left out."""
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["L"]), r["layout"], r["method"], int(r["n"]), float(r["cutoff"]))].append(r)
    out = {}
    for key, group in groups.items():
        v = complete(group, key, npanels)
        if v is None:
            continue

        def col(c, v=v):
            return [float(r[c]) for r in v]

        m, e, s = (sum(col(c)) for c in ("macs", "eig_n3", "svd_n3"))
        expand = sum(col("macs_expand")) + EIG * sum(col("eig_n3_expand"))
        expand += SVD * sum(float(r.get("svd_n3_expand") or 0) for r in v)
        w = m + EIG * e + SVD * s
        out[key] = {
            "err": max(col("err")), "chi": max(col("chi")), "gamma": col("gamma")[-1],
            "nmatvec": sum(col("nmatvec")), "products": m, "eigen": e, "svd": s,
            "weighted": w, "expand": expand / w if w else 0.0,
        }
    return out


def cost_at(pts, eps, key):
    """Cost at error eps: log-log interpolation along the cheapest points; None outside them."""
    env = []
    for p in sorted(pts, key=lambda p: (p["err"], p[key])):
        if not env or p[key] < env[-1][key]:
            env.append(p)
    for a, b in pairwise(env):
        if a["err"] <= eps <= b["err"]:
            t = math.log(eps / a["err"]) / math.log(b["err"] / a["err"])
            return math.exp((1 - t) * math.log(a[key]) + t * math.log(b[key]))
    return None


def equal_error(pts, L, key, fmt, errors):
    """Markdown table of the cost `key` at equal error, linsolve and BUG in both layouts."""
    print("| max err | linsolve inter | BUG inter | linsolve super | BUG super |")
    print("|" + "---|" * 5)
    for eps in errors:
        cells = []
        for lay in ("inter", "super"):
            for bug in (False, True):
                sel = [p for k, p in pts.items() if k[:2] == (L, lay) and k[2].startswith("bug") == bug and k[2] not in SKIP]
                c = cost_at(sel, eps, key)
                cells.append("–" if c is None else format(c, fmt))
        print(f"| {eps:.1e} | " + " | ".join(cells) + " |")


def tables(path, npanels=4):
    pts = points(read([path]), npanels)
    for L in sorted({k[0] for k in pts}):
        print(f"\n### L = {L}\n")
        print("| method | $n$ | cutoff | layout | max err | $\\chi$ | $\\gamma$ | matvecs | products | eigen | svd/qr | weighted | expansion |")
        print("|" + "---|" * 13)
        order = [k for k in pts if k[0] == L]
        order.sort(key=lambda k: (not k[2].startswith("spec"), k[2] != "trap", -k[4], k[2], k[3], k[1]))
        for k in order:
            p, bug = pts[k], k[2].startswith("bug")
            print(
                f"| {k[2]} | {k[3]} | {k[4]:.0e} | {k[1]} | {p['err']:.2e} | {p['chi']:.0f} "
                f"| {format(p['gamma'], '.2f') if bug else '–'} | {p['nmatvec']:.0f} | {p['products']:.2e} "
                f"| {p['eigen']:.1e} | {p['svd']:.1e} | {p['weighted']:.2e} "
                f"| {format(100 * p['expand'], '.0f') + ' %' if bug else '–'} |"
            )
        for key in ("products", "weighted"):
            print(f"\n{key} at equal error (interpolated)\n")
            equal_error(pts, L, key, ".2e", (2e-2, 1e-2, 7e-3, 5e-3, 3e-3, 2e-3, 1.2e-3))


def provenance(paths):
    """One line on where the timed points come from; walltimes of different hosts do not mix."""
    seen = defaultdict(set)
    for p in paths:
        manifest = Path(p).with_name("manifest-m7.txt")
        if not manifest.is_file():
            sys.exit(f"{manifest} is missing")
        for word in manifest.read_text().split():
            k, _, v = word.partition("=")
            if k in ("host", "job", "commit", "dirty", "threads", "blas"):
                seen[k].add(v)
    if len(seen["host"]) != 1:
        sys.exit(f"points from different hosts: {sorted(seen['host'])}")
    return f"{len(paths)} files, " + ", ".join(f"{k} {'/'.join(sorted(v))}" for k, v in seen.items())


def timing(paths, npanels=4, counts=COUNTS):
    print(provenance(paths) + "\n")
    reps = defaultdict(lambda: defaultdict(list))
    for r in read(paths):
        reps[(int(r["L"]), r["layout"], r["method"], int(r["n"]), float(r["cutoff"]))][r["rep"]].append(r)
    ops, pts, change = points(read([counts]), npanels), {}, defaultdict(float)
    print("| L | layout | method | $n$ | cutoff | max err | reps | min s | median s | matvec | expansion | ns / op |")
    print("|" + "---|" * 12)
    for k in sorted(reps):
        full = [v for v in (complete(g, (k, rep), npanels) for rep, g in reps[k].items()) if v]
        if not full:
            continue
        wall = [sum(float(r["wall_s"]) for r in v) for v in full]
        best = full[wall.index(min(wall))]
        share = {t: 100 * sum(float(r[t]) for r in best) / min(wall) for t in ("t_matvec", "t_expand")}
        errs = {max(float(r["err"]) for r in v) for v in full}
        if len(errs) > 1:
            print(f"note: the reps of {k} differ in max err: {sorted(errs)}", file=sys.stderr)
        err = max(errs)
        pts[k] = {"err": err, "wall": min(wall)}
        per_op = "–"
        if k in ops:
            per_op = f"{1e9 * min(wall) / ops[k]['weighted']:.1f}"
            arm = "BUG" if k[2].startswith("bug") else "linsolve"
            change[arm] = max(change[arm], abs(err / ops[k]["err"] - 1))
        print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]:.0e} | {err:.2e} | {len(wall)} "
              f"| {min(wall):.1f} | {statistics.median(wall):.1f} | {share['t_matvec']:.0f} % "
              f"| {format(share['t_expand'], '.0f') + ' %' if k[2].startswith('bug') else '–'} | {per_op} |")
    if not pts:
        sys.exit(f"no trajectory has the panels 1 to {npanels}")
    for L in sorted({k[0] for k in pts}):
        print(f"\nL = {L}: minimum walltime in s at equal error (interpolated)\n")
        equal_error(pts, L, "wall", ".1f", (8e-3, 6e-3, 5e-3, 3e-3, 2e-3, 1.2e-3))
    print(f"\nlargest relative change of max err against {Path(counts).name}: "
          + ", ".join(f"{a} {c:.1e}" for a, c in sorted(change.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("mode", choices=("merge", "tables", "timing"))
    ap.add_argument("files", nargs="*")
    ap.add_argument("--panels", type=int, default=4)
    ap.add_argument("--counts", default=COUNTS)
    a = ap.parse_args()
    if a.panels < 1:
        ap.error("--panels must be at least 1")
    if a.mode == "merge" and len(a.files) >= 2:
        merge(a.files[0], a.files[1:])
    elif a.mode == "tables" and len(a.files) <= 1:
        tables(a.files[0] if a.files else COUNTS, a.panels)
    elif a.mode == "timing" and a.files:
        timing(a.files, a.panels, a.counts)
    else:
        sys.exit(__doc__)
