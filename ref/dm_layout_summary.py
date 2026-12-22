"""Tables of the pre-M8 layout probe (ref/dm_layout_probe.jl).

usage:
  uv run python ref/dm_layout_summary.py merge <out.csv> <panels.csv>...
      concatenate dm_layout_panels.csv files and empty the timing columns (Mac counts)
  uv run python ref/dm_layout_summary.py tables [<counts.csv>]
      Markdown table per L and the operation counts at equal error
  uv run python ref/dm_layout_summary.py timing <panels.csv>...
      min / median walltime over the reps of every point (kng, dmlayout stage)

"weighted" = products + 4.5 eigen + 10 svd/qr in multiply-adds: 9 n^3 flops for a Hermitian
eigen decomposition and 20 m n min(m, n) for an SVD, textbook upper values.
"""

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
PANELS = 4
SKIP = ("bug0", "bugF")  # shown in the table, not used as the BUG arm at equal error


def read(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def merge(out, paths):
    rows = read(paths)
    fields = [c for c in rows[0] if c != "rep"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({**r, **dict.fromkeys(TIMING, "")})


def points(rows):
    """{(L, layout, method, n, cutoff): totals over the panels}; unfinished runs are left out."""
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["L"]), r["layout"], r["method"], int(r["n"]), float(r["cutoff"]))].append(r)
    out = {}
    for key, v in groups.items():
        if len(v) != PANELS:
            continue

        def col(c, v=v):
            return [float(r[c]) for r in v]

        m, e, s = (sum(col(c)) for c in ("macs", "eig_n3", "svd_n3"))
        expand = sum(col("macs_expand")) + EIG * sum(col("eig_n3_expand"))
        w = m + EIG * e + SVD * s
        out[key] = {
            "err": max(col("err")), "chi": max(col("chi")), "gamma": col("gamma")[-1],
            "nmatvec": sum(col("nmatvec")), "products": m, "eigen": e, "svd": s,
            "weighted": w, "expand": expand / w,
        }
    return out


def cost_at(pts, eps, key):
    """Cost at error eps: log-log interpolation along the cheapest points; None outside them."""
    env = []
    for p in sorted(pts, key=lambda p: p["err"]):
        if not env or p[key] < env[-1][key]:
            env.append(p)
    for a, b in pairwise(env):
        if a["err"] <= eps <= b["err"]:
            t = math.log(eps / a["err"]) / math.log(b["err"] / a["err"])
            return math.exp((1 - t) * math.log(a[key]) + t * math.log(b[key]))
    return None


def tables(path):
    pts = points(read([path]))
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
            print("| max err | linsolve inter | BUG inter | linsolve super | BUG super |")
            print("|" + "---|" * 5)
            for eps in (2e-2, 1e-2, 7e-3, 5e-3, 3e-3, 2e-3, 1.2e-3):
                cells = []
                for lay in ("inter", "super"):
                    for bug in (False, True):
                        sel = [p for k, p in pts.items() if k[:2] == (L, lay) and k[2].startswith("bug") == bug and k[2] not in SKIP]
                        c = cost_at(sel, eps, key)
                        cells.append("–" if c is None else f"{c:.2e}")
                print(f"| {eps:.1e} | " + " | ".join(cells) + " |")


def timing(paths):
    reps = defaultdict(lambda: defaultdict(list))
    for r in read(paths):
        reps[(int(r["L"]), r["layout"], r["method"], int(r["n"]), float(r["cutoff"]))][r["rep"]].append(r)
    print("| L | layout | method | $n$ | cutoff | max err | reps | min s | median s | expansion |")
    print("|" + "---|" * 10)
    for k in sorted(reps):
        full = [v for v in reps[k].values() if len(v) == PANELS]
        if not full:
            continue
        wall = [sum(float(r["wall_s"]) for r in v) for v in full]
        share = sum(float(r["t_expand"]) for v in full for r in v) / sum(wall)
        err = max(float(r["err"]) for r in full[0])
        print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]:.0e} | {err:.2e} | {len(wall)} "
              f"| {min(wall):.2f} | {statistics.median(wall):.2f} | {100 * share:.0f} % |")


if __name__ == "__main__":
    mode, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if mode == "merge" and len(args) >= 2:
        merge(args[0], args[1:])
    elif mode == "tables":
        tables(args[0] if args else COUNTS)
    elif mode == "timing" and args:
        timing(args)
    else:
        sys.exit(__doc__)
