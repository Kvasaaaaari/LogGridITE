"""Summarise ref/m7_crossover.jl outputs into the tables of reports/m7-cost-audit-2026-12-17.md.

Usage (repository root):
    uv run python ref/m7_crossover_summary.py [outputs/m7_crossover] [--export test/fig/data]
                                              [--interrupted outputs/_interrupted/m7_crossover]

Reads   <root>/scan/*/scan_runs.csv      (directories ending in _oldexpand were run with the
                                          uncapped expansion and are relabelled <method>F;
                                          directories with tier e5c15 (M7_CUTOFF=1e-15) are
                                          relabelled <method>_c15),
        <root>/pilot/*/pilot_runs.csv, <root>/pilot/*/pilot_perstep.csv,
        <root>/time/*/time_runs.csv,
        and the scan and pilot CSVs of the same layout under the interrupted directory
        (default <root>/../_interrupted/<root name>): runs stopped on 2026-12-17 when the
        machine ran out of memory.  Every CSV row is a finished trajectory (a row is written
        only after the run ends); column "source" says where it was read (outputs or
        interrupted).  Column "status" is per scan: "finished" when the scan reached eps or
        its n_max (from the "n in [a, b]" line of its log.txt; 64, the harness default, when
        the log has none), "stopped" when it did not
        or when it was read from the interrupted directory, and "unknown" when the log has
        no n range (logs overwritten by a resumed run) and eps was not reached.
        Pilot rows from the interrupted directory have status "stopped".  Files there named
        otherwise (*_original.csv, *_partial.csv: duplicate reruns) are not read.  On a
        duplicate (config, method, n) the <root> row wins.
Prints  markdown tables: minimal substeps n* per panel reaching max_err <= eps, the
        timed runs at n* (min / median / max over reps), and m_K vs dt*Lambda.
With --export, writes the merged CSVs m7_crossover_{scan,time,pilot_runs,pilot_perstep}.csv
to the given directory (outputs/ is gitignored; test/fig/data/ is tracked, CSV only).
With --time-jobs, prints instead one line per (config, method) that reached eps,
"<env> <model> <horizon> <tier> <method> <n*>", for ref/m7_crossover_time.sh; uncapped PBUG
hits get a second line for the threaded variant (pbugF_mt, JULIA_NUM_THREADS=4), and a
finished pbugF scan without a hit is listed at its largest n (serial and threaded: the PBUG
multi-core column, not at eps).
"""

from __future__ import annotations

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EPS = {"e3": 1e-3, "e5": 1e-5}
HARNESS_NMAX = 64  # M7_NMAX default in ref/m7_crossover.jl; no scan used a larger value
ORDER = [
    "trap", "trap_sw4", "trap_c15", "spec4", "spec6", "spec6_sw4", "spec6_c15", "tdvp2",
    "tdvp1", "tdvp1F", "tdvp1t", "tdvp1tF", "bug", "bugF", "pbug", "pbugF", "pbugF_mt",
]


def read_rows(paths: list[Path], extra: dict | None = None) -> list[dict]:
    rows = []
    for p in paths:
        with p.open() as f:
            for r in csv.DictReader(f):
                if extra:
                    r.update(extra(p))
                rows.append(r)
    return rows


def fnum(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def method_key(m: str) -> tuple[int, str]:
    return (ORDER.index(m) if m in ORDER else len(ORDER), m)


def _variant(p: Path) -> dict:
    return {"_dir": p.parent.name, "_log": str(p.parent / "log.txt")}


def read_both(root: Path, stopped: Path | None, pattern: str, extra=None) -> list[dict]:
    """Rows of <root>/<pattern>, then <stopped>/<pattern>, tagged with "source"."""
    rows = []
    for base, source in ((root, "outputs"), (stopped, "interrupted")):
        if base is None or not base.is_dir():
            continue
        for r in read_rows(sorted(base.glob(pattern)), extra):
            r["source"] = source
            rows.append(r)
    return rows


def scan_nmax(logs: set[str]) -> int | None:
    """n_max of a scan from the last "n in [a, b]" line of its logs (None if absent)."""
    nmax = None
    for log in logs:
        path = Path(log)
        if path.is_file():
            found = re.findall(r"n in \[\d+, (\d+)\]", path.read_text(errors="replace"))
            if found:
                nmax = max(nmax or 0, int(found[-1]))
    return nmax


def scan_table(root: Path, stopped: Path | None = None) -> tuple[list[dict], dict]:
    rows = read_both(root, stopped, "scan/*/scan_runs.csv", _variant)
    for r in rows:
        if r["_dir"].endswith("_oldexpand"):
            r["method"] += "F"
        elif "_e5c15_" in r["_dir"]:
            r["method"] += "_c15"
        del r["_dir"]
    logs: dict[tuple, set[str]] = defaultdict(set)
    for r in rows:
        logs[(r["model"], r["horizon"], r["tier"], r["method"])].add(r.pop("_log"))
    # a (config, method, n) point can appear twice when a scan was relaunched; keep the first
    seen: set[tuple] = set()
    uniq = []
    for r in rows:
        k = (r["model"], r["horizon"], r["tier"], r["method"], r["n"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    rows = uniq
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["horizon"], r["tier"], r["method"])].append(r)
    best = {}
    for key, rs in groups.items():
        rs.sort(key=lambda r: int(r["n"]))
        eps = EPS[key[2]]
        hit = [r for r in rs if not r["failed"] and fnum(r["max_err"]) <= eps]
        nmax = scan_nmax(logs[key])
        if hit or int(rs[-1]["n"]) >= (nmax or HARNESS_NMAX):
            status = "finished"
        elif nmax is not None or any(r["source"] == "interrupted" for r in rs):
            status = "stopped"
        else:
            status = "unknown"
        for r in rs:
            r["status"] = status
        best[key] = (hit[0] if hit else None, rs)
    return rows, best


def print_scan(best: dict) -> None:
    configs = sorted({k[:3] for k in best}, key=lambda c: (c[0], c[1], c[2]))
    print("| model | horizon | eps | method | scan | n* | max_err(n*) | dtΛ_max | χ_max | χ_aux | nmatvec | σ_H² | ΔE/|E0| | max global res | frac ceiling | n tried: max_err |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in configs:
        for m in sorted({k[3] for k in best if k[:3] == c}, key=method_key):
            hit, rs = best[c + (m,)]
            tried = ", ".join(f"{r['n']}: {fnum(r['max_err']):.1e}" for r in rs)
            scan = rs[0]["status"]
            if hit is None:
                print(f"| {c[0]} | {c[1]} | {EPS[c[2]]:.0e} | {m} | {scan} | > {rs[-1]['n']} | – | – | – | – | – | – | – | – | – | {tried} |")
                continue
            print(
                f"| {c[0]} | {c[1]} | {EPS[c[2]]:.0e} | {m} | {scan} | {hit['n']} | {fnum(hit['max_err']):.2e} | "
                f"{fnum(hit['dtLambda_max']):.3g} | {hit['chi_max']} | {hit['chi_aux_max']} | {hit['nmatvec']} | "
                f"{fnum(hit['var_H']):.1e} | {fnum(hit['E_relerr']):.1e} | {fnum(hit['max_global_res']):.1e} | "
                f"{fnum(hit['frac_ceiling']):.2f} | {tried} |"
            )


def time_table(root: Path) -> list[dict]:
    rows = read_rows(sorted(root.glob("time/*/time_runs.csv")))
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["horizon"], r["tier"], r["method"], r["n"])].append(r)
    if not groups:
        return rows
    print("| model | horizon | eps | method | n | reps | wall min / median / max [s] | nmatvec | max_err | σ_H² | peak RSS [MiB] |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], method_key(k[3]))):
        rs = groups[key]
        w = sorted(fnum(r["wall_s"]) for r in rs)
        rss = max(fnum(r["peak_rss_mib"]) for r in rs)
        print(
            f"| {key[0]} | {key[1]} | {EPS[key[2]]:.0e} | {key[3]} | {key[4]} | {len(rs)} | "
            f"{w[0]:.2f} / {statistics.median(w):.2f} / {w[-1]:.2f} | {rs[0]['nmatvec']} | "
            f"{fnum(rs[0]['max_err']):.2e} | {fnum(rs[0]['var_H']):.1e} | {rss:.0f} |"
        )
    return rows


def mk_table(root: Path, stopped: Path | None = None) -> tuple[list[dict], list[dict]]:
    run_rows = read_both(root, stopped, "pilot/*/pilot_runs.csv")
    step_rows = read_both(root, stopped, "pilot/*/pilot_perstep.csv")
    for r in run_rows + step_rows:
        r["status"] = "finished" if r["source"] == "outputs" else "stopped"
    by = defaultdict(list)
    for r in step_rows:
        model = "_".join(r["label"].split("_")[:2])
        n = r["label"].split("_")[-2]
        kd = r["label"].split("_")[-1]
        by[(model, r["method"], n, kd)].append(r)
    print("| model | method | n | krylovdim | dtΛ per panel → mean m_K / ceiling fraction |")
    print("|---|---|---|---|---|")
    for key in sorted(by):
        if key[2] != "n1":
            continue
        cells = " · ".join(
            f"{fnum(r['dtLambda']):.3g}: {fnum(r['mK_mean']):.1f}/{fnum(r['frac_ceiling']):.2f}" for r in by[key]
        )
        print(f"| {key[0]} | {key[1]} | 1 | {key[3][2:]} | {cells} |")
    print()
    print("| model | arm | n | status | nmatvec | mK_max | mean m_K | ceiling frac | final-sweep max rel local res | max global res | max_err |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in run_rows:
        print(
            f"| {r['model']}_{r['horizon']} | {r['method']} | {r['n']} | {r['status']} | {r['nmatvec']} | {r['mK_max']} | "
            f"{fnum(r['mK_mean']):.2f} | {fnum(r['frac_ceiling']):.3f} | "
            f"{fnum(r['final_sweep_max_rel_local_res']):.1e} | {fnum(r['max_global_res']):.1e} | {fnum(r['max_err']):.3e} |"
        )
    return run_rows, step_rows


def export(dest: Path, name: str, rows: list[dict]) -> None:
    if not rows:
        return
    dest.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))  # union: newer rows add `commit`
    with (dest / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def print_time_jobs(best: dict) -> None:
    for key in sorted(best, key=lambda k: (k[0], k[1], k[2], method_key(k[3]))):
        hit, rs = best[key]
        model, horizon, tier, method = key
        # PBUG multi-core column: uncapped PBUG reaches eps nowhere at n <= 64 (report §6.3),
        # so a finished pbugF scan without a hit is timed at its largest n, serial and on
        # 4 threads; the timing table marks these points "not at eps" (their max_err is
        # in time_runs.csv).
        if hit is None and method == "pbugF" and rs[0]["status"] == "finished":
            n = rs[-1]["n"]
            print(f"- {model} {horizon} {tier} pbugF {n}")
            print(f"JULIA_NUM_THREADS=4 {model} {horizon} {tier} pbugF_mt {n}")
            continue
        # untruncated 1TDVP runs at near-full rank (chi ~ 246 of 256 at L = 16): not timed
        if hit is None or method in ("tdvp1", "tdvp1F"):
            continue
        env = "M7_CUTOFF=1e-15" if method.endswith("_c15") else "-"
        base = method.removesuffix("_c15")
        print(f"{env} {model} {horizon} {tier} {base} {hit['n']}")
        if base == "pbugF":
            print(f"JULIA_NUM_THREADS=4 {model} {horizon} {tier} pbugF_mt {hit['n']}")


def main(argv: list[str]) -> None:
    opts = {}
    for flag in ("--export", "--interrupted"):
        if flag in argv:
            opts[flag] = argv[argv.index(flag) + 1]
    args = [a for a in argv if not a.startswith("--") and a not in opts.values()]
    root = Path(args[0]) if args else Path("outputs/m7_crossover")
    stopped = Path(opts.get("--interrupted", root.parent / "_interrupted" / root.name))
    dest = Path(opts["--export"]) if "--export" in opts else None
    if "--time-jobs" in argv:
        print_time_jobs(scan_table(root, stopped)[1])
        return
    print("## minimal n per panel at max_err <= eps\n")
    scan_rows, best = scan_table(root, stopped)
    print_scan(best)
    print("\n## timed runs\n")
    time_rows = time_table(root)
    print("\n## Krylov budget (pilots)\n")
    run_rows, step_rows = mk_table(root, stopped)
    if dest is not None:
        export(dest, "m7_crossover_scan.csv", scan_rows)
        export(dest, "m7_crossover_time.csv", time_rows)
        export(dest, "m7_crossover_pilot_runs.csv", run_rows)
        export(dest, "m7_crossover_pilot_perstep.csv", step_rows)


if __name__ == "__main__":
    main(sys.argv[1:])
