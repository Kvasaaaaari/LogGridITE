"""Summarise ref/m7_crossover.jl outputs into the tables of reports/m7-cost-audit-2026-12-17.md.

Usage (repository root):
    uv run python ref/m7_crossover_summary.py [outputs/m7_crossover] [--export test/fig/data]
                                              [--interrupted outputs/_interrupted/m7_crossover]
                                              [--time-root DIR ...]

Reads   <root>/scan/*/scan_runs.csv      (directories ending in _oldexpand were run with the
                                          uncapped expansion and are relabelled <method>F;
                                          directories with tier e5c15 (M7_CUTOFF=1e-15) are
                                          relabelled <method>_c15),
        <root>/pilot/*/pilot_runs.csv, <root>/pilot/*/pilot_perstep.csv,
        <root>/time/*/time_runs.csv, or with --time-root (repeatable) DIR/time/*/time_runs.csv
                                         of each DIR instead: a (model, horizon, tier)
                                         configuration is read from the last DIR that has it,
                                         so all methods of one configuration come from one
                                         job; columns "job", "host" and "cpu" come from
                                         DIR/manifest-samenode-*.txt (a run with a cutoff
                                         other than its tier default, from
                                          the `cutoff` column or, in files written before that
                                          column existed, from an M7_CUTOFF_<c> directory suffix,
                                          is relabelled <method>_c<k> for c = 1e-<k>),
        and the scan and pilot CSVs of the same layout under the interrupted directory
        (default <root>/../_interrupted/<root name>): runs stopped on 2026-12-17 when the
        machine ran out of memory.  Every CSV row is a finished trajectory (a row is written
        only after the run ends); column "source" says where it was read (outputs or
        interrupted).  Column "status" is per scan, decided in this order: "finished" when
        the scan reached eps or its largest n is at least its n_max (from the last
        "n in [a, b]" line of its log.txt; 64, the harness default, when the log has none),
        whichever directory its rows came from; otherwise "stopped" when its log has an
        n range or any of its rows was read from the interrupted directory; otherwise
        "unknown" (no n range in the log, e.g. a log overwritten by a resumed run).
        Pilot rows from the interrupted directory have status "stopped".  Files there named
        otherwise (*_original.csv, *_partial.csv: duplicate reruns) are not read.  On a
        duplicate (config, method, n) the <root> row wins.
        Every row gets a column "ncalls", the operator applications actually made: equal
        to "nmatvec" in files that have the "numops" column (written since R-34), and in
        older files "nmatvec" (then KrylovKit's numops, which omits one scalar-type probe
        call per GMRES local solve) plus the fixed number of local solves of the
        trajectory for trapezoid and spectral rows (local_solves_per_step; TDVP and BUG
        rows unchanged).  The tables print "ncalls".
        Scan rows of a threaded method (*_mt) whose manifest-m7.txt records threads=1 are
        dropped (a batch line cannot change the thread count of its process).
        <root>/repro/*/scan_runs.csv: the repeat test of the report (§6.7), exported as
        m7_crossover_repro.csv with columns "run" (directory) and "threads" (manifest).
Prints  markdown tables: minimal substeps n* per panel reaching max_err <= eps, the
        timed runs at n* (min / median / max over reps), and m_K vs dt*Lambda.
With --export, writes the merged CSVs m7_crossover_{scan,time,pilot_runs,pilot_perstep,repro}.csv
to the given directory (outputs/ is gitignored; test/fig/data/ is tracked, CSV only).
With --time-jobs, prints instead one line per (config, method) that reached eps,
"<env> <model> <horizon> <tier> <method> <n*>", for ref/m7_crossover_time.sh; uncapped PBUG
hits get a second line for the threaded variant (pbugF_mt, JULIA_NUM_THREADS=4), and a
finished pbugF scan without a hit is listed at its largest n (serial and threaded: the PBUG
multi-core column, not at eps).
"""

from __future__ import annotations

import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EPS = {"e3": 1e-3, "e5": 1e-5}
TIER_CUTOFF = {"e3": 1e-10, "e5": 1e-13}  # tier_cutoff in ref/m7_crossover.jl
MODEL_L = {"heis16": 16, "hub8": 8}
HORIZON_P = {"long": 10, "short": 5}  # horizon_grid in ref/m7_crossover.jl


def local_solves_per_step(method: str, L: int) -> int | None:
    """GMRES local solves per substep of a trapezoid / spectral arm (None: not GMRES).

    Trapezoid: nsweeps two-site sweeps over L - 1 bonds, both directions.  Spectral
    (stage MPS with L + 1 sites): nsweeps two-site sweeps over L bonds plus one
    one-site sweep over L + 1 sites (step! in ref/m7_crossover.jl; checked against
    n_local in pilot_perstep.csv: 60 / 98 for heis16, 28 / 50 for hub8).
    """
    base = re.sub(r"(_kd\d+|_c\d+)$", "", method)
    trap = {"trap": 2, "trap_sw4": 4, "trap_sw1": 1}
    spec = {"spec4": 2, "spec6": 2, "spec6_sw4": 4}
    if base in trap:
        return 2 * trap[base] * (L - 1)
    if base in spec:
        return 2 * spec[base] * L + 2 * (L + 1)
    return None


def add_ncalls(r: dict) -> dict:
    """Set r["ncalls"], the operator applications actually made (module docstring)."""
    if r.get("numops", "") != "":
        r["ncalls"] = r["nmatvec"]
        return r
    k = local_solves_per_step(r["method"], MODEL_L[r["model"]])
    if k is None:
        r["ncalls"] = r["nmatvec"]
    elif r["failed"]:
        r["ncalls"] = ""
    else:
        r["ncalls"] = str(int(r["nmatvec"]) + HORIZON_P[r["horizon"]] * int(r["n"]) * k)
    return r


def manifest_threads(d: Path) -> set[int]:
    path = d / "manifest-m7.txt"
    if not path.is_file():
        return set()
    return {int(t) for t in re.findall(r"\bthreads=(\d+)", path.read_text(errors="replace"))}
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
    return {"_dir": p.parent.name, "_log": str(p.parent / "log.txt"), "_threads": manifest_threads(p.parent)}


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
    single = [r for r in rows if r["method"].endswith("_mt") and r.pop("_threads") == {1}]
    for r in single:
        print(f"dropped {r['_dir']} n={r['n']}: threaded method run with threads=1", file=sys.stderr)
    rows = [r for r in rows if r not in single]
    for r in rows:
        r.pop("_threads", None)
        add_ncalls(r)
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
    print("| model | horizon | eps | method | scan | n* | max_err(n*) | dtΛ_max | χ_max | χ_aux | ncalls | σ_H² | ΔE/|E0| | max global res | frac ceiling | n tried: max_err |")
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
                f"{fnum(hit['dtLambda_max']):.3g} | {hit['chi_max']} | {hit['chi_aux_max']} | {hit['ncalls']} | "
                f"{fnum(hit['var_H']):.1e} | {fnum(hit['E_relerr']):.1e} | {fnum(hit['max_global_res']):.1e} | "
                f"{fnum(hit['frac_ceiling']):.2f} | {tried} |"
            )


def cutoff_suffix(r: dict, dirname: str) -> str:
    """'_c<k>' when the run used cutoff 1e-<k> instead of its tier default, else ''."""
    cut = fnum(r.get("cutoff", ""))
    if math.isnan(cut):  # NaN: file written before the cutoff column; use the directory name
        m = re.search(r"M7_CUTOFF_([0-9.eE+-]+)", dirname)
        cut = fnum(m.group(1)) if m else TIER_CUTOFF[r["tier"]]
    if cut == TIER_CUTOFF[r["tier"]] or cut <= 0:
        return ""
    k = -math.log10(cut)
    return f"_c{round(k)}" if abs(k - round(k)) < 1e-9 else f"_c{cut:g}"


def job_manifest(d: Path) -> dict:
    """job, host and cpu of the hpc/paper_samenode.sbatch job that wrote directory d."""
    info = {"job": "", "host": "", "cpu": ""}
    paths = sorted(d.glob("manifest-samenode-*.txt"))
    if not paths:
        return info
    for line in paths[0].read_text(errors="replace").splitlines():
        m = re.match(r"(host|cpu|job)=(\S.*?)(?: partition=.*)?$", line)
        if m and not info[m.group(1)]:
            info[m.group(1)] = m.group(2).strip()
    return info


def time_table(roots: list[Path]) -> list[dict]:
    """Timed runs; a configuration is read from the last root that has it (module docstring)."""
    rows: list[dict] = []
    for root in roots:
        new = read_rows(sorted(root.glob("time/*/time_runs.csv")), lambda p: {"_dir": p.parent.name})
        info = job_manifest(root)
        for r in new:
            r.update(info)
        configs = {(r["model"], r["horizon"], r["tier"]) for r in new}
        rows = [r for r in rows if (r["model"], r["horizon"], r["tier"]) not in configs] + new
    for r in rows:
        r["method"] += cutoff_suffix(r, r.pop("_dir"))
        add_ncalls(r)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["horizon"], r["tier"], r["method"], r["n"])].append(r)
    if not groups:
        return rows
    for job, cpu in sorted({(r["job"], r["cpu"]) for r in rows}):
        print(f"job {job or '?'}: {cpu or '?'}")
    print()
    print("| model | horizon | eps | method | n | job | reps | wall min / median / max [s] | ncalls | max_err | σ_H² | peak RSS [MiB] |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], method_key(k[3]))):
        rs = groups[key]
        w = sorted(fnum(r["wall_s"]) for r in rs)
        rss = max(fnum(r["peak_rss_mib"]) for r in rs)
        print(
            f"| {key[0]} | {key[1]} | {EPS[key[2]]:.0e} | {key[3]} | {key[4]} | {rs[0]['job']} | {len(rs)} | "
            f"{w[0]:.2f} / {statistics.median(w):.2f} / {w[-1]:.2f} | {rs[0]['ncalls']} | "
            f"{fnum(rs[0]['max_err']):.2e} | {fnum(rs[0]['var_H']):.1e} | {rss:.0f} |"
        )
    return rows


def mk_table(root: Path, stopped: Path | None = None) -> tuple[list[dict], list[dict]]:
    run_rows = read_both(root, stopped, "pilot/*/pilot_runs.csv")
    step_rows = read_both(root, stopped, "pilot/*/pilot_perstep.csv")
    for r in run_rows:
        add_ncalls(r)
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
    print("| model | arm | n | status | ncalls | mK_max | mean m_K | ceiling frac | final-sweep max rel local res | max global res | max_err |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in run_rows:
        print(
            f"| {r['model']}_{r['horizon']} | {r['method']} | {r['n']} | {r['status']} | {r['ncalls']} | {r['mK_max']} | "
            f"{fnum(r['mK_mean']):.2f} | {fnum(r['frac_ceiling']):.3f} | "
            f"{fnum(r['final_sweep_max_rel_local_res']):.1e} | {fnum(r['max_global_res']):.1e} | {fnum(r['max_err']):.3e} |"
        )
    return run_rows, step_rows


def repro_table(root: Path) -> list[dict]:
    """Repeat test (report §6.7): one row per run directory under <root>/repro."""
    rows = read_rows(
        sorted(root.glob("repro/*/scan_runs.csv")),
        lambda p: {"run": p.parent.name, "threads": ",".join(map(str, sorted(manifest_threads(p.parent))))},
    )
    for r in rows:
        add_ncalls(r)
    if rows:
        print("| run | point | threads | max_err | χ_max | χ_aux | ncalls |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print(
                f"| {r['run']} | {r['model']} {r['horizon']} {r['tier']} {r['method']} n={r['n']} | {r['threads']} | "
                f"{fnum(r['max_err']):.6e} | {r['chi_max']} | {r['chi_aux_max']} | {r['ncalls']} |"
            )
    return rows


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
    opts: dict[str, str] = {}
    time_roots: list[Path] = []
    args: list[str] = []
    it = iter(argv)
    for a in it:
        if a in ("--export", "--interrupted"):
            opts[a] = next(it)
        elif a == "--time-root":
            time_roots.append(Path(next(it)))
        elif not a.startswith("--"):
            args.append(a)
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
    time_rows = time_table(time_roots or [root])
    print("\n## Krylov budget (pilots)\n")
    run_rows, step_rows = mk_table(root, stopped)
    print("\n## repeat test\n")
    repro_rows = repro_table(root)
    if dest is not None:
        export(dest, "m7_crossover_scan.csv", scan_rows)
        export(dest, "m7_crossover_time.csv", time_rows)
        export(dest, "m7_crossover_pilot_runs.csv", run_rows)
        export(dest, "m7_crossover_pilot_perstep.csv", step_rows)
        export(dest, "m7_crossover_repro.csv", repro_rows)


if __name__ == "__main__":
    main(sys.argv[1:])
