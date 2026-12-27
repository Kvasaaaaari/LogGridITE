#!/usr/bin/env python3
"""BUG-FIG1: figure and summary table for reports/bug-fig1-2026-12-26.md.

    uv run python ref/bug_fig1_plot.py [<campaign_dir>]

Reads bug_fig1_*.csv of <campaign_dir> (default
cluster_results/paper-itensor-L100-P16-bugfig1) and the archived Fig. 1/2 curves with the
errors against refs_cache_v4 (…-fig1-final-refv4, …-fig12-samenode-refv4), prints one line
per arm and writes bug_fig1_L100.{png,pdf} to <campaign_dir>.
"""

from __future__ import annotations

import csv
import math
import sys
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "cluster_results"
FIG1 = RESULTS / "paper-itensor-L100-P16-fig1-final-refv4"
FIG2 = RESULTS / "paper-itensor-L100-P16-fig12-samenode-refv4"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED = "#191919", "#666666"
MAXDIM = 200
E0_ABS = 44.127739892938  # |E0| of compare_meta.csv
TAU_SPLIT = 16.0  # refs_cache_v4 holds the 1e-14 states up to here, the v3 states above

Curve = dict[str, list[float]]


def load(path: Path) -> Curve:
    """Columns of a curve CSV; `time` is the cumulative walltime of the steps."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    curve = {key: [float(r[key]) for r in rows] for key in rows[0]}
    if "wall_s" in curve:
        curve["time"] = list(accumulate(curve["wall_s"]))
    return curve


def summary(name: str, c: Curve) -> str:
    i = max(range(len(c["err"])), key=lambda j: c["err"][j])
    line = (
        f"{name:22s} peak {c['err'][i]:.2e} at tau {c['tau'][i]:<6g} terminal {c['err'][-1]:.2e}"
        f"  chi_max {max(c['chi']):.0f}  walltime {c['time'][-1]:.0f} s"
    )
    early = [t for tau, t in zip(c["tau"], c["time"], strict=True) if tau <= TAU_SPLIT]
    line += f" (tau <= 16: {early[-1]:.0f} s)"
    if "trunc_sum" in c:
        # weight w removed from a normalized state changes the metric by sqrt(w / 2)
        shift = math.sqrt(c["trunc_sum"][-1] / 2)
        line += f"  chi_aug_max {max(c['chi_aug']):.0f}  last truncation {shift:.1e}"
    return line


def time_shift(name: str, c: Curve, grid: Curve) -> str:
    """Share of the error that is a shift of the imaginary time, at the panel ends 1/2 to 64.

    E - E_ref = dtau dE_ref/dtau and sigma_H^2 = -(1/2) dE_ref/dtau give the shift dtau and
    the error sigma_H |dtau| / sqrt(2) it causes.  E_ref comes from the energies in `grid`,
    its derivative from a quadratic in log(tau) through three neighbouring points.
    """
    tau = grid["tau"]
    e_ref = [e - d * E0_ABS for e, d in zip(grid["E"], grid["dE_rel"], strict=True)]
    parts = []
    for t in (2.0**k for k in range(-1, 7)):
        i = next(j for j, x in enumerate(tau) if math.isclose(x, t))
        x = [math.log(tau[j] / t) for j in (i - 1, i, i + 1)]
        f = [e_ref[j] for j in (i - 1, i, i + 1)]
        slope = sum(
            -f[a] * (x[b] + x[d]) / ((x[a] - x[b]) * (x[a] - x[d]))
            for a, b, d in ((0, 1, 2), (1, 0, 2), (2, 0, 1))
        )  # dE_ref / dlog(tau)
        k = next(j for j, y in enumerate(c["tau"]) if math.isclose(y, t))
        rel = (c["E"][k] - e_ref[i]) / slope  # dtau / tau
        share = math.sqrt(-slope * t / 2) * abs(rel) / math.sqrt(2) / c["err"][k]
        parts.append(f"{t:g}: {100 * rel:+.2f}% {share:.2f}")
    return f"{name:10s} dtau/tau and share of err at tau = " + ", ".join(parts)


def main(campaign: Path) -> None:
    arms = {
        "BUG n=4": (load(campaign / "bug_fig1_bugF_n4.csv"), BLUE, "-"),
        "BUG n=8": (load(campaign / "bug_fig1_bugF_n8.csv"), BLUE, "--"),
        "Trap n=4": (load(FIG1 / "compare_trapezoid_sh_n4.csv"), ORANGE, "-"),
        "Trap n=8": (load(FIG1 / "compare_trapezoid_sh_n8.csv"), ORANGE, "--"),
        "Spectral p=6 hw_auto": (
            load(FIG1 / "compare_spectral_p6-hw-auto_p6.csv"),
            AQUA,
            "-",
        ),
        "log-grid TDVP n=4": (load(FIG2 / "compare_tdvp_log_n4.csv"), VIOLET, "-"),
    }
    capped = load(campaign / "bug_fig1_bug_n4.csv")
    for name, (c, _, _) in arms.items():
        print(summary(name, c))
    print(summary("BUG n=4, capped", capped))
    print(summary("Trap n=16", load(FIG1 / "compare_trapezoid_sh_n16.csv")))

    for name in ("BUG n=4", "BUG n=8", "Trap n=4", "Trap n=8"):
        print(time_shift(name, arms[name][0], arms["BUG n=8"][0]))

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK})
    fig, (ax_err, ax_t, ax_chi) = plt.subplots(
        3,
        1,
        figsize=(7.2, 9.2),
        sharex=True,
        height_ratios=[1.35, 1, 1],
        layout="constrained",
    )
    for name, (c, color, ls) in arms.items():
        ax_err.plot(c["tau"], c["err"], ls, color=color, lw=1.8, label=name)
        if "TDVP" not in name:  # timed on another CPU type
            ax_t.plot(c["tau"], c["time"], ls, color=color, lw=1.8)
    ends = [i for i, s in enumerate(capped["substep"]) if s == 4]
    for ax, key in ((ax_err, "err"), (ax_t, "time")):
        ax.plot(
            [capped["tau"][i] for i in ends],
            [capped[key][i] for i in ends],
            "o", mfc="white", mec=BLUE, mew=1.4, ms=5.5, label="BUG n=4, capped expansion",
        )  # fmt: skip
        ax.set_yscale("log")
    ax_err.set_ylim(5e-6, 2)
    ax_err.set_ylabel(r"overlap error $\sqrt{1-|\langle\psi|\psi_{\rm ref}\rangle|}$")
    ax_err.axvline(TAU_SPLIT, color=MUTED, lw=0.8, ls=":")
    ax_err.text(
        TAU_SPLIT * 0.9, 7e-6, "reference 1e-14", ha="right", fontsize=7.5, color=MUTED
    )
    ax_err.text(TAU_SPLIT * 1.1, 7e-6, "reference 1e-12", fontsize=7.5, color=MUTED)
    ax_err.legend(fontsize=8, ncols=2, loc="upper left", frameon=False)

    ax_t.set_ylabel("cumulative walltime (s)")
    for name, y in (
        ("BUG n=8", 1.2),
        ("BUG n=4", 0.95),
        ("Trap n=8", 1.2),
        ("Trap n=4", 1.0),
    ):
        c = arms[name][0]
        ax_t.text(1350, c["time"][-1] * y, name, fontsize=7.5, va="center")
    ax_t.text(1350, capped["time"][-1], "BUG n=4, capped", fontsize=7.5, va="center")
    ax_t.text(1350, 205, "Spectral p=6", fontsize=7.5, va="center")

    bug = arms["BUG n=4"][0]
    for key, ls, label in (
        ("chi", "-", r"$\chi$ after truncation"),
        ("chi_exp", "--", r"expanded $\chi_e$"),
        ("chi_aug", ":", r"augmented (at most $2\chi_e$)"),
    ):
        ax_chi.plot(bug["tau"], bug[key], ls, color=BLUE, lw=1.8, label=label)
    ax_chi.plot(
        bug["tau"], bug["mK_max"], "-", color=MUTED, lw=1.8, label=r"largest $m_K$"
    )
    ax_chi.axhline(MAXDIM, color=MUTED, lw=0.8)
    ax_chi.text(8.5e-3, MAXDIM * 1.12, f"maxdim = {MAXDIM}", fontsize=7.5, color=MUTED)
    ax_chi.set_yscale("log")
    ax_chi.set_ylabel("BUG n=4: bond dimension, $m_K$")
    ax_chi.set_xlabel(r"$\tau$")
    ax_chi.set_xscale("log")
    ax_chi.set_xlim(7e-3, 15000)
    ax_chi.legend(fontsize=8, loc="lower right", frameon=False)
    for ax in (ax_err, ax_t, ax_chi):
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(campaign / f"bug_fig1_L100.{ext}", dpi=170)


if __name__ == "__main__":
    main(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else RESULTS / "paper-itensor-L100-P16-bugfig1"
    )
