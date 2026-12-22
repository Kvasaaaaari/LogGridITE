#!/usr/bin/env python3
"""Plot the Anderson impurity METTS Pomeranchuk curve (Zima et al. Fig. 3).

Reads archived `metts_summary.csv` and `chains/chain_*.csv` campaigns under
`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b*`
and writes:
  - test/fig/figures/fig3_anderson_metts_NB29_U8.png
  - test/fig/figures/fig3_anderson_metts_NB29_U8.pdf

All suppression values `1 - D(T) / D(0)` are referenced consistently to the
24-sweep DMRG ground-state double occupancy `D(0)` recorded in the clean
`beta = 128` (and `beta = 2, 8, 256`) summary CSVs.

Usage:
    uv run python scripts/plot_anderson_metts.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
CLUSTER_DIR = REPO_ROOT / "cluster_results"
FIG_DIR = REPO_ROOT / "test" / "fig" / "figures"

BETAS = (2, 8, 32, 128, 256)
CAMPAIGN_PREFIX = "anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b"
# b256 without suffix holds only the 2026-12 prep probe (18690468)
CAMPAIGN_SUFFIX = {256: "256-zmdqn300"}


def _t975(df: int) -> float:
    return float(stats.t.ppf(0.975, df))


def load_campaign(beta: int) -> dict[str, float | int]:
    """Load summary and basis-split statistics directly from archived CSVs."""
    cdir = CLUSTER_DIR / f"{CAMPAIGN_PREFIX}{CAMPAIGN_SUFFIX.get(beta, beta)}"
    summary_path = cdir / "metts_summary.csv"
    with summary_path.open(encoding="utf-8") as fh:
        summ = next(csv.DictReader(fh))

    burn_in = int(summ["burn_in"])
    cap_x = int(summ["maxdim"])
    cap_z = int(summ.get("maxdim_qn") or cap_x)
    chain_files = sorted((cdir / "chains").glob("chain_*.csv"))
    if not chain_files:
        raise FileNotFoundError(f"No chain CSVs found in {cdir / 'chains'}")

    z_means: list[float] = []
    x_means: list[float] = []
    z_sat = 0
    z_tot = 0
    x_sat = 0
    x_tot = 0

    for cf in chain_files:
        with cf.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        zs = [
            float(r["observable"])
            for r in rows
            if int(r["step"]) > burn_in and int(r["used_qn"]) == 1
        ]
        xs = [
            float(r["observable"])
            for r in rows
            if int(r["step"]) > burn_in and int(r["used_qn"]) == 0
        ]
        z_means.append(float(np.mean(zs)))
        x_means.append(float(np.mean(xs)))
        for r in rows:
            if int(r["step"]) > burn_in:
                chi = max(int(r["peak_chi_state"]), int(r["peak_chi_stage"]))
                if int(r["used_qn"]) == 1:
                    z_tot += 1
                    z_sat += int(chi >= cap_z)
                else:
                    x_tot += 1
                    x_sat += int(chi >= cap_x)

    n_chains = len(chain_files)
    tcrit = _t975(n_chains - 1)
    dz_arr = np.asarray(z_means, dtype=float)
    dx_arr = np.asarray(x_means, dtype=float)
    diff = dz_arr - dx_arr
    diff_se = float(np.std(diff, ddof=1) / math.sqrt(n_chains))

    return {
        "beta": beta,
        "T": 1.0 / beta,
        "n_chains": n_chains,
        "n_samples": int(summ["n_samples"]),
        "D0": float(summ["D0"]),
        "D_mean": float(summ["D_mean"]),
        "D_se": float(summ["D_se"]),
        "D_ci95": float(summ["D_ci95"]),
        "D_Z": float(np.mean(dz_arr)),
        "D_Z_ci95": tcrit * float(np.std(dz_arr, ddof=1) / math.sqrt(n_chains)),
        "D_X": float(np.mean(dx_arr)),
        "D_X_ci95": tcrit * float(np.std(dx_arr, ddof=1) / math.sqrt(n_chains)),
        "t_zx": float(np.mean(diff) / diff_se),
        "z_sat_pct": 100.0 * z_sat / z_tot,
        "x_sat_pct": 100.0 * x_sat / x_tot,
    }


def make_figure(records: list[dict[str, float | int]]) -> None:
    """Render two-panel Fig. 3 reproduction and write PNG/PDF outputs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Consistent 24-sweep DMRG ground-state reference (recorded in beta = 2, 8, 128, 256).
    rec_by_beta = {int(r["beta"]): r for r in records}
    d0_ref = float(rec_by_beta[128]["D0"])
    for b in (2, 8, 256):
        if abs(float(rec_by_beta[b]["D0"]) - d0_ref) > 1e-14:
            raise ValueError(f"Mismatched 24-sweep D0 between beta=128 and beta={b}")

    ts = np.array([float(r["T"]) for r in records])
    ds = np.array([float(r["D_mean"]) for r in records])
    d_cis = np.array([float(r["D_ci95"]) for r in records])

    supps = 1.0 - ds / d0_ref
    supp_cis = d_cis / d0_ref
    supp_z = np.array([1.0 - float(r["D_Z"]) / d0_ref for r in records])
    supp_z_ci = np.array([float(r["D_Z_ci95"]) / d0_ref for r in records])
    supp_x = np.array([1.0 - float(r["D_X"]) / d0_ref for r in records])
    supp_x_ci = np.array([float(r["D_X_ci95"]) / d0_ref for r in records])

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 11.0,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), constrained_layout=True)

    # --- Panel (a): Absolute double occupancy D(T) vs T ---
    ax1.axhline(
        d0_ref,
        color="#444444",
        linestyle="--",
        linewidth=1.2,
        label=rf"$D(0) = {d0_ref:.5f}$ (24-sweep DMRG)",
        zorder=1,
    )
    ax1.errorbar(
        ts,
        ds,
        yerr=d_cis,
        fmt="o-",
        color="#1f5aa6",
        ecolor="#1f5aa6",
        markersize=6.2,
        linewidth=1.5,
        capsize=3.5,
        label=r"METTS pooled (95% CI)",
        zorder=3,
    )

    # Clean non-overlapping annotations for beta values
    ann_a = {
        256: (0, -18),
        128: (0, -18),
        32: (-4, -18),
        8: (-24, -10),
        2: (-34, 8),
    }
    for r in records:
        b = int(r["beta"])
        t = float(r["T"])
        d = float(r["D_mean"])
        dx, dy = ann_a[b]
        ax1.annotate(
            rf"$\beta={b}$",
            xy=(t, d),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=9.2,
            color="#1f3b64",
        )

    ax1.set_xscale("log")
    ax1.set_xlim(2.2e-3, 0.9)
    ax1.set_ylim(0.032, 0.0625)
    ax1.set_xlabel(r"Temperature $T = 1/\beta$")
    ax1.set_ylabel(r"Impurity double occupancy $D(T) = \langle n_{d\uparrow} n_{d\downarrow} \rangle_\beta$")
    ax1.set_title(r"(a) Kondo Pomeranchuk dip in $D(T)$")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # --- Panel (b): Relative suppression 1 - D(T)/D(0) vs T (log-log) ---
    # Fermi-liquid T^2 guide anchored at beta = 32
    t_b32 = float(rec_by_beta[32]["T"])
    s_b32 = 1.0 - float(rec_by_beta[32]["D_mean"]) / d0_ref
    t_grid = np.geomspace(2.5e-3, 0.35, 100)
    s_fl = s_b32 * (t_grid / t_b32) ** 2
    ax2.loglog(
        t_grid,
        s_fl,
        color="#666666",
        linestyle=":",
        linewidth=1.4,
        label=r"Fermi-liquid $\propto T^2$ (anchored at $\beta=32$)",
        zorder=1,
    )

    # Basis-resolved markers slightly offset horizontally in log space for visibility
    ax2.errorbar(
        ts * 0.90,
        supp_z,
        yerr=supp_z_ci,
        fmt="s",
        mfc="white",
        mec="#c0392b",
        ecolor="#c0392b",
        markersize=5.2,
        linewidth=1.0,
        capsize=2.5,
        alpha=0.88,
        label=r"QN-$Z$ steps only (95% CI)",
        zorder=2,
    )
    ax2.errorbar(
        ts * 1.11,
        supp_x,
        yerr=supp_x_ci,
        fmt="^",
        mfc="white",
        mec="#2e8b57",
        ecolor="#2e8b57",
        markersize=5.4,
        linewidth=1.0,
        capsize=2.5,
        alpha=0.88,
        label=r"Dense-$X$ steps only (95% CI)",
        zorder=2,
    )
    ax2.errorbar(
        ts,
        supps,
        yerr=supp_cis,
        fmt="o-",
        color="#1f5aa6",
        ecolor="#1f5aa6",
        markersize=6.2,
        linewidth=1.6,
        capsize=3.5,
        label=r"METTS pooled (95% CI)",
        zorder=4,
    )

    # Annotate exact percentages and saturation regime cleanly
    ann_b = {
        256: (56, -8, "0.014%"),
        128: (52, -10, "0.072%"),
        32: (42, -16, "1.05%"),
        8: (42, -14, "10.8%"),
        2: (-8, -24, "40.9%"),
    }
    for r in records:
        b = int(r["beta"])
        t = float(r["T"])
        s = 1.0 - float(r["D_mean"]) / d0_ref
        dx, dy, pct = ann_b[b]
        ax2.annotate(
            rf"$\beta={b}$ ({pct})",
            xy=(t, s),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            color="#1f3b64",
        )

    ax2.text(
        0.98,
        0.03,
        "$Z$ and $X$ markers are drawn at $0.90\\,T$ and $1.11\\,T$ for visibility;\n"
        "all three points of one $\\beta$ have the same temperature",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#444444",
    )

    ax2.set_xlim(2.2e-3, 0.9)
    ax2.set_ylim(2.5e-5, 0.95)
    ax2.set_xlabel(r"Temperature $T = 1/\beta$")
    ax2.set_ylabel(r"Relative suppression $1 - D(T)/D(0)$")
    ax2.set_title(r"(b) Log–log scaling & $Z \leftrightarrow X$ basis check")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        r"Single-impurity Anderson model ($N_B = 29$, $U = 8$, $\varepsilon_d = -4$, "
        r"two-branch Fermion METTS, $\chi_{\max} = 200$; 300 for QN-$Z$ at $\beta = 256$)",
        fontsize=12.0,
    )

    out_png = FIG_DIR / "fig3_anderson_metts_NB29_U8.png"
    out_pdf = FIG_DIR / "fig3_anderson_metts_NB29_U8.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Wrote {out_png} and {out_pdf}")


def main() -> None:
    records = [load_campaign(b) for b in BETAS]
    make_figure(records)


if __name__ == "__main__":
    main()
