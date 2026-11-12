#!/usr/bin/env python3
"""Plot Fig. 1 and Fig. 2 comparisons from the CSVs written by compare_heisenberg.jl.

Reproduces the layout and curves of Fig. 1 and Fig. 2 in:
  J. P. Zima et al., "Fast Tensor Network Imaginary Time Evolution by Implicit
  Stepping on Logarithmic Grids", arXiv:2606.02930.

Usage:
    python test/fig/plot_compare.py [data_dir] [N] [tau_max]
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "data"
)
N = sys.argv[2] if len(sys.argv) > 2 else "16"
tau_max = sys.argv[3] if len(sys.argv) > 3 else "20"


def load_csv(fname):
    path = os.path.join(data_dir, fname)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.size == 0:
        return None
    return {
        k: np.atleast_1d(data[k])
        for k in data.dtype.names
    }


# ============================================================================
# FIGURE 1: CPU time, bond dimension χ inset, and overlap error vs τ
# ============================================================================
# Colors/markers follow Zima et al. Fig. 1 (k 's' TDVP, blue '^' Trap n=4,
# green '^' Trap n=8, orange '^' Trap n=16, red 'o' Spectral p=4); extra curves
# not plotted in the paper (Spectral p=6) use distinct purple 'v' '--'.
fig1_series = [
    ("compare_tdvp.csv",          r"TDVP ($\Delta\tau=0.1$)", "k",          "s", "-",  3.0),
    ("compare_trapezoid_n4.csv",  r"Trapezoid ($n=4$)",       "tab:blue",   "^", "-",  3.8),
    ("compare_trapezoid_n8.csv",  r"Trapezoid ($n=8$)",       "tab:green",  "^", "-",  3.2),
    ("compare_trapezoid_n16.csv", r"Trapezoid ($n=16$)",      "tab:orange", "^", "-",  3.0),
    ("compare_spectral_p4.csv",   r"Spectral ($p=4$)",        "tab:red",    "o", "-",  3.8),
    ("compare_spectral_p6.csv",   r"Spectral ($p=6$)",        "tab:purple", "v", "--", 3.8),
]


def _plot_last_decade_fit(ax, tau, t, color="0.55", lw=1.3):
    """Overlay a linear fit in log10(tau) over the late-time logarithmic tail."""
    mask = np.isfinite(tau) & np.isfinite(t) & (tau >= max(32.0, tau.max() / 16.0))
    if np.count_nonzero(mask) < 3:
        return
    lx = np.log10(tau[mask])
    slope, intercept = np.polyfit(lx, t[mask], 1)
    tau_fit = np.geomspace(tau[mask].min() * 0.85, tau[mask].max() * 1.15, 40)
    ax.plot(tau_fit, slope * np.log10(tau_fit) + intercept, "-", color=color, lw=lw, zorder=1)


def render_fig1(y_scale_time, out_stem, title_suffix=""):
    # Compact single-column aspect ratio matching Zima et al. Fig. 1
    fig1 = plt.figure(figsize=(5.6, 7.1))
    ax1 = fig1.add_axes([0.14, 0.54, 0.82, 0.40])
    ax2 = fig1.add_axes([0.14, 0.08, 0.82, 0.40])

    axin_chi = ax1.inset_axes([0.13, 0.56, 0.37, 0.39])
    axin_zoom = ax1.inset_axes([0.13, 0.14, 0.37, 0.35]) if y_scale_time == "linear" else None

    loaded = []
    max_t = 0.0
    max_chi = 0
    tau_vals = []
    spectral_curves = []

    for fname, label, color, marker, ls, ms in fig1_series:
        d = load_csv(fname)
        if d is None and fname == "compare_trapezoid_n4.csv":
            d = load_csv("compare_trapezoid.csv")
        if d is None:
            continue
        tau, t, chi, err = d["tau"], d["time"], d["chi"], d["err"]
        loaded.append(fname)
        max_t = max(max_t, float(np.nanmax(t)))
        max_chi = max(max_chi, int(np.nanmax(chi)))
        tau_vals.append(tau)

        # Thin guide line + paper-style markers
        ax1.plot(tau, t, ls, color=color, marker=marker, ms=ms, lw=0.85, alpha=0.92,
                 label=label, zorder=3)
        axin_chi.plot(tau, chi, ls, color=color, marker=marker, ms=2.0, lw=0.7, alpha=0.9)
        if axin_zoom is not None:
            axin_zoom.plot(tau, t, ls, color=color, marker=marker, ms=2.5, lw=0.8, alpha=0.92)
            if "spectral" in fname or "trapezoid_n4" in fname:
                spectral_curves.append((tau, t))
        if y_scale_time == "linear" and "trapezoid" in fname:
            _plot_last_decade_fit(ax1, tau, t)

        good = np.isfinite(err) & (err > 0)
        if np.any(good):
            ax2.plot(tau[good], err[good], ls, color=color, marker=marker, ms=ms,
                     lw=0.85, alpha=0.92, label=label)

    if not loaded:
        plt.close(fig1)
        return []

    if axin_zoom is not None:
        for tau_c, t_c in spectral_curves:
            _plot_last_decade_fit(axin_zoom, tau_c, t_c)

    all_tau = np.concatenate(tau_vals)
    x_lo = 0.08 if float(tau_max) >= 500 else max(1e-3, float(all_tau.min()) * 0.75)
    x_hi = 1400.0 if float(tau_max) >= 500 else float(all_tau.max()) * 1.25

    ax1.set_xscale("log")
    ax1.set_yscale(y_scale_time)
    ax1.set_xlim(x_lo, x_hi)
    if y_scale_time == "linear" and max_t > 0:
        ax1.set_ylim(-0.03 * max_t, max_t * 1.15)
    ax1.set_ylabel("CPU time (s)" if y_scale_time == "linear" else "CPU time (s)  [log]")
    ax1.grid(True, which="major", alpha=0.25)
    if y_scale_time == "linear":
        ax1.legend(loc="upper left", bbox_to_anchor=(0.51, 0.99), fontsize=7.6,
                   frameon=True, facecolor="white", framealpha=0.92)
    else:
        ax1.legend(loc="lower right", fontsize=7.6, frameon=True,
                   facecolor="white", framealpha=0.92)

    # Upper inset: χ_max on log y-axis matching paper Fig. 1
    axin_chi.set_xscale("log")
    axin_chi.set_yscale("log")
    axin_chi.set_xlim(x_lo, x_hi)
    if max_chi >= 80:
        axin_chi.set_ylim(4, max(350, max_chi * 1.6))
    axin_chi.yaxis.set_minor_formatter(plt.NullFormatter())
    axin_chi.set_ylabel(r"$\chi_{\max}$", fontsize=7.5, labelpad=1.5)
    axin_chi.tick_params(labelsize=6.5, pad=1.5)
    axin_chi.patch.set_alpha(0.95)
    axin_chi.grid(True, which="major", alpha=0.25)

    # Lower inset: zoom of CPU time for Spectral & early Trapezoid + grey O(log τ) fits
    if axin_zoom is not None:
        zoom_hi = 1650.0 if max_t > 2000 else max(4.8, max_t * 0.36)
        axin_zoom.set_xscale("log")
        axin_zoom.set_xlim(x_lo, x_hi)
        axin_zoom.set_ylim(-0.04 * zoom_hi, zoom_hi)
        axin_zoom.set_ylabel("CPU time (s)", fontsize=7.0, labelpad=1.5)
        axin_zoom.tick_params(labelsize=6.5, pad=1.5)
        axin_zoom.patch.set_alpha(0.95)
        axin_zoom.grid(True, which="major", alpha=0.25)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(x_lo, x_hi)
    if float(tau_max) >= 500:
        ax2.set_ylim(1e-6, 1.2e-1)
    ax2.set_xlabel(r"$\tau$")
    ax2.set_ylabel("Overlap error")
    ax2.grid(True, which="major", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True,
               facecolor="white", framealpha=0.92)

    fig1.suptitle(
        rf"Fig. 1 — Heisenberg chain ($L={N}$, $\tau_{{\max}}={tau_max}${title_suffix})",
        fontsize=10.2,
        y=0.985,
    )

    out_png = os.path.join(data_dir, f"{out_stem}.png")
    out_pdf = os.path.join(data_dir, f"{out_stem}.pdf")
    fig1.savefig(out_png, dpi=200, bbox_inches="tight")
    fig1.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig1)
    return loaded


loaded_fig1 = render_fig1("linear", f"fig1_compare_N{N}", r", $t\text{–}\log\tau$")
if loaded_fig1:
    render_fig1("log", f"fig1_loglog_N{N}", ", log-log ref.")
    print("Fig. 1 loaded:", ", ".join(loaded_fig1))


# ============================================================================
# FIGURE 2: Explicit Heun (Top) & Log-Grid TDVP (Bottom) for n = 2, 4, 8, 16
# ============================================================================
# Compact 1.48:1 aspect ratio and colors/markers matching Zima et al. Fig. 2
fig2_n_styles = [
    (2, "tab:blue", "o", "-"),
    (4, "tab:orange", "s", "-"),
    (8, "tab:green", "^", "-"),
    (16, "tab:red", "D", "-"),
]

thresholds = load_csv("compare_heun_thresholds.csv")
tau_crit_map = {}
if thresholds is not None:
    for n_val, tc_val in zip(thresholds["n"], thresholds["tau_crit"]):
        if np.isfinite(tc_val):
            tau_crit_map[int(n_val)] = float(tc_val)

fig2 = plt.figure(figsize=(5.6, 3.9))
ax_heun = fig2.add_axes([0.14, 0.53, 0.82, 0.39])
ax_tdvp = fig2.add_axes([0.14, 0.14, 0.82, 0.39], sharex=ax_heun)

loaded_fig2 = []
heun_err_vals, tdvp_err_vals, fig2_tau_vals = [], [], []
for nper, color, marker, ls in fig2_n_styles:
    # Top: Explicit Heun
    d_heun = load_csv(f"compare_heun_n{nper}.csv")
    if d_heun is not None:
        loaded_fig2.append(f"compare_heun_n{nper}.csv")
        tau, err = d_heun["tau"], d_heun["err"]
        good = np.isfinite(err) & (err > 0)
        if np.any(good):
            heun_err_vals.append(err[good])
            fig2_tau_vals.append(tau[good])
            ax_heun.plot(
                tau[good], err[good], ls, color=color, marker=marker,
                ms=3.5, lw=1.2, label=rf"$n={nper}$"
            )

    # Bottom: Log-grid TDVP
    d_tdvp = load_csv(f"compare_tdvp_log_n{nper}.csv")
    if d_tdvp is not None:
        loaded_fig2.append(f"compare_tdvp_log_n{nper}.csv")
        tau, err = d_tdvp["tau"], d_tdvp["err"]
        good = np.isfinite(err) & (err > 0)
        if np.any(good):
            tdvp_err_vals.append(err[good])
            fig2_tau_vals.append(tau[good])
            ax_tdvp.plot(
                tau[good], err[good], ls, color=color, marker=marker,
                ms=3.5, lw=1.2, label=rf"$n={nper}$"
            )

if loaded_fig2:
    all_tau2 = np.concatenate(fig2_tau_vals) if fig2_tau_vals else np.array([1e-2, 20.0])
    x2_lo = min(8e-3, float(all_tau2.min()) * 0.75)
    x2_hi = max(25.0, float(all_tau2.max()) * 1.25)

    ax_heun.set_xscale("log")
    ax_heun.set_yscale("log")
    ax_heun.set_xlim(x2_lo, x2_hi)
    y_h_lo = min(2e-5, float(np.min(np.concatenate(heun_err_vals))) * 0.5) if heun_err_vals else 2e-5
    ax_heun.set_ylim(y_h_lo, 4.5)
    ax_heun.tick_params(axis="x", labelbottom=False)
    ax_heun.set_ylabel("Overlap error", fontsize=9.5)
    ax_heun.grid(True, which="major", alpha=0.25)
    ax_heun.legend(loc="upper right", fontsize=7.6, frameon=True,
                   facecolor="white", framealpha=0.92)
    ax_heun.text(0.03, 0.87, "Explicit Heun", transform=ax_heun.transAxes,
                 fontsize=8.2, fontweight="bold")

    # Paper-style vertical stability threshold arrows from bottom of top panel
    for nper, color, _, _ in fig2_n_styles:
        if nper in tau_crit_map:
            tc = tau_crit_map[nper]
            ax_heun.annotate(
                "", xy=(tc, y_h_lo * 28.0), xytext=(tc, y_h_lo * 1.15),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=11),
                zorder=5,
            )

    ax_tdvp.set_xscale("log")
    ax_tdvp.set_yscale("log")
    ax_tdvp.set_xlim(x2_lo, x2_hi)
    y_t_hi = max(3e-3, float(np.max(np.concatenate(tdvp_err_vals))) * 2.0) if tdvp_err_vals else 2.0
    ax_tdvp.set_ylim(1e-6, y_t_hi)
    ax_tdvp.set_xlabel(r"$\tau$", fontsize=10)
    ax_tdvp.set_ylabel("Overlap error", fontsize=9.5)
    ax_tdvp.grid(True, which="major", alpha=0.25)
    ax_tdvp.text(0.03, 0.87, "Log-grid TDVP", transform=ax_tdvp.transAxes,
                 fontsize=8.2, fontweight="bold")

    fig2.suptitle(
        rf"Fig. 2 — Explicit Heun & Log-Grid TDVP ($L={N}$, $\tau_{{\max}}={tau_max}$)",
        fontsize=10.2,
        y=0.985,
    )

    out2_png = os.path.join(data_dir, f"fig2_compare_N{N}.png")
    out2_pdf = os.path.join(data_dir, f"fig2_compare_N{N}.pdf")
    fig2.savefig(out2_png, dpi=200, bbox_inches="tight")
    fig2.savefig(out2_pdf, bbox_inches="tight")
    print("Fig. 2 loaded:", ", ".join(loaded_fig2))
    print("wrote", out2_png)
plt.close(fig2)
