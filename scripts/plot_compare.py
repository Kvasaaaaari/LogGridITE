#!/usr/bin/env python3
"""Plot Fig. 1 and Fig. 2 comparisons from the CSVs written by compare_heisenberg.jl.

Reproduces the layout and curves of Fig. 1 and Fig. 2 in:
  J. P. Zima et al., "Fast Tensor Network Imaginary Time Evolution by Implicit
  Stepping on Logarithmic Grids", arXiv:2606.02930.

Usage:
    python scripts/plot_compare.py [data_dir] [N] [tau_max]
"""
import csv
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    REPO_ROOT, "test", "fig", "data"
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
has_v2_trap = (
    str(N) == "100"
    and os.path.isfile(os.path.join(data_dir, "compare_trapezoid_sh_n4.csv"))
    and os.path.isfile(os.path.join(data_dir, "compare_trapezoid_sh_n16.csv"))
)
has_v2_spec = (
    str(N) == "100"
    and os.path.isfile(os.path.join(data_dir, "compare_spectral_modal-tol6-v2_p6.csv"))
)
has_hw_auto_spec = (
    str(N) == "100"
    and os.path.isfile(os.path.join(data_dir, "compare_spectral_p6-hw-auto_p6.csv"))
)

fig1_series = [
    ("compare_tdvp.csv", r"TDVP ($\Delta\tau=0.1$)", "k", "s", "-", 3.0),
    (
        "compare_trapezoid_sh_n4.csv" if has_v2_trap else "compare_trapezoid_n4.csv",
        r"Trapezoid ($n=4$, $H_s$)" if has_v2_trap else r"Trapezoid ($n=4$)",
        "tab:blue", "^", "-", 3.8,
    ),
    (
        "compare_trapezoid_sh_n8.csv" if has_v2_trap else "compare_trapezoid_n8.csv",
        r"Trapezoid ($n=8$, $H_s$)" if has_v2_trap else r"Trapezoid ($n=8$)",
        "tab:green", "^", "-", 3.2,
    ),
    (
        "compare_trapezoid_sh_n16.csv" if has_v2_trap else "compare_trapezoid_n16.csv",
        r"Trapezoid ($n=16$, $H_s$)" if has_v2_trap else r"Trapezoid ($n=16$)",
        "tab:orange", "^", "-", 3.0,
    ),
]
if has_hw_auto_spec:
    if os.path.isfile(os.path.join(data_dir, "compare_spectral_p4-hw-auto_p4.csv")):
        fig1_series.append(
            ("compare_spectral_p4-hw-auto_p4.csv", r"Spectral ($p=4$, hw_auto)", "tab:cyan", "D", "-", 3.5)
        )
    fig1_series.append(
        ("compare_spectral_p6-hw-auto_p6.csv", r"Spectral ($p=6$, hw_auto)", "tab:red", "o", "-", 3.8)
    )
    if os.path.isfile(os.path.join(data_dir, "compare_spectral_modal-tol6-v2_p6.csv")):
        fig1_series.append(
            ("compare_spectral_modal-tol6-v2_p6.csv", r"Spectral ($p=6$, modal)", "tab:purple", "v", "--", 3.4)
        )
elif has_v2_spec:
    if os.path.isfile(os.path.join(data_dir, "compare_spectral_fast-v2_p4.csv")):
        fig1_series.append(
            ("compare_spectral_fast-v2_p4.csv", r"Spectral ($p=4$, fast-v2)", "tab:cyan", "D", "-", 3.6)
        )
    fig1_series.extend([
        ("compare_spectral_modal-tol6-v2_p6.csv", r"Spectral ($p=6$, modal-tol6)", "tab:red", "o", "-", 3.8),
        ("compare_spectral_modal-hyb-v2_p6.csv",  r"Spectral ($p=6$, modal-hyb)",  "tab:purple", "v", "--", 3.8),
    ])
else:
    fig1_series.extend([
        ("compare_spectral_p4.csv", r"Spectral ($p=4$)", "tab:red", "o", "-", 3.8),
        ("compare_spectral_p6.csv", r"Spectral ($p=6$)", "tab:purple", "v", "--", 3.8),
    ])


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
            if "spectral" in fname or "trapezoid_n4" in fname or "trapezoid_sh_n4" in fname:
                spectral_curves.append((tau, t))
        if y_scale_time == "linear" and ("trapezoid" in fname or "spectral" in fname):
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

    # Lower inset: zoom of CPU time (< 200 s for paper scale, matching Zima et al. Fig. 1)
    if axin_zoom is not None:
        zoom_hi = 200.0 if max_t > 200 else max(4.8, max_t * 0.36)
        axin_zoom.set_xscale("log")
        axin_zoom.set_xlim(x_lo, x_hi)
        axin_zoom.set_ylim(-0.04 * zoom_hi, zoom_hi)
        if zoom_hi == 200.0:
            axin_zoom.set_yticks([0, 50, 100, 150, 200])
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


is_radau_only = (
    os.path.isfile(os.path.join(data_dir, "compare_spectral_radau-p6-sw3_diag_p6.csv"))
    and not os.path.isfile(os.path.join(data_dir, "compare_trapezoid_sh_n4.csv"))
    and not os.path.isfile(os.path.join(data_dir, "compare_spectral_p6-hw-auto_p6.csv"))
)
loaded_fig1 = [] if is_radau_only else render_fig1("linear", f"fig1_compare_N{N}", r", $t\text{–}\log\tau$")
if loaded_fig1:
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
tdvp_halt_points = []
tdvp_log_stop_err = float(os.environ.get("ITE_TDVP_LOG_STOP_ERR", "0.2"))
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

    # Bottom: Log-grid TDVP (stop at last step below breakdown threshold)
    d_tdvp = load_csv(f"compare_tdvp_log_n{nper}.csv")
    if d_tdvp is not None:
        loaded_fig2.append(f"compare_tdvp_log_n{nper}.csv")
        tau, err = d_tdvp["tau"], d_tdvp["err"]
        good = np.isfinite(err) & (err > 0)
        if np.any(good):
            tau_g, err_g = tau[good], err[good]
            halted = False
            if np.isfinite(tdvp_log_stop_err) and tdvp_log_stop_err > 0:
                over = np.flatnonzero(err_g > tdvp_log_stop_err)
                if over.size > 0:
                    halted = True
                    cut = max(int(over[0]), 1)
                    tau_g, err_g = tau_g[:cut], err_g[:cut]
            tdvp_err_vals.append(err_g)
            fig2_tau_vals.append(tau_g)
            ax_tdvp.plot(
                tau_g, err_g, ls, color=color, marker=marker,
                ms=3.5, lw=1.2, label=rf"$n={nper}$"
            )
            if halted:
                tdvp_halt_points.append((float(tau_g[-1]), float(err_g[-1]), color, marker))

if loaded_fig2:
    all_tau2 = np.concatenate(fig2_tau_vals) if fig2_tau_vals else np.array([1e-2, 20.0])
    if float(tau_max) >= 500:
        x2_lo, x2_hi = 1e-2, 1e3
    else:
        x2_lo = min(8e-3, float(all_tau2.min()) * 0.75)
        x2_hi = max(25.0, float(all_tau2.max()) * 1.25)

    ax_heun.set_xscale("log")
    ax_heun.set_yscale("log")
    ax_heun.set_xlim(x2_lo, x2_hi)
    if float(tau_max) >= 500:
        y_h_lo = 1e-6
        ax_heun.set_ylim(y_h_lo, 2.0)
    else:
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
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.5, "mutation_scale": 11},
                zorder=5,
            )

    ax_tdvp.set_xscale("log")
    ax_tdvp.set_yscale("log")
    ax_tdvp.set_xlim(x2_lo, x2_hi)
    y_t_lo = 1e-6
    y_t_hi = max(3e-3, float(np.max(np.concatenate(tdvp_err_vals))) * 1.8) if tdvp_err_vals else 2.5e-3
    ax_tdvp.set_ylim(y_t_lo, y_t_hi)
    for tx, ty, color, marker in tdvp_halt_points:
        ax_tdvp.plot([tx], [ty], linestyle="None", color=color, marker=marker, ms=6.8, zorder=5)
        ax_tdvp.annotate(
            "", xy=(tx, ty * 0.78), xytext=(tx, y_t_lo * 1.15),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.5, "mutation_scale": 11},
            zorder=5,
        )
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


# ============================================================================
# DIRECT OVERLAY COMPARISONS AGAINST ZIMA ET AL. (arXiv:2606.02930) AT L = 100
# ============================================================================
def _pixel_box(W, H, x0, x1, y_top, y_bot):
    """Convert image pixel box (origin top-left) to normalized figure [l, b, w, h]."""
    return [x0 / W, (H - y_bot) / H, (x1 - x0) / W, (y_bot - y_top) / H]


def _make_side_by_side(left_path, right_path, out_stem, title_left, title_right):
    from PIL import Image
    im_l = Image.open(left_path)
    im_r = Image.open(right_path)
    h_fig = max(5.6 * im_l.height / im_l.width, 5.6 * im_r.height / im_r.width)
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.5, h_fig))
    axl.imshow(im_l)
    axl.axis("off")
    axl.set_title(title_left, fontsize=10.5, fontweight="bold", pad=8)
    axr.imshow(im_r)
    axr.axis("off")
    axr.set_title(title_right, fontsize=10.5, fontweight="bold", pad=8)
    plt.tight_layout(w_pad=1.5)
    sbs_png = os.path.join(data_dir, f"{out_stem}.png")
    sbs_pdf = os.path.join(data_dir, f"{out_stem}.pdf")
    fig.savefig(sbs_png, dpi=180, bbox_inches="tight")
    fig.savefig(sbs_pdf, bbox_inches="tight")
    plt.close(fig)
    print("wrote", sbs_png)


assets_dir = os.path.join(REPO_ROOT, "test", "fig", "assets")

if str(N) == "100" and loaded_fig1:
    crop1 = os.path.join(assets_dir, "zima2026_fig1_crop.png")
    if os.path.isfile(crop1):
        from PIL import Image
        im1 = Image.open(crop1)
        W1, H1 = im1.size  # 1097 x 1290
        fig_ov1 = plt.figure(figsize=(6.4, 6.4 * H1 / W1))
        ax_bg1 = fig_ov1.add_axes([0.0, 0.0, 1.0, 1.0])
        ax_bg1.imshow(im1)
        ax_bg1.axis("off")

        x1_max = 10.0 ** (3.0 + (1038.5 - 1002.4) / 207.1)
        xi1_max = 10.0 ** (3.0 + (571.5 - 559.5) / 70.5)

        ax_t = fig_ov1.add_axes(_pixel_box(W1, H1, 174.0, 1038.5, 39.5, 653.5))
        ax_chi = fig_ov1.add_axes(_pixel_box(W1, H1, 277.5, 571.5, 70.5, 279.0))
        ax_zm = fig_ov1.add_axes(_pixel_box(W1, H1, 277.5, 571.5, 321.5, 530.5))
        ax_err = fig_ov1.add_axes(_pixel_box(W1, H1, 174.0, 1038.5, 776.0, 1144.0))

        for ax in (ax_t, ax_chi, ax_zm, ax_err):
            ax.patch.set_alpha(0.0)
            ax.set_axis_off()

        ax_t.set_xscale("log"); ax_t.set_xlim(0.1, x1_max); ax_t.set_ylim(0.0, 5000.0)
        ax_chi.set_xscale("log"); ax_chi.set_yscale("log"); ax_chi.set_xlim(0.1, xi1_max); ax_chi.set_ylim(4.97, 208.5)
        ax_zm.set_xscale("log"); ax_zm.set_xlim(0.1, xi1_max); ax_zm.set_ylim(0.0, 200.0)
        ax_err.set_xscale("log"); ax_err.set_yscale("log"); ax_err.set_xlim(0.1, x1_max); ax_err.set_ylim(1e-6, 1e-1)

        for fname, label, color, marker, _, ms in fig1_series:
            d = load_csv(fname)
            if d is None and fname == "compare_trapezoid_n4.csv":
                d = load_csv("compare_trapezoid.csv")
            if d is None:
                continue
            tau, t, chi, err = d["tau"], d["time"], d["chi"], d["err"]
            kw = {"linestyle": "--", "color": color, "marker": marker, "mfc": "none",
                      "mec": color, "mew": 1.0, "lw": 1.45, "alpha": 0.92, "zorder": 6}
            ax_t.plot(tau, t, ms=ms * 0.9, label=f"QN {label}", **kw)
            ax_chi.plot(tau, chi, ms=ms * 0.55, **kw)
            ax_zm.plot(tau, t, ms=ms * 0.6, **kw)
            good = np.isfinite(err) & (err > 0)
            if np.any(good):
                ax_err.plot(tau[good], err[good], ms=ms * 0.9, **kw)

        leg = ax_t.legend(
            loc="lower right",
            bbox_to_anchor=(0.985, 0.455),
            fontsize=6.0,
            title="Dashed / open: QN Repro\n(Solid / filled: Paper Fig. 1)",
            title_fontsize=5.8,
            labelspacing=0.30,
            frameon=True,
            facecolor="white",
            framealpha=0.94,
        )
        leg.set_zorder(20)
        fig_ov1.suptitle(
            r"Direct Overlay: Zima et al. Fig. 1 (Solid) vs. QN Reproduction (Dashed, $L=100$)",
            fontsize=9.6,
            fontweight="bold",
            y=0.995,
        )
        ov1_png = os.path.join(data_dir, f"fig1_paper_vs_repro_N{N}.png")
        ov1_pdf = os.path.join(data_dir, f"fig1_paper_vs_repro_N{N}.pdf")
        fig_ov1.savefig(ov1_png, dpi=220, bbox_inches="tight")
        fig_ov1.savefig(ov1_pdf, bbox_inches="tight")
        plt.close(fig_ov1)
        print("wrote", ov1_png)
        _make_side_by_side(
            crop1,
            os.path.join(data_dir, f"fig1_compare_N{N}.png"),
            f"fig1_side_by_side_N{N}",
            "Original Paper (Zima et al. Fig. 1)",
            f"Our QN Reproduction (L={N}, P=16, maxdim=200)",
        )

if str(N) == "100" and loaded_fig2 and float(tau_max) >= 500:
    crop2 = os.path.join(assets_dir, "zima2026_fig2_crop.png")
    if os.path.isfile(crop2):
        from PIL import Image
        im2 = Image.open(crop2)
        W2, H2 = im2.size  # 1071 x 696
        fig_ov2 = plt.figure(figsize=(6.4, 6.4 * H2 / W2))
        ax_bg2 = fig_ov2.add_axes([0.0, 0.0, 1.0, 1.0])
        ax_bg2.imshow(im2)
        ax_bg2.axis("off")

        ax_h2 = fig_ov2.add_axes(_pixel_box(W2, H2, 198.0, 1005.0, 32.5, 289.0))
        ax_t2 = fig_ov2.add_axes(_pixel_box(W2, H2, 198.0, 1005.0, 289.0, 544.0))
        for ax in (ax_h2, ax_t2):
            ax.patch.set_alpha(0.0)
            ax.set_axis_off()
        ax_h2.set_xscale("log"); ax_h2.set_yscale("log")
        ax_h2.set_xlim(1e-2, 1e3); ax_h2.set_ylim(8.675e-7, 1.869)
        ax_t2.set_xscale("log"); ax_t2.set_yscale("log")
        ax_t2.set_xlim(1e-2, 1e3); ax_t2.set_ylim(9.142e-7, 1.874e-3)

        for nper, color, marker, _ in fig2_n_styles:
            d_heun = load_csv(f"compare_heun_n{nper}.csv")
            if d_heun is not None:
                tau, err = d_heun["tau"], d_heun["err"]
                good = np.isfinite(err) & (err > 0)
                if np.any(good):
                    ax_h2.plot(
                        tau[good], err[good], "--", color=color, marker=marker,
                        mfc="none", mec=color, mew=1.0, ms=3.4, lw=1.45, alpha=0.92,
                        label=rf"QN $n={nper}$", zorder=6,
                    )
            if nper in tau_crit_map:
                tc = tau_crit_map[nper]
                ax_h2.annotate(
                    "", xy=(tc, 8.675e-7 * 45.0), xytext=(tc, 8.675e-7 * 1.4),
                    arrowprops={"arrowstyle": "-|>", "color": color, "ls": "--", "lw": 1.2, "mutation_scale": 9},
                    zorder=6,
                )

            d_tdvp = load_csv(f"compare_tdvp_log_n{nper}.csv")
            if d_tdvp is not None:
                tau, err = d_tdvp["tau"], d_tdvp["err"]
                good = np.isfinite(err) & (err > 0)
                if np.any(good):
                    tau_g, err_g = tau[good], err[good]
                    halted = False
                    if np.isfinite(tdvp_log_stop_err) and tdvp_log_stop_err > 0:
                        over = np.flatnonzero(err_g > tdvp_log_stop_err)
                        if over.size > 0:
                            halted = True
                            cut = max(int(over[0]), 1)
                            tau_g, err_g = tau_g[:cut], err_g[:cut]
                    ax_t2.plot(
                        tau_g, err_g, "--", color=color, marker=marker,
                        mfc="none", mec=color, mew=1.0, ms=3.4, lw=1.45, alpha=0.92,
                        zorder=6,
                    )
                    if halted:
                        tx, ty = float(tau_g[-1]), float(err_g[-1])
                        ax_t2.plot(
                            [tx], [ty], linestyle="None", color=color, marker=marker,
                            mfc="none", mec=color, mew=1.5, ms=7.0, zorder=7,
                        )
                        ax_t2.annotate(
                            "", xy=(tx, ty * 0.72), xytext=(tx, 9.142e-7 * 1.4),
                            arrowprops={"arrowstyle": "-|>", "color": color, "ls": "--", "lw": 1.2, "mutation_scale": 9},
                            zorder=7,
                        )

        ax_h2.legend(
            loc="upper left",
            fontsize=6.5,
            title="Dashed / open: QN Repro",
            title_fontsize=6.3,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
        )
        fig_ov2.suptitle(
            r"Direct Overlay: Zima et al. Fig. 2 (Solid) vs. QN Reproduction (Dashed, $L=100, P=16$)",
            fontsize=9.4,
            fontweight="bold",
            y=0.995,
        )
        ov2_png = os.path.join(data_dir, f"fig2_paper_vs_repro_N{N}.png")
        ov2_pdf = os.path.join(data_dir, f"fig2_paper_vs_repro_N{N}.pdf")
        fig_ov2.savefig(ov2_png, dpi=220, bbox_inches="tight")
        fig_ov2.savefig(ov2_pdf, bbox_inches="tight")
        plt.close(fig_ov2)
        print("wrote", ov2_png)
        _make_side_by_side(
            crop2,
            out2_png,
            f"fig2_side_by_side_N{N}",
            "Original Paper (Zima et al. Fig. 2, P=16)",
            f"Our QN Reproduction (L={N}, P=16, tau_max={tau_max})",
        )

# ============================================================================
# L = 100 SPECTRAL ABLATION COMPARISON (4 ARMS VS BASELINE & TRAPEZOID)
# ============================================================================
if str(N) == "100":
    ablation_files = [
        "compare_spectral_init_p4.csv",
        "compare_spectral_modal_p6.csv",
        "compare_spectral_fast_p4.csv",
        "compare_spectral_schur_p4.csv",
        "compare_spectral_modal-tol6_p6.csv",
        "compare_spectral_modal-hyb_p6.csv",
        "compare_spectral_fast-v2_p4.csv",
        "compare_spectral_modal-tol6-v2_p6.csv",
        "compare_spectral_modal-hyb-v2_p6.csv",
    ]
    if not has_hw_auto_spec and any(os.path.isfile(os.path.join(data_dir, f)) for f in ablation_files):
        ablation_series = [
            ("compare_trapezoid_sh_n4.csv" if has_v2_trap else "compare_trapezoid_n4.csv",
             r"Trapezoid ($n=4$, $H_s$)" if has_v2_trap else r"Trapezoid ($n=4$, 414s)",
             "#1f77b4", "^", "--", 1.20, 0.75, 3.6),
            ("compare_spectral_p4.csv",         r"Base $p=4$ (euler+quad, 641s)",                     "#d62728", "o", ":",  1.15, 0.70, 3.3),
            ("compare_spectral_p6.csv",         r"Base $p=6$ (euler+quad, 569s)",                     "#9467bd", "v", ":",  1.15, 0.70, 3.3),
            ("compare_spectral_init_p4.csv",    r"R1 init ($p=4$, auto+quad, 530s)",                  "#ff7f0e", "s", "--", 1.20, 0.80, 3.4),
            ("compare_spectral_schur_p4.csv",   r"R1 schur ($p=4$, schur+modal, 559s)",               "#8c564b", "x", "-.", 1.15, 0.75, 3.8),
            ("compare_spectral_modal_p6.csv",   r"R1 modal ($p=6$, tol=1e-12, v1 ref, 438s)",         "#66c2a5", "D", "--", 1.25, 0.80, 3.5),
            ("compare_spectral_modal-tol6_p6.csv",    r"R2 modal-tol6 ($p=6$, v1 ref, 309s)",         "#80cdc1", "P", ":",  1.30, 0.80, 3.7),
            ("compare_spectral_modal-tol6-v2_p6.csv", r"R2 modal-tol6 ($p=6$, v2 ref, 353s)",         "#018571", "P", "-",  1.75, 1.00, 4.1),
            ("compare_spectral_modal-hyb_p6.csv",     r"R2 modal-hyb ($p=6$, v1 ref, 221s)",          "#74c476", "D", ":",  1.30, 0.80, 3.6),
            ("compare_spectral_modal-hyb-v2_p6.csv",  r"R2 modal-hyb ($p=6$, v2 ref, 328s)",          "#006d2c", "D", "-",  1.75, 1.00, 4.1),
            ("compare_spectral_fast_p4.csv",    r"R1 fast ($p=4$, auto>15, 219s)",                    "#fb9a99", "o", "--", 1.25, 0.80, 3.4),
            ("compare_spectral_fast-v2_p4.csv", r"R2 fast-v2 ($p=4$, auto>100 tol=1e-6, 181s)",       "#e31a1c", "o", "-",  1.70, 1.00, 4.0),
        ]
        fig_ab, (ax_t, ax_c, ax_e) = plt.subplots(3, 1, figsize=(6.8, 7.9), sharex=True)
        for fname, lbl, color, marker, ls, lw, alpha, ms in ablation_series:
            d = load_csv(fname)
            if d is None:
                continue
            tau = d["tau"]
            t_mask = np.isfinite(tau) & np.isfinite(d["time"]) & (tau > 0)
            c_mask = np.isfinite(tau) & np.isfinite(d["chi"]) & (tau > 0) & (d["chi"] > 0)
            e_mask = np.isfinite(tau) & np.isfinite(d["err"]) & (tau > 0) & (d["err"] > 0)
            if np.any(t_mask):
                ax_t.plot(tau[t_mask], d["time"][t_mask], ls, color=color, marker=marker,
                          lw=lw, ms=ms, alpha=alpha, label=lbl)
            if np.any(c_mask):
                ax_c.plot(tau[c_mask], d["chi"][c_mask], ls, color=color, marker=marker,
                          lw=lw, ms=ms, alpha=alpha)
            if np.any(e_mask):
                ax_e.plot(tau[e_mask], d["err"][e_mask], ls, color=color, marker=marker,
                          lw=lw, ms=ms, alpha=alpha)

        ax_t.set_xscale("log")
        ax_t.set_xlim(2.5e-2, 1.3e3)
        ax_t.set_ylabel("CPU time (s)", fontsize=9.5)
        ax_t.grid(True, which="major", alpha=0.25)
        ax_t.legend(loc="upper left", fontsize=5.8, ncol=2, frameon=True, framealpha=0.92, columnspacing=0.8)

        ax_c.set_xscale("log")
        ax_c.set_yscale("log")
        ax_c.axhline(200.0, color="0.45", ls=":", lw=0.9)
        ax_c.text(3.0e-2, 212.0, "maxdim = 200", fontsize=7.2, color="0.35")
        ax_c.set_ylim(3.5, 290.0)
        ax_c.set_ylabel(r"$\chi_{\mathrm{stage}}$ / $\chi_{\max}$", fontsize=9.5)
        ax_c.grid(True, which="major", alpha=0.25)

        ax_e.set_xscale("log")
        ax_e.set_yscale("log")
        ax_e.set_ylim(1e-5, 1.2e-1)
        ax_e.set_ylabel("Overlap error", fontsize=9.5)
        ax_e.set_xlabel(r"$\tau$", fontsize=10)
        ax_e.grid(True, which="major", alpha=0.25)

        fig_ab.suptitle(
            rf"Spectral Stiffness & Solver Ablation ($L={N}$, $\tau_{{\max}}={tau_max}$, $P=16$, QN)",
            fontsize=10.0,
            fontweight="bold",
            y=0.992,
        )
        fig_ab.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.6)
        ab_png = os.path.join(data_dir, f"fig1_spectral_ablation_L{N}.png")
        ab_pdf = os.path.join(data_dir, f"fig1_spectral_ablation_L{N}.pdf")
        fig_ab.savefig(ab_png, dpi=200, bbox_inches="tight")
        fig_ab.savefig(ab_pdf, bbox_inches="tight")
        plt.close(fig_ab)
        print("wrote", ab_png)

    # Shifted-MPO Trapezoid & v2 reference ablation plot
    if not has_hw_auto_spec and os.path.isfile(os.path.join(data_dir, "compare_trapezoid_sh_n16.csv")):
        trap_ab_series = [
            ("compare_trapezoid_n4.csv",              r"Old unshifted $n=4$ (v1 ref, 414s)",              "#6baed6", "^", ":",  1.15, 0.70, 3.0),
            ("compare_trapezoid_n8.csv",              r"Old unshifted $n=8$ (v1 ref, 1133s)",             "#74c476", "^", ":",  1.15, 0.70, 2.8),
            ("compare_trapezoid_n16.csv",             r"Old unshifted $n=16$ (v1 ref, 2107s)",            "#fdae6b", "^", ":",  1.15, 0.70, 2.6),
            ("compare_trapezoid_unsh-fix_n16.csv",    r"unsh-fix $n=16$ ($H$ + add\_cutoff, 262h, 3511s)", "#9467bd", "s", "-.", 1.50, 0.90, 3.2),
            ("compare_trapezoid_sh_n4.csv",           r"Shifted $H_s$ $n=4$ (hua02, 952s)",               "#1f77b4", "^", "-",  1.60, 0.95, 3.8),
            ("compare_trapezoid_sh_n8.csv",           r"Shifted $H_s$ $n=8$ (hua02, 2567s)",              "#2ca02c", "^", "-",  1.60, 0.95, 3.5),
            ("compare_trapezoid_sh_n16.csv",          r"Shifted $H_s$ $n=16$ (262h, 1622s)",              "#ff7f0e", "^", "-",  1.70, 1.00, 3.3),
            ("compare_spectral_modal-tol6-v2_p6.csv", r"Spectral $p=6$ modal-tol6 (v2 ref, 353s)",        "#d62728", "o", "-",  1.70, 1.00, 3.9),
        ]
        fig_ta, (ax_tt, ax_tc, ax_te) = plt.subplots(3, 1, figsize=(6.8, 7.9), sharex=True)
        for fname, lbl, color, marker, ls, lw, alpha, ms in trap_ab_series:
            d = load_csv(fname)
            if d is None:
                continue
            tau = d["tau"]
            t_mask = np.isfinite(tau) & np.isfinite(d["time"]) & (tau > 0)
            c_mask = np.isfinite(tau) & np.isfinite(d["chi"]) & (tau > 0) & (d["chi"] > 0)
            e_mask = np.isfinite(tau) & np.isfinite(d["err"]) & (tau > 0) & (d["err"] > 0)
            if np.any(t_mask):
                ax_tt.plot(tau[t_mask], d["time"][t_mask], ls, color=color, marker=marker,
                           lw=lw, ms=ms, alpha=alpha, label=lbl)
            if np.any(c_mask):
                ax_tc.plot(tau[c_mask], d["chi"][c_mask], ls, color=color, marker=marker,
                           lw=lw, ms=ms, alpha=alpha)
            if np.any(e_mask):
                ax_te.plot(tau[e_mask], d["err"][e_mask], ls, color=color, marker=marker,
                           lw=lw, ms=ms, alpha=alpha)

        ax_tt.set_xscale("log")
        ax_tt.set_xlim(2.5e-2, 1.3e3)
        ax_tt.set_ylabel("CPU time (s)", fontsize=9.5)
        ax_tt.grid(True, which="major", alpha=0.25)
        ax_tt.legend(loc="upper left", fontsize=5.8, ncol=2, frameon=True, framealpha=0.92, columnspacing=0.8)

        ax_tc.set_xscale("log")
        ax_tc.set_yscale("log")
        ax_tc.axhline(200.0, color="0.45", ls=":", lw=0.9)
        ax_tc.text(3.0e-2, 212.0, "maxdim = 200", fontsize=7.2, color="0.35")
        ax_tc.set_ylim(1.8, 290.0)
        ax_tc.set_ylabel(r"$\chi_{\max}$ / $\chi_{\mathrm{stage}}$", fontsize=9.5)
        ax_tc.grid(True, which="major", alpha=0.25)

        ax_te.set_xscale("log")
        ax_te.set_yscale("log")
        ax_te.set_ylim(5e-6, 1.2e-1)
        ax_te.set_ylabel("Overlap error", fontsize=9.5)
        ax_te.set_xlabel(r"$\tau$", fontsize=10)
        ax_te.grid(True, which="major", alpha=0.25)

        fig_ta.suptitle(
            rf"Shifted-MPO Trapezoid & v2 Reference Ablation ($L={N}$, $\tau_{{\max}}={tau_max}$, $P=16$, QN)",
            fontsize=10.0,
            fontweight="bold",
            y=0.992,
        )
        fig_ta.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.6)
        ta_png = os.path.join(data_dir, f"fig1_trapezoid_shift_ablation_L{N}.png")
        ta_pdf = os.path.join(data_dir, f"fig1_trapezoid_shift_ablation_L{N}.pdf")
        fig_ta.savefig(ta_png, dpi=200, bbox_inches="tight")
        fig_ta.savefig(ta_pdf, bbox_inches="tight")
        plt.close(fig_ta)
        print("wrote", ta_png)


# ============================================================================
# L = 100 PHASE 2 SPECTRAL DIAGNOSTIC (:hw, :hw_auto, INTERIOR, & RESIDUAL)
# ============================================================================
def _load_csv_rows(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows or None


def _plot_interior_panels(ax, path, color, ls, lw, alpha, label):
    rows = _load_csv_rows(path)
    if not rows:
        return
    panels = {}
    for r in rows:
        panels.setdefault(int(float(r["panel"])), []).append(
            (float(r["tau"]), float(r["err_poly"]))
        )
    labeled = False
    for pid in sorted(panels):
        pts = panels[pid]
        taus = np.array([pt[0] for pt in pts], dtype=float)
        errs = np.array([pt[1] for pt in pts], dtype=float)
        mask = np.isfinite(taus) & np.isfinite(errs) & (taus > 0) & (errs > 0)
        if not np.any(mask):
            continue
        ax.plot(
            taus[mask],
            errs[mask],
            ls,
            color=color,
            lw=lw,
            alpha=alpha,
            label=label if not labeled else None,
        )
        labeled = True


if str(N) == "100" and os.path.isfile(
    os.path.join(data_dir, "compare_spectral_p6-hw-auto_diag_p6.csv")
):
    abs_data = os.path.abspath(data_dir)
    parent_dir = os.path.dirname(abs_data)
    p1_dir = os.path.join(parent_dir, "paper-itensor-L100-P16-spectral-diag")
    sn_dir = os.path.join(parent_dir, "paper-itensor-L100-P16-fig12-samenode")

    fig_p2, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(7.4, 9.2), sharex=True)

    # Panel (a): Endpoint Overlap Error vs tau
    sibling_refs = [
        (os.path.join(sn_dir, "compare_trapezoid_sh_n4.csv"),
         r"Trapezoid ($n=4$, $H_s$)", "#1f77b4", "^", "--", 1.25, 0.80, 3.6),
        (os.path.join(p1_dir, "compare_spectral_p4-quad-m400_p4.csv"),
         r"P1 $p=4$ :quad ($m=400$)", "#a6bddb", "s", ":", 1.25, 0.85, 3.3),
        (os.path.join(p1_dir, "compare_spectral_p6-quad-m400_p6.csv"),
         r"P1 $p=6$ :quad ($m=400$)", "0.50", "v", ":", 1.30, 0.85, 3.4),
    ]
    for fpath, lbl, color, marker, ls, lw, alpha, ms in sibling_refs:
        rows = _load_csv_rows(fpath)
        if not rows:
            continue
        taus = np.array([float(r["tau"]) for r in rows])
        errs = np.array([float(r["err"]) for r in rows])
        mask = np.isfinite(taus) & np.isfinite(errs) & (taus > 0) & (errs > 0)
        if np.any(mask):
            ax_a.plot(taus[mask], errs[mask], ls, color=color, marker=marker,
                      lw=lw, ms=ms, alpha=alpha, label=lbl)

    p2_arms = [
        ("compare_spectral_p4-hw_p4.csv",         r"P2 $p=4$ :hw (sw=2, 306s)",      "#ff7f0e", "s", "--", 1.35, 0.90, 3.6),
        ("compare_spectral_p4-hw-sw3_p4.csv",     r"P2 $p=4$ :hw (sw=3, 594s)",      "#b15928", "D", "-.", 1.40, 0.90, 3.5),
        ("compare_spectral_p4-hw-auto_p4.csv",    r"P2 $p=4$ :hw_auto (sw=2, 176s)", "#e31a1c", "^", "-",  1.45, 0.92, 3.8),
        ("compare_spectral_p6-hw_p6.csv",         r"P2 $p=6$ :hw (sw=3, 245s)",      "#984ea3", "P", "--", 1.50, 0.95, 4.0),
        ("compare_spectral_p6-modal-diag_p6.csv", r"P2 $p=6$ :modal (sw=3, 280s)",   "#377eb8", "x", "-.", 1.45, 0.90, 4.0),
        ("compare_spectral_p6-hw-auto_p6.csv",    r"P2 $p=6$ :hw_auto (sw=3, 284s)", "#018571", "o", "-",  2.00, 1.00, 4.3),
    ]
    for fname, lbl, color, marker, ls, lw, alpha, ms in p2_arms:
        rows = _load_csv_rows(os.path.join(data_dir, fname))
        if not rows:
            continue
        taus = np.array([float(r["tau"]) for r in rows])
        errs = np.array([float(r["err"]) for r in rows])
        mask = np.isfinite(taus) & np.isfinite(errs) & (taus > 0) & (errs > 0)
        if np.any(mask):
            ax_a.plot(taus[mask], errs[mask], ls, color=color, marker=marker,
                      lw=lw, ms=ms, alpha=alpha, label=lbl)

    ax_a.axvline(6.0, color="0.35", ls=":", lw=1.1)
    ax_a.text(6.8, 1.8e-5, r":hw $\rightarrow$ :modal (P9, $h=4$)", fontsize=7.6, color="0.25")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(2.5e-2, 1.3e3)
    ax_a.set_ylim(3e-6, 2.5e0)
    ax_a.set_ylabel("Endpoint overlap error", fontsize=9.5)
    ax_a.set_title("(a) Panel-Endpoint Overlap Error: Phase 1 vs. Phase 2", fontsize=9.8, loc="left", pad=4)
    ax_a.grid(True, which="major", alpha=0.25)
    ax_a.legend(loc="upper left", fontsize=6.3, ncol=2, frameon=True, framealpha=0.92, columnspacing=0.9)

    # Panel (b): 256-Point Intra-Panel Polynomial Evaluation (eval_stage_mps)
    _plot_interior_panels(
        ax_b,
        os.path.join(data_dir, "compare_spectral_p4-hw-auto_interior_p4.csv"),
        "#e31a1c", "-", 1.15, 0.80, r"$p=4$ :hw_auto interior (16 pts/panel)",
    )
    _plot_interior_panels(
        ax_b,
        os.path.join(data_dir, "compare_spectral_p6-modal-diag_interior_p6.csv"),
        "#377eb8", "--", 1.15, 0.78, r"$p=6$ :modal interior (16 pts/panel)",
    )
    _plot_interior_panels(
        ax_b,
        os.path.join(data_dir, "compare_spectral_p6-hw-auto_interior_p6.csv"),
        "#018571", "-", 1.45, 0.95, r"$p=6$ :hw_auto interior (16 pts/panel)",
    )
    rows_p6_hwa = _load_csv_rows(os.path.join(data_dir, "compare_spectral_p6-hw-auto_p6.csv"))
    if rows_p6_hwa:
        taus = np.array([float(r["tau"]) for r in rows_p6_hwa])
        errs = np.array([float(r["err"]) for r in rows_p6_hwa])
        ax_b.plot(taus, errs, "o", color="#018571", ms=4.2, zorder=5,
                  label=r"$p=6$ :hw_auto panel endpoints")

    ax_b.axvline(6.0, color="0.35", ls=":", lw=1.1)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_ylim(3e-5, 1.2e-1)
    ax_b.set_ylabel("Intra-panel overlap error", fontsize=9.5)
    ax_b.set_title(r"(b) 256-Point Intra-Panel Polynomial Error ($\mathrm{eval\_stage\_mps}$)", fontsize=9.8, loc="left", pad=4)
    ax_b.grid(True, which="major", alpha=0.25)
    ax_b.legend(loc="upper right", fontsize=7.0, ncol=1, frameon=True, framealpha=0.92)

    # Panel (c): Relative Stage Residual (left log axis) & chi_state (right linear axis)
    diag_res_arms = [
        ("compare_spectral_p4-hw_diag_p4.csv",      r"$p=4$ :hw (sw=2) residual",      "#ff7f0e", "s", "--"),
        ("compare_spectral_p4-hw-sw3_diag_p4.csv",  r"$p=4$ :hw (sw=3) residual",      "#b15928", "D", "-."),
        ("compare_spectral_p6-hw-auto_diag_p6.csv", r"$p=6$ :hw_auto (sw=3) residual", "#018571", "o", "-"),
    ]
    h1, l1 = [], []
    ref_taus, ref_vals = [], []
    for fname, lbl, color, marker, ls in diag_res_arms:
        drows = _load_csv_rows(os.path.join(data_dir, fname))
        if not drows:
            continue
        taus = np.array([float(r["tau"]) for r in drows])
        res = np.array([float(r["rel_residual"]) for r in drows])
        hs = np.array([float(r["h"]) for r in drows])
        mask = np.isfinite(taus) & np.isfinite(res) & (taus > 0) & (res > 0)
        if np.any(mask):
            ln, = ax_c.plot(taus[mask], res[mask], ls, color=color, marker=marker,
                            lw=1.45, ms=3.8, label=lbl)
            h1.append(ln)
            l1.append(lbl)
        if len(ref_taus) == 0 and np.any(hs >= 16):
            rm = hs >= 16
            ref_taus = taus[rm]
            ref_vals = 2.4e-4 * hs[rm]
    if len(ref_taus):
        ln_ref, = ax_c.plot(ref_taus, ref_vals, ":", color="0.25", lw=1.4,
                            label=r"$2.4 \times 10^{-4}\,h$ scaling")
        h1.append(ln_ref)
        l1.append(r"$2.4 \times 10^{-4}\,h$ scaling")

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_ylim(1.5e-5, 3.5e-1)
    ax_c.set_ylabel("Relative stage residual", fontsize=9.5)
    ax_c.set_xlabel(r"$\tau$", fontsize=10)
    ax_c.set_title(r"(c) Coupled Stage Residual and Final State Bond Dimension $\chi_{\mathrm{state}}$", fontsize=9.8, loc="left", pad=4)
    ax_c.grid(True, which="major", alpha=0.25)

    ax_c2 = ax_c.twinx()
    diag_chi_arms = [
        ("compare_spectral_p4-hw_diag_p4.csv",      r"$p=4$ :hw $\chi_{\mathrm{state}}$",      "#ff7f0e", ":"),
        ("compare_spectral_p6-hw_diag_p6.csv",      r"$p=6$ :hw $\chi_{\mathrm{state}}$",      "#984ea3", "--"),
        ("compare_spectral_p6-hw-auto_diag_p6.csv", r"$p=6$ :hw_auto $\chi_{\mathrm{state}}$", "#018571", "--"),
    ]
    h2, l2 = [], []
    for fname, lbl, color, ls in diag_chi_arms:
        drows = _load_csv_rows(os.path.join(data_dir, fname))
        if not drows:
            continue
        taus = np.array([float(r["tau"]) for r in drows])
        chis = np.array([float(r["chi_state"]) for r in drows])
        mask = np.isfinite(taus) & np.isfinite(chis) & (taus > 0) & (chis > 0)
        if np.any(mask):
            ln, = ax_c2.plot(taus[mask], chis[mask], ls, color=color, lw=1.20, alpha=0.82, label=lbl)
            h2.append(ln)
            l2.append(lbl)
    ax_c2.set_ylim(0, 225)
    ax_c2.set_ylabel(r"$\chi_{\mathrm{state}}$", fontsize=9.5)
    ax_c.axvline(6.0, color="0.35", ls=":", lw=1.1)
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.4, ncol=2, frameon=True, framealpha=0.92, columnspacing=0.9)

    fig_p2.suptitle(
        rf"Phase 2 Spectral Diagnostic ($L={N}$, $\tau_{{\max}}={tau_max}$, $P=16$, $H_s$, $\mathrm{{tol}}=10^{{-6}}$, QN)",
        fontsize=10.2,
        fontweight="bold",
        y=0.992,
    )
    fig_p2.tight_layout(rect=(0, 0, 1, 0.978), h_pad=0.75)
    p2_png = os.path.join(data_dir, f"fig1_spectral_phase2_diag_L{N}.png")
    p2_pdf = os.path.join(data_dir, f"fig1_spectral_phase2_diag_L{N}.pdf")
    fig_p2.savefig(p2_png, dpi=200, bbox_inches="tight")
    fig_p2.savefig(p2_pdf, bbox_inches="tight")
    plt.close(fig_p2)
    print("wrote", p2_png)


# ============================================================================
# L = 100 SAME-NODE RADAU IIA VS. GAUSS-LEGENDRE COMPARISON (ITE_STAGE=radau)
# ============================================================================
if os.path.isfile(os.path.join(data_dir, "compare_spectral_radau-p6-sw3_diag_p6.csv")):
    radau_arms = [
        (
            "compare_spectral_gl-p6-hw-auto_p6.csv",
            "compare_spectral_gl-p6-hw-auto_diag_p6.csv",
            r"GL $p=6$ :hw_auto (sw=3, 354 s)",
            "#018571", "o", "-", 2.05, 4.5, 5,
        ),
        (
            "compare_spectral_radau-p6-sw3_p6.csv",
            "compare_spectral_radau-p6-sw3_diag_p6.csv",
            r"Radau IIA $p=6$ :modal (sw=3, 336 s)",
            "#7b3294", "s", "-", 1.65, 4.0, 4,
        ),
        (
            "compare_spectral_radau-p5-sw3_p5.csv",
            "compare_spectral_radau-p5-sw3_diag_p5.csv",
            r"Radau IIA $p=5$ :modal (sw=3, 339 s)",
            "#2b83ba", "D", "--", 1.55, 3.8, 3,
        ),
        (
            "compare_spectral_radau-p4-sw3_p4.csv",
            "compare_spectral_radau-p4-sw3_diag_p4.csv",
            r"Radau IIA $p=4$ :modal (sw=3, 342 s)",
            "#d95f02", "^", "-.", 1.50, 4.0, 3,
        ),
        (
            "compare_spectral_radau-p4-sw2_p4.csv",
            "compare_spectral_radau-p4-sw2_diag_p4.csv",
            r"Radau IIA $p=4$ :modal (sw=2, 183 s)",
            "#e31a1c", "v", ":", 1.45, 4.0, 2,
        ),
    ]

    fig_rd, (ax_e, ax_t, ax_c) = plt.subplots(3, 1, figsize=(7.4, 8.8), sharex=True)

    for c_name, d_name, lbl, color, marker, ls, lw, ms, zord in radau_arms:
        crows = _load_csv_rows(os.path.join(data_dir, c_name))
        drows = _load_csv_rows(os.path.join(data_dir, d_name))
        if not crows:
            continue
        taus = np.array([float(r["tau"]) for r in crows], dtype=float)
        errs = np.array([float(r["err"]) for r in crows], dtype=float)
        times = np.array([float(r["time"]) for r in crows], dtype=float)

        m_e = np.isfinite(taus) & np.isfinite(errs) & (taus > 0) & (errs > 0)
        if np.any(m_e):
            ax_e.plot(taus[m_e], errs[m_e], ls, color=color, marker=marker,
                      lw=lw, ms=ms, zorder=zord, label=lbl)

        m_t = np.isfinite(taus) & np.isfinite(times) & (taus > 0)
        if np.any(m_t):
            ax_t.plot(taus[m_t], times[m_t], ls, color=color, marker=marker,
                      lw=lw, ms=ms, zorder=zord, label=lbl)

        if drows:
            d_taus = np.array([float(r["tau"]) for r in drows], dtype=float)
            chi_st = np.array([float(r["chi_state"]) for r in drows], dtype=float)
            chi_sg = np.array([float(r["chi_stage"]) for r in drows], dtype=float)
            ax_c.plot(d_taus, chi_st, ls, color=color, marker=marker,
                      lw=lw, ms=ms, zorder=zord, label=lbl)
            ax_c.plot(d_taus, chi_sg, "--", color=color, lw=0.95, alpha=0.45, zorder=1)

    for ax in (ax_e, ax_t, ax_c):
        ax.axvline(6.0, color="0.35", ls=":", lw=1.1)
        ax.set_xscale("log")
        ax.set_xlim(2.5e-2, 1.35e3)
        ax.grid(True, which="major", alpha=0.25)

    # Panel (a): Overlap error
    ax_e.set_yscale("log")
    ax_e.set_ylim(2.8e-6, 1.8e-2)
    ax_e.set_ylabel("Overlap error", fontsize=9.5)
    ax_e.set_title("(a) Panel-Endpoint Overlap Error", fontsize=9.8, loc="left", pad=4)
    ax_e.text(6.8, 6.5e-3, r"GL :hw $\rightarrow$ :modal (P9, $h=4$)", fontsize=7.8, color="0.25")
    ax_e.legend(loc="lower right", fontsize=7.2, ncol=2, frameon=True, framealpha=0.94, columnspacing=0.9)

    # Panel (b): Cumulative same-node walltime
    ax_t.set_ylim(0, 390)
    ax_t.set_ylabel("Cumulative time (s)", fontsize=9.5)
    ax_t.set_title("(b) Same-Node Cumulative Walltime (th-cl-rome06n3)", fontsize=9.8, loc="left", pad=4)
    ax_t.legend(loc="upper left", fontsize=7.4, ncol=1, frameon=True, framealpha=0.94)

    # Panel (c): Bond dimensions chi_state (solid/marked) & chi_stage (faint dashed)
    ax_c.set_ylim(0, 178)
    ax_c.set_ylabel(r"Bond dimension $\chi$", fontsize=9.5)
    ax_c.set_xlabel(r"$\tau$", fontsize=10)
    ax_c.set_title(
        r"(c) Endpoint $\chi_{\mathrm{state}}$ (marked) and Coupled Stage $\chi_{\mathrm{stage}}$ (faint dashed)",
        fontsize=9.8, loc="left", pad=4,
    )
    ax_c.annotate(
        r"P8: $\chi_{\mathrm{state}}=33\text{–}35$ vs $42$",
        xy=(4.0, 35.0), xytext=(0.22, 68.0),
        fontsize=7.6, color="0.20",
        arrowprops={"arrowstyle": "->", "color": "0.35", "lw": 0.9},
    )

    fig_rd.suptitle(
        rf"Radau IIA vs. Gauss–Legendre Collocation ($L={N}$, $\tau_{{\max}}={tau_max}$, $P=16$, $H_s$, $\mathrm{{tol}}=10^{{-6}}$, QN)",
        fontsize=10.0,
        fontweight="bold",
        y=0.992,
    )
    fig_rd.tight_layout(rect=(0, 0, 1, 0.978), h_pad=0.75)
    rd_png = os.path.join(data_dir, f"fig1_radau_vs_gl_L{N}.png")
    rd_pdf = os.path.join(data_dir, f"fig1_radau_vs_gl_L{N}.pdf")
    fig_rd.savefig(rd_png, dpi=200, bbox_inches="tight")
    fig_rd.savefig(rd_pdf, bbox_inches="tight")
    plt.close(fig_rd)
    print("wrote", rd_png)
