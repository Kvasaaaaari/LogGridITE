#!/usr/bin/env python3
"""Plot a Fig. 1-style comparison from the CSVs written by compare_heisenberg.jl
and compare_tdvp.jl.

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

series = [
    ("compare_tdvp.csv", r"TDVP ($\Delta\tau=0.1$)", "k", "o", "-"),
    ("compare_trapezoid.csv", r"Trapezoid $n=4$", "tab:blue", "s", "-"),
    ("compare_spectral_p4.csv", r"Spectral $p=4$", "tab:red", "^", "-"),
    ("compare_spectral_p5.csv", r"Spectral $p=5$", "tab:green", "D", "-"),
    ("compare_spectral_p4_tight.csv",
     r"Spectral $p=4$ (cutoff $10^{-14}$)", "tab:purple", "^", "--"),
]

fig = plt.figure(figsize=(7.2, 8.0))
ax1 = fig.add_axes([0.12, 0.56, 0.80, 0.38])
ax2 = fig.add_axes([0.12, 0.09, 0.80, 0.38], sharex=ax1)
axin = ax1.inset_axes([0.08, 0.55, 0.40, 0.38])

loaded = []
for fname, label, color, marker, ls in series:
    path = os.path.join(data_dir, fname)
    if not os.path.isfile(path):
        continue
    data = np.genfromtxt(path, delimiter=",", names=True)
    tau = np.atleast_1d(data["tau"])
    t = np.atleast_1d(data["time"])
    chi = np.atleast_1d(data["chi"])
    err = np.atleast_1d(data["err"])
    loaded.append(fname)
    ax1.plot(tau, t, ls, color=color, marker=marker, ms=3.5, lw=1.3, label=label)
    axin.plot(tau, chi, ls, color=color, marker=marker, ms=2.5, lw=1.0)
    good = err > 0
    ax2.plot(tau[good], err[good], ls, color=color, marker=marker, ms=3.5,
             lw=1.3, label=label)

ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_ylabel("CPU time [s]")
ax1.grid(True, which="both", alpha=0.25)
ax1.legend(loc="lower right", fontsize=9, frameon=True)

axin.set_xscale("log")
axin.set_ylabel(r"$\chi$")
axin.tick_params(labelsize=7)
axin.grid(True, which="major", alpha=0.25)
axin.set_title(r"bond dimension", fontsize=8)

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlabel(r"$\tau$")
ax2.set_ylabel("overlap error")
ax2.grid(True, which="both", alpha=0.25)

fig.suptitle(
    rf"Heisenberg chain, $N={N}$, $\tau_{{\max}}={tau_max}$", fontsize=11
)

out_png = os.path.join(data_dir, f"compare_N{N}.png")
out_pdf = os.path.join(data_dir, f"compare_N{N}.pdf")
fig.savefig(out_png, dpi=200, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print("loaded:", ", ".join(loaded) if loaded else "(none)")
print("wrote", out_png)
print("wrote", out_pdf)
