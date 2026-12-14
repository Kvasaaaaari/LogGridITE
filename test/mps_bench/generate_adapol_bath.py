#!/usr/bin/env python3
"""Generate and verify the frozen 29-site semi-circular Anderson bath table.

Reproduces Zima et al. (arXiv:2606.02930, Appendix D):
  - Semi-circular spectral density rho(w) = (2/pi) * sqrt(1 - w^2) on [-1, 1]
    (half-bandwidth D = 1, integral rho(w) dw = 1, Gamma_0 = pi * rho(0) = 2).
  - Adaptive pole fitting via flatironinstitute/adapol (`approx_sop_fast` with
    AAA + L-BFGS-B nonlinear optimization) at beta_fit = 10000 and aaa_tol = 1e-6.
  - A posteriori pointwise verification on all imaginary frequencies
    iw >= i * pi / 1024 to tolerance <= 1e-6 against the exact analytic
    hybridization Delta(iw) = -2i / (w + sqrt(w^2 + 1)).

Run:
    uv run --with adapol python test/mps_bench/generate_adapol_bath.py
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import adapol
import numpy as np
from numpy.polynomial.legendre import leggauss


def delta_semicircular_exact(iw: np.ndarray) -> np.ndarray:
    """Exact hybridization Delta(iw) = int_{-1}^1 (2/pi)*sqrt(1-x^2)/(iw - x) dx."""
    w = np.imag(iw)
    return 2.0 * (iw - 1j * np.sign(w) * np.sqrt(w**2 + 1.0))


def build_reference_sop() -> tuple[np.ndarray, np.ndarray]:
    """Build a ~1e-12 accurate composite log Gauss-Legendre input SOP on [-1, 1]."""
    edges_pos = np.concatenate(
        (
            [0.0],
            np.geomspace(1e-6, 0.5, 24),
            1.0 - np.geomspace(0.5, 1e-6, 16)[1:],
            [1.0],
        )
    )
    edges_pos = np.unique(edges_pos)
    edges = np.concatenate((-edges_pos[::-1][:-1], edges_pos))
    xg, wg = leggauss(12)
    w_list: list[np.ndarray] = []
    r_list: list[np.ndarray] = []
    for a, b in itertools.pairwise(edges):
        x = 0.5 * (b - a) * xg + 0.5 * (b + a)
        wt = 0.5 * (b - a) * wg
        rho = (2.0 / np.pi) * np.sqrt(np.maximum(0.0, 1.0 - x**2))
        w_list.append(x)
        r_list.append(rho * wt)
    return np.concatenate(w_list), np.concatenate(r_list)


def symmetrize_poles(poles: np.ndarray, residues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Enforce exact particle-hole symmetry (eps_{-k} = -eps_k, R_{-k} = R_k) if roundoff-symmetric."""
    idx = np.argsort(poles)
    p = poles[idx].copy()
    r = residues[idx].copy()
    p_sym = 0.5 * (p - p[::-1])
    r_sym = 0.5 * (r + r[::-1])
    if len(p_sym) % 2 == 1:
        p_sym[len(p_sym) // 2] = 0.0
    return p_sym, r_sym


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "bath_semicircular_b1024_tol1e-6.csv",
        help="Output CSV path for frozen bath parameters.",
    )
    parser.add_argument("--beta-fit", type=float, default=10000.0)
    parser.add_argument("--beta-max", type=float, default=1024.0)
    parser.add_argument("--aaa-tol", type=float, default=1e-6)
    parser.add_argument("--target-tol", type=float, default=1e-6)
    args = parser.parse_args()

    w_quad, res_quad = build_reference_sop()
    poles_raw, res_raw, l2_err = adapol.approx_sop_fast(
        w_quad,
        res_quad,
        beta=args.beta_fit,
        aaa_tol=args.aaa_tol,
        nonlinear_optimization=True,
        verbose=False,
    )
    poles_raw = np.real(poles_raw)
    res_raw = np.real(res_raw)

    # Check raw PH asymmetry before exact symmetrization
    idx = np.argsort(poles_raw)
    p_sorted, r_sorted = poles_raw[idx], res_raw[idx]
    raw_p_asym = float(np.max(np.abs(p_sorted + p_sorted[::-1])))
    raw_r_asym = float(np.max(np.abs(r_sorted - r_sorted[::-1])))

    poles, residues = symmetrize_poles(poles_raw, res_raw)
    if np.any(residues <= 0.0):
        raise RuntimeError(f"Non-positive bath residue encountered: min={residues.min():.3e}")
    V = np.sqrt(residues)

    # A posteriori pointwise check across iw >= i * pi / beta_max and all beta = 2^k Matsubara grids
    w_cont = np.geomspace(np.pi / args.beta_max, 1e4, 8000)
    iw_cont = 1j * w_cont
    d_ex = delta_semicircular_exact(iw_cont)
    d_fit = np.sum(residues[None, :] / (iw_cont[:, None] - poles[None, :]), axis=1)
    max_iw_err = float(np.max(np.abs(d_fit - d_ex)))

    max_mats_err = 0.0
    for k in range(1, 11):
        beta = float(2**k)
        wn = np.pi * (2 * np.arange(0, 4000) + 1) / beta
        iwn = 1j * wn
        err_b = float(
            np.max(
                np.abs(
                    np.sum(residues[None, :] / (iwn[:, None] - poles[None, :]), axis=1)
                    - delta_semicircular_exact(iwn)
                )
            )
        )
        max_mats_err = max(max_mats_err, err_b)

    if max_iw_err > args.target_tol or max_mats_err > args.target_tol:
        raise RuntimeError(
            f"A posteriori pointwise tolerance {args.target_tol:.1e} violated: "
            f"max_iw_err={max_iw_err:.3e}, max_mats_err={max_mats_err:.3e}"
        )

    lines = [
        "# Frozen semi-circular Anderson bath (Zima et al., arXiv:2606.02930, Appendix D)",
        "# spectral_density: rho(w) = (2/pi)*sqrt(1 - w^2), D = 1.0, Gamma_0 = pi*rho(0) = 2.0",
        f"# method: flatironinstitute/adapol approx_sop_fast(beta={args.beta_fit:g}, aaa_tol={args.aaa_tol:.1e}, nonlinear_optimization=True)",
        f"# N_B={len(poles)}, L2_tau_err={l2_err:.6e}, max_iw_err_ge_pi_over_{args.beta_max:g}={max_iw_err:.6e}, max_matsubara_err={max_mats_err:.6e}",
        f"# sum_V2={residues.sum():.15f}, raw_ph_asym_pole={raw_p_asym:.3e}, raw_ph_asym_res={raw_r_asym:.3e}",
        "index,epsilon,V,V2",
    ]
    for j, (eps, vj, rj) in enumerate(zip(poles, V, residues), start=1):
        lines.append(f"{j},{eps:.17e},{vj:.17e},{rj:.17e}")

    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.output}: N_B={len(poles)}, max_iw_err={max_iw_err:.3e}, "
        f"max_mats_err={max_mats_err:.3e}, sum(V^2)={residues.sum():.12f}, "
        f"raw_ph_asym=({raw_p_asym:.2e}, {raw_r_asym:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
