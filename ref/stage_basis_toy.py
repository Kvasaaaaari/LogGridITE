"""Dense toy check of algorithm_tutorial.md §4.2 and §5.3 (choice of Stage basis).

Physical register: L-site open spin-1/2 Heisenberg chain, held dense (no MPS
truncation on physical bonds). Only the Stage leg is truncated, to rank r, by a
Galerkin projector U (p x r) applied to both bra and ket, which is what the
two-site sweep does at bond (Stage, Site 1) once the stage bond is truncated.
U spans the r lowest Legendre modes.

Checks:
  1. p = 2 stage matrices V, S, S_tilde = V^-1 S; Sym(S_tilde) indefinite;
     W S_tilde + (W S_tilde)^T = diag(4, 0, ...).
  2. Reduced stage pairs at rank r: raw mixed basis (U^T V U, U^T S U) vs.
     modal (I_r, U^T S_tilde U). The modal rank-r reduction must equal r-stage
     Gauss-Legendre collocation exactly; the raw one must not.
  3. Stage-bond singular values in nodal vs. modal basis: the exact Schmidt
     rank is basis independent; each singular value changes by a factor in
     [sigma_min(V), sigma_max(V)], ratios sigma_k / sigma_1 by at most cond(V).

This toy does not run an alternating sweep, so it checks the inconsistency of
the reduced operator, not the rank-1 fixed point of the sweep itself.

Usage:
  uv run python ref/stage_basis_toy.py
"""

import numpy as np
from numpy.polynomial import legendre as leg

np.set_printoptions(precision=4, suppress=True, linewidth=110)


def legendre_p(mu, x):
    c = np.zeros(mu + 1)
    c[mu] = 1.0
    return leg.legval(x, c)


def stage_matrices(p):
    """Gauss nodes x, Vandermonde V[i,mu] = P_mu(x_i), S[i,mu] = int_{-1}^{x_i} P_mu, S_tilde = V^-1 S."""
    x, _ = leg.leggauss(p)
    V = np.array([[legendre_p(mu, xi) for mu in range(p)] for xi in x])
    S = np.empty((p, p))
    for i, xi in enumerate(x):
        S[i, 0] = xi + 1.0
        for mu in range(1, p):
            S[i, mu] = (legendre_p(mu + 1, xi) - legendre_p(mu - 1, xi)) / (2 * mu + 1)
    return x, V, S, np.linalg.solve(V, S)


def heisenberg(L):
    sp = np.array([[0.0, 1.0], [0.0, 0.0]])
    sz = np.diag([0.5, -0.5])

    def op(o, j):
        out = np.array([[1.0]])
        for k in range(L):
            out = np.kron(out, o if k == j else np.eye(2))
        return out

    H = np.zeros((2**L, 2**L))
    for j in range(L - 1):
        H += 0.5 * (op(sp, j) @ op(sp.T, j + 1) + op(sp.T, j) @ op(sp, j + 1))
        H += op(sz, j) @ op(sz, j + 1)
    return H


def propagate(evals, evecs, t, psi):
    return evecs @ (np.exp(-t * evals) * (evecs.T @ psi))


def solve_stage(stage_a, stage_b, rhs_stage, Hs, h, psi_a, U):
    """Galerkin-reduced stage solve. Returns modal coefficients c (p x N)."""
    N = Hs.shape[0]
    A_r = U.T @ stage_a @ U
    B_r = U.T @ stage_b @ U
    M = np.kron(A_r, np.eye(N)) + 0.5 * h * np.kron(B_r, Hs)
    y = np.linalg.solve(M, np.kron(U.T @ rhs_stage, psi_a))
    return U @ y.reshape(U.shape[1], N)


def endpoint_modal(c):
    return c.sum(axis=0)  # P_mu(+1) = 1


def part1():
    print("== 1. p = 2 stage matrices ==")
    _, V, S, St = stage_matrices(2)
    print("V =\n", V)
    print("S =\n", S)
    print("S_tilde = V^-1 S =\n", St)
    print("eig Sym(S_tilde) =", np.linalg.eigvalsh(0.5 * (St + St.T)))
    W = np.diag([2.0 / (2 * mu + 1) for mu in range(2)])
    print("W S_tilde + (W S_tilde)^T =\n", W @ St + (W @ St).T)
    print()


def part2(L=4):
    H = heisenberg(L)
    evals, evecs = np.linalg.eigh(H)
    Hs = H - evals[0] * np.eye(len(evals))
    ev_s = evals - evals[0]
    Lam = ev_s[-1]
    neel = np.zeros(2**L)
    neel[int("01" * (L // 2), 2)] = 1.0
    psi_mid = propagate(ev_s, evecs, 2.0, neel)
    psi_mid /= np.linalg.norm(psi_mid)
    panels = [("early: psi_a = Neel, h = 0.5", neel, 0.5),
              ("mid:   psi_a ~ e^{-2 H_s} Neel, h = 4", psi_mid, 4.0)]

    print(f"== 2. Rank-r Galerkin reduction of the stage leg (L = {L} Heisenberg, Lambda = {Lam:.3f}) ==")
    _, V2, S2, St2 = stage_matrices(2)
    U1 = np.eye(2)[:, :1]
    print("p = 2, r = 1 reduced stage pair (A_r, B_r):")
    print(f"  raw   (U^T V U, U^T S U)       = ({(U1.T @ V2 @ U1)[0, 0]:.4f}, {(U1.T @ S2 @ U1)[0, 0]:.4f})")
    print(f"  modal (1,       U^T S_tilde U) = (1.0000, {(U1.T @ St2 @ U1)[0, 0]:.4f})")
    print()

    for p in (2, 6):
        _, V, S, St = stage_matrices(p)
        ones = np.ones(p)
        e1 = np.eye(p)[:, 0]
        for label, psi_a, h in panels:
            exact = propagate(ev_s, evecs, h, psi_a)
            print(f"p = {p}, {label}, h*Lambda = {h * Lam:.2f}")
            print("   r | ||psi_b - exact||: raw      modal  | ||modal_r - GL_r|| | ||raw_r - GL_r||")
            for r in range(1, p + 1):
                U = np.eye(p)[:, :r]
                c_raw = solve_stage(V, S, ones, Hs, h, psi_a, U)
                c_mod = solve_stage(np.eye(p), St, e1, Hs, h, psi_a, U)
                _, _, _, St_r = stage_matrices(r)
                c_gl = solve_stage(np.eye(r), St_r, np.eye(r)[:, 0], Hs, h, psi_a, np.eye(r))
                b_raw, b_mod, b_gl = endpoint_modal(c_raw), endpoint_modal(c_mod), endpoint_modal(c_gl)
                print(f"  {r:2d} |        {np.linalg.norm(b_raw - exact):9.2e}  {np.linalg.norm(b_mod - exact):9.2e}"
                      f" |     {np.linalg.norm(b_mod - b_gl):9.2e}      |   {np.linalg.norm(b_raw - b_gl):9.2e}")
            print()


def part3(L=4, p=6, cutoff=1e-10):
    print(f"== 3. Stage-bond singular values, nodal vs modal (p = {p}, L = {L}) ==")
    H = heisenberg(L)
    evals, evecs = np.linalg.eigh(H)
    Hs = H - evals[0] * np.eye(len(evals))
    _, V, _, St = stage_matrices(p)
    e1 = np.eye(p)[:, 0]
    gs = evecs[:, 0]
    exc = evecs[:, 1]
    print(f"cond_2(V) = {np.linalg.cond(V):.3f}")
    for label, psi_a, h in [("psi_a = E0 exactly, h = 4", gs, 4.0),
                            ("psi_a = E0 + 1e-3 E1, h = 4", (gs + 1e-3 * exc) / np.linalg.norm(gs + 1e-3 * exc), 4.0),
                            ("psi_a = Neel, h = 0.5", np.eye(2**L)[:, int("01" * (L // 2), 2)], 0.5)]:
        c = solve_stage(np.eye(p), St, e1, Hs, h, psi_a, np.eye(p))
        s_mod = np.linalg.svd(c, compute_uv=False)
        s_nod = np.linalg.svd(V @ c, compute_uv=False)

        def kept(s):
            w = s**2 / np.sum(s**2)
            tail = np.cumsum(w[::-1])[::-1]
            return int(np.sum(tail > cutoff))

        fmt = {"float_kind": lambda v: f"{v:.1e}"}
        print(f"  {label}")
        print(f"    modal sigma = {np.array2string(s_mod, formatter=fmt)}  kept(cutoff={cutoff:g}) = {kept(s_mod)}")
        print(f"    nodal sigma = {np.array2string(s_nod, formatter=fmt)}  kept(cutoff={cutoff:g}) = {kept(s_nod)}")
    print()


if __name__ == "__main__":
    part1()
    part2()
    part3()
