"""Double occupancy of the Anderson model: grand canonical vs. fixed (N_up, N_dn).

Determinant quantum Monte Carlo, no MPS.  A discrete Hubbard-Stratonovich field
s_l = +-1 on L = beta / dtau time slices decouples U, so each spin contributes
det(1 + A_sigma) with a one-particle propagator A_sigma.  At particle-hole
symmetry (eps_d = -U / 2) there is no sign problem.  Replacing A by
exp(i phi) A and Fourier transforming over phi projects the same configuration
on a fixed particle number, so both ensembles come from the same samples and
their difference is far more precise than either value.

Used in docs/metts.md 7.4 to compare with Fig. 3 of Zima et al.

    uv run python ref/anderson_sector_dqmc.py --check          # exact diagonalisation, N_B = 3
    uv run python ref/anderson_sector_dqmc.py --beta 2 --dtau 0.05 --seed 1 --out out.csv

Limits: Trotter error O(dtau^2); the cost grows with beta / dtau, and beta > 32 was
not tried.  The projection uses stabilised solves: diagonalising A loses all digits
for single configurations from beta = 8 on.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

BATH = Path(__file__).resolve().parent.parent / "test/mps_bench/bath_semicircular_b1024_tol1e-6.csv"
U = 8.0
CHUNK = 10  # slices between two numerical stabilisations
SPIN = np.array([1.0, -1.0])
UDT = tuple[np.ndarray, np.ndarray, np.ndarray]  # Q, d, X of a product Q diag(d) X
# (label, N - (N_B + 1), |N_up - N_dn|); None = summed over
SECTORS = [
    ("N=half,M=0", 0, 0),
    ("N=half,|M|=2", 0, 2),
    ("N=half,|M|=4", 0, 4),
    ("any N,M=0", None, 0),
    ("N=half,any M", 0, None),
]


def one_particle_matrix(eps: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Impurity (index 0) plus bath hopping matrix at particle-hole symmetry."""
    k = np.diag(np.concatenate(([0.0], eps)))
    k[0, 1:] = k[1:, 0] = v
    return k


def exact(eps: np.ndarray, v: np.ndarray, beta: float) -> tuple[float, float]:
    """Exact D in the grand canonical ensemble and in the half-filled M = 0 sector."""
    k = one_particle_matrix(eps, v)
    n = len(k)
    dim = 1 << n
    h = np.zeros((dim, dim))
    for s in range(dim):
        for j in (j for j in range(n) if s >> j & 1):
            t = s ^ (1 << j)
            sign = (-1) ** (s & ((1 << j) - 1)).bit_count()
            for i in (i for i in range(n) if not t >> i & 1):
                h[t | 1 << i, s] += k[i, j] * sign * (-1) ** (t & ((1 << i) - 1)).bit_count()
    nd = np.array([s & 1 for s in range(dim)], float)
    num = np.array([s.bit_count() for s in range(dim)])
    levels = []
    for a in range(n + 1):
        for b in range(n + 1):
            ia, ib = np.flatnonzero(num == a), np.flatnonzero(num == b)
            block = np.kron(h[np.ix_(ia, ia)], np.eye(len(ib))) + np.kron(np.eye(len(ia)), h[np.ix_(ib, ib)])
            w, vec = np.linalg.eigh(block + U * np.diag(np.kron(nd[ia] - 0.5, nd[ib] - 0.5)))
            levels.append((a == b == n // 2, w, np.kron(nd[ia], nd[ib]) @ vec**2))
    e0 = min(w[0] for _, w, _ in levels)
    z = [(half, np.exp(-beta * (w - e0)), d) for half, w, d in levels]
    gc = sum(p @ d for _, p, d in z) / sum(p.sum() for _, p, _ in z)
    fixed = sum(p @ d for half, p, d in z if half) / sum(p.sum() for half, p, _ in z if half)
    return float(gc), float(fixed)


def extend(f: UDT, b: np.ndarray) -> UDT:
    """Factors of B Q diag(d) X as a new Q diag(d) X, by a column-pivoted QR step."""
    q, d, x = f
    w = (b @ q) * d[:, :, None, :]
    order = np.argsort(-(w**2).sum(2), -1)
    q, r = np.linalg.qr(np.take_along_axis(w, order[:, :, None, :], 3))
    d = np.abs(np.diagonal(r, axis1=2, axis2=3))
    return q, d, (r / d[..., None]) @ np.take_along_axis(x, order[..., None], 2)


class Walkers:
    """Independent Markov chains of Hubbard-Stratonovich fields."""

    def __init__(self, k: np.ndarray, beta: float, dtau: float, walkers: int, seed: int, ordered: bool = False):
        self.n, self.nw = len(k), walkers
        self.slices = CHUNK * max(1, round(beta / dtau / CHUNK))
        dt = beta / self.slices
        w, q = np.linalg.eigh(k)
        self.hop, self.hop_inv, self.half, self.half_inv = ((q * np.exp(x * dt * w)) @ q.T for x in (-1, 1, -0.5, 0.5))
        self.lam = np.arccosh(np.exp(dt * U / 2))
        self.rng = np.random.default_rng(seed)
        self.field = self.rng.choice([-1.0, 1.0], size=(walkers, 1 if ordered else self.slices))
        self.field = np.broadcast_to(self.field, (walkers, self.slices)).copy()
        self.chunks = [self.chunk(c) for c in range(self.slices // CHUNK)]
        prefix = self.unit()
        for b in self.chunks:
            prefix = extend(prefix, b)
        self.refresh(prefix, self.unit())

    def kick(self, sl: int) -> np.ndarray:
        return np.exp(self.lam * SPIN * self.field[:, sl, None])

    def chunk(self, c: int) -> np.ndarray:
        a = np.broadcast_to(np.eye(self.n), (self.nw, 2, self.n, self.n)).copy()
        for sl in range(c * CHUNK, (c + 1) * CHUNK):
            a = self.hop @ a
            a[:, :, 0, :] *= self.kick(sl)[:, :, None]
        return a

    def unit(self) -> UDT:
        one = np.broadcast_to(np.eye(self.n), (self.nw, 2, self.n, self.n))
        return one, np.ones((self.nw, 2, self.n)), one

    def refresh(self, prefix: UDT, suffix: UDT) -> None:
        """Set the propagator A = P S and G = (1 + A)^-1 from the factors of P and S^T."""
        (qp, dp, xp), (qs, ds, xs) = prefix, suffix
        q, d, x = extend((np.swapaxes(xs, 2, 3), ds, np.swapaxes(qs, 2, 3)), dp[..., None] * xp)
        self.full = qp @ q, d, x
        self.g = self.green()

    def green(self) -> np.ndarray:
        """(1 + A)^-1 from the stabilised product."""
        q, d, x = self.full
        xi, qt = np.linalg.inv(x), np.swapaxes(q, 2, 3)
        big, small = np.maximum(d, 1), np.minimum(d, 1)
        m = (qt @ xi) / big[..., None]
        m[:, :, np.arange(self.n), np.arange(self.n)] += small
        return xi @ np.linalg.solve(m, qt / big[..., None])

    def sweep(self) -> None:
        suffix = [self.unit()]  # factors of (B_last ... B_{c+1})^T, for c counting down
        for b in self.chunks[:0:-1]:
            suffix.append(extend(suffix[-1], np.swapaxes(b, 2, 3)))
        prefix = self.unit()
        for sl in range(self.slices):
            f = self.kick(sl)
            g = self.hop @ self.g @ self.hop_inv
            g[:, :, 0, :] *= f[:, :, None]
            g[:, :, :, 0] /= f[:, :, None]
            delta = f**-2 - 1
            ratio = 1 + delta * (1 - g[:, :, 0, 0])
            accept = self.rng.random(self.nw) < np.abs(ratio.prod(1))
            coef = np.where(accept[:, None], delta / ratio, 0.0)
            col, row = g[:, :, :, 0].copy(), -g[:, :, 0, :]
            row[:, :, 0] += 1
            self.g = g - coef[:, :, None, None] * col[..., None] * row[:, :, None, :]
            self.field[accept, sl] *= -1
            if sl % CHUNK == CHUNK - 1:
                self.chunks[sl // CHUNK] = self.chunk(sl // CHUNK)
                prefix = extend(prefix, self.chunks[sl // CHUNK])
                self.refresh(prefix, suffix.pop())

    def measure(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """D per walker, weight of each (N_up, N_dn), and weight times D."""
        n = self.n
        dens = 1 - (self.half @ self.g @ self.half_inv)[:, :, 0, 0]
        # 1 + z A = Q big [Q^T X^-1 / big + z small] X, so only the bracket depends on z.
        q, d, x = self.full
        xi, qt = np.linalg.inv(x), np.swapaxes(q, 2, 3)
        big, small = np.maximum(d, 1), np.minimum(d, 1)
        left, right = self.half[0] @ xi, (qt @ self.half_inv[:, 0]) / big
        fixed = (qt @ xi) / big[..., None]
        modes = n + 1
        phase = np.exp(2j * np.pi * np.arange(modes) / modes)
        det = np.empty((self.nw, 2, modes), complex)
        occ = np.empty_like(det)
        for k in range(modes // 2 + 1):  # A is real: phase -k gives the conjugate
            m = fixed.astype(complex)
            m[:, :, np.arange(n), np.arange(n)] += phase[k] * small
            sign, logabs = np.linalg.slogdet(m)
            if k == 0:
                sign0, logabs0 = sign, logabs
            det[:, :, k] = sign / sign0 * np.exp(logabs - logabs0)
            occ[:, :, k] = 1 - (left * np.linalg.solve(m, right[..., None])[..., 0]).sum(-1)
            det[:, :, -k % modes], occ[:, :, -k % modes] = det[:, :, k].conj(), occ[:, :, k].conj()
        fourier = phase[None, :] ** -np.arange(modes)[:, None] / modes
        p = (det @ fourier.T).real
        pd = ((det * occ) @ fourier.T).real
        return dens.prod(1), p[:, 0, :, None] * p[:, 1, None, :], pd[:, 0, :, None] * pd[:, 1, None, :]


def run(
    k: np.ndarray, beta: float, dtau: float, walkers: int, warmup: int, sweeps: int, seed: int, ordered: bool
) -> list[dict]:
    """Rows with D of the grand canonical ensemble and D - D_gc of each sector (1 sigma errors)."""
    w = Walkers(k, beta, dtau, walkers, seed, ordered)
    for _ in range(warmup):
        w.sweep()
    d, p, pd = np.zeros(walkers), 0.0, 0.0
    for _ in range(sweeps):
        w.sweep()
        a, b, c = w.measure()
        d, p, pd = d + a / sweeps, p + b / sweeps, pd + c / sweeps
    num = np.arange(len(k) + 1)
    total, m = np.add.outer(num, num) - len(k), np.abs(np.subtract.outer(num, num))
    base = {"N_B": len(k) - 1, "beta": beta, "dtau": beta / w.slices, "seed": seed, "walkers": walkers}
    base |= {"start": "ordered" if ordered else "random", "warmup": warmup, "sweeps": sweeps}
    weight = p.mean(0)
    rows = [base | {"sector": "all", "weight": weight.sum(), "D": d.mean(), "err": d.std(ddof=1) / walkers**0.5}]
    rows[0]["var_M"] = (weight * m**2).sum()
    for label, q_sel, m_sel in SECTORS:
        mask = (q_sel is None or total == q_sel) & (m_sel is None or m == m_sel)
        ws, ds = (p * mask).sum((1, 2)), (pd * mask).sum((1, 2))
        ratio = ds.mean() / ws.mean()
        err = ((ds - ratio * ws) / ws.mean() - (d - d.mean())).std(ddof=1) / walkers**0.5
        rows.append(base | {"sector": label, "weight": ws.mean(), "D_minus_all": ratio - d.mean(), "err": err})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with exact diagonalisation at N_B = 3")
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--dtau", type=float, default=0.05)
    ap.add_argument("--walkers", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=16, help="beta = 32 needs about 20 sweeps")
    ap.add_argument("--ordered", action="store_true", help="start from a field constant in time, to test equilibration")
    ap.add_argument("--sweeps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.check:
        eps, v = np.array([-0.5, 0.0, 0.5]), np.array([0.6, 0.5, 0.6])
        gc, fixed = exact(eps, v, a.beta)
        print(f"exact: D_gc = {gc:.6f}, D(N=half,M=0) - D_gc = {fixed - gc:+.6f}")
    else:
        with BATH.open(encoding="utf-8") as fh:
            table = list(csv.DictReader(line for line in fh if not line.startswith("#")))
        eps, v = (np.array([float(r[c]) for r in table]) for c in ("epsilon", "V"))
    rows = run(one_particle_matrix(eps, v), a.beta, a.dtau, a.walkers, a.warmup, a.sweeps, a.seed, a.ordered)
    for r in rows:
        value = f"D = {r['D']:.6f}" if "D" in r else f"D - D_gc = {r['D_minus_all']:+.2e}"
        print(f"{r['sector']:>14}  weight {r['weight']:.4f}  {value} +- {r['err']:.1e}")
    if a.out:
        with a.out.open("w", newline="", encoding="utf-8") as fh:
            names = [*rows[1], "D", "var_M"]
            writer = csv.DictWriter(fh, fieldnames=names)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
