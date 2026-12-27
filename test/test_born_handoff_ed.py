"""Checks of ref/born_handoff_ed.py on clusters of at most four sites."""

import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("born_handoff_ed", ROOT / "ref" / "born_handoff_ed.py")
bh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bh)


def fock_hamiltonian(cluster, n, U):
    """Full Fock-space Hamiltonian from Jordan-Wigner matrices, independent of the block code."""
    a, z, one = np.array([[0.0, 1.0], [0.0, 0.0]]), np.diag([1.0, -1.0]), np.eye(2)

    def mode(k):
        op = np.eye(1)
        for m in range(2 * n):
            op = np.kron(op, z if m < k else a if m == k else one)
        return op

    c = [mode(k) for k in range(2 * n)]  # up spins first
    num = [x.T @ x for x in c]
    H = sum(U * num[i] @ num[n + i] for i in range(n))
    for i, j in bh.bonds(cluster, n):
        for s in (0, n):
            H = H - c[s + i].T @ c[s + j] - c[s + j].T @ c[s + i]
    return H, np.array([np.diag(x) for x in num]).round().astype(int)


def test_dimer_ground_state():
    E0 = min(b[1][0] for b in bh.blocks("chain", 2, 2, 8.0))
    assert E0 == pytest.approx(4 - math.sqrt(16 + 4), abs=1e-12)


@pytest.mark.parametrize("cluster, n_el", [("chain", 4), ("chain", 3), ("ladder", 4)])
def test_against_fock_space(cluster, n_el):
    n, beta0, beta = 4, 1.0, 4.0
    H, occ = fock_hamiltonian(cluster, n, 8.0)
    E, V = np.linalg.eigh(H)
    sector = occ.sum(axis=0) == n_el
    p0, p = ((V**2 @ np.exp(-b * (E - E[0])))[sector] for b in (beta0, beta))
    labels = np.array([3**i for i in range(n)]) @ (occ[:n] + occ[n:])[:, sector]
    mult0, mult = (np.bincount(labels, weights=x) for x in (p0, p))
    (row,) = bh.handoff(cluster, n, n_el, betas=(beta,))
    assert row["eta_product"] == pytest.approx(bh.efficiency(p, p0), rel=1e-9)
    assert row["eta_multiplet"] == pytest.approx(bh.efficiency(mult, mult0), rel=1e-9)
    assert row["docc"] == pytest.approx(p @ (occ[:n] * occ[n:]).sum(axis=0)[sector] / p.sum() / n, rel=1e-9)
    assert row["eta_product"] < row["eta_multiplet"] < 1


def test_no_loss_without_cooling():
    (row,) = bh.handoff("chain", 4, 4, betas=(1.0,))
    assert row["eta_product"] == pytest.approx(1, abs=1e-12)
    assert row["eta_multiplet"] == pytest.approx(1, abs=1e-12)


def test_committed_table():
    with open(ROOT / "ref" / "born_handoff_ed.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["sites"] == "4"]
    assert len(rows) == 12
    for r in rows:
        (new,) = bh.handoff(r["cluster"], 4, int(r["Ne"]), betas=(float(r["beta"]),))
        for k in bh.FIELDS[3:]:
            assert float(r[k]) == pytest.approx(new[k], rel=1e-6)
