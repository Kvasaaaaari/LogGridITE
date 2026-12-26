"""Exact sampling efficiency of the Born handoff beta0 -> beta (COLLAB.md R-29, dense ED).

Ancilla configurations alpha drawn at beta0 with p0(alpha) = P_alpha(beta0) / Z(beta0),
P_alpha(beta) = Tr[Pi_alpha exp(-beta H)], and cooled to beta carry the weights
w_alpha = P_alpha(beta) / P_alpha(beta0).  The efficiency N_eff / N_s for many samples is

    eta = E[w]^2 / E[w^2] = Z(beta)^2 / (Z(beta0) sum_alpha P_alpha(beta)^2 / P_alpha(beta0)).

Two choices of Pi_alpha:
  multiplet   whole local multiplets, n_i in {0, 1, 2}; a singly occupied site keeps its
              spin-1/2 ancilla (partial purification, marker dimensions [1, 2, 1] of StoMPS.jl)
  product     single product states |n_up, n_dn> on every site

Hubbard clusters, t = 1, open ends, canonical (fixed N_e, all S_z).  Both Pi_alpha are diagonal
in the occupation basis, so only the diagonal of exp(-beta H) is needed.  No sampling, no
truncation.

    uv run python ref/born_handoff_ed.py                       # table of ref/born_handoff_ed.csv, ~1 min
    uv run python ref/born_handoff_ed.py --max-sites 6         # a few seconds
    uv run python ref/born_handoff_ed.py --csv ref/born_handoff_ed.csv
"""

import argparse
import csv
import itertools
import math

import numpy as np

CASES = [
    ("chain", 4, 4), ("chain", 6, 6), ("chain", 8, 8),
    ("chain", 4, 3), ("chain", 8, 7), ("chain", 8, 6),
    ("ladder", 4, 4), ("ladder", 6, 6), ("ladder", 8, 8),
    ("ladder", 8, 7), ("ladder", 8, 6),
]  # fmt: skip
FIELDS = ["cluster", "sites", "Ne", "U", "beta0", "beta", "eta_multiplet", "rate_multiplet",
          "eta_product", "rate_product", "docc_beta0", "docc"]  # fmt: skip


def bonds(cluster, n):
    """Nearest-neighbour bonds; the 2-leg ladder has site (x, y) at 2x + y."""
    if cluster == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if cluster != "ladder" or n % 2:
        raise ValueError(f"unknown cluster {cluster} with {n} sites")
    rungs = [(2 * x, 2 * x + 1) for x in range(n // 2)]
    legs = [(2 * x + y, 2 * x + 2 + y) for x in range(n // 2 - 1) for y in (0, 1)]
    return rungs + legs


def hopping(n, n_el, bond_list):
    """Bit-string basis and hopping matrix of `n_el` fermions of one spin species."""
    states = [sum(1 << i for i in c) for c in itertools.combinations(range(n), n_el)]
    index = {s: k for k, s in enumerate(states)}
    T = np.zeros((len(states), len(states)))
    for s in states:
        for i, j in bond_list:
            for a, b in ((i, j), (j, i)):
                if s >> b & 1 and not s >> a & 1:
                    lo, hi = min(a, b), max(a, b)
                    between = (s >> (lo + 1)) & ((1 << (hi - lo - 1)) - 1)
                    T[index[s ^ (1 << a) ^ (1 << b)], index[s]] -= (-1) ** between.bit_count()
    return states, T


def blocks(cluster, n, n_el, U):
    """Per (N_up >= N_dn) block: degeneracy, energies, |V|^2, multiplet label, double occupancy."""
    out = []
    for n_up in range(max(0, n_el - n), min(n, n_el) + 1):
        n_dn = n_el - n_up
        if n_up < n_dn:
            continue
        up, T_up = hopping(n, n_up, bonds(cluster, n))
        dn, T_dn = hopping(n, n_dn, bonds(cluster, n))
        docc = np.array([(a & b).bit_count() for a in up for b in dn])
        label = np.array([sum(((a >> i & 1) + (b >> i & 1)) * 3**i for i in range(n)) for a in up for b in dn])
        H = np.kron(T_up, np.eye(len(dn))) + np.kron(np.eye(len(up)), T_dn) + U * np.diag(docc)
        E, V = np.linalg.eigh(H)
        out.append((1 if n_up == n_dn else 2, E, V**2, label, docc))
    return out


def efficiency(p, p0):
    """eta for the weights p / p0 of configurations drawn from p0 / sum(p0)."""
    keep = p0 > 0
    return p.sum() ** 2 / (p0.sum() * np.sum(p[keep] ** 2 / p0[keep]))


def handoff(cluster, n, n_el, U=8.0, beta0=1.0, betas=(2.0, 4.0, 8.0, 16.0)):
    data = blocks(cluster, n, n_el, U)
    e0 = min(E[0] for _, E, _, _, _ in data)

    def weights(beta):
        diag = [(g, V2 @ np.exp(-beta * (E - e0)), lab, d) for g, E, V2, lab, d in data]
        product = np.concatenate([p for g, p, _, _ in diag for _ in range(g)])
        labels = np.concatenate([lab for g, _, lab, _ in diag for _ in range(g)])
        docc = sum(g * (p @ d) for g, p, _, d in diag) / product.sum() / n
        return product, np.bincount(labels, weights=product, minlength=3**n), docc

    prod0, mult0, docc0 = weights(beta0)
    rows = []
    for beta in betas:
        prod, mult, docc = weights(beta)
        em, ep = efficiency(mult, mult0), efficiency(prod, prod0)
        rows.append(dict(zip(FIELDS, [cluster, n, n_el, U, beta0, beta, em, -math.log(em) / n,
                                      ep, -math.log(ep) / n, docc0, docc])))  # fmt: skip
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-sites", type=int, default=8)
    ap.add_argument("--csv", help="also write the rows to this file")
    args = ap.parse_args()
    print("cluster sites Ne beta  eta_multiplet  -ln/N   eta_product  -ln/N   docc(beta0) docc", flush=True)
    rows = []
    for case in CASES:
        if case[1] > args.max_sites:
            continue
        for r in handoff(*case):
            rows.append(r)
            print(f"{r['cluster']:7s} {r['sites']:5d} {r['Ne']:2d} {r['beta']:4.0f}  {r['eta_multiplet']:13.4f}  "
                  f"{r['rate_multiplet']:.4f}  {r['eta_product']:11.4f}  {r['rate_product']:.4f}  "
                  f"{r['docc_beta0']:11.4f} {r['docc']:.4f}", flush=True)  # fmt: skip
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
