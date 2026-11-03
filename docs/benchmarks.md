# Benchmarks: the Fig. 1 pilot (`N = 16`)

The canonical verification record for the Fig. 1 pilot: the model, the exact
reference, every numerical parameter that enters the run, the recorded
results, and the caveats.  The runner — commands, files and environment — is
[`test/fig/README.md`](../test/fig/README.md); the raw data are
`test/fig/data/*.csv`.  This note is a record, not a plan; the HPC port and
the paper-scale runs are deliberately out of scope.

> **Canonical source.** This note owns the pilot's parameters, results and
> caveats.  The test READMEs own the commands and the artifact mapping; their
> result tables are summaries that point back here.

| | |
|---|---|
| Scope | workstation, `N = 16`, single process |
| Repository state | commit `aef2337b5b9bcecfed280d20b58b2e60d876c79a` (2026-10-16), plus the uncommitted working tree.  The CSVs were produced on 2026-10-21; this note was reorganised on 2026-11-03 without re-running anything. |
| Environment | Julia 1.13.2; ITensors 0.9.32, ITensorMPS 0.4.2, ITensorNetworks 0.22.0, NDTensors 0.4.32, KrylovKit 0.10.4 |
| TDVP environment (separate) | ITensorTDVP 0.4.10, ITensors 0.6.23, NDTensors 0.3.74, KrylovKit 0.8.3 |

---

## 1. Model

A one-dimensional spin-½ antiferromagnetic Heisenberg chain with **open**
boundary conditions:

```
H = Σ_{j=1}^{N-1} [ ½ (S⁺_j S⁻_{j+1} + S⁻_j S⁺_{j+1}) + S^z_j S^z_{j+1} ]
```

The authoritative MPO construction is
[`test/mps_bench/heisenberg_common.jl`](../test/mps_bench/heisenberg_common.jl)
lines 11–20 (`heisenberg_mpo`).  The same Hamiltonian exists in four places:

| Form | Location | Used by |
|---|---|---|
| MPO | `test/mps_bench/heisenberg_common.jl:11-20` | the Fig. 1 driver |
| sparse `2^N × 2^N` | [`test/fig/compare_exact.jl:15-32`](../test/fig/compare_exact.jl) (`sparse_heisenberg`) | the reference |
| dense `2^N × 2^N` | `test/mps_bench/heisenberg_common.jl:24-38` (`dense_heisenberg`) | ED cross-checks in `test/mps_bench/*.jl` only |
| MPO (duplicate) | [`test/fig/compare_tdvp.jl:23-32`](../test/fig/compare_tdvp.jl) | TDVP subprocess, which must load in the ITensors 0.6.23 environment |

Site indices are **dense**, `siteinds("S=1/2", N)` (`test/fig/compare_heisenberg.jl:53`):
no quantum-number conservation is used anywhere in this pilot.  (The trapezoid
module supports QN-conserving indices; the spectral module does not — see
`src/spectral.jl:316-319`.)

Initial state: the Néel state `|↑↓↑↓…⟩`, `test/fig/compare_heisenberg.jl:60`;
the reference side builds the same vector with `neel_vector`
(`test/fig/compare_exact.jl:34-43`).

Dynamics: **imaginary** time evolution, `d|ψ>/dτ = -(H - shift·I)|ψ>`, integrated
to `τ_max = 20`.  The spectral shift is `shift = E0`, the exact ground-state
energy (`test/fig/compare_heisenberg.jl:57,73-75`), which makes `H - E0` positive
semi-definite and conditions the linear systems.

> **This is not the paper's production model.**  `src/trapezoid.jl:67-74`
> documents that the paper's main calculations are Anderson-impurity / METTS
> runs, where the shift is updated from the energy of each new state
> (Appendix D) instead of being held at `E0`.  The repository currently only
> benchmarks Heisenberg; [`PROJECT.md`](../PROJECT.md) §3 records that the
> pilot is not the paper's full parameter set, and
> [`test/mps_bench/README.md`](../test/mps_bench/README.md) holds the
> fixed-shift Heisenberg checks.

## 2. Reference object

The reference is an **exact state vector**, not an exact energy and not
another tensor-network run: `exp(-τH)|Néel⟩` on the full `2^N`-dimensional
Hilbert space, computed with `KrylovKit.exponentiate` applied matrix-free to
the sparse Hamiltonian.  All of it lives in
[`test/fig/compare_exact.jl`](../test/fig/compare_exact.jl):

| Quantity | Function | Lines | Call |
|---|---|---|---|
| reference state | `exact_state(H, v0, τ)` | 51–60 | `exponentiate(H, -τ, v0; krylovdim=50, maxiter=200, tol=1e-12)`, then normalize |
| ground-state energy | `exact_ground_energy` | 62–66 | `eigsolve(H, v0, 1, :SR; krylovdim=40, maxiter=100, tol=1e-10)` → `E0 = -6.911737145575` |
| error metric | `overlap_error` | 68–71 | `sqrt(1 - |⟨a|b⟩|²)` — a **state distance**, not an energy error |
| CSV writer | `write_compare_csv` | 74–81 | columns `tau,time,chi,energy,err` |

The basis convention is "site 1 is the most significant tensor factor",
`index = 1 + Σ_k (s_k - 1)·2^{N-k}` (`compare_exact.jl:7-9`), matched by
`mps_to_vector` in `test/mps_bench/heisenberg_common.jl:43-57`.

Reference states are memoised per τ by a `Dict` + `get!`
(`test/fig/compare_heisenberg.jl:64-67`), because each one is a fresh Krylov
exponential.

Cost at `N = 16`: `2^16 = 65536` amplitudes, ~5.6e5 nonzeros in `Hs`,
0.1–0.7 s per τ.  The energy column in every CSV is a *diagnostic* obtained
from the MPS (`mps_energy`, `heisenberg_common.jl:59` = `⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`); the
error column is the comparison against the Krylov state.

`overlap_error` is defined twice — `compare_exact.jl:68-71` and
`heisenberg_common.jl:73-76` — because the former must load in both the
project environment and the ITensorTDVP environment.

## 3. Time grid

`P = 8` **geometric** panels with endpoints

```
τ_j = τ_max / 2^(P-j),   j = 1..P        (τ_0 = 0)
```

i.e. `0, 0.156, 0.3125, …, 10, 20` for `τ_max = 20, P = 8`
(`test/fig/compare_heisenberg.jl:69-70`): narrow panels at early τ, wide ones
at late τ.  The trapezoid method subdivides each panel into `n = 4` uniform
steps (`:43,88-92`, 32 steps total); the spectral method solves one linear
system per panel (`:106-128`).

The recorded runs use `P = 8` because with `P = 4` the first panel is too wide
for trapezoid `n = 4` to be accurate at early τ (design note in
`test/fig/README.md`; no `P = 4` control run is stored).
Note that the driver's *default* is `P = 4` (`compare_heisenberg.jl:37`) —
every recorded number below used the explicit argument `8`.

## 4. Methods exercised

### 4.1 Trapezoid, `n = 4` steps per panel

[`src/trapezoid.jl`](../src/trapezoid.jl), solving
`(I + Δτ/2(H-s))|ψ'⟩ = (I - Δτ/2(H-s))|ψ⟩` (Zima et al., Eq. 4):

1. right-hand side `b = (I - Δτ/2(H-s))|ψ⟩` with the density-matrix MPO–MPS
   algorithm plus a direct-sum compression (`trapezoid_rhs`, lines 92–121);
2. `(a0 + a1 H)x = b` with `a0 = 1 - c·shift`, `a1 = c = Δτ/2`, solved by
   `ITensorMPS.linsolve` (lines 188–200), initial guess `x = b` (the
   forward-Euler half step);
3. driver call: `Trapezoid.trapezoid_step(H, ψ, dt; shift=E0, maxdim, cutoff)`
   (`compare_heisenberg.jl:91`) — default `nsweeps = 1`, `krylovdim = 10`,
   `gmres_maxiter = 1`, `gmres_tol = 1e-12`.

### 4.2 Spectral (Gauss–Legendre collocation)

[`src/spectral.jl`](../src/spectral.jl): `p`-stage collocation on each panel,
with the stage index carried as an extra MPS site of dimension `p`.

- nodes/weights via Golub–Welsch, `eigen(SymTridiagonal(...))` (lines 104–112);
- `V[i,m] = P_{m-1}(x_i)`, `S[i,m] = ∫_{-1}^{x_i} P_{m-1}` (lines 141–154);
- one combined MPO `A⊗I + B⊗H` on `[stage, physical…]` (lines 172–233);
- one `linsolve` of the `p×p` block system (lines 337–348);
- endpoint reconstruction `|ψ_b⟩ = |ψ_a⟩ + h·s·|c₀⟩ - h·H|c₀⟩` (lines 350–356).

Driver configurations (`compare_heisenberg.jl`):

| Label | `p` | `maxdim` | `cutoff` | `nsweeps` | `krylovdim` | Lines |
|---|---|---|---|---|---|---|
| `spectral_p4` | 4 | 200 | 1e-10 | 10 | 30 | 106–128 |
| `spectral_p5` | 5 | 200 | 1e-10 | 10 | 30 | 106–128 |
| `spectral_p4_tight` | 4 | 400 | 1e-14 | 10 | 30 | 134–154 |

`p = 6` was **not** run: at `N = 16` the stage DMRG solve stalls at a rank-1
fixed point with residual ~0.15 (the `p = 6` note in `test/fig/README.md`,
`src/spectral.jl:298-301`).  It works at `N ≤ 12`.

### 4.3 TDVP baseline (separate environment)

[`test/fig/compare_tdvp.jl`](../test/fig/compare_tdvp.jl), launched as a
subprocess by the driver (`compare_heisenberg.jl:162-195`) because
ITensorTDVP 0.4.10 pins ITensors 0.6.23.  Uniform `Δτ = 0.1` (200 steps),
**unshifted** `H`, state renormalized after every step, `maxdim = 200`,
`cutoff = 1e-10`.  Not one of the two methods under study — it is the
reference baseline curve.

## 5. Recorded results (`N = 16`, `τ_max = 20`, `P = 8`)

Exact ground-state energy `E0 = -6.911737145575`; every row is the value at
`τ = 20`.

| Method | err | E | χ | CPU [s] | CSV |
|---|---|---|---|---|---|
| TDVP, Δτ = 0.1 | 1.4215e-04 | -6.911676855 | 21 | 37.31 | `compare_tdvp.csv` |
| Trapezoid, n = 4 | 1.0468e-03 | -6.911684320 | 34 | 1.43 | `compare_trapezoid.csv` |
| Spectral p=4, cutoff 1e-10 | 5.5667e-04 | -6.911676247 | 34 | 26.46 | `compare_spectral_p4.csv` |
| Spectral p=5, cutoff 1e-10 | 5.6042e-04 | -6.911676247 | 34 | 34.64 | `compare_spectral_p5.csv` |
| Spectral p=4, cutoff 1e-14, maxdim 400 | **1.8462e-05** | -6.911676956 | 63 | 75.40 | `compare_spectral_p4_tight.csv` |

What the pilot concluded (the conclusions in `test/fig/README.md`): at the paper's cutoff
`1e-10` the truncation floor masks the spectral order (p=4 and p=5 are
indistinguishable at late τ); with tight truncation the spectral curve is ~8×
more accurate than TDVP at ~2× the CPU time; trapezoid is by far the cheapest
per unit τ but its time-discretization error plateaus at ~1e-3.

## 6. Data provenance

Everything below was produced by a single command on the workstation:

```bash
julia --project=. test/fig/compare_heisenberg.jl 16 20 8
```

| Artifact | Rows | Meaning |
|---|---|---|
| `test/fig/data/compare_trapezoid.csv` | 32 | one row per trapezoid step (8 panels × n=4) |
| `test/fig/data/compare_spectral_p4.csv` | 8 | one row per panel |
| `test/fig/data/compare_spectral_p5.csv` | 8 | one row per panel |
| `test/fig/data/compare_spectral_p4_tight.csv` | 8 | one row per panel |
| `test/fig/data/compare_tdvp.csv` | 200 | one row per TDVP step |
| `test/fig/data/compare_N16.png`, `.pdf` | — | `test/fig/plot_compare.py`; regenerate with `.venv/bin/python test/fig/plot_compare.py test/fig/data 16 20` |

Total wall time for the full driver, including the one-time TDVP subprocess:
~15–20 min.  Trapezoid χ rises from 4 at the first step to 34 at the last, with
one non-monotone dip around τ ≈ 4–5 (25 → 24 → 23, then back up); the table
quotes the final value.  The tight spectral run peaks at χ = 70 at τ = 5 and
ends at 63, i.e. its bond dimension is not monotone in τ either.

## 7. Known discrepancies and caveats

Recorded here so that the next change does not have to rediscover them.

1. **Resolved: header comment vs. code.** The driver header used to say the
   spectral runs use `p = 4 and p = 6` while the loop at line 106 is
   `for p in (4, 5)`.  The header was corrected on 2026-11-03; `p = 6` was
   never run by this driver.
2. **Default `P = 4` vs. recorded `P = 8`.** `compare_heisenberg.jl:37`
   defaults to `P = 4`, which the run section of `test/fig/README.md` says is
   too coarse.  Every recorded run passes `8` explicitly; no `P = 4` control
   run is stored, so "too coarse" is a design statement, not a measured
   comparison.
3. **Duplicated panel grid.** The driver builds panel endpoints inline
   (`compare_heisenberg.jl:69-70`) instead of calling `panel_grid`
   (`heisenberg_common.jl:63-70`), which the `test/mps_bench` scripts use.
4. **Duplicated Hamiltonian.** `compare_tdvp.jl:23-32` re-declares
   `heisenberg_mpo`.  This duplication is intentional (environment split) but
   must not drift from `heisenberg_common.jl:11-20`.
5. **Duplicated `overlap_error`.** `compare_exact.jl:68-71` and
   `heisenberg_common.jl:73-76`, for the same reason.
6. **The `O(2^N)` cost is in the measurement, not the evolution.**
   `mps_to_vector` (`heisenberg_common.jl:43-57`) enumerates all `2^N`
   configurations and is called after **every** step or panel
   (`compare_heisenberg.jl:95,121,148`).  Combined with the `2^N` reference,
   this is what limits `N`, well before the MPS bond dimension does.
7. **No seeding.** There is no `Random.seed!` anywhere in the tree, so runs
   are not bit-reproducible.
8. **No checkpointing.** No code path saves the MPS, the panel index, τ or the
   RNG state; a killed run restarts from τ = 0.
9. **Spectral is dense-only** (`src/spectral.jl:316-319`), and `p = 6` stalls
   at `N = 16` (`:298-301`).  The trapezoid path is the QN-capable, memory-safe
   one.
10. **The shift is fixed at `E0`** for every run here.  The paper's
    Anderson/METTS procedure updates it per step (Appendix D); nothing in this
    repository exercises that branch of `trapezoid_step`.

## 8. Out of scope for this snapshot

Paper-scale `N`, `τ_max`, panel count and bond dimension (`PROJECT.md §10`
open decision 2); HPC execution; QN-conserving production runs; the
Anderson/METTS model; and any Telum.jl port.

---

## 9. Related documents

- Runner, commands and artifact list:
  [`test/fig/README.md`](../test/fig/README.md).
- Method notes: [`docs/trapezoid.md`](trapezoid.md),
  [`docs/spectral.md`](spectral.md), [`docs/heun.md`](heun.md).
- Small-system verification and stored tables:
  [`test/mps_bench/README.md`](../test/mps_bench/README.md).
- Plan and open decisions: [`PROJECT.md`](../PROJECT.md) §3 and §10.
