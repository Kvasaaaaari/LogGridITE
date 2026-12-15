# Reference material

This folder collects **reference code and investigation notes** that are not
part of the production path.  Production code lives in
[`src/trapezoid.jl`](../src/trapezoid.jl) and calls the exported
`ITensorMPS.linsolve`.

| File | Contents |
|---|---|
| [`algorithm_tutorial.md`](algorithm_tutorial.md) | self-contained pedagogical tutorial expanding [`../docs/algorithm_overview.md`](../docs/algorithm_overview.md) with explicit Butcher tableaux, closed-form tridiagonal $\tilde S$, Stage-MPO channel matrices, and multi-index $(L, R) / (L_b, R_b)$ recurrences |
| [`itensor_symmetry.md`](itensor_symmetry.md) | investigation of QN / symmetry protection in ITensors and ITensorMPS (Index arrows, flux, block-sparse tensors, MPS, MPO, factorizations, fermions) |
| [`telum_symmetry_comparison.md`](telum_symmetry_comparison.md) | verification audit of `itensor_symmetry.md` and source-level comparison of ITensors Abelian QN protection vs. Telum.jl non-Abelian CGR/RMT protection |
| [`opsum_mpo_design.md`](opsum_mpo_design.md) | feasibility audit of porting ITensor's `OpSum` to Telum.jl, `svdMPO`/`qn_svdMPO` algorithm breakdown, non-Abelian IROP obstructions, and Tier A/B Telum MPO factory designs |
| [`mps_solvers_and_stiffness.md`](mps_solvers_and_stiffness.md) | pedagogical & complexity analysis of MPS linear solvers (`linsolve`, Option 1 vs. multi-MPS decoupling), `nsweeps`/`krylovdim` sizing, stiffness traps, and bond-dimension ($\chi$) dynamics |
| `custom_linsolver.jl` | `CustomLinsolver` module: hand-written `gmres_solve`, `linsolve_mps!`, `linsolve_mps`, plus a `trapezoid_step` built on this solver |
| `test_custom_linsolver.jl` | comparison of the custom solver with `ITensorMPS.linsolve` and with dense references |
| [`custom_linsolver.md`](custom_linsolver.md) | formulas, algorithm and delegation history of the custom solver |
| `bench_local.jl` | steady-state timing of dgemm, SVD, DMRG and trapezoid steps at $L = 16$ (dense and QN, 1 and $n$ BLAS threads) for choosing a local machine |
| `radau_iia_bench.jl` | prototype and benchmark of $p$-stage Radau IIA collocation (Legendre modal basis) vs. Gauss–Legendre collocation; `julia --project=. ref/radau_iia_bench.jl [stage1\|stage2\|all]` |

## Local machine benchmark

Run from the repository root on each candidate machine and compare the
printed `E =` values (equivalence) and timings:

```bash
julia --project=. ref/bench_local.jl 4 5
```

Baseline, 2026-12-15, commit `a607bd4`: `th-ws-7010m27` (Xeon W-2245,
cascadelake, 5 physical cores in the session's affinity mask), module
`julia/1.13.1`, OpenBLAS, 5 timed runs after one warmup run.

| kernel | BLAS threads | median [s] |
|---|---|---|
| `using ImaginaryTimeEvo, ITensors, ITensorMPS` (cold process) | – | 5.1–5.3 |
| dgemm $n = 2000$ | 1 / 4 | 0.150 / 0.043 |
| `svdvals` $n = 1000$ | 1 | 0.258 |
| DMRG $L = 16$ dense / QN | 1 | 0.293 / 0.481 |
| DMRG $L = 16$ dense / QN | 4 | 0.365 / 0.496 |
| trapezoid $10 \times \Delta\tau = 0.1$ dense / QN | 1 | 0.408 / 1.474 |
| trapezoid $10 \times \Delta\tau = 0.1$ dense / QN | 4 | 0.410 / 1.496 |
| `test/runtests.jl` end to end (210 tests) | default | 177.9 (single run) |

Energies printed: DMRG $E = -6.9117371456$ (dense and QN); trapezoid
$E = -6.5058776916$ (dense), $-6.5058763578$ (QN).

## Symmetry notes

[`itensor_symmetry.md`](itensor_symmetry.md) documents how ITensor enforces
Abelian quantum-number conservation (and optional fermionic signs), including
the rules that matter for this project:

- shared QN indices must have opposite arrows to contract;
- `Index` equality ignores `dir`, so `i == dag(i)`;
- `directsum` requires equal directions (the reason QN MPS addition uses the
  density-matrix algorithm);
- `setindex!` refuses wrong-flux blocks;
- block-sparse SVD/QR truncate per QN sector;
- `MPS(sites, states)` fixes the total-charge sector and the link QN blocks;
- `random_mps` on QN sites requires an initial state.

## Custom linear solver

The hand-written solver was removed from the production path to avoid
duplicating the library (see
[`custom_linsolver.md`](custom_linsolver.md) §11); it is kept here
because it exposes the local GMRES residual, the discarded weight and the
matvec count, which `linsolve` does not return.

Run the verification from the repository root:

```bash
julia --project=. ref/test_custom_linsolver.jl
```

Using the module from the project root:

```julia
using ITensors, ITensorMPS
include("ref/custom_linsolver.jl")
using .CustomLinsolver

res = CustomLinsolver.trapezoid_step(H, ψ, Δτ; shift = E0, maxdim = 200, cutoff = 1e-10)
x, info = CustomLinsolver.linsolve_mps(H, b, x0, a0, a1; maxdim = 200, cutoff = 1e-10, nsite = 2)
x, ginfo = CustomLinsolver.gmres_solve(A, b; krylovdim = 10, maxiter = 1)
```

## Verification summary

`test_custom_linsolver.jl` verifies 8 Heisenberg parity and unit-test groups
(2026-12-05, `ITensors 0.9.32` / `ITensorMPS 0.4.2` / `Julia 1.13.2`):

| check | result |
|---|---|
| single step, L = 10, Δτ = 0.1, dense | `rel_diff = 2.73e-16` (`4.794e-07` vs dense ED) |
| single step, L = 8, Δτ = 0.1, QN-conserving | `rel_diff = 7.72e-16` (`χ = 7/7`) |
| stiff steps, L = 12, Δτ ∈ {0.1..128} (dense & QN; H & H_s) | `rel_diff = 9.01e-16` to `1.22e-11` |
| panel grid (L = 10, τmax = 10, P = 4, n = 4), Néel & QN Dimer | `rel_diff = 2.18e-14` to `7.84e-14` (dense Dimer `cutoff=1e-14`: `1.34e-12`) |
| schedules, `nsite=1`, small/large `‖b‖`, `tol=1e-3`, `maxiter=2` | `rel_diff = 1.50e-14` to `1.05e-10` |
| complex `(a0, a1)` on real/complex `b` (dense & QN) | `rel_diff = 3.03e-15` to `1.18e-14` |
| spectral stage MPO (L = 10, p = 4, h = 16, dense & QN) | `rel_diff = 1.38e-11` (dense), `4.89e-15` (QN) |
| `gmres_solve` unit checks (real, complex, `b=0/x0≠0`, `2*I`) | error `0.00` to `5.09e-16`; `1` matvec on `2*I` |

The two solvers implement the same algorithm and agree to round-off / solver
tolerance across all tested Heisenberg regimes.

## Relation to the library

| step | custom (this folder) | ITensorMPS `linsolve` (production) |
|---|---|---|
| projected operator | incremental `L`, `R` environments; `noprime(L*Θ*H*R)` | `ProjMPO` |
| projected RHS | incremental `Lb`, `Rb` with `dag(prime(b, "Link"))` | `ReducedLinearProblem` / `ReducedConstantTerm` |
| local solve | Givens-QR `gmres_solve` (complex-promoting, KrylovKit `tol`) | `KrylovKit.linsolve` (GMRES) |
| truncation / split | `svd(...; maxdim, mindim, cutoff, lefttags, righttags)` / `factorize` | `replacebond!` / `orthogonalize!` |
| sweep control | 2-site/1-site `_sweep_forward_*!` / `_sweep_backward_*!` | `alternating_update` / `sweep_update` |

The custom version returns diagnostics that `linsolve` does not expose
(`maxlocalres`, `maxdiscarded`, `nmatvec`), which is the main reason to keep
it for experiments.
