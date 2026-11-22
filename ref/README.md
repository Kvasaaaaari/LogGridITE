# Reference material

This folder collects **reference code and investigation notes** that are not
part of the production path.  Production code lives in
[`src/trapezoid.jl`](../src/trapezoid.jl) and calls the exported
`ITensorMPS.linsolve`.

| File | Contents |
|---|---|
| [`itensor_symmetry.md`](itensor_symmetry.md) | investigation of QN / symmetry protection in ITensors and ITensorMPS (Index arrows, flux, block-sparse tensors, MPS, MPO, factorizations, fermions) |
| [`telum_symmetry_comparison.md`](telum_symmetry_comparison.md) | verification audit of `itensor_symmetry.md` and source-level comparison of ITensors Abelian QN protection vs. Telum.jl non-Abelian CGR/RMT protection |
| [`opsum_mpo_design.md`](opsum_mpo_design.md) | feasibility audit of porting ITensor's `OpSum` to Telum.jl, `svdMPO`/`qn_svdMPO` algorithm breakdown, non-Abelian IROP obstructions, and Tier A/B Telum MPO factory designs |
| [`mps_solvers_and_stiffness.md`](mps_solvers_and_stiffness.md) | pedagogical & complexity analysis of MPS linear solvers (`linsolve`, Option 1 vs. multi-MPS decoupling), `nsweeps`/`krylovdim` sizing, stiffness traps, and bond-dimension ($\chi$) dynamics |
| `custom_linsolver.jl` | `CustomLinsolver` module: hand-written `gmres_solve`, `linsolve_mps!`, `linsolve_mps`, plus a `trapezoid_step` built on this solver |
| `test_custom_linsolver.jl` | comparison of the custom solver with `ITensorMPS.linsolve` and with dense references |
| [`custom_linsolver.md`](custom_linsolver.md) | formulas, algorithm and delegation history of the custom solver |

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

Run the verification from this folder:

```bash
cd ref
julia --project=.. test_custom_linsolver.jl
```

Using the module from the project root:

```julia
using ITensors, ITensorMPS
include("ref/custom_linsolver.jl")
using .CustomLinsolver

res = CustomLinsolver.trapezoid_step(H, ψ, Δτ; shift = E0, maxdim = 200, cutoff = 1e-10)
x, info = CustomLinsolver.linsolve_mps(H, b, a0, a1; maxdim = 200, cutoff = 1e-10)
x, ginfo = CustomLinsolver.gmres_solve(A, b; krylovdim = 10, maxiter = 1)
```

## Verification summary

`test_custom_linsolver.jl` checks, for the trapezoid settings of the paper
(`maxdim = 64`, `cutoff = 1e-10`, one sweep, Krylov dimension 10):

| check | result |
|---|---|
| one step, N = 10, custom vs `linsolve` | state difference 3.5e-13 |
| one step, N = 10, both vs dense solution | state distance 4.8e-7 (the truncation floor) |
| one step, N = 8, QN-conserving | state difference 1.6e-13 |
| large step Δτ = 1.25 on an evolved state | state difference 1.4e-13, χ = 19 both |
| generic system A x = b (H, no shift) | state difference 3.6e-13 |
| `gmres_solve` on a two-site system | residual 6e-17, error vs dense 5e-16 |

The two solvers are the same algorithm, so they agree at round-off; the
remaining difference to the dense solution is the MPS truncation, not the
solver.

## Relation to the library

| step | custom (this folder) | ITensorMPS `linsolve` (production) |
|---|---|---|
| projected operator | environments `L`, `R` built by hand, applied as `L W Θ W R` | `ProjMPO` |
| projected RHS | overlap environments with `dag(prime(b, "Link"))` | `ReducedLinearProblem` / `ReducedConstantTerm` |
| local solve | `gmres_solve` (Arnoldi + least squares) | `KrylovKit.linsolve` (GMRES) |
| truncation | `svd(...; maxdim, cutoff)` then assign `U`/`S*V` | `replacebond!` |
| sweep control | `_sweep_forward!` / `_sweep_backward!` | `alternating_update` / `sweep_update` |

The custom version returns diagnostics that `linsolve` does not expose
(`maxlocalres`, `maxdiscarded`, `nmatvec`), which is the main reason to keep
it for experiments.
