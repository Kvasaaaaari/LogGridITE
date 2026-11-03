# Project instructions

## Default rule: check the library before implementing

**Before writing any nontrivial function, check whether it already exists in
the libraries used by this project, and reuse it if it does.**

Concretely:

1. Search the installed sources of
   - `ITensors.jl` (including `NDTensors.jl`),
   - `ITensorMPS.jl`,
   - the Julia standard library (`LinearAlgebra`, `SparseArrays`,
     `Random`, `Printf`, ...),
   - and any package already listed in `Project.toml`,
   for an existing implementation.
2. If a suitable function exists, call it instead of reimplementing it.
   If it lives in a package that is only a transitive dependency, do not
   rely on `using` it; either add the package explicitly to `Project.toml`
   (with justification) or write the small missing piece.
3. If no implementation exists, write the smallest possible helper and
   document in the docstring/comment which library functions were checked.
4. Do not duplicate library solvers.  In particular:
   - use `ITensorMPS.linsolve` for `(a0 + a1 A)x = b`,
   - use `ITensorMPS.dmrg` / `tdvp` / `applyexp` where applicable,
   - use `apply`, `contract`, `+`, `truncate`, `svd`, `factorize`,
     `orthogonalize!` instead of hand-written tensor contractions.
5. Reference or experimental code that intentionally duplicates a library
   routine (for teaching or debugging) lives in `ref/`, never in `src/`.

## Layout

| Path | Role |
|---|---|
| `src/trapezoid.jl` | production trapezoid step (Eq. 4 of Zima et al.); delegates the linear solve to `ITensorMPS.linsolve` |
| `src/heun.jl` | explicit Heun (predictor–corrector) step; no linear solve, not A-stable |
| `src/spectral.jl` | spectral (Gauss–Legendre collocation) step, the higher-order variant |
| `test/` | benchmarks and dense-ED verification |
| `docs/` | formula-level documentation, one note per method, plus the Fig. 1 benchmark record (`docs/benchmarks.md`) |
| `hpc/` | SLURM job scripts and the LMU `kng` runbook |
| `env/` | cluster module and instantiate helpers |
| `ref/` | reference code and investigation notes (custom solver, symmetry) |

Documentation entry point: [`README.md`](README.md) → [`000_Index_MOC.md`](000_Index_MOC.md);
the plan and status live only in [`PROJECT.md`](PROJECT.md).

## Conventions

- ITensors 0.9.32 / ITensorMPS 0.4.2 / Julia 1.13.2; registry-based
  environment (`julia --project=.`).
- QN-conserving site indices (`conserve_qns = true`) should work wherever the
  algorithm only uses library operations; note any dense-only limitation.
  (The spectral stage MPO is dense-only; the trapezoid path supports QN.)
- `cutoff` is ITensor's relative discarded-weight cutoff; `nsweeps` counts
  full DMRG sweeps (forward + backward).
- Benchmark results are checked against dense diagonalization for
  `N <= 12`.
