# Project instructions

## Domain & Solver Rules

- **Library first:** Before writing any nontrivial routine, check `ITensors.jl` (including `NDTensors.jl`), `ITensorMPS.jl`, the Julia stdlib, and packages in `Project.toml`. Reuse `ITensorMPS.linsolve`, `dmrg`, `tdvp`, `apply`, `truncate`, `svd`, `orthogonalize!`. Keep experimental/reference solvers in `ref/`, never in `src/`.
- **Spectral shift & stiffness:** For antiferromagnetic chains (`E0 < 0`), prefer pre-shifting the MPO (`H_s = H - E0 * I` with `shift = 0.0`) so `apply` and QN `densitymatrix` sums avoid dynamic-range loss. Guard implicit solver initial guesses against large `Δτ * Λ` stiffness (use `|ψ⟩`, not `|b⟩`, once stiff).
- **Numerical verification:** Validate every new stepper against dense exact diagonalization for `L <= 12` (single step, convergence order, and stability) and verify $U(1)$ QN-conserving (`conserve_qns = true`) parity.

## Compute & Cluster Routing

- Run `L <= 16` / ED checks locally (`Apple M4`, `16 GiB`).
- Run `L = 100` or `x86_64 + MKL` (`Telum.jl`) workloads on LMU `kng` SLURM (`hpc/`) or Colab High-RAM CPU.
- On LMU `kng`: never run compute on login nodes (precompile inside `intjob`/`salloc`); Julia depot lives on `$WORK`, job outputs live on `$SCRATCH`.

## Verification Gate

Run all three checks before finishing:

```bash
uv run python test/check_repo_hygiene.py
uv run pytest
julia --project=. test/runtests.jl
```
