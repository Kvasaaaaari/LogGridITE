# imaginary_time_evo

MPS imaginary-time evolution on logarithmic grids (Zima et al., *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*, arXiv:2606.02930), implemented in Julia (`ITensors.jl` / `ITensorMPS.jl`) with Python (`uv`) plotting and linting.

## Quick start

```bash
# Julia environment (registry-based, Julia 1.13+)
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl

# Python tooling (uv)
uv sync
uv run python test/check_repo_hygiene.py
uv run pytest
```

## Steppers (`src/`)

- [`src/trapezoid.jl`](src/trapezoid.jl) — implicit trapezoid step (Eq. 4), dense & $U(1)$ QN via `ITensorMPS.linsolve` ([`docs/trapezoid.md`](docs/trapezoid.md))
- [`src/spectral.jl`](src/spectral.jl) — order-$2p$ Gauss–Legendre collocation, dense & $U(1)$ QN via zero-charge `Stage` index ([`docs/spectral.md`](docs/spectral.md))
- [`src/heun.jl`](src/heun.jl) — explicit predictor–corrector control arm, conditionally stable for $\Delta\tau \le 2/\Lambda$ ([`docs/heun.md`](docs/heun.md))

## Benchmarks & Docs

- [`PROJECT.md`](PROJECT.md) — milestones, baseline, and Phase 2–5 roadmap
- [`AGENTS.md`](AGENTS.md) — domain rules and verification gate
- [`docs/algorithm_overview.md`](docs/algorithm_overview.md) — algorithmic design progression
- [`docs/benchmarks.md`](docs/benchmarks.md) & [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md) — $L=100$ reproduction records
- [`docs/telum_migration.md`](docs/telum_migration.md) — `Telum.jl` porting guide & M4 capability audit
- [`test/README.md`](test/README.md), [`test/fig/README.md`](test/fig/README.md), [`hpc/README.md`](hpc/README.md), [`ref/README.md`](ref/README.md), [`reports/README.md`](reports/README.md)
