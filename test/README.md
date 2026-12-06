# Tests and benchmarks

Automated verification runs via `julia --project=. test/runtests.jl` (dense ED, QN parity, convergence, and typed input checks) and `uv run pytest` (static repo linter tests). Benchmark scripts below also compare against dense or MPS references.

## Layout

```
test/
├── mps_bench/     Julia MPS benchmarks (DMRG, trapezoid, Heun, spectral)
└── fig/           Fig. 1-style comparison + plot
```

| Folder | Contents | Documentation |
|---|---|---|
| [`mps_bench/`](mps_bench/README.md) | `heisenberg_common.jl` (shared helpers), `dmrg_heisenberg.jl`, `trapezoid_heisenberg.jl`, `heun_heisenberg.jl`, `spectral_heisenberg.jl` | [mps_bench/README.md](mps_bench/README.md) |
| [`fig/`](fig/README.md) | `compare_heisenberg.jl` (unified Fig. 1 & Fig. 2 driver: DMRG $E_0$, MPS reference trajectory, Trapezoid, Spectral, in-process TDVP, Explicit Heun), `plot_compare.py`, `data/`, `figures/` | [fig/README.md](fig/README.md) |
| `check_repo_hygiene.py` | static layout, naming, artifact separation, MOC/report indexing, and Markdown link check (`uv run python test/check_repo_hygiene.py`) | [`AGENTS.md`](../AGENTS.md) |

## Quick start

All Julia commands run from the **project root** (`julia --project=.`), so
`include(joinpath(@__DIR__, ...))` resolves the moved scripts without changes.
The Python plot script expects the uv environment (`numpy`, `matplotlib`):
`uv run python test/fig/plot_compare.py`.

```bash
# DMRG ground state vs dense ED (N = 8)
julia --project=. test/mps_bench/dmrg_heisenberg.jl 8

# implicit trapezoid step on a small Heisenberg chain
julia --project=. test/mps_bench/trapezoid_heisenberg.jl 10 4 10

# explicit Heun step (predictor-corrector, no linear solve)
julia --project=. test/mps_bench/heun_heisenberg.jl 10 10 4 4

# spectral (Gauss-Legendre) step
julia --project=. test/mps_bench/spectral_heisenberg.jl 10 10 4

# Fig. 1-style comparison (N = 16) and plot
julia --project=. test/fig/compare_heisenberg.jl 16 20 8
```

## Script reference

| Script | Arguments | What it checks |
|---|---|---|
| `mps_bench/dmrg_heisenberg.jl` | `[N=8]` | DMRG energy vs dense diagonalization |
| `mps_bench/trapezoid_heisenberg.jl` | `[N=10] [n=4] [tau_max=10] [P=4]` | one step vs dense, QN consistency, full evolution vs ED, convergence in `n` |
| `mps_bench/heun_heisenberg.jl` | `[N=10] [tau_max=10] [P=4] [n=4]` | one step vs dense polynomial, second-order convergence, failure above `2/λ_max` on the log grid |
| `mps_bench/spectral_heisenberg.jl` | `[N=10] [tau_max=10] [P=4]` | `p=1` vs trapezoid, dense coefficient solve, `p=2,4,6,8` convergence |
| `fig/compare_heisenberg.jl` | `[N=16] [tau_max=20] [P=8] [outdir] [ref_mode]` | Fig. 1 (TDVP vs trapezoid $n=4,8,16$ vs spectral $p=4,6$) and Fig. 2 (explicit Heun $n=2,4,8,16$ with $\Delta\tau_{\text{crit}}$ crossings vs log-grid TDVP); writes CSVs and plots |

## Sources under test

| Source | Tested by |
|---|---|
| `src/trapezoid.jl` | `mps_bench/trapezoid_heisenberg.jl`, `fig/compare_heisenberg.jl` |
| `src/heun.jl` | `mps_bench/heun_heisenberg.jl`, `fig/compare_heisenberg.jl` |
| `src/spectral.jl` | `mps_bench/spectral_heisenberg.jl`, `fig/compare_heisenberg.jl` |

Formula-level documentation for those sources is in
[`docs/trapezoid.md`](../docs/trapezoid.md),
[`docs/spectral.md`](../docs/spectral.md) and
[`docs/heun.md`](../docs/heun.md).  The Fig. 1 and Fig. 2 parameters, results
and caveats are in [`docs/benchmarks.md`](../docs/benchmarks.md).

## Environment notes

- All benchmarks and figure drivers run in the single project environment
  (`julia --project=.`, `ITensors 0.9.32` + `ITensorMPS 0.4.2`).  `compare_heisenberg.jl`
  calls `ITensorMPS.dmrg` for $E_0$ and `ITensorMPS.tdvp` in-process for TDVP
  baselines (the legacy `ITensorTDVP` subprocess and $\mathcal{O}(2^N)$ sparse
  reference have been retired).
- Timings measure the algorithm only; the first call in each script is an
  untimed JIT warmup.
