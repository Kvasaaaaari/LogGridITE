# Tests and benchmarks

Everything in this folder is a verification/benchmark script (there is no
`Pkg.test` suite yet): each result is compared against a dense or exact
reference, never merely timed.

## Layout

```
test/
├── mps_bench/     Julia MPS benchmarks (DMRG, trapezoid, Heun, spectral)
├── fig/           Fig. 1-style comparison + plot
└── cpp_dmrg/      C++ / ITensor DMRG benchmark
```

| Folder | Contents | Documentation |
|---|---|---|
| [`mps_bench/`](mps_bench/README.md) | `heisenberg_common.jl` (shared helpers), `dmrg_heisenberg.jl`, `trapezoid_heisenberg.jl`, `heun_heisenberg.jl`, `spectral_heisenberg.jl` | [mps_bench/README.md](mps_bench/README.md) |
| [`fig/`](fig/README.md) | `compare_heisenberg.jl` (driver), `compare_tdvp.jl` (ITensorTDVP baseline), `compare_exact.jl` (exact reference), `plot_compare.py`, `data/` | [fig/README.md](fig/README.md) |
| [`cpp_dmrg/`](cpp_dmrg/README.md) | `heisenberg_dmrg.cc`, `Makefile`, compiled `heisenberg_dmrg` | [cpp_dmrg/README.md](cpp_dmrg/README.md) |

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

```bash
# C++ DMRG benchmark
cd test/cpp_dmrg && make && ./heisenberg_dmrg 8
```

## Script reference

| Script | Arguments | What it checks |
|---|---|---|
| `mps_bench/dmrg_heisenberg.jl` | `[N=8]` | DMRG energy vs dense diagonalization |
| `mps_bench/trapezoid_heisenberg.jl` | `[N=10] [n=4] [tau_max=10] [P=4]` | one step vs dense, QN consistency, full evolution vs ED, convergence in `n` |
| `mps_bench/heun_heisenberg.jl` | `[N=10] [tau_max=10] [P=4] [n=4]` | one step vs dense polynomial, second-order convergence, failure above `2/λ_max` on the log grid |
| `mps_bench/spectral_heisenberg.jl` | `[N=10] [tau_max=10] [P=4]` | `p=1` vs trapezoid, dense coefficient solve, `p=2,4,6` convergence |
| `fig/compare_heisenberg.jl` | `[N=16] [tau_max=20] [P=4] [outdir]` | TDVP vs trapezoid vs spectral: CPU time, χ, overlap error; writes the plot.  The recorded Fig. 1 runs pass `P=8` explicitly |
| `fig/compare_tdvp.jl` | `N tau_max dtau maxdim cutoff out.csv` | TDVP baseline (run in the ITensorTDVP environment; spawned by the driver) |

## Sources under test

| Source | Tested by |
|---|---|
| `src/trapezoid.jl` | `mps_bench/trapezoid_heisenberg.jl`, `fig/compare_heisenberg.jl` |
| `src/heun.jl` | `mps_bench/heun_heisenberg.jl` |
| `src/spectral.jl` | `mps_bench/spectral_heisenberg.jl`, `fig/compare_heisenberg.jl` |

Formula-level documentation for those sources is in
[`docs/trapezoid.md`](../docs/trapezoid.md),
[`docs/spectral.md`](../docs/spectral.md) and
[`docs/heun.md`](../docs/heun.md).  The Fig. 1 pilot's parameters, results and
caveats are in [`docs/benchmarks.md`](../docs/benchmarks.md).

## Environment notes

- **ITensorTDVP** pins `ITensors 0.6.23`, which cannot coexist with the
  project's `ITensors 0.9.32`.  The TDVP baseline therefore runs in a
  subprocess with a separate project (default
  `~/Documents/code_projects/ITensor_libs/ITensorTDVP.jl`, override with
  `ITENSORTDVP_PROJECT`).
- The exact reference of the Fig. 1 comparison uses `KrylovKit`, which is a
  direct dependency of the project for that purpose.
- Timings measure the algorithm only; the first call in each script is an
  untimed JIT warmup.
