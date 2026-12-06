# PROJECT.md — Zima2026 reproduction & Telum.jl roadmap

**Reference:** J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye, *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*, arXiv:2606.02930.

## Current Baseline

- **Phase 1 (ITensor reproduction):** Complete at $L = 100, \tau_{\max} = 1024, P = 16$ ($U(1)$ QN) on LMU `kng` (`cluster_results/paper-itensor-L100-P16-fig1-final/`, `docs/benchmarks_paper_L100.md`). All three steppers (`src/trapezoid.jl`, `src/spectral.jl`, `src/heun.jl`) support both dense and $U(1)$ QN-conserving MPSs and are verified by `test/runtests.jl`.
- **Phase 2 (`Telum.jl` port):** M4 source capability audit recorded in [`docs/telum_migration.md`](docs/telum_migration.md); porting (`env/telum/`, `src/telum/`, `test/telum/`) not yet started.
- **Phases 3–5 (TDVP finite-step study, tanTRG density-matrix evolution, Born sampling):** Planned sequentially after `Telum.jl` cutover.

## Milestones & Exit Gates

| Milestone | Scope | Exit criterion |
|---|---|---|
| M1–M3 | ITensor production + $L=100$ HPC Fig. 1/2 | `test/runtests.jl` green; paper-scale CSVs/plots archived; tag `zima2026-repro-v1` |
| M4 | `Telum.jl` capability matrix | 8 required primitives classified in [`docs/telum_migration.md`](docs/telum_migration.md) |
| M5 | `Telum.jl` trapezoid port (`src/telum/trapezoid.jl`) | Numerical parity with ITensor oracle on full test suite |
| M6 | `Telum.jl` spectral port & cutover | Fig. 1 parity & performance; promote `src/telum/` → `src/` (no permanent dual path) |
| M7 | TDVP finite-step study | Recommendation backed by dense ED and large-$L$ scaling |
| M8 | tanTRG (`src/tantrg.jl`) | Half-$\beta$ purification $|\hat\rho(\beta/2)\rangle\!\rangle$; exact check + trace/positivity audit |
| M9 | Born sampling (`src/born.jl`) | Exact small-$L$ distribution check + sample-cost scaling |

## Open Decisions

1. Exact `Telum.jl` commit/version pin for `env/telum/`.
2. Phase 3: TDVP targeting differential Eq. (2) vs integral Eq. (3) and CBE + 1-site crossover.
3. Phase 4: tanTRG representation (purification vs MPDO) and observables.
4. Phase 5: Born sampling target observables and precision budgets.

## Next Actions

1. Tag `zima2026-repro-v1` once Phase 1 review is signed off.
2. Execute M5 (`env/telum/` + `src/telum/trapezoid.jl`) on `x86_64 + MKL` (Colab High-RAM CPU or LMU `kng`).
