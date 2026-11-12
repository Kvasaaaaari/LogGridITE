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
| `docs/` | formula-level documentation, one note per method, plus the benchmark index (`docs/benchmarks.md`) |
| `hpc/` | SLURM job scripts and the LMU `kng` runbook |
| `env/` | cluster module and instantiate helpers |
| `cluster_results/` | synchronized SLURM job output (CSV metrics, figures) for paper-scale ($L = 100$) runs |
| `reports/` | internal auditing, governance, and document migration records |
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
  `L <= 12` (`N <= 12`).

## Execution targets & Colab CLI (`google-colab-cli`)

Choose execution targets based on **memory, architecture (`MKL`), GPU suitability,
and queue latency** (calibrated against Apple M4 16 GiB vs. Colab EPYC 7B12
50 GiB on `test/mps_bench/spectral_heisenberg.jl 10 10 4`: M4 is ~2.7x faster
in both JIT/loading and MPS contractions, and Colab adds ~107 s cold setup):

- **Local workstation (Apple M4, 16 GiB RAM) — default**: All `L <= 12` dense-ED
  checks, single-shot `L = 16` pilots (`test/fig/compare_heisenberg.jl`), and any
  CPU run fitting comfortably in `16 GiB` RAM. Do **not** offload small/medium
  CPU jobs to Colab expecting a speedup.
- **Colab CPU (`google-colab-cli`) — use for**:
  1. **Memory > 16 GiB (up to 50 GiB)** without SLURM queue latency (`--high-mem`,
     `0.26 CU/hr`): intermediate `L ≈ 20–60` / high-`maxdim` sweeps, dense
     spectral stage solves, and Phase 4 `tanTRG` (MPDO/purification) prototypes
     whose memory exceeds local RAM.
  2. **Interactive `x86_64-linux-gnu` + `MKL` sandbox**: Phase 2 `Telum.jl`
     capability audits and smoke tests (`Telum.jl` hard-depends on `MKL` /
     `HPTT_jll`, whereas the local Mac is `aarch64-darwin`).
  3. **Background / multi-session CPU sweeps**: offloading 10–60 min parameter
     scans to spare local CPU/thermal load. (Standard CPU `12 GiB` / 2 vCPUs at
     `0.08 CU/hr` has less RAM than the workstation; prefer `--high-mem` for
     heavy Julia/MPS runs.)
- **Colab CUDA GPU (`--gpu T4` verified available at `1.15 CU/hr`)**:
  - **Not useful** for current small-$\chi$ 1D Heisenberg runs ($\chi \le 200$,
    launch-latency bound) or `Telum.jl` (`MKL` CPU-only).
  - **Potentially useful** only for dense `ITensors`/`NDTensorsCUDAExt` runs
    with large bond dimensions ($\chi \gtrsim 300\text{--}500+$, e.g., high-$\chi$
    `tanTRG` in Phase 4, 2D-mapped/long-range MPOs, or batched Born-sampling
    contractions in Phase 5). Build `combined_mpo` (`src/spectral.jl`) on CPU
    before moving tensors with `cu(...)` (scalar indexing fails on `CuArray`),
    and test `CUDA.jl` in a separate environment/branch unless explicitly added
    to `Project.toml`.
- **LMU `kng` HPC (`hpc/`)**: Paper-scale (`L = 100`) and multi-hour batch runs.

Operational rules for agents invoking `colab` (`google-colab-cli` v0.8.0):

1. **Session lifecycle & cost hygiene**: Always pass `-s <name>` to `colab new`
   (e.g. `colab new -s ite-bench --high-mem`). Reuse a warm session across
   related runs to amortize the ~1.8 min Julia setup. Always run
   `colab stop -s <name>` when done and verify with `colab sessions` and
   `colab usage`.
2. **Auth & flag placement**: Default auth is `--auth=oauth2` (cached in the
   macOS Keychain; `gcloud`/ADC is not configured). Global flags (`--auth`,
   `--config`) must precede the subcommand (`colab --auth=oauth2 new ...`).
3. **Non-interactive commands only**: Never invoke `colab drivemount`,
   `colab auth`, `colab repl`, or bare `colab ssh` from an agent (they block on
   TTY/browser prompts). Transfer code and results as tarballs via
   `colab upload` / `colab download`.
4. **Remote shell & Julia commands**: Prefer
   `colab ssh -s <name> -- "<cmd>" </dev/null` (uses `~/.ssh/id_ed25519`); if SSH
   hits concurrent-session limits (429), fall back to
   `colab exec -s <name> --timeout 0` (the default `30s` idle timeout fails quiet
   Julia builds/runs). Pin `--default-channel 1.13.2` with `juliaup` for exact
   patch parity (bare `1.13` installs `1.13.3`), and use bash builtin `time`
   (the Colab container has no `/usr/bin/time`).
