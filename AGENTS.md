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

| Path | Role | Status |
|---|---|---|
| `src/trapezoid.jl` | production trapezoid step (Eq. 4 of Zima et al.); delegates to `ITensorMPS.linsolve` | active (Phase 1) |
| `src/heun.jl` | explicit Heun (predictor–corrector) step; no linear solve, not A-stable | active (Phase 1) |
| `src/spectral.jl` | spectral (Gauss–Legendre collocation) step, the higher-order variant | active (Phase 1) |
| `src/telum/` | Telum.jl port (`trapezoid.jl`, `heun.jl`, `spectral.jl`, `adapter.jl`) during M4–M6 gate; promotes to `src/` at M6 cutover | reserved (Phase 2) |
| `src/tantrg.jl`, `src/born.jl` | canonical production entry points for tanTRG (Phase 4) and Born sampling (Phase 5); `src/tdvp.jl` only if Phase 3 adopts TDVP | reserved (Phases 3–5) |
| `test/mps_bench/` | small-system dense-ED & QN checks (`<method>_<model>.jl`) | active |
| `test/fig/` | paper-figure drivers (`compare_<model>.jl`), raw CSVs (`data/`), and consolidated plots (`figures/`) | active |
| `test/telum/` | Telum primitive, DMRG, and ITensor-oracle parity benchmarks | reserved (Phase 2) |
| `docs/` | formula-level notes (`<method>.md`), benchmark hub/records (`benchmarks*.md`), migration guide (`telum_migration.md`) | active |
| `hpc/` | SLURM job scripts and the LMU `kng` runbook | active |
| `env/` | cluster module and instantiate helpers for the root ITensor environment | active |
| `env/telum/` | isolated `Project.toml` / `Manifest.toml` / setup scripts for `Telum.jl` (`MKL`, `HPTT_jll`, non-registry deps) | reserved (Phase 2) |
| `cluster_results/` | synchronized SLURM job output (CSV metrics, manifests, figures) for paper-scale ($L = 100$) runs | active |
| `reports/` | dated audit snapshots and governance records (read-only historical inputs) | active |
| `ref/` | reference/experimental code, superseded drafts (`*_zh.md`), and investigations (never a second live production path) | active |

Do **not** create empty placeholder directories in git for unstarted phases (`src/telum/`, `test/telum/`, `env/telum/`, etc.); instantiate a reserved directory only when its first active file lands.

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

## Folder & Naming Conventions

To prevent naming collisions across [`PROJECT.md`](PROJECT.md) Phases 2–5 (`Telum.jl`, `TDVP`, `tanTRG`, `Born sampling`) without breaking the Phase 1 (`zima2026-repro-v1`) ITensor baseline:

### 1. Freeze vs. forward rule

- **Phase 1 frozen baseline (`zima2026`):** Existing ITensor files (`src/{trapezoid,heun,spectral}.jl`, `test/mps_bench/*_heisenberg.jl`, `env/{init_modules,instantiate}.sh`, `hpc/{pilot,scan,paper}.sbatch`, and archived `cluster_results/paper-L100-*` / `fig*_N{16,100}` provenance names) stay intact until the `zima2026-repro-v1` tag and Phase 2.4 cutover.
- **Phase 2+ additions:** Every new file, script, artifact, or benchmark directory must obey the zone case rules and task-mark grammar below.

### 2. Case and separator rules by zone

| Zone | Style | Example |
|---|---|---|
| Root governance | `UPPERCASE.md` (or `000_Index_MOC.md`) | `README.md`, `PROJECT.md`, `AGENTS.md` |
| Code, tests, `docs/`, `ref/`, `env/` | `snake_case` + uppercase physical marks (`_L16`) | `telum_migration.md`, `benchmarks_pilot_L16.md` |
| `reports/`, `cluster_results/` campaigns | `kebab-case` | `audit-2026-11-02.md`, `paper-L100-P8-fig2/` |

### 3. Canonical task & dimension marks

Use standardized tokens when disambiguating backend, task, physical model, scale, or status:

| Token | Allowed values / format | Rule |
|---|---|---|
| `<backend>` | `itensor`, `telum` | Omit in single-path post-cutover `src/<method>.jl`; **required** whenever two backends coexist in `src/`, `test/`, `env/`, `hpc/`, or `cluster_results/` |
| `<method>` / `<task>` | `trapezoid`, `spectral`, `heun`, `tdvp`, `tantrg`, `born`, `dmrg` | Primary algorithm or capability name |
| `<model>` | `heisenberg`, `anderson`, `tfim`, ... | Required on test drivers, figure drivers, and multi-model HPC scripts |
| `<scale>` | `L<L>`, `P<P>`, `chi<D>` | Always use **`L`** (never `N`) for chain length in all Phase 2+ filenames, figures, and docs |
| `<status>` | `YYYY-MM-DD`, `_zh`, `-notdvp`, `-wip` | Date prefix/suffix for `reports/`; language tag only for non-canonical drafts in `ref/`; campaign qualifiers in `cluster_results/` |

### 4. Zone-by-zone file naming templates

- **`src/` (production modules):**
  - Canonical active path: `src/<method>.jl` (e.g. `src/trapezoid.jl`, `src/tantrg.jl`, `src/born.jl`).
  - Phase 2 migration gate (M4–M6): `src/telum/<method>.jl` and `src/telum/adapter.jl`; once M6 passes, promote Telum to `src/` and preserve ITensor at tag `zima2026-repro-v1` (never maintain two live production implementations of the same method).
  - Phase 3 (`TDVP`) prototypes stay in `ref/` or `test/` until accepted; create `src/tdvp.jl` only if Phase 3 recommends production use.
- **`test/` (verification & figures):**
  - `test/mps_bench/<method>_<model>.jl` and `<model>_common.jl` (ITensor small-system & ED checks).
  - `test/telum/<method>_<model>.jl` and `parity_<method>_<model>.jl` (Telum unit checks & ITensor-oracle cross-checks).
  - `test/fig/compare_<model>.jl` + `plot_<campaign>.py`; new Phase 2+ outputs in `data/` and `figures/` use `<campaign>_<backend>_<model>_L<L>.csv/.png/.pdf` (leaving Phase 1 `fig*_N{16,100}` untouched for manifest parity).
- **`docs/` (canonical English documentation):**
  - Method notes: `docs/<method>.md` (`trapezoid.md`, `spectral.md`, `heun.md`, `tdvp.md`, `tantrg.md`, `born.md`).
  - Benchmarks: `docs/benchmarks.md` (index) and `docs/benchmarks_<scope>_L<L>.md` (or `docs/benchmarks_<task>_<model>_L<L>.md` for Phase 3–5 campaigns).
  - Architecture / migration plans: `docs/<topic>_<kind>.md` (e.g. `docs/telum_migration.md`). Every new note must be indexed in [`000_Index_MOC.md`](000_Index_MOC.md).
- **`env/` & `hpc/`:**
  - Root `env/{init_modules,instantiate}.sh` serves ITensor; `env/telum/` holds `Project.toml`, `Manifest.toml`, and `init_<target>.sh` (e.g. `init_colab_mkl.sh`, `init_kng.sh`).
  - Phase 2+ SLURM scripts follow `hpc/<task>_<backend>[_<model>].sbatch` (e.g. `hpc/telum_heisenberg.sbatch`, `hpc/tantrg_heisenberg.sbatch`).
- **`cluster_results/`:**
  - Directory format: `cluster_results/<campaign>[-<backend>][-<model>]-L<L>-P<P>-<target>[-<qualifier>]/`, containing `compare_meta.csv`, `manifest*.txt`, and result CSVs/plots. Terminal SLURM stdout/stderr stay in `cluster_results/logs/` (gitignored).
- **`ref/` & `reports/`:**
  - `ref/`: experimental, exploratory, or superseded material (`<topic>.jl`, `test_<topic>.jl`, `<topic>[_<lang>].md`); mark non-production status at top of file.
  - `reports/`: immutable snapshots (`audit-YYYY-MM-DD.md`, `<topic>-slug.md`); update `reports/README.md` when adding a report.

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
