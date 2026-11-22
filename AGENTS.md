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
  Both the trapezoid and spectral paths support QN-conserving indices
  (spectral via a zero-charge `Stage` index).
- `cutoff` is ITensor's relative discarded-weight cutoff; `nsweeps` counts
  full DMRG sweeps (forward + backward).
- Benchmark results are checked against dense diagonalization for
  `L <= 12` (`N <= 12`).
- **Execution routing**: run `L <= 16` / ED checks locally on Apple M4 (`16 GiB`) and paper-scale (`L = 100`) or Phase 2 `x86_64+MKL` workloads on LMU `kng` SLURM (`hpc/`); optional Colab offload instructions are archived in [`test/fig/README.md`](test/fig/README.md).

## Folder & Naming Conventions

- **Freeze vs. forward rule:** Phase 1 (`zima2026`) files stay intact until tag `zima2026-repro-v1` and Phase 2.4 cutover. All Phase 2+ additions must follow the zone rules below and pass `uv run python test/check_repo_hygiene.py` before finishing structure/doc edits.
- **Zone styles:** root governance = `UPPERCASE.md` (`README.md`, `PROJECT.md`, `AGENTS.md`, `000_Index_MOC.md`); code, tests, `docs/`, `ref/`, `env/` = `snake_case` + uppercase `_L<L>` (`telum_migration.md`, `benchmarks_paper_L100.md`); `reports/` & `cluster_results/` = `kebab-case` (`paper-L100-P8-fig2-dense/`).
- **Task & dimension marks:** `<backend>` (`itensor` | `telum`, required whenever two backends coexist), `<method>` (`trapezoid` | `spectral` | `heun` | `tdvp` | `tantrg` | `born` | `dmrg`), `<model>` (`heisenberg` | `anderson` | `tfim`), `<scale>` (always `L<L>`, `P<P>`, `chi<D>` — never `N`), `<status>` (`YYYY-MM-DD`, `-notdvp`, `-dense`).
- **Templates:**
  - `src/`: `<method>.jl` (Phase 2 coexistence in `src/telum/<method>.jl`, promoted at M6 cutover; Phase 3 TDVP prototypes stay in `ref/`/`test/` unless adopted).
  - `test/`: `test/mps_bench/<method>_<model>.jl`; Phase 2 in `test/telum/<method>_<model>.jl`; `test/fig/data/` holds CSVs only, `test/fig/figures/` holds plots (`<campaign>_<backend>_<model>_L<L>.png/.pdf`).
  - `docs/`: `<method>.md`, `benchmarks.md` (index), `benchmarks_<scope>_L<L>.md`, `<topic>_<kind>.md` — all indexed in [`000_Index_MOC.md`](000_Index_MOC.md).
  - `env/` & `hpc/`: `env/telum/` for isolated MKL/Telum `Project.toml`; `hpc/<task>_<backend>[_<model>].sbatch`.
  - `cluster_results/`, `ref/`, `reports/`: `cluster_results/<campaign>[-<backend>][-<model>]-L<L>-P<P>-<target>[-<qualifier>]/` (with `compare_meta.csv` & `manifest*.txt`; `logs/` gitignored); `ref/` for non-production code/notes only; `reports/` for immutable dated snapshots registered in `reports/README.md`.
