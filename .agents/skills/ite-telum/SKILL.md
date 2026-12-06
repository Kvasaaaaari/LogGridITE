---
name: ite-telum
description: >-
  Phase 2 Telum.jl capability audit, porting, and ITensor-oracle parity role
  for imaginary_time_evo (Milestones M4-M6). Use for docs/telum_migration.md,
  env/telum/, src/telum/, and test/telum/ work.
---

# ITE Phase 2 Telum.jl Migration Role (M4–M6)

Project-local workflow for porting validated ITensor steppers to `Telum.jl` per `PROJECT.md` §4 Phase 2. Stack with global `@p-numerics` / `@p-hpc` as needed.

## 1. Strict Milestone & Thread Isolation
Keep one fresh conversation per milestone (avoid > 120k context; compact while warm or open a new thread at each gate):
- **M4 (Capability Matrix)**: Read-only audit of `Telum.jl` against the 8 required primitives in `PROJECT.md` §2.1. Record results directly in `docs/telum_migration.md`. Do not write production code yet.
- **M5 (Trapezoid Port)**: Create `src/telum/trapezoid.jl` (+ thin `adapter.jl` if justified) and `test/telum/trapezoid_heisenberg.jl`; verify numerical parity against ITensor oracle to solver/truncation tolerance.
- **M6 (Spectral Port & Cutover)**: Port `src/telum/spectral.jl`, verify Fig. 1 parity and performance, then execute Phase 2.4 cutover (promote `src/telum/` to `src/`, no permanent dual live paths).

## 2. Environment & Hardware Routing
- `Telum.jl` hard-depends on `x86_64-linux-gnu` + `MKL`/`HPTT_jll`; **do not** burn context trying to run MKL binaries natively on the local Apple M4 (`aarch64-darwin`).
- Isolate dependencies strictly in `env/telum/` (`Project.toml` / `Manifest.toml` / setup scripts); instantiate `src/telum/`, `test/telum/`, `env/telum/` only when their first real file lands (no empty dirs or `.gitkeep`).
- Route interactive audits to Tier 2 Colab High-RAM CPU (`x86_64 + MKL`) and batch scaling to Tier 3 LMU `kng` (`hpc/<task>_telum[_<model>].sbatch`).

## 3. Minimal Read Set & Freeze Guard
- Phase 1 ITensor code (`src/trapezoid.jl`, `src/heun.jl`, `src/spectral.jl`) is the frozen reference oracle until `zima2026-repro-v1` and M6 cutover — read only the specific method file being ported plus `docs/telum_migration.md`.
- Library-first order for missing primitives: (a) existing Telum API, (b) minimal upstream-compatible helper, (c) temporary ITensor fallback for that single method only.
- Run `uv run python test/check_repo_hygiene.py` whenever adding new files under `src/telum/`, `test/telum/`, `env/telum/`, or `docs/`.
