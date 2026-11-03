# Global Knowledge Map (MOC)

> **Vault scope.** 16 project Markdown documents (this MOC excluded).  The
> `.pytest_cache/`, `.obsidian/`, `.venv/` and `test/fig/data/` entries are
> generated or tool-owned and are not notes.
>
> **Linking convention.** Wikilinks are vault-relative.  Every wikilink below
> resolves to an existing file.  This file is the only index; topic notes carry
> the content, `PROJECT.md` carries the plan, and `AGENTS.md` carries the rules.

## Start here

| If you want to… | Read |
|---|---|
| understand the project and run something | [`README.md`](README.md) |
| see what is planned, done, or blocked | [`PROJECT.md`](PROJECT.md) |
| know the coding/layout rules | [`AGENTS.md`](AGENTS.md) |
| understand the trapezoid method | [`docs/trapezoid.md`](docs/trapezoid.md) |
| understand the higher-order spectral method | [`docs/spectral.md`](docs/spectral.md) |
| understand the explicit comparison method | [`docs/heun.md`](docs/heun.md) |
| see the Fig. 1 pilot parameters and results | [`docs/benchmarks.md`](docs/benchmarks.md) |
| run or extend the benchmarks | [`test/README.md`](test/README.md) |
| submit on the cluster | [`hpc/README.md`](hpc/README.md) |
| inspect the historical solver / symmetry work | [`ref/README.md`](ref/README.md) |

## Core knowledge structure

### Planning and policy

- **Project plan and status** — [`PROJECT.md`](PROJECT.md): purpose, baseline,
  work breakdown, HPC plan, milestones, risks, open decisions.  The only place
  where planned work is recorded.
- **Coding and layout rules** — [`AGENTS.md`](AGENTS.md): library-first rule,
  layout table, QN/dense conventions, benchmark tolerances.

### Methods

- **Implicit trapezoid** (primary) — [`docs/trapezoid.md`](docs/trapezoid.md):
  Eq. (4) of Zima et al., shift `H -> H - E0`, density-matrix RHS, delegated
  `ITensorMPS.linsolve`, QN path, verification table.
- **Spectral Gauss–Legendre** (extension) — [`docs/spectral.md`](docs/spectral.md):
  order-`2p` collocation on each panel, stage site and combined MPO, `p = 1`
  reduction to trapezoid, dense-only limitation.
- **Explicit Heun** (comparison arm) — [`docs/heun.md`](docs/heun.md):
  predictor–corrector, `R(z) = 1 - z + z^2/2`, `h <= 2/λ_max`, not A-stable;
  the log-grid failure experiment and its caveats.

### Verification and data

- **Test index** — [`test/README.md`](test/README.md): what each script checks,
  commands, environment split.
- **Small-system results** — [`test/mps_bench/README.md`](test/mps_bench/README.md):
  DMRG, trapezoid, Heun and spectral checks against dense ED.
- **Fig. 1 pilot record** — [`docs/benchmarks.md`](docs/benchmarks.md): model,
  exact reference, every parameter, the five final numbers, and the caveats.
  This is the canonical description of the pilot; the test READMEs own the
  commands and artifact list.
- **Fig. 1 runner** — [`test/fig/README.md`](test/fig/README.md): the driver,
  the TDVP subprocess, and the CSV/PNG/PDF artifacts.
- **Independent C++ cross-check** — [`test/cpp_dmrg/README.md`](test/cpp_dmrg/README.md):
  the same DMRG energy from the C++ ITensor library.

### Execution

- **HPC runbook** — [`hpc/README.md`](hpc/README.md): LMU `kng` paths, module
  and environment setup, `pilot.sbatch` / `scan.sbatch`, validation gate, and
  the missing checkpoint/seed/reference items.

### Reference and history

- **Reference index** — [`ref/README.md`](ref/README.md): what is reference
  code, what is investigation, and why none of it is a second production path.
- **Hand-written solver** — [`ref/docs/custom_linsolver.md`](ref/docs/custom_linsolver.md):
  formulas and algorithm of the removed two-site DMRG-GMRES solver.
- **Delegation evidence** — [`ref/docs/custom_linsolver_to_delegated.md`](ref/docs/custom_linsolver_to_delegated.md):
  equivalence with `ITensorMPS.linsolve` and the production refactor.
- **QN / symmetry investigation** — [`ref/itensor_symmetry.md`](ref/itensor_symmetry.md):
  arrow and flux rules behind the QN path and the dense-only spectral stage.

## Strong relationship chains

- [`docs/trapezoid.md`](docs/trapezoid.md) <-> [`docs/spectral.md`](docs/spectral.md):
  the spectral step is the order-`2p` extension; `p = 1` reduces exactly to the
  trapezoid/implicit-midpoint update.
- [`docs/trapezoid.md`](docs/trapezoid.md) <-> [`docs/heun.md`](docs/heun.md):
  implicit A-stable step vs explicit conditionally stable step; same order,
  different stability and cost.
- [`docs/benchmarks.md`](docs/benchmarks.md) <-> [`test/fig/README.md`](test/fig/README.md):
  the record (parameters, results, caveats) vs the runner (commands, files,
  artifacts).
- [`test/mps_bench/README.md`](test/mps_bench/README.md) <-> [`docs/trapezoid.md`](docs/trapezoid.md)
  and [`docs/spectral.md`](docs/spectral.md): the small-system checks verify the
  formulas; the Fig. 1 pilot is the scale comparison.
- [`hpc/README.md`](hpc/README.md) <-> [`PROJECT.md`](PROJECT.md) §7 and
  [`test/fig/README.md`](test/fig/README.md): the runbook executes the plan and
  reproduces the pilot's artifacts.
- [`ref/docs/custom_linsolver_to_delegated.md`](ref/docs/custom_linsolver_to_delegated.md)
  <-> [`AGENTS.md`](AGENTS.md): the delegation note is the concrete enforcement
  of the library-first rule.
- [`ref/itensor_symmetry.md`](ref/itensor_symmetry.md) <-> [`docs/trapezoid.md`](docs/trapezoid.md)
  and [`docs/spectral.md`](docs/spectral.md): the QN rules explain the
  density-matrix additions and the dense-only stage index.

## Document index

| Document | Role | Status | Inbound from |
|---|---|---|---|
| [`README.md`](README.md) | entry point, environment, quick commands | current | MOC |
| [`PROJECT.md`](PROJECT.md) | plan, baseline, milestones, decisions | active (2026-11-03) | README, MOC, benchmarks, hpc |
| [`AGENTS.md`](AGENTS.md) | coding and layout rules | current | README, MOC, ref |
| [`docs/trapezoid.md`](docs/trapezoid.md) | canonical trapezoid note | verified; numbers pre-audit | README, MOC, spectral, heun, bench |
| [`docs/spectral.md`](docs/spectral.md) | canonical spectral note | prototype; dense-only | README, MOC, trapezoid, bench |
| [`docs/heun.md`](docs/heun.md) | canonical Heun note | explicit control; numbers `REQUIRES RERUN` | README, MOC, trapezoid, test |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Fig. 1 pilot record | frozen 2026-11-02 | README, MOC, PROJECT, test/fig |
| [`test/README.md`](test/README.md) | test index and commands | current | README, MOC, test/fig |
| [`test/mps_bench/README.md`](test/mps_bench/README.md) | small-system results | current; print-only data | MOC, test, docs |
| [`test/fig/README.md`](test/fig/README.md) | Fig. 1 runner and artifacts | current | README, MOC, test, benchmarks |
| [`test/cpp_dmrg/README.md`](test/cpp_dmrg/README.md) | C++ DMRG cross-check | maintained | MOC, test |
| [`hpc/README.md`](hpc/README.md) | cluster runbook | draft (2026-11-02) | README, MOC, PROJECT |
| [`ref/README.md`](ref/README.md) | reference-code index | current | README, MOC, AGENTS |
| [`ref/docs/custom_linsolver.md`](ref/docs/custom_linsolver.md) | removed solver, formulas | historical | ref, MOC |
| [`ref/docs/custom_linsolver_to_delegated.md`](ref/docs/custom_linsolver_to_delegated.md) | equivalence and refactor | historical evidence | ref, MOC, AGENTS |
| [`ref/itensor_symmetry.md`](ref/itensor_symmetry.md) | QN/symmetry investigation | reference | ref, MOC, docs |

## Known documentation gaps

These are content gaps, not a note-creation wishlist:

1. `p = 6` at `N = 16`: the rank-1 fixed point is asserted in
   `src/spectral.jl` and the READMEs, but no residual trace or CSV is stored.
2. The Heun log-grid experiment never crosses `h_crit`; the failure is shown
   only when every step is already above it.
3. `test/mps_bench` results are printed only; there is no CSV or log artifact,
   so the tables cannot be re-derived without a rerun.
4. The TDVP CSV reuse in `compare_heisenberg.jl` does not record `N`, `maxdim`,
   `cutoff` or `Δτ`, so a stale file can be silently accepted.
5. No single CI entry point; verification is manual.

## Maintenance rules

- One canonical note per topic; a new note needs a genuinely new topic and must
  be linked from this MOC and from at least one topic note.
- The Fig. 1 result table lives in [`docs/benchmarks.md`](docs/benchmarks.md);
  small-system tables live in [`test/mps_bench/README.md`](test/mps_bench/README.md).
  Do not add a third copy.
- The plan lives only in [`PROJECT.md`](PROJECT.md); the MOC is an index.
- Reference material lives under `ref/` and is marked non-production there.
- Do not create new top-level folders for notes; use `docs/` or `ref/`.
