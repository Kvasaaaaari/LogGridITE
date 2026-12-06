# Global Knowledge Map (MOC)

> **Vault scope.** Active project Markdown documents (this MOC excluded).
> The `.pytest_cache/`, `.obsidian/`, `.venv/`, `test/fig/data/`, and `cluster_results/`
> entries are generated, data-holding, or tool-owned.
>
> **Linking convention.** Wikilinks are vault-relative.  Every wikilink below
> resolves to an existing file.  This file is the only index; topic notes carry
> the content, `PROJECT.md` carries the plan, and `AGENTS.md` carries the rules.

## Start here

| If you want to… | Read |
|---|---|
| understand the project and run something | [`README.md`](README.md) |
| grasp the algorithmic motivation & design progression (ODEs → MPS → $SU(2)$) | [`docs/algorithm_overview.md`](docs/algorithm_overview.md) |
| see what is planned, done, or blocked | [`PROJECT.md`](PROJECT.md) |
| know the coding/layout rules | [`AGENTS.md`](AGENTS.md) |
| understand the trapezoid method | [`docs/trapezoid.md`](docs/trapezoid.md) |
| understand the higher-order spectral method | [`docs/spectral.md`](docs/spectral.md) |
| understand the explicit comparison method | [`docs/heun.md`](docs/heun.md) |
| see the benchmark index ($L = 16$ pilot & $L = 100$ paper scale) | [`docs/benchmarks.md`](docs/benchmarks.md) |
| plan the migration to Telum.jl | [`docs/telum_migration.md`](docs/telum_migration.md) |
| run or extend the benchmarks | [`test/README.md`](test/README.md) |
| submit on the cluster | [`hpc/README.md`](hpc/README.md) |
| inspect the historical solver / symmetry work | [`ref/README.md`](ref/README.md) |

## Core knowledge structure

### Planning and policy

- **Project plan and status** — [`PROJECT.md`](PROJECT.md): purpose, baseline,
  work breakdown, HPC plan, milestones, risks, open decisions.  The only place
  where planned work is recorded.
- **Coding, layout, and naming rules** — [`AGENTS.md`](AGENTS.md): library-first rule,
  layout table (active + reserved Phase 2–5 paths), folder & naming conventions,
  QN/dense conventions, benchmark tolerances.
- **Telum.jl migration guide** — [`docs/telum_migration.md`](docs/telum_migration.md):
  systematic method comparison, API mapping, linsolve adaptation plan, and roadmap.

### Methods

- **Algorithmic overview** — [`docs/algorithm_overview.md`](docs/algorithm_overview.md):
  peer-facing design progression from imaginary-time spectral filtering and implicit
  log-grid stepping through Gauss–Legendre collocation, MPS/QN mapping, local `linsolve`,
  and the non-Abelian $SU(2)$ / `Telum.jl` roadmap.
- **Implicit trapezoid** (primary) — [`docs/trapezoid.md`](docs/trapezoid.md):
  Eq. (4) of Zima et al., shift `H -> H - E0`, density-matrix RHS, delegated
  `ITensorMPS.linsolve`, QN path, verification table.
- **Spectral Gauss–Legendre** (extension) — [`docs/spectral.md`](docs/spectral.md):
  order-`2p` collocation on each panel, zero-charge `Stage` index (dense & QN),
  `init_guess = :auto` + modal `endpoint` options, `p = 1` reduction to trapezoid.
- **Explicit Heun** (comparison arm) — [`docs/heun.md`](docs/heun.md):
  predictor–corrector, `R(z) = 1 - z + z^2/2`, `h <= 2/λ_max`, not A-stable;
  the log-grid failure experiment and its caveats.

### Verification and data

- **Test index** — [`test/README.md`](test/README.md): what each script checks,
  commands, environment split.
- **Small-system results** — [`test/mps_bench/README.md`](test/mps_bench/README.md):
  DMRG, trapezoid, Heun and spectral checks against dense ED.
- **Benchmark index** — [`docs/benchmarks.md`](docs/benchmarks.md):
  dual-tier benchmark architecture ($L = 16$ pilot vs $L = 100$ paper scale),
  notation unification ($L$ vs $N$), cross-scale comparison table, and findings.
- **Workstation pilot record ($L = 16$, Deprecated)** — [`docs/benchmarks_pilot_L16.md`](docs/benchmarks_pilot_L16.md):
  obsolete Phase 1 dense pilot ($L = 16, P = 8$); superseded by the $U(1)$ QN
  paper-scale suite and `test/mps_bench/` ED checks.
- **Paper-scale benchmark record ($L = 100$)** — [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md):
  canonical $U(1)$ QN-conserving scale-out ($L=100, \tau_{\max}=1024, P=16$ for both Fig. 1 and Fig. 2),
  exact theoretical thresholds, standalone and direct-overlay comparison figures, and links to the archived dense postmortem.
- **Fig. 1 & Fig. 2 runner** — [`test/fig/README.md`](test/fig/README.md): the
  unified driver (`compare_heisenberg.jl`), in-process TDVP, and the CSV/PNG/PDF
  artifacts.

### Execution and data

- **HPC runbook** — [`hpc/README.md`](hpc/README.md): LMU `kng` paths, module
  and environment setup, `pilot.sbatch` / `scan.sbatch` / `paper.sbatch`, and
  the validation gate.
- **Cluster results** — `cluster_results/`: synchronized SLURM job outputs
  (CSV metrics and generated figures) for paper-scale ($L = 100$) runs.
- **Governance & postmortem reports** — [`reports/README.md`](reports/README.md): dated
  audit snapshots, canonical map (`audit-2026-11-02.md`, `canonical-map.md`),
  and archived dense $L=100$ postmortem (`paper-L100-dense-postmortem-2026-11-16.md`).

### Reference and history

- **Reference index** — [`ref/README.md`](ref/README.md): what is reference
  code, what is investigation, and why none of it is a second production path.
- **Expanded algorithmic tutorial** — [`ref/algorithm_tutorial.md`](ref/algorithm_tutorial.md):
  full pedagogical companion to [`docs/algorithm_overview.md`](docs/algorithm_overview.md)
  with explicit Butcher tableaux, tridiagonal $\tilde S$, block-MPO channel matrices, and
  multi-index $(L, R) / (L_b, R_b)$ contraction recurrences.
- **Hand-written solver** — [`ref/custom_linsolver.md`](ref/custom_linsolver.md):
  formulas and algorithm of the removed two-site DMRG-GMRES solver, plus the
  delegation history and the formula-level comparison with `ITensorMPS.linsolve`.
- **MPS solvers, stiffness & $\chi$ dynamics** — [`ref/mps_solvers_and_stiffness.md`](ref/mps_solvers_and_stiffness.md):
  error budgeting (`nsweeps`, `krylovdim`), multi-MPS decoupling tradeoffs, stiffness traps, and bond-dimension growth/collapse mechanisms.
- **QN / symmetry investigation** — [`ref/itensor_symmetry.md`](ref/itensor_symmetry.md):
  arrow and flux rules behind the QN path and the zero-charge QN spectral stage.
- **ITensor vs. Telum symmetry comparison** — [`ref/telum_symmetry_comparison.md`](ref/telum_symmetry_comparison.md):
  verification audit of `itensor_symmetry.md` plus source-level comparison of
  ITensors Abelian block-sparse guards vs. Telum non-Abelian SoA CGR/RMT symmetry protection.
- **MPO construction & `OpSum` assessment** — [`ref/opsum_mpo_design.md`](ref/opsum_mpo_design.md):
  feasibility audit of porting `OpSum` to Telum.jl, `ITensorMPS.svdMPO`/`qn_svdMPO`
  mechanics, non-Abelian IROP obstructions, and tiered Tier A/B MPO factory designs.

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
- [`ref/custom_linsolver.md`](ref/custom_linsolver.md)
  <-> [`AGENTS.md`](AGENTS.md): the delegation section is the concrete
  enforcement of the library-first rule.
- [`ref/itensor_symmetry.md`](ref/itensor_symmetry.md) <-> [`docs/trapezoid.md`](docs/trapezoid.md)
  and [`docs/spectral.md`](docs/spectral.md): the QN rules explain the
  density-matrix additions and zero-charge `Stage` index.
- [`docs/telum_migration.md`](docs/telum_migration.md) <-> [`AGENTS.md`](AGENTS.md)
  and [`ref/telum_symmetry_comparison.md`](ref/telum_symmetry_comparison.md):
  migration plan, reserved Phase 2 namespaces (`src/telum/`, `env/telum/`, `test/telum/`),
  and ITensor-vs-Telum symmetry protection internals.

## Document index

| Document | Role | Status | Inbound from |
|---|---|---|---|
| [`README.md`](README.md) | entry point, environment, quick commands | current | MOC |
| [`PROJECT.md`](PROJECT.md) | plan, baseline, milestones, decisions | active (2026-12-03) | README, MOC, benchmarks, hpc |
| [`AGENTS.md`](AGENTS.md) | coding, layout, and folder/naming rules | current | README, MOC, ref, telum_migration |
| [`docs/algorithm_overview.md`](docs/algorithm_overview.md) | peer-facing algorithmic motivation & design progression | current (concise review) | MOC, ref |
| [`docs/trapezoid.md`](docs/trapezoid.md) | canonical trapezoid note | verified; 2026-11-20 shifted-MPO QN fix verified | README, MOC, spectral, heun, bench |
| [`docs/spectral.md`](docs/spectral.md) | canonical spectral note | verified (`p=1..8`, dense & QN); 2026-11-20 Two-Round ablation resolved | README, MOC, trapezoid, bench |
| [`docs/heun.md`](docs/heun.md) | canonical Heun note | explicit control; Fig. 2 thresholds recorded | README, MOC, trapezoid, test |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Central benchmark index | current (dual-tier architecture) | README, MOC, PROJECT, test/fig |
| [`docs/benchmarks_pilot_L16.md`](docs/benchmarks_pilot_L16.md) | Fig. 1 & Fig. 2 workstation pilot record ($L = 16$) | **deprecated** (superseded dense pilot) | benchmarks, MOC, test/fig |
| [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md) | Paper-scale benchmark record ($L = 100$, QN) | finalized 2026-12-04 (`18438277`) | benchmarks, MOC, hpc, reports |
| [`docs/telum_migration.md`](docs/telum_migration.md) | ITensor → Telum.jl porting guide & M4 capability matrix | M4 source audit synced 2026-12-05 (pre-porting) | MOC, AGENTS |
| [`test/README.md`](test/README.md) | test index and commands | current | README, MOC, test/fig |
| [`test/mps_bench/README.md`](test/mps_bench/README.md) | small-system results | current; print-only data | MOC, test, docs |
| [`test/fig/README.md`](test/fig/README.md) | Fig. 1 & Fig. 2 runner and artifacts | current (2026-11-11) | README, MOC, test, benchmarks |
| [`hpc/README.md`](hpc/README.md) | cluster runbook | current (2026-11-11) | README, MOC, PROJECT |
| [`reports/README.md`](reports/README.md) | dated audit & canonical-map index | current (read-only archive) | MOC |
| [`ref/README.md`](ref/README.md) | reference-code index | current | README, MOC, AGENTS |
| [`ref/algorithm_tutorial.md`](ref/algorithm_tutorial.md) | expanded pedagogical tutorial companion to `algorithm_overview.md` | reference (2026-12-03) | ref, MOC, algorithm_overview |
| [`ref/custom_linsolver.md`](ref/custom_linsolver.md) | removed solver, formulas, delegation history | historical | ref, MOC, trapezoid |
| [`ref/itensor_symmetry.md`](ref/itensor_symmetry.md) | QN/symmetry investigation (audited 2026-11-21) | reference | ref, MOC, docs, telum_symmetry_comparison |
| [`ref/telum_symmetry_comparison.md`](ref/telum_symmetry_comparison.md) | ITensors vs. Telum.jl symmetry protection comparison | reference (2026-11-21) | ref, MOC, telum_migration, opsum_mpo_design |
| [`ref/opsum_mpo_design.md`](ref/opsum_mpo_design.md) | `OpSum` porting feasibility, `svdMPO` mechanics & Telum MPO factory design | reference (2026-11-21) | ref, MOC, telum_migration |
| [`ref/mps_solvers_and_stiffness.md`](ref/mps_solvers_and_stiffness.md) | solver sizing, stiffness & bond-dim dynamics | reference | ref, MOC, docs |

## Known documentation gaps

These are content gaps, not a note-creation wishlist:

1. **Resolved (2026-11-11):** the `p = 6, 8` stage-DMRG rank-1 stall was
   eliminated by Legendre-basis preconditioning (`S_leg = V \ S`) and a rank-2
   Legendre–Euler initial guess (`src/spectral.jl`, `docs/spectral.md` §4.3).
2. **Resolved (2026-11-11):** the Heun stability threshold crossings
   ($\Delta\tau_{\mathrm{crit}} = 2/\Lambda$) are now located and stored in
   `test/fig/data/compare_heun_thresholds.csv` (`compare_heisenberg.jl`).
3. `test/mps_bench` results are printed only; there is no CSV or log artifact,
   so those small-system tables cannot be re-derived without a rerun.
4. No single CI entry point; verification is manual.

## Maintenance rules

- One canonical note per topic; a new note needs a genuinely new topic and must
  be linked from this MOC and from at least one topic note.
- Benchmark tables live in [`docs/benchmarks_pilot_L16.md`](docs/benchmarks_pilot_L16.md)
  and [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md) (indexed by
  [`docs/benchmarks.md`](docs/benchmarks.md)); small-system tables live in
  [`test/mps_bench/README.md`](test/mps_bench/README.md). Do not add duplicate copies.
- The plan lives only in [`PROJECT.md`](PROJECT.md); layout and naming rules live
  in [`AGENTS.md`](AGENTS.md); this MOC is the index.
- Reference material lives under `ref/` and is marked non-production there.
- Do not create new top-level folders for notes; use `docs/` or `ref/`.
