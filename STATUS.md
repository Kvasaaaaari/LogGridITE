# STATUS — plan, state, document map, collaboration

Last updated: 2026-12-12.  This file is the single home for the plan, the
milestone state and the map of active documents.  It replaces the deleted
`PROJECT.md`, `000_Index_MOC.md` and `reports/canonical-map.md` (all
recoverable from git history, e.g. `git show 051c306:PROJECT.md`).  Keep it
short: one line per item, details live in the linked document.

## 1. Naming

- **Roadmap milestones** are `M0`–`M9` (§2).  Do not use "Phase N" in new
  text; old Phase 0/1/2/3/4/5 map to M0 / M1–M3 / M4–M6 / M7 / M8 / M9.
- **Experiment rounds** inside a milestone are `<topic>-r<N>`, e.g. `diag-r1`
  (Spectral endpoint diagnostic, jobs `18428895–18428901`) and `diag-r2`
  (Hairer–Wanner endpoint diagnostic, jobs `18437737–18437742`).
- Artifacts produced before 2026-12-12 keep their original names for
  provenance (e.g. `fig1_spectral_phase2_diag_L100.png`,
  `cluster_results/paper-itensor-L100-P16-spectral-diag-p2/`).

## 2. Roadmap

| M | Milestone | Gate | State (2026-12-12) |
|---|---|---|---|
| M0 | Paper contract | equation/parameter map and tolerances agreed | not formally closed (Q1) |
| M1 | ITensor production | dense/QN/convergence tests pass from clean checkout | `test/runtests.jl` + CI since `051c306`; clean-checkout pass not re-verified |
| M2 | Fig. 1 workstation | $L = 16$ pilot matches paper | done; pilot record deleted in `cac574d` (in git history) |
| M3 | HPC reproduction | paper-scale Fig. 1/2 archived; tag `zima2026-repro-v1` | results final in [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md); **tag missing → gate open** |
| M3b | Fig. 3 / App. D: Anderson METTS | METTS matches ED ($N_B = 3, 4$); $N_B = 29$ reference run archived | engine + ED suite committed (`576dda4`); $N_B = 29$ run pending; numbering provisional (Q2) |
| M4 | Telum capability matrix | every required capability classified | source audit done 2026-12-05 ([`docs/telum_migration.md`](docs/telum_migration.md) §3.0); runtime smoke tests pending |
| M5 | Telum trapezoid | parity with ITensor on the full test suite | not started |
| M6 | Telum spectral + cutover | parity, performance, Fig. 1 rerun in Telum | not started |
| M7 | TDVP finite-step study | recommendation backed by dense and scaling checks | not started |
| M8 | tanTRG | exact small-system check, trace/positivity audit | not started |
| M9 | Born sampling | exact distribution check, sampling-cost statement | not started (M3b already uses `ITensorMPS.sample!`) |

M4 may run in parallel with M1–M3; M5→M9 are sequential.

## 3. Decisions

| # | Decision | Since |
|---|---|---|
| D1 | Telum's non-registry deps live in an isolated project `env/telum/`; root `Project.toml` stays registry-only | 2026-11 (old `AGENTS.md`/`PROJECT.md` §6) |
| D2 | Telum code in `src/telum/`, tests in `test/telum/` during M4–M6; promote to `src/` at M6 cutover; no empty placeholder dirs | 2026-11 (old `AGENTS.md`) |
| D3 | Naming per §1 | 2026-12-12 |
| D4 | Claude and Antigravity both implement and cross-review (§5) | 2026-12-12 |

Open questions (owner: user):

- **Q1** Which figures are in scope for "reproduced", and at what tolerance?
- **Q2** Is Fig. 3 / METTS part of the reproduction (M3b) or its own milestone?
- **Q3** Which Telum.jl commit and licence to pin?
- **Q4** TDVP in M7: finite stepper for the ODE (2) or the integral form (3)?
- **Q5** Which tanTRG variant and density-matrix representation?
- **Q6** Which observables and precision targets define success for M9?

## 4. Where things live

One canonical document per topic; any other place links instead of restating.

| Topic | Canonical document |
|---|---|
| setup, build, verify commands | [`README.md`](README.md) |
| rules for agents | [`AGENTS.md`](AGENTS.md) |
| plan, state, decisions, collaboration | this file |
| method overview / tutorial | [`docs/algorithm_overview.md`](docs/algorithm_overview.md), [`ref/algorithm_tutorial.md`](ref/algorithm_tutorial.md) |
| trapezoid / spectral / Heun (formula level) | [`docs/trapezoid.md`](docs/trapezoid.md), [`docs/spectral.md`](docs/spectral.md), [`docs/heun.md`](docs/heun.md) |
| METTS / Anderson | missing (R-2); interim: `src/metts.jl` header, [`test/mps_bench/README.md`](test/mps_bench/README.md) |
| $L = 100$ results (only place for these numbers) | [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md) |
| small-system ED checks (only place for these numbers) | [`test/mps_bench/README.md`](test/mps_bench/README.md) |
| Telum port | [`docs/telum_migration.md`](docs/telum_migration.md), [`ref/telum_symmetry_comparison.md`](ref/telum_symmetry_comparison.md), [`ref/opsum_mpo_design.md`](ref/opsum_mpo_design.md) |
| solver background, reference code | [`ref/README.md`](ref/README.md) |
| cluster jobs | `hpc/*.sbatch` headers, `env/` |
| dated snapshots (never canonical) | [`reports/README.md`](reports/README.md) |

## 5. Collaboration: Claude + Antigravity

Both agents implement and both review each other.  The repository is the only
shared memory; neither agent keeps state elsewhere.

1. **Claim before editing.**  Add a row to §6 (agent, scope, files) before
   touching code or docs; remove it when the work is committed.  Do not edit
   files claimed by the other agent; leave a note in §7 instead.
2. **Never touch the other agent's uncommitted changes** (no `add`, `commit`,
   `stash`, `checkout`, `reset` on them).  If `git status` shows unclaimed
   changes, ask the user.
3. **Small commits**, one topic each, message ending with a trailer
   `Agent: claude` or `Agent: antigravity`.  Use a branch
   (`claude/<topic>`, `ag/<topic>`) only when the work spans several sessions.
4. **Review before building on it.**  Review every commit range of the other
   agent since your last review (`git log <last-reviewed>..HEAD
   --grep='Agent: <other>'`).  Check: the three verify commands in
   `AGENTS.md`; numerical claims carry a value, a baseline and a CSV/job id,
   and no superlatives; §4 is still true; no duplicated content.  File
   findings in §7 as `R-<n>`; the author fixes them and deletes the item.
   Record the last reviewed commit in §6.
5. **Numerical disagreements** are settled by a small dense-ED check added to
   `test/`; anything else goes to the user.
6. **Execution limits.**  Claude's shell has no Julia at present: Claude's
   Julia changes are committed only after Antigravity or the user has run
   `julia --project=. test/runtests.jl`.  $L = 100$ runs are submitted to
   `kng` by the user; agents prepare the `sbatch` command and the manifest.

## 6. Active work

| Agent | Scope | Files | State |
|---|---|---|---|
| claude | review + governance cleanup | `STATUS.md`, `AGENTS.md`, `reports/{README,review-2026-12-12}.md`, `reports/canonical-map.md` (deleted), `reports/paper-L100-ablations-2026-12-04.md` (renamed from `…-phase1-…`), `docs/{spectral,trapezoid,benchmarks_paper_L100,telum_migration}.md`, `ref/{opsum_mpo_design,mps_solvers_and_stiffness}.md`, `ref/custom_linsolver.jl`, `hpc/pilot.sbatch`, `test/check_repo_hygiene.py` | committed 2026-12-12 (`Add STATUS.md, retire canonical map…`); awaiting antigravity review |

Last reviewed commit — by claude: `0d01129` (static review, 2026-12-12; M3b
commits `576dda4`, `42bb033` only skimmed); by antigravity: —.

## 7. Open review items and follow-ups

- **R-1** Claude: full review of the M3b commits `576dda4..42bb033`.
- **R-2** Write `docs/metts.md` (formula level, like `docs/trapezoid.md`).
- **R-3** `docs/spectral.md` §7 holds run logs, job ids and verdicts; move
  them to `docs/benchmarks_paper_L100.md` / `reports/` and link.
- **R-4** `test/check_repo_hygiene.py` still carries optional
  `000_Index_MOC.md` checks (harmless, remove when convenient); it needs
  Python ≥ 3.11 (`tomllib`).
- **R-5** `test/fig/plot_compare.py` titles and output names still say
  "Phase 1/2"; rename to `diag-r1/r2` at the next regeneration.
- **R-6** Tag `zima2026-repro-v1` to close M3 (user).
- **R-7** Make the code a package (`name`/`uuid`/`[compat]` in
  `Project.toml`, one `ImaginaryTimeEvo` module, drop unused
  `ITensorNetworks`); move drivers out of `test/fig/` into `scripts/`.
- **R-8** Mark each `cluster_results/` campaign `canonical` or `superseded`
  in its manifest; unify the `paper-L100-` / `paper-itensor-L100-` prefixes
  for new campaigns.
