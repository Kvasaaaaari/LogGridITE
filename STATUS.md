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
| Claude ↔ Antigravity exchange & review notes | [`COLLAB.md`](COLLAB.md) |
| method overview / tutorial | [`docs/algorithm_overview.md`](docs/algorithm_overview.md), [`ref/algorithm_tutorial.md`](ref/algorithm_tutorial.md) |
| trapezoid / spectral / Heun (formula level) | [`docs/trapezoid.md`](docs/trapezoid.md), [`docs/spectral.md`](docs/spectral.md), [`docs/heun.md`](docs/heun.md) |
| METTS / Anderson | [`docs/metts.md`](docs/metts.md), [`test/mps_bench/README.md`](test/mps_bench/README.md) |
| $L = 100$ results (only place for these numbers) | [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md) |
| small-system ED checks (only place for these numbers) | [`test/mps_bench/README.md`](test/mps_bench/README.md) |
| Telum port | [`docs/telum_migration.md`](docs/telum_migration.md), [`ref/telum_symmetry_comparison.md`](ref/telum_symmetry_comparison.md), [`ref/opsum_mpo_design.md`](ref/opsum_mpo_design.md) |
| solver background, reference code | [`ref/README.md`](ref/README.md) |
| cluster jobs, HPC profile | §8, `hpc/*.sbatch` headers, `env/` |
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
6. **Execution limits.**  Both agent shells run the three verify commands
   in `AGENTS.md` (Claude since 2026-12-12: Julia 1.13.2 via juliaup,
   `julialang.org` reachable, `gh` authenticated).  $L = 100$ runs are
   submitted to `kng` by the user; agents prepare the `sbatch` command and
   the manifest.

## 6. Active work

| Agent | Scope | Files | State |
|---|---|---|---|
| — | — | — | — |

Last reviewed commit — by claude: `bd1fa95` (R-2/R-7 range
`7039818..bd1fa95`, reviewed on the working tree before commit, 2026-12-12:
`check_repo_hygiene.py` 0 issues, `pytest` 11/11,
`julia --project=. test/runtests.jl` 178/178; findings R-16–R-19); by antigravity: `a31cc2e`
(2026-12-12; `check_repo_hygiene.py` 0 issues, `pytest` 11/11, `julia --project=. test/runtests.jl` 178/178 pass).

## 7. Open review items and follow-ups

- **R-3** `docs/spectral.md` §7 holds run logs, job ids and verdicts; move
  them to `docs/benchmarks_paper_L100.md` / `reports/` and link.
- **R-4** `test/check_repo_hygiene.py` still carries optional
  `000_Index_MOC.md` checks (harmless, remove when convenient); it needs
  Python ≥ 3.11 (`tomllib`).
- **R-5** `scripts/plot_compare.py` titles and output names still say
  "Phase 1/2"; rename to `diag-r1/r2` at the next regeneration.
- **R-6** Tag `zima2026-repro-v1` to close M3 (user).
- **R-8** Mark each `cluster_results/` campaign `canonical` or `superseded`
  in its manifest; unify the `paper-L100-` / `paper-itensor-L100-` prefixes
  for new campaigns.
- **R-9** Index `ref/radau_iia_bench.jl` in `ref/README.md` (minor,
  pre-existing).
- **R-10** Run provenance: archived campaign `18623170` (Radau) ran with
  `commit=dd0e376 dirty=13`, so it cannot be reproduced from the commit alone.
  Proposal: commit before every submission, update the cluster checkout only
  with `git pull` (no rsync overlay), and let the `sbatch` scripts refuse
  `dirty != 0` unless `ITE_ALLOW_DIRTY=1`.  Needs user approval (changes the
  cluster workflow).
- **R-12** `anderson_exact_thermal`: assign sectors by diagonalizing each
  $(N, S_z)$ block instead of rounding eigenvector expectation values;
  fix the false $\beta = 2$ assertion at `metts_ed_anderson.jl:86`
  (exact: +0.40 %, not > 4 %).  Review F1/F2.
- **R-13** QN dynamic shift is uncapped: log $c\,(s - E_\mathrm{rel})$ and
  guard bisections per step, and fail loudly if the depth-2 step still
  raises the energy.  Review F3.
- **R-14** Walltime margin: derive it from the measured step time (e.g.
  `max(600, 2 * max step time)`), and log when `SLURM_JOB_END_TIME` is
  absent.  Review F4.
- **R-15** Replace sample-index `clamp` by assertions, assert equal local
  basis order of `sites_dense`/`sites_qn` in `METTSProblem`, tighten the
  register of the `metts.jl` docstrings.  Review F5/F6.
- **R-16** `docs/metts.md` §7: the dual-geometry row is marked VERIFIED
  without noting that the exact thermal reference `anderson_exact_thermal`
  has the sector-labelling defect of R-12; link R-12 and state which
  quantities ($E_0$, $D_0$ of a non-degenerate ground state) it does not
  affect.  Owner: antigravity.
- **R-17** `COLLAB.md` §1.3 and §4 assign "L5" to Claude, but no L5 is
  defined anywhere in the repository; §4 item 4 points to a §3 that was not
  committed.  Define or drop L5 and the stale pointer.  Owner: antigravity.
- **R-18** After `7039818` (`Manifest.toml` re-resolved, package added) the
  `kng` depot needs `./env/instantiate.sh` on the login node and a
  compute-node `Pkg.precompile()` before the next submission (§8).
  Owner: user.
- **R-19** Minor: drivers moved to `scripts/` still default their outputs to
  `test/fig/data*` (`scripts/run_anderson_metts.jl:58`, usage lines in
  `scripts/compare_heisenberg.jl`, `scripts/plot_compare.py`); pick an
  output location outside `test/` at the next driver change.

## 8. HPC profile (LMU `kng`)

Agents cannot reach the cluster (no SSH from agent shells); the user syncs and
submits, agents prepare commands and check manifests.

| Item | Value |
|---|---|
| login | SSH alias `kng-sv-clhead04` (user's SSH config) |
| partition | `cluster`; never `cip` (teaching partition, preempted) |
| `$WORK` | `/project/theorie/z/Zhiyue.Chen` (Lustre, survives purges; Julia depot `$WORK/.julia`) |
| `$SCRATCH` | `/scratch/z/Zhiyue.Chen` (purged; run outputs and per-job depot layer `$SCRATCH/imaginary_time_evo/depot/<job>`) |
| repository / runs | `REPO=$WORK/imaginary_time_evo`; `RUNS=$SCRATCH/imaginary_time_evo/runs/<tag>`; finished campaigns are copied to `cluster_results/<campaign>/` |
| Julia | `source env/init_modules.sh` in a login shell (module `julia/1.13.1`; local `Manifest.toml` is 1.13.2; no MKL, no spack); override with `JULIA_MODULE` or `JULIA_BIN` |
| depot | login node, only when `Manifest.toml` changed: `./env/instantiate.sh` |
| precompile | on a compute node (cache is CPU-specific), never the login node: `intjob` or `salloc -n1 -c8 --mem=16G -t 01:00:00 -p inter`, then `source env/init_modules.sh && julia --project=. -e 'using Pkg; Pkg.precompile()'` |
| nodes | heterogeneous (`th-cl-rome*` EPYC 7352, `hua*`, `naples*`, `262h*`, `1024us*`; up to ~2.2x walltime spread): compare timings only within one `hpc/paper_samenode.sbatch` job |
| sync (current) | `rsync -avz --exclude .git --exclude .venv <repo>/ kng-sv-clhead04:$WORK/imaginary_time_evo/` onto a cluster git checkout; the overlay shows up as `dirty` in manifests (R-10) |
| provenance | every `sbatch` writes `manifest*.txt` (host, cpu, job, commit, dirty, julia, threads, depot) |
| `--output` | relative path, submit from the repository root; `$SCRATCH` is not expanded in `#SBATCH` lines |
