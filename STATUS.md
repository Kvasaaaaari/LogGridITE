# STATUS — plan, state, document map, collaboration

Last updated: 2026-12-15.  This file is the single home for the plan, the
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
| M3b | Fig. 3 / App. D: Anderson METTS | METTS matches ED ($N_B = 3, 4$); $N_B = 29$ reference run archived | engine + exact block-diagonal ED suite verified; $N_B = 29, U = 8$ archived at $\beta = 32$ ([`docs/metts.md`](docs/metts.md) §7.1, jobs `18658232–18658234`), clean-provenance (`dirty=0`) $\beta = 128$ (§7.2, jobs `18662807`, `18670813–18670814`, `64` chains, `9.4σ` suppression with `-2.83σ` paired $Z \leftrightarrow X$ caveat), clean-provenance $\beta \in \{2, 8\}$ (§7.3, jobs `18685357–18685360`, `0%` sat, `Z ↔ X` null check passes; 4-point curve in [`fig3_anderson_metts_NB29_U8.png`](test/fig/figures/fig3_anderson_metts_NB29_U8.png)), and clean-provenance diagnostic probes (§7.4): Probe A (`18715630_[1-8]` + `18690467`: `maxdim = 200` vs. `400` $\Delta D = +9.85\times 10^{-9} \pm 8.50\times 10^{-9}$, ruling out single-step MPS truncation as the `1.65e-5` $Z \leftrightarrow X$ gap) and Probe B (`18715632` + `18690468`: $\beta = 256$ `Dense-X` walltime grows `1.25–1.29×` over $\beta = 128$, steady `QN-Z` saturates `maxdim = 200`, hot step-1 `srat > 1` on `7/8`); $\beta = 256$ production pending R-21/R-22 `aggregate` gate and R-23/R-24 follow-ups; numbering provisional (Q2) |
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

Last reviewed commit — by claude: `0506490` (`2339551..0506490`, 2026-12-15 via
`agent-bridge` thread `t-81bf167b`: Stage 1 pre-submit review of `2339551..2b5c46a`
filed R-22–R-24; Stage 2 of `0506490` PASS WITH NITS (R-25): every number in
`docs/metts.md` §7.4 and the `STATUS.md` M3b/R-21 lines recomputed from the committed
CSVs, manifests, `sacct.txt` and `slurm-18690468.log` of `18715630_[1-8]`, `18715632`,
`18690467_[1-12]`, `18690468` and the `18670813` chains (paired $\Delta D(Z-X) =
-1.6458\times 10^{-5}$, `t = -2.83`); at `0506490`: `check_repo_hygiene.py` 0 issues,
`pytest` 11/11, `ruff` clean, `julia --project=. test/runtests.jl` 245/245).
Earlier by claude: `3e366ba` (`7c12881..3e366ba`, i.e. `a054567` and
`3e366ba`, 2026-12-13 via `agent-bridge` thread `t-7eabc03f` msgs 20–22: PASS; §7.1–§7.2
numbers independently reproduced from committed CSVs and the local `18662807` log;
14-sweep tail-estimate error and four minor items fixed in `3e366ba`; at `3e366ba`:
`check_repo_hygiene.py` 0 issues, `pytest` 11/11, `ruff` clean,
`julia --project=. test/runtests.jl` 199/199; earlier: `b4b1efe` PASS via `t-134d5405`,
`15d21d6` PASS WITH NITS, R-12–R-16 confirmed closed); by antigravity: `28220d8`
(2026-12-12; reviewed `2e90bf2`, `28220d8`; `check_repo_hygiene.py` 0 issues,
`pytest` 11/11, `ruff check .` clean, `julia --project=. test/runtests.jl` 178/178 at `28220d8`, 199/199 after `713f122`).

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
- **R-10** Run provenance: archived campaigns `18623170` (Radau, `commit=dd0e376 dirty=13`) and `18658232–18658234` (Anderson METTS $\beta=32$, `commit=42bb0335 dirty=13`) cannot be reproduced from the commit alone.
  Proposal: commit before every submission, update the cluster checkout only
  with `git pull` (no rsync overlay), and let the `sbatch` scripts refuse
  `dirty != 0` unless `ITE_ALLOW_DIRTY=1`.  Needs user approval (changes the
  cluster workflow).
- **R-17** `COLLAB.md` §1.3 and §4 assign "L5" to Claude, but no L5 is
  defined anywhere in the repository; §4 item 4 points to a §3 that was not
  committed.  Define or drop L5 and the stale pointer.  Owner: antigravity.
- **R-19** Minor: `scripts/compare_heisenberg.jl` and `scripts/plot_compare.py`
  usage lines still point outputs to `test/fig/data*` (`scripts/run_anderson_metts.jl:58`
  now defaults to gitignored `outputs/anderson_metts`); pick an output
  location outside `test/` at the next Heisenberg driver change.
- **R-21** High-temperature `step = 1` QN pole straddling (`18670813`,
  `docs/metts.md` §7.2): `31/32` `hot_random` (`even`) chains at $\beta = 128$
  recorded `max_qn_shift_ratio ∈ [1.006, 1.825]` on `step = 1` with `qn_bis = 0`
  (inferred: unclamped $\delta_s = E_{\mathrm{before}}$ straddled the trapezoid
  denominator pole while still lowering $\langle H\rangle$, evading the
  monotonicity guard; all `step >= 2` recorded lower-bound ratio $\le 0.347$).
  **Dual post-step pole guard landed in `src/metts.jl` + `test/runtests.jl`**
  (bisecting on $c_{\mathrm{eff}}\max(0,\delta s - E_{\mathrm{after}}) > \eta_{\mathrm{safe}}$
  and failing loudly on depth-2 pole crossings $\ge 1$, verified locally up to
  $L = 16, \beta = 256$).  On `kng` ($N_B = 29, \beta = 256$, [`docs/metts.md`](docs/metts.md) §7.4),
  hot step-1 trajectories still exceeded `1` retrospectively (`18690468`: `4/4`
  in `[1.0007, 1.3137]`, `qn_bis = 0` on `3/4`; Probe B `18715632`: `7/8` `> 1`,
  `[0.8714, 1.9384]`, `qn_bis = 5` across `4/8`, `peak_chi = 200` on `8/8`).
  Per **R-22** (user decision 2026-12-15), hot step-1 straddling is accepted as
  a burn-in transient and **R-21 remains open** until the `aggregate`
  post-burn-in `max_qn_shift_ratio > safe_shift_eta` gate lands and passes on
  the $\beta = 128$ archive.
- **R-22** (Claude pre-submit review of `2339551..2b5c46a`, 2026-12-15) R-21 guard and
  diagnostic disagree (`COLLAB.md` §5.3 item 2).  The guard in `_trapezoid_substep`
  tests $c(\delta s - E_{\mathrm{after}}) > \eta$ per substep; `max_qn_shift_ratio`
  uses $E_{\mathrm{fin}}$.  Both lower-bound $c(\delta s - E_{\min}(\text{sector}))$
  (the QN sector is conserved, so $E_{\mathrm{fin}} \ge E_{\min}$), so a logged ratio
  $> 1$ proves the pole was inside the sector spectrum.  `18690468` ran commit
  `e661bf3` with the guard in place (`_trapezoid_substep` unchanged through `2b5c46a`)
  and logged ratios `1.0007–1.314` on `4/4` hot step-1 trajectories (`qn_bis = 0` on
  `3/4`): the R-21 fix is not verified.  Probe B's hot check reuses the same seeds
  (`base_seed + 10007·2k`) and code, so `ITE_PREP_HOT_CHECK=1` reproduces traj 1
  (ratio `1.257`) and cannot close R-21.  **Decided (user, 2026-12-15): accept** straddling
  as a hot-seed step-1 transient (inside `burn_in`; a first transition sets only the
  chain start, not the stationary kernel) and close R-21 by an `aggregate` gate:
  flag (non-zero exit or explicit `FAIL` line plus a count in `metts_summary.csv`)
  any post-burn-in step with `max_qn_shift_ratio > safe_shift_eta` ($\beta = 128$:
  max `0.347` over `1535` steps), with a regression test.  The per-substep
  $E_{\mathrm{after}}$ guard stays as a cheap early bisection trigger; its docstring
  and `docs/metts.md` §3.3 must call it a lower bound, not a proof of pole safety.
  Not chosen: enforcing the retrospective criterion in code.  Probe B may run with
  a new `ITE_BASE_SEED` and `ITE_PREP_HOT_CHECK=8` (step-1 ratios are expected to
  exceed `1`; they document the transient, not a failure).  R-21 closes once the gate
  lands and passes on the $\beta = 128$ archive.  Owner: antigravity.
- **R-23** Probe A (`probe_x_maxdim`) design, before submission.  (1) The warmup
  fallback (`ITE_PROBE_WARMUP=3`, seed `base_seed + 7919·task`, warmup at `maxdim`,
  parent at `400`) repeats `18690467` (`post_x`, K = 12, archived in `544be17`)
  bit-for-bit on tasks 1–8; only the infidelity and panel CSVs are new.  Require the
  step-50 production checkpoints (fail when `chain_%04d.jls` is missing) or use
  `ITE_PROBE_WARMUP >= 11` with a new `ITE_BASE_SEED`.  (2) The positional fallback
  `jls_files[task_id]` gives two tasks the same checkpoint (same state and RNG) when
  one file is missing; remove it.  (3) The QN-Z parent runs at the reference `maxdim`
  (400), not production `200`; use `cfg.maxdim` so X states come from the production
  kernel.  (4) On the checkpoint path the `seed` column is not the RNG used (the
  chain's own).  (5) Add a time-step arm (`ITE_N=8`, `maxdim = 200`, same $\phi_x$):
  `18690467` already puts single-step `dD_200_400` at `+1.39e-8 ± 0.55e-8` (1σ, K = 12),
  about `1/1200` of $|\Delta D(Z-X)| = 1.65\times 10^{-5}$, while the trapezoid
  log-weight error $-\tfrac{2}{3}c^3(\lambda - \delta s)^3$ depends on the shift, which
  differs between QN-Z ($\delta s = E_{\mathrm{before}}$) and Dense-X
  ($\delta s \le \eta/c$).  (6) `docs/metts.md` §7.2 says `maxdim = 400` never
  saturates (`peak_chi = 395`); `18690467` has `peak_chi = 400` on `3/12`
  trajectories, and `18690467`/`18690468` are not yet in `docs/metts.md`.
  Item (6) is fixed in `0506490` (§7.2 qualified, `18690467`/`18690468` in §7.4;
  verified by Claude Stage 2, delete it with the next R-23 change).  The `18715630`
  run used step-50 checkpoints on `8/8` tasks, so (1)–(2) did not affect its data;
  the code fallbacks remain.  Owner: antigravity.
- **R-24** `test/runtests.jl` covers `probe_x_maxdim` only with unsaturated arms
  (infidelity trivially `0`) and the `direct_x` checkpoint branch; production
  checkpoints at step 50 hold Z states (`qn_z_to_x` branch).  Claude checked both
  locally (scratch script, $N_B = 3$, `maxdims = 4,8,16`, step-12 Z checkpoints):
  `infidelity_4_16 = 1.0667e-3`, equal to an independent dense-vector overlap to
  7 digits; provenance `qn_z_to_x`.  Add this as a regression test.  Owner: antigravity.
- **R-25** (Claude Stage 2 review of `0506490`, 2026-12-15; non-blocking, numbers
  reproduce).  (1) Scope of "ruling out" (§2 M3b, `docs/metts.md` §7.3 and §7.4
  "Diagnostic" bullet): Probe A measures the shift of $D$ on one `Dense-X` step from
  a fixed $X$ product state.  It does not measure the kernel effect: truncation also
  changes the next $Z$-collapse distribution, by at most the trace distance
  $\sqrt{1-F} = 4.8\times 10^{-4}$ (mean; max $6.1\times 10^{-4}$).  Times the
  single-sample $D_Z$ range `1.58e-3` (`18670813` chains, `step > 10`), that is
  $\lesssim 10^{-6}$ per transition, about `15×` (not `1671×`) below `1.65e-5`.  It
  also leaves out `QN-Z` truncation (`3.91%` saturated at $\beta = 128$).  The
  conclusion stands; reword as "single-step `Dense-X` observable shift" and add
  `QN-Z` truncation to the remaining candidates.  (2) §7.4 Probe A table:
  `400`/`200` wall ratio is `2.219×` (`1450.85/653.92`), not `2.218×`.  The "Sat
  (`peak_chi = final_chi`)" header should read `peak_chi = maxdim`, because
  `peak_chi = final_chi` also holds on the `5` unsaturated `400` rows.  (3) §7.4
  Probe B table: `18715632` step times are panel sums (evolution only) and
  `18690468`/`18662807` are step totals.  The gap is `< 0.3%` (Probe A
  `wall_s − Σpanels = 0.4–1.7 s`), so the ratios hold; label the column.
  (4) `manifest*.txt` `params=` does not record `ITE_BASE_SEED`.  The "fresh seed"
  for `18715632` can only be inferred (traj 1 `E_init = 9.458` vs. `10.220` in
  `18690468`).  Add `base_seed=` to the `sbatch` params line.  (5) The §2 M3b cell
  now repeats §7.4 numbers (§4: link, don't restate); trim it to a pointer the next
  time it is touched.  Owner: antigravity.

## 8. HPC profile (LMU `kng`)

The user works mainly on the Mac and submits jobs on the cluster.  Agent
shells on the Mac cannot reach the cluster; an agent session on the workstation
`th-ws-970r21` (mounts `/project` and `/scratch`, has `sbatch`/`sacct`, no
`julia`/`uv` on PATH) can, but is used only occasionally.  Agents prepare
`sbatch` commands and check manifests; the user submits.

| Item | Value |
|---|---|
| login | SSH alias `kng-sv-clhead04` (user's SSH config) |
| partition | `cluster`; never `cip` (teaching partition, preempted) |
| `$WORK` | `/project/theorie/z/Zhiyue.Chen` (Lustre, survives purges; Julia depot `$WORK/.julia`) |
| `$SCRATCH` | `/scratch/z/Zhiyue.Chen` (purged; run outputs and per-job depot layer `$SCRATCH/imaginary_time_evo/depot/<job>`) |
| repository / runs | `REPO=$WORK/imaginary_time_evo`; `RUNS=$SCRATCH/imaginary_time_evo/runs/<tag>`; finished campaigns are copied to `cluster_results/<campaign>/` |
| Julia | `source env/init_modules.sh` in a login shell (module `julia/1.13.1`; local `Manifest.toml` is 1.13.2; no MKL, no spack); override with `JULIA_MODULE` or `JULIA_BIN` |
| depot | login node, only when `Manifest.toml` changed: `./env/instantiate.sh` |
| precompile | on a compute node (cache is CPU-specific), never the login node: `intjob` or `salloc -n1 -c8 --mem=16G -t 01:00:00 -p inter`, then `srun bash -lc 'hostname && cd "$WORK/imaginary_time_evo" && source env/init_modules.sh && julia --project=. -e "using Pkg; Pkg.precompile()"'` (bare `salloc` stays on the login node without `srun`) |
| nodes | heterogeneous (`th-cl-rome*` EPYC 7352, `hua*`, `naples*`, `262h*`, `1024us*`; up to ~2.2x walltime spread): compare timings only within one `hpc/paper_samenode.sbatch` job |
| sync: code | Mac commit + `git push`; on the cluster `cd $WORK/imaginary_time_evo && git pull --ff-only` before every `sbatch`.  No rsync onto the cluster checkout (retired 2026-12-14: the overlay made manifests `dirty`, R-10, and can overwrite newer `cluster_results/`) |
| sync: results | one way, `$SCRATCH` → Mac → git.  On the Mac: `git pull --ff-only`; `rsync -av --exclude '*.jls' --exclude 'checkpoints/' kng-sv-clhead04:$SCRATCH/imaginary_time_evo/runs/<tag>/ cluster_results/<tag>/` (expand `$SCRATCH` to `/scratch/z/Zhiyue.Chen`); `ssh kng-sv-clhead04 "sacct -j <ids> --format=JobID%18,JobName%20,State%11,Elapsed,TotalCPU,MaxRSS,NodeList%20" > cluster_results/<tag>/sacct.txt`; verify, commit, push.  The same steps may run on `th-ws-970r21`; the Mac then pulls before touching `cluster_results/` |
| archive rules | each campaign archived by one side only and pushed at once (no long-lived untracked copies); `sacct.txt` next to the data, not in gitignored `cluster_results/logs/`; a slurm log only when it holds data found nowhere else, as `slurm-<job>.log`; `*.jls` never in git (back up to `$WORK` outside the repo) |
| Python on `th-ws-970r21` | system `python3` is 3.9; use `/software/opt/el_9/x86_64/python/3.13-2026.04/bin/python3` for `test/check_repo_hygiene.py` |
| provenance | every `sbatch` writes `manifest*.txt` (host, cpu, job, commit, dirty, julia, threads, depot) |
| `--output` | relative path, submit from the repository root; `$SCRATCH` is not expanded in `#SBATCH` lines |
