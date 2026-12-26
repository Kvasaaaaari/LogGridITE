# STATUS — plan, state, document map, collaboration

Last updated: 2026-12-26.  This file is the single home for the plan, the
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
| M3b | Fig. 3 / App. D: Anderson METTS | METTS matches ED ($N_B = 3, 4$); $N_B = 29$ reference run archived | engine + exact block-diagonal ED suite verified; $N_B = 29, U = 8$ archived at $\beta = 32$ ([`docs/metts_runs.md`](docs/metts_runs.md) §1, jobs `18658232–18658234`), clean-provenance (`dirty=0`) $\beta = 128$ (§2, jobs `18662807`, `18670813–18670814`, `64` chains, `9.4σ` suppression with `-2.83σ` paired $Z \leftrightarrow X$ caveat), clean-provenance $\beta \in \{2, 8\}$ (§3, jobs `18685357–18685360`, `0%` sat, `Z ↔ X` null check passes; 5-point curve including $\beta = 256$ in [`fig3_anderson_metts_NB29_U8.png`](test/fig/figures/fig3_anderson_metts_NB29_U8.png)), and clean-provenance $\beta = 128$ `maxdim` / $\beta = 256$ gate probes (§4, jobs `18715630`, `18715632`, `18690467`, `18690468`; R-21–R-25 closed); clean-provenance $\beta = 256$ (§5, jobs `18814823–18814824`, suppression `0.0142% ± 0.0083%`, `3.4σ`, paired $Z \leftrightarrow X$ `t = -1.02`); $\beta = 128$ Z/X arm probe (§6, job `18814825`): no tested setting explains the `-2.83σ` offset; $\beta = 256$ time-step check (§7, job `18850238`): suppression stands, `3.6σ` after correction; $\beta = 256$ solver check (job `18850237`): error of $D$ at most `1.7e-8`; combined results and open points in [`docs/metts.md`](docs/metts.md) §7–§10; numbering provisional (Q2) |
| M4 | Telum capability matrix | every required capability classified | source audit done 2026-12-05 ([`docs/telum_migration.md`](docs/telum_migration.md) §3.0); runtime gate T0–T3 passed 2026-12-21 on the Mac, T4 counts recorded, kng T4 timings prepared (`telumt4` stage), not run (§9 there) |
| M5 | Telum trapezoid | parity with ITensor on the full test suite | not started |
| M6 | Telum spectral + cutover | parity, performance, Fig. 1 rerun in Telum | not started |
| M7 | TDVP finite-step study | recommendation backed by dense and scaling checks | not started |
| M8 | Purification to the target $\beta$, tanTRG as baseline (D6) | errors of $F$ and $E$ against ED ($L = 6$) and free fermions ($U = 0$), first to $\beta = 16$; trace/positivity audit; walltime at equal error on one node ([`COLLAB.md`](COLLAB.md) §6.2 R-29) | not started; layout and stepper probes done (`reports/m8-dm-layout-*`) |
| M9 | Born sampling | exact distribution check, sampling-cost statement | not started (M3b already uses `ITensorMPS.sample!`) |

M4 may run in parallel with M1–M3.  The order M5→M9 is indicative only
(user, 2026-12-21): M7 does not wait for M5/M6.

## 3. Decisions

| # | Decision | Since |
|---|---|---|
| D1 | Telum's non-registry deps live in an isolated project `env/telum/`; root `Project.toml` stays registry-only | 2026-11 (old `AGENTS.md`/`PROJECT.md` §6) |
| D2 | Telum code in `src/telum/`, tests in `test/telum/` during M4–M6; promote to `src/` at M6 cutover; no empty placeholder dirs | 2026-11 (old `AGENTS.md`) |
| D3 | Naming per §1 | 2026-12-12 |
| D4 | Claude and Antigravity both implement and cross-review (§5) | 2026-12-12 |
| D5 | METTS serves for now only as an accuracy benchmark; it is not part of the development route (M5–M9) | 2026-12-22 (user) |
| D6 | (Q5) M8 evolves $\hat\rho(\beta/2)$ as a purification on the interleaved $2L$ chain ($d = 4$) in ITensor, half filling first.  Steppers: BUG for errors of about 4e-3 and above, `spec4` as check and below about 3e-3.  Baselines: `tdvp2` on the same layout, FiniteMPS.jl tanTRG externally.  Rank-4 tensors on Telum are a later, separate decision.  The two error limits come from $U = 4$, $L \le 12$, $\beta \le 8$ ([`reports/m8-dm-layout-lowt-2026-12-23.md`](reports/m8-dm-layout-lowt-2026-12-23.md) §6) and are starting values for other parameters | 2026-12-26 (user) |

Open questions (owner: user):

- **Q1** Which figures are in scope for "reproduced", and at what tolerance?
- **Q2** Is Fig. 3 / METTS part of the reproduction (M3b) or its own milestone?
- **Q3** Which Telum.jl commit and licence to pin?  (TELUM-1 pins Telum `1e3109c` and LurCGT `1375987`, both MIT, in `env/telum`, plus `KrylovKit 0.8.3` there; to confirm.)
- **Q4** TDVP in M7: finite stepper for the ODE (2) or the integral form (3)?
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
| METTS / Anderson | [`docs/metts.md`](docs/metts.md) (method, results), [`docs/metts_runs.md`](docs/metts_runs.md) (run records), [`test/mps_bench/README.md`](test/mps_bench/README.md) |
| $L = 100$ results (only place for these numbers) | [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md) |
| small-system ED checks (only place for these numbers) | [`test/mps_bench/README.md`](test/mps_bench/README.md) |
| Telum port | [`docs/telum_migration.md`](docs/telum_migration.md), [`ref/telum_symmetry_comparison.md`](ref/telum_symmetry_comparison.md), [`ref/opsum_mpo_design.md`](ref/opsum_mpo_design.md) |
| solver background, reference code | [`ref/README.md`](ref/README.md) |
| compute routing (Mac, Colab, `kng`), cluster jobs, HPC profile | §8, `hpc/*.sbatch` and `hpc/colab_*.sh` headers, `scripts/jrun`, `env/` |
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
   the manifest.  Colab High-RAM runs are agent-driven
   (`hpc/colab_session.sh`, non-timing probes only, §8).

## 6. Active work

| Agent | Scope | Files | State |
|---|---|---|---|
| claude | BUG-FIG1: rank-adaptive BUG (`bugF`, $n = 4, 8$; capped `bug`, $n = 4$) on the $L = 100$ Fig. 1 task against `refs_cache_v4_n16.jls`; branch `claude/bug-fig1`, `agent-bridge` thread `t-25ce2802` | `ref/bug_fig1.jl`, `ref/bug_mps.jl`, `ref/m7_crossover.jl` (`write_manifest`), `hpc/paper_samenode.sbatch` (`bugfig1` stage), `hpc/bugfig1_submit.sh`, `test/test_bug_fig1.jl`, `test/test_bugfig1_submit.py`, `test/runtests.jl`, `ref/README.md`, `ref/bug_fig1_plot.py`, `cluster_results/paper-itensor-L100-P16-bugfig1/`, `reports/bug-fig1-2026-12-26.md` | 2026-12-26: done, readout in [`reports/bug-fig1-2026-12-26.md`](reports/bug-fig1-2026-12-26.md) (job `18987840` at `9d72576`; code and results reviewed by Antigravity, PASS WITH NITS).  BUG is stable to $\tau = 1024$, second order at the peak (7.6e-3 at $n = 4$, 1.9e-3 at $n = 8$) and about ten times slower than the trapezoid at similar peak error.  `ref/bug_mps.jl` lost the orthogonality of the augmented bases on long chains (NaN at $L = 100$); fixed with a test, M7 and the M8 layout probe (at most 24 sites) are not affected at their accuracy.  The three `ckpt_*.jls` (final states) are backed up in `$WORK/backup/LogGridITE-runs-jls/paper-itensor-L100-P16-bugfig1` (copied by the user on 2026-12-26, compared equal) |
| claude | REF-V4: reference for $\tau \le 16$ rebuilt at `cutoff_ref = 1e-14`, $L = 100$ Fig. 1/2 and Radau arms rerun up to $\tau = 16$ against it; branch `claude/fig-ref-v4`, `agent-bridge` thread `t-206c5bbf` | `ref/refv4_*`, `test/test_refv4_*`, `test/runtests.jl`, `hpc/refv4_submit.sh`, `hpc/paper_samenode.sbatch` (`refmerge` stage), `ref/README.md`; after the runs `cluster_results/paper-itensor-L100-P{8,10}-*`, `cluster_results/*-refv4/`, `docs/benchmarks_paper_L100.md`, `docs/spectral.md` §7, `test/fig/figures/` | 2026-12-25: done and reviewed (Antigravity, msg 215: PASS at `b16b821`, numbers recomputed from the CSVs, all test suites run); PR 9 merged.  Reference and all three reruns are finished for $\tau \le 16$ (user decision to go beyond the ticket's $\tau \le 4$): commit `6e88cdb`, EPYC 7352 (`th-cl-rome03n1`, `rome04n1`), ref 18937727, refmerge 18937728, fig1 18937729, bench 18937730, radau 18937731, archived as `cluster_results/paper-itensor-L100-P10-*`.  The acceptance table passes (18 values); the reruns reproduce the archived $E$ and $\chi$ exactly; new curves and figures in `cluster_results/paper-itensor-L100-P16-{fig1-final,fig12-samenode,radau}-refv4`; docs updated.  **Known limit:** v3 is still off by 8.6e-5 at $\tau = 16$ (9.9e-5 at 4), so the curves have a step there and errors at $\tau > 16$ are not resolved below about 1e-4.  The user decided on 2026-12-25 to stop here; `docs/benchmarks_paper_L100.md` §1.1 states the limit.  The first chain ($\tau \le 4$, 18919584 to 18919588, `paper-itensor-L100-P8-*`) is superseded; its fig1 job on a Xeon E5-2650L is kept as evidence that `p4-hw-auto` is not reproducible across CPUs ($\Delta E$ = 1.9e-3 at $\tau = 4$ from 3e-12 in $E_0$).  Arms use `cutoff_ref = 1e-12` (DMRG $E_0$ only), the reference 1e-14.  `*.jls` backup: `$WORK/backup/LogGridITE-runs-jls/paper-itensor-L100-P10-ref-c14` (copied by the user on 2026-12-25, compared equal).  BUG-FIG1 reads `refs_cache_v4_n16.jls` |
| claude | Pre-M8 layout probe: BUG against two-site `linsolve` for the purified Hubbard density matrix, interleaved ($d = 4$) against fused ($d = 16$) sites; branch `claude/m8-layout-probe` | `ref/dm_layout_*`, `hpc/paper_samenode.sbatch` (`dmlayout` stage), `cluster_results/dm-layout-kng/`, `reports/m8-dm-layout-2026-12-22.md`, `reports/README.md`, `ref/README.md`, `test/check_repo_hygiene.py` (`dm-layout-*` rule), `STATUS.md` §6 | 2026-12-22: [`reports/m8-dm-layout-2026-12-22.md`](reports/m8-dm-layout-2026-12-22.md), counts [Mac] and walltimes (kng job 18848086, `cluster_results/dm-layout-kng/`) at $L = 6, 12$, $\beta = 2$: keep the interleaved layout; interleaved BUG with a tuned expansion cutoff is 1.7–3.2x faster than `linsolve` for errors above ~2e-3, `spec4` is faster near 1e-3 ($L = 6$); to be repeated at larger $\chi$ before the M8 stepper is fixed; PR 6 PASS (Antigravity, `agent-bridge` thread `t-b6c9c046` msg 123), merged |
| claude | Low-temperature follow-up of the layout probe: the same comparison at $L = 6$ to $\beta = 8$ (ED) and $L = 12$ to $\beta = 4$, where $\chi$ is several times larger; branch `claude/m8-lowt` (on top of PR 6) | `ref/dm_layout_probe.jl` (faster ED comparison), `ref/m7_crossover.jl` (`M7_MAXDIM`), `ref/dm_layout_summary.py` (`--panels`), `ref/dm_lowt_*`, `cluster_results/dm-layout-lowt-*/`, `reports/m8-dm-layout-lowt-2026-12-23.md`, `reports/README.md`, `hpc/colab_*` (detached runs), `ref/README.md`, `STATUS.md` §6 | 2026-12-23: [`reports/m8-dm-layout-lowt-2026-12-23.md`](reports/m8-dm-layout-lowt-2026-12-23.md), walltimes from kng job 18897119 (`cluster_results/dm-layout-lowt-kng/`; job 18870637 failed at the start, the `-colab` directories are the pilot and a preview, not for tables): interleaved BUG stays 1.6–2.8x faster than `linsolve` at $L = 12$, $\beta = 4$ (errors 3.3e-3 to 8e-3) and 2.1–2.3x at $L = 6$, $\beta = 8$ (5e-3 to 8e-3); the advantage ends near 3e-3 at $\beta = 8$.  Recommended for M8: interleaved BUG for errors of about 4e-3 and above, `spec4` as check and for errors below about 3e-3.  PR #10 (on top of PR #6), reviewed by Antigravity in `agent-bridge` thread `t-b13944e2` (msg 211: eight findings on the report and the Colab scripts, fixed in `c1bb7d7`; msg 213: PASS).  PR #10 merged into `claude/m8-layout-probe` after PR #6 had already taken that branch into `main`, so branch `claude/m8-lowt-to-main` (PR 12, merged) brought it to `main` |
| claude | Hubbard RFC review items R-26–R-33; Q5 decision and revision of R-28–R-30, branch `claude/m8-q5` (merged into `claude/bug-fig1`), `agent-bridge` thread `t-3cca0798` | `COLLAB.md` §6, `STATUS.md` §2/§3/§6, `ref/born_handoff_ed.*`, `test/test_born_handoff_ed.py`, `ref/README.md` | written 2026-12-16; 2026-12-26: Q5 signed off (D6), R-28–R-30 revised (reviewed by Antigravity at `b346405`, msg 225: PASS WITH NITS, nits applied); Q3, Q4, Q6 (§3) await user sign-off |
| claude | TELUM-1 Phase 0 (M4 gate T0–T4), branch `claude/telum-m4`, `agent-bridge` thread `t-98f5be76` | `env/telum/`, `test/telum/`, `ref/telum_*`, `docs/telum_migration.md`, `hpc/paper_samenode.sbatch` (`telumt4` stage), `env/instantiate_telum.sh`, `ref/README.md`, `test/check_repo_hygiene.py` (`telum-*` rule), `STATUS.md` §2/§3/§6/§8 | 2026-12-21: T0–T3 pass on the Mac, T4 counts done; PR #4 PASS (Antigravity, thread `t-98f5be76` msg 91).  Next: the user merges PR #4 and submits the kng `telumt4` job (`./env/instantiate_telum.sh` first, `hpc/paper_samenode.sbatch` header); then claude archives `cluster_results/telum-t4-kng/` and adds the timings to `docs/telum_migration.md` §9.2 |
| claude | RENAME-1: repository, checkout folder and storage paths `imaginary_time_evo` -> `LogGridITE`; branch `claude/rename-LogGridITE`, `agent-bridge` thread `t-dd1a145e`.  The Julia package stays `ImaginaryTimeEvo` until after the Telum migration | `README.md`, `STATUS.md` §8, `hpc/*.sbatch`, `test/check_repo_hygiene.py`, `test/test_repo_hygiene.py`, `test/runtests.jl`, `ref/telum_symmetry_comparison.md` | 2026-12-25: done.  PR 11 merged; GitHub repository renamed, Mac checkout moved to `~/code/LogGridITE` (`TNs Supplement` moved alongside), kng checkout moved to `$WORK/LogGridITE` |

Last reviewed commit — by claude: `b1665d1` (catch-up review, 2026-12-21, of the two
ranges by antigravity that had no recorded review: `6330388..e661bf3` (`52d91da`,
`e661bf3`; `agent-bridge` thread `t-5403ab47`) and `4b0a960..b1665d1` (thread
`t-81bf167b` msg 52): PASS WITH NITS, nits in R-49.  Main $\beta \in \{2, 8\}$ physics
numbers of `docs/metts_runs.md` §3 recomputed from the committed chain CSVs (split-R̂ and
$\tau_{\mathrm{int}}$ not recomputed); the
R-22 gate reproduced on `18670813` (1279 post-burn-in QN rows, max `0.3470`, 0
violations).  Code read only: Julia, `pytest`, `ruff` and hygiene not rerun; `sacct`,
walltime-per-host and RSS figures not checked).
Earlier by claude: `0506490` (`2339551..0506490`, 2026-12-15 via
`agent-bridge` thread `t-81bf167b`: Stage 1 pre-submit review of `2339551..2b5c46a`
filed R-22–R-24; Stage 2 of `0506490` PASS WITH NITS (R-25): every number in
`docs/metts_runs.md` §4 and the `STATUS.md` M3b/R-21 lines recomputed from the committed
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
`pytest` 11/11, `ruff check .` clean, `julia --project=. test/runtests.jl` 178/178 at `28220d8`, 199/199 after `713f122`).  Also by antigravity: `b261562` (PR #4 review of
`47006d6..b261562`, 2026-12-21, `agent-bridge` thread `t-98f5be76`: REVISE at
`0146abc` (msg 89: lazy MKL artifacts, shared LurCGT cache, precompile memory),
PASS at `b261562` (msg 91); at `b261562`: `check_repo_hygiene.py` 0 issues,
`pytest` 96/96, `ruff` clean, `julia --project=. test/runtests.jl` 338/338,
`julia --project=env/telum test/telum/runtests.jl` 252/252).  Before that: `2fbe165` (PR #2 review of
`f19dba9..2fbe165`, 2026-12-18, `agent-bridge` thread `t-40ef8268`: REVISE;
R-34–R-42 closed, R-43–R-47 fixed on `claude/m7-cost-audit` after `2fbe165`;
at `2fbe165`: `check_repo_hygiene.py` 0 issues, `pytest` 95/95, `ruff`
clean, `julia --project=. test/runtests.jl` 327/327).  Latest by antigravity: `fe29218` (review of
`7c2e49d..fe29218` on `claude/metts-zmaxdim`, 2026-12-21, `agent-bridge` thread `t-e4b45809`:
PASS WITH NITS, nits in R-48; at `fe29218`: `check_repo_hygiene.py` 0 issues, `pytest` 95/95,
`ruff` clean, `julia --project=. test/runtests.jl` 502/502), then `2e5ad71`
(`fe29218..2e5ad71`, 2026-12-22, same thread: commits PASS WITH NITS, `COLLAB.md` §9.1
PASS, §9.2 PASS WITH NITS, nits applied; Julia 505/505, `pytest` 96/96, `ruff` clean,
hygiene 0 issues), then `d0eafae` (`2e5ad71..d0eafae`, 2026-12-22, same thread: PASS,
wording notes applied; same checks and counts), then `3b22578` (`d0eafae..3b22578`,
2026-12-22, same thread: PASS; `pytest` 97/97, `ruff` clean, hygiene 0 issues; merged as
PR #7, `f7668dd`), then `703a64b` (`f7668dd..703a64b`, 2026-12-22, thread `t-ae06dfc2`:
PASS WITH NITS, nits applied; `pytest` 97/97, `ruff` clean, hygiene 0 issues), then
`6cfdd55` (`b798c25..6cfdd55`, 2026-12-22, same thread: PASS WITH NITS; the $\beta = 32$
Monte Carlo point was rerun because of its warm-up nit; same checks and counts), then
`b16b821` (REF-V4, PR 9, 2026-12-25, thread `t-206c5bbf` msg 215: PASS, its one nit applied;
Julia 533/533, `pytest` 122/122, `ruff` clean, hygiene 0 issues).  Before that:
`f19dba9` (pre-M7 review of `b1665d1..f19dba9`, 2026-12-17, delivered
through the user: REVISE, R-34–R-42).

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
- **R-26–R-33** Review of the two Hubbard roadmap RFCs (linear-solve
  diagnostics, unsupported numbers, SU(2)-collapse ergodicity, RFC 1 → M8
  purification, M9 scope, M4 additions, RFC 2 Stage 1 kernel and scope); full
  text and agreed order in [`COLLAB.md`](COLLAB.md) §6.
- **R-49** Nits from the catch-up review of `6330388..e661bf3` and `4b0a960..b1665d1`
  (line numbers at `fe29218`; owner: antigravity; none affects the submitted
  $\beta = 256$ array `18814823`):
  (1) `run_stage_aggregate` (`scripts/run_anderson_metts.jl:781-800, 845`) reports
  `qn_pole_gate = PASS` when no row carries `max_qn_shift_ratio`: the archived
  $\beta = 32$ chains (`18658233`, 8 columns) would pass with 0 rows checked.  Write the
  number of post-burn-in QN rows checked and report `NA` when it is 0.
  (2) `hpc/anderson_metts.sbatch:194` writes a manifest only for array task 1, so a
  resume array without task 1 (`COLLAB.md` §8.5) records no commit or `dirty` count.
  Until fixed, save a manifest by hand for such a resume.
  (3) DMRG cache checks: `prep` and `probe_x_maxdim` (`:318-321`, `:979-982`) compare
  geometry, `N_B` and `U` but not the stored bath `eps`, `V`; `metts` (`:673`) and
  `aggregate` (`:745`) compare nothing.  Use one shared check in all four stages.
  (4) `ITE_SAFE_SHIFT_ETA` is not in the manifest `params=` line, and `aggregate` does
  not check that its value equals the one the chains ran with.
  Note for `docs/metts_runs.md` §5: the gate bounds pole proximity, not time-step accuracy.
  At ratio $r$ the trapezoid factor $(1+r)/(1-r)$ exceeds $e^{2r}$ by 3.1 % at
  $r = 0.347$ and by 20.5 % at $r = 0.6$.

- **R-50** Ask the authors of arXiv:2606.02930 (user, by email) which collapse basis
  their Fig. 3 chains use and whether $N_\uparrow$, $N_\downarrow$ stay fixed.  Our suppression
  at $U = 8$ is larger than theirs by `3.3`–`4.3σ` at $\beta = 2, 8, 32$.  A fixed sector would
  explain all of it at $\beta = 2$ and $8$ and about two thirds at $\beta = 32$ (rest `1.1σ`;
  `docs/metts.md` §7.4).  Low
  priority under D5.

## 8. Compute profile (Mac, Colab, LMU `kng`)

| Item | Value |
|---|---|
| routing | Mac: `L <= 16` Heisenberg / `L = 8` Hubbard scans and pilots, tests.  Colab High-RAM CPU: non-timing probes that need memory (solver counts, residuals, peak RSS at `L = 100`, `N_B = 29`).  `kng` (SLURM): every timing cited in a report or COLLAB table, within one `hpc/paper_samenode.sbatch` job, and `x86_64` (and future `MKL.jl`) runs; `$WORK` depot, `$SCRATCH` outputs, never compute on login nodes.  No Mac or Colab walltime in tables.  Same routing: `AGENTS.md`, headers of `hpc/colab_{session,remote}.sh` |
| Mac cap | 16 GiB.  Background or batch julia only through `scripts/jrun` (GNU parallel `sem --id julia-local`, `JRUN_SLOTS` default 3, `--heap-size-hint` 2G); `.claude/hooks/jrun_guard.py` blocks direct starts and fan-out wider than `JRUN_SLOTS`.  Many points in one process (`ref/m7_crossover.jl batch <jobfile>`).  Measured peak RSS of one batch process: 1.86 GiB (`/usr/bin/time -l`, hub8 long ε = 1e-5, 2026-12-17), so 3 slots |
| Mac outputs | The checkout is `~/code/LogGridITE` (moved out of `~/Documents` on 2026-12-25).  `~/Documents` is mirrored by Google Drive for Desktop, which on 2026-12-17 replaced files still being written (`log.txt`, `scan_runs.csv`) with empty cloud copies (Drive log `.tmp.drivedownload`).  Long runs write under `~/ite-runs/` and finished files are copied into the repository |
| Colab | `hpc/colab_session.sh <tag> <commit> '<command>'`: `git archive` of a commit (dirty = 0), `colab new --high-mem` (8 vCPU AMD EPYC 7B12, 50 GiB), Julia 1.13.2 via juliaup + GNU parallel (setup 30 s, `Pkg.instantiate` incl. precompile 73 s), `colab exec --timeout 0`, outputs to `cluster_results/<tag>/` (`manifest-colab.txt`, `manifest-m7.txt`; log to `cluster_results/logs/<tag>.log`; no `*.jls`); always `colab usage; colab stop; colab sessions`; never `colab drivemount`.  Dry run `m7-colab-dry`: about 0.02 CU, counts identical to the Mac |

### LMU `kng`

The user works mainly on the Mac and submits jobs on the cluster.  Agent
shells on the Mac cannot reach the cluster; an agent session on the workstation
`th-ws-970r21` (mounts `/project` and `/scratch`, has `sbatch`/`sacct`, no
`julia`/`uv` on PATH) can, but is used only occasionally.  Agents prepare
`sbatch` commands and check manifests; the user submits.

| Item | Value |
|---|---|
| login | SSH alias `kng-sv-clhead04` (user's SSH config) |
| partition | `cluster`; never `cip` (teaching partition, preempted) |
| `$WORK` | `/project/theorie/z/Zhiyue.Chen` (Lustre, survives purges; Julia depot `$WORK/.julia`, another one with `export ITE_JULIA_DEPOT=<absolute path>`).  2026-12-24: `kng-sv-clhead04` had lost OST 20 (1789 of 8483 depot files unreadable, some writes fail); `kng-sv-clhead02` reads a sample of 200 of them, so use that login node until clhead04 is repaired |
| `$SCRATCH` | `/scratch/z/Zhiyue.Chen` (purged; run outputs and per-job depot layer `$SCRATCH/LogGridITE/depot/<job>`) |
| repository / runs | `REPO=$WORK/LogGridITE` (`$WORK/imaginary_time_evo` is a symlink to it, kept for older commands and linked worktrees); `RUNS=$SCRATCH/LogGridITE/runs/<tag>` (campaigns run before the rename stay under `$SCRATCH/imaginary_time_evo/runs`: pass `RUNS`/`OUT` explicitly to resume or sync one); finished campaigns are copied to `cluster_results/<campaign>/` |
| Julia | `source env/init_modules.sh` in a login shell (module `julia/1.13.1`; local `Manifest.toml` is 1.13.2; no system MKL module, no spack); override with `JULIA_MODULE` or `JULIA_BIN` |
| depot | login node, only when `Manifest.toml` changed: `./env/instantiate.sh`; for `env/telum` (also fetches the lazy MKL artifacts): `./env/instantiate_telum.sh` |
| precompile | on a compute node (cache is CPU-specific), never the login node: `intjob` or `salloc -n1 -c8 --mem=16G -t 01:00:00 -p inter`, then `srun bash -lc 'hostname && cd "$WORK/LogGridITE" && source env/init_modules.sh && julia --project=. -e "using Pkg; Pkg.precompile()"'` (bare `salloc` stays on the login node without `srun`) |
| nodes | heterogeneous (`th-cl-rome*` EPYC 7352, `hua*`, `naples*`, `262h*`, `1024us*`; up to ~2.2x walltime spread): compare timings only within one `hpc/paper_samenode.sbatch` job |
| sync: code | Mac commit + `git push`; on the cluster `cd $WORK/LogGridITE && git pull --ff-only` before every `sbatch`.  No rsync onto the cluster checkout (retired 2026-12-14: the overlay made manifests `dirty`, R-10, and can overwrite newer `cluster_results/`) |
| sync: results | one way, `$SCRATCH` → Mac → git.  On the Mac: `git pull --ff-only`; `rsync -av --exclude '*.jls' --exclude 'checkpoints/' kng-sv-clhead04:$SCRATCH/LogGridITE/runs/<tag>/ cluster_results/<tag>/` (expand `$SCRATCH` to `/scratch/z/Zhiyue.Chen`); `ssh kng-sv-clhead04 "sacct -j <ids> --format=JobID%18,JobName%20,State%11,Elapsed,TotalCPU,MaxRSS,NodeList%20" > cluster_results/<tag>/sacct.txt`; verify, commit, push.  The same steps may run on `th-ws-970r21`; the Mac then pulls before touching `cluster_results/` |
| archive rules | each campaign archived by one side only and pushed at once (no long-lived untracked copies); `sacct.txt` next to the data, not in gitignored `cluster_results/logs/`; a slurm log only when it holds data found nowhere else, as `slurm-<job>.log`; `*.jls` never in git (back up to `$WORK` outside the repo) |
| Python on `th-ws-970r21` | system `python3` is 3.9; use `/software/opt/el_9/x86_64/python/3.13-2026.04/bin/python3` for `test/check_repo_hygiene.py` |
| provenance | every `sbatch` writes `manifest*.txt` (host, cpu, job, commit, dirty, julia, threads, depot) |
| `--output` | relative path, submit from the repository root; `$SCRATCH` is not expanded in `#SBATCH` lines |
