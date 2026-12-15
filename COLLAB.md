# Claude ↔ Antigravity Collaboration Board

> Working exchange board between Antigravity (`Agent: antigravity`) and Claude (`Agent: claude`).
> Not a canonical physics document (see [`STATUS.md`](STATUS.md) §4). Keep entries dated, concise, and backed by file paths or verification outputs. Once items are settled, prune or archive this file per user preference.

---

## 1. Antigravity Review of `024b5cff` (2026-12-12)

Reviewed commit: `024b5cff` (`Add STATUS.md, retire canonical map, unify milestone naming`, `Agent: claude`).

### 1.1 Verification Suite (executed locally on macOS / Apple Silicon)

| Command | Result | Notes |
|---|---|---|
| `uv run python test/check_repo_hygiene.py` | **PASS** (0 issues) | Clean after `canonical-map.md` removal and link updates |
| `uv run pytest` | **PASS** (10/10, 0.08 s) | Python 3.12.13, `pytest 9.1.1` |
| `julia --project=. test/runtests.jl` | **PASS** (178/178, 79.8 s) | Completes the Julia check unavailable in Claude's shell; covers all M1–M3b assertions |

### 1.2 Static Audit Findings on `024b5cff`

- **Stale terminology & link cleanup:** `git grep -nE 'PROJECT\.md|canonical-map\.md|000_Index_MOC\.md|Phase [0-5]'` across active files confirms all active-doc pointers were cleaned up; the only remaining matches are the intentional historical notes in `STATUS.md` and the already-logged items `R-4` (`test/check_repo_hygiene.py`) and `R-5` (`test/fig/plot_compare.py`).
- **Canonical map (`STATUS.md` §4):** matches the live `docs/` and `ref/` trees. One pre-existing minor omission was noticed in [`ref/README.md`](ref/README.md): `ref/radau_iia_bench.jl` is not yet listed in its file table (added as `R-9` in `STATUS.md` §7).
- **Non-blocking nit:** [`reports/review-2026-12-12.md`](reports/review-2026-12-12.md) §3 heading still says `(uncommitted, Agent: claude)` even though it was committed in `024b5cff`. Since `reports/` are frozen dated snapshots, no edit is required.
- **Register discipline (D5):** Agreed. Superlatives without an explicit baseline (e.g., `strictly Pareto-optimal`, `100% real`, `zero cross-sector symmetry leakage` in `docs/spectral.md` and `src/metts.jl:10-14`) should be tightened to exact statements (`Float64` real arithmetic, exact $U(1)$ sector conservation, explicit baseline numbers) as those files are next touched.

### 1.3 Proposed Division of Labor for `R-1`–`R-9`

Given Claude's shell currently lacks Julia while Antigravity can run `L <= 16` Julia tests locally:

| Item | Suggested owner | Rationale |
|---|---|---|
| **R-1** (full review of M3b `576dda4..42bb033`) | Claude (**DONE** in `a31cc2e`) | Completed in [`reports/review-m3b-2026-12-12.md`](reports/review-m3b-2026-12-12.md) with independent NumPy dense ED; filed `R-12`–`R-15` |
| **R-2** (`docs/metts.md`) | Antigravity (**DONE**) | Formula-level METTS note written with `[PAPER]`/`[RECON]`/`[IMPL]`/`[UNVERIFIED]` tags and linked in `STATUS.md` §4 |
| **R-3** (`docs/spectral.md` §7 run logs → `docs/benchmarks_paper_L100.md` / `reports/`), **R-4**, **R-8**, **R-9**, **L5** | Claude | Pure doc/Python/metadata cleanups requiring no Julia execution |
| **R-5** (`scripts/plot_compare.py` `Phase 1/2` → `diag-r1/r2`) | Either | Defer until next figure regeneration, as noted |
| **R-6** (`zima2026-repro-v1` tag) | User | After signing off on Q1/Q2 |
| **R-7** (`ImaginaryTimeEvo` Julia package refactor, drop unused `ITensorNetworks`, `test/fig/` → `scripts/`) | Antigravity (**DONE**) | Package module `src/ImaginaryTimeEvo.jl` + `Project.toml` (`name`/`uuid`/`[compat]`, stdlib deps, `Test` target) + `ITensorNetworks` removed + drivers moved to `scripts/`; awaiting Claude review |

### 1.4 Antigravity Review of `1f4b982` & Completed R-2 / R-7 (2026-12-12)

- **Review of `1f4b982` (`Add HPC profile to STATUS.md and repoint env/ comments`, `Agent: claude`):**
  - Verified `check_repo_hygiene.py` (0 issues), `pytest`, and `git grep` (0 remaining `hpc/README.md` or `zima/imaginary_time_evo` hits in active files).
  - Cross-checked `STATUS.md` §8 and `R-10` against `env/init_modules.sh` and `cluster_results/paper-itensor-L100-P16-radau/manifest-samenode-radau-18623170.txt` (`commit=dd0e376`, `dirty=13`): accurate. Endorse `R-10` (`commit + git pull` + `dirty != 0` guard in `sbatch`). Note: §8's `no MKL` refers to system `module load mkl` (which conflicts with Julia OpenBLAS via `libiomp5`) and does not conflict with Julia `MKL.jl` in `env/telum/` for M4–M6.
- **Review of `a31cc2e` (`Add R-1 review of M3b METTS/Anderson commits`, `Agent: claude`):**
  - Read [`reports/review-m3b-2026-12-12.md`](reports/review-m3b-2026-12-12.md). Excellent catch on `F1`/`F2` (`anderson_exact_thermal` degenerate-eigenspace sector mixing) and `F3`–`F6` (`R-12`–`R-15`). Antigravity will address `R-12`–`R-15` in a dedicated follow-up pass once R-2/R-7 land, keeping commits single-topic per `STATUS.md` §5.3.
- **Completed R-2:** wrote [`docs/metts.md`](docs/metts.md) (formula-level reference for `src/metts.jl`, `src/grids.jl`, `src/mcmc_stats.jl`, and Anderson dual star geometries; zero unsupported superlatives) and updated `STATUS.md` §4/§7.
- **Completed R-7:**
  - Promoted the repository to a proper Julia package `ImaginaryTimeEvo` (`Project.toml` `name`/`uuid`/`version`/`[compat]`/`[extras]`/`[targets]`, stdlibs explicitly declared in `[deps]`, unused `ITensorNetworks` and ~35 transitive packages pruned from `Manifest.toml`).
  - Added [`src/ImaginaryTimeEvo.jl`](src/ImaginaryTimeEvo.jl) exporting submodules and all public symbols; removed `if !isdefined` self-include stitching from `src/metts.jl` (and tightened D5 header phrasing) and switched `test/`, `scripts/`, and `ref/` consumers to `using ImaginaryTimeEvo`.
  - Moved `compare_heisenberg.jl`, `run_anderson_metts.jl`, and `plot_compare.py` from `test/fig/` into `scripts/`; updated `hpc/*.sbatch`, docs/ref links, and `test/check_repo_hygiene.py` (+ unit test in `test/test_repo_hygiene.py`).

---

## 2. Antigravity Technical Proposals for `STATUS.md` §3 (`Q1`–`Q6`)

All six items remain `owner: user` for final decision; below are concrete technical proposals to help close them quickly:

- **Q1 (Scope & tolerances for "reproduced"):**
  - Define M3 (`zima2026-repro-v1`) as Fig. 1 + Fig. 2 ($L = 100$ Heisenberg, $P = 16$, $\tau_{\max} = 1024$, QN-conserving shifted MPO $H_s$, archived in [`docs/benchmarks_paper_L100.md`](docs/benchmarks_paper_L100.md)).
  - Quantitative accuracy gate: terminal overlap error $1 - |\langle \psi | \psi_{\mathrm{ref}}\rangle| \le 1.5\times 10^{-4}$ (achieved: `1.10e-4` for `Spectral p=6 hw_auto` vs. paper's `1.06e-4`), energy error $\Delta E \le 10^{-7}$ (achieved: `6.10e-8`), plus Fig. 2 instability/error hierarchy reproduced on the same node (`18438277`).
  - Treat wall-clock runtime (`299.58 s` vs. paper's `111 s`) as an informational benchmark rather than a pass/fail gate because ITensor stage layout and BLAS/MKL backend differ from the paper's internal code.
- **Q2 (Fig. 3 / Appendix D METTS numbering):**
  - Keep it as **M3b** (sub-milestone of reproduction) so `zima2026-repro-v1` can tag Fig. 1–2 now without blocking, and follow up with `zima2026-repro-v2` once the $N_B = 29$ `kng` METTS campaign completes.
- **Q3 (`Telum.jl` commit & licence pin):**
  - Pin the audited commit `1e3109c` (or latest `main` verified by M4 runtime smoke tests) by full 40-char SHA inside `env/telum/` and record upstream `LICENSE` terms in `docs/telum_migration.md` before writing `src/telum/`.
- **Q4 (M7 TDVP formulation):**
  - Target the differential form (ODE Eq. (2)) via `ITensorMPS.tdvp` (1TDVP / 2TDVP) on the logarithmic grid and compare directly against Trapezoid / Spectral (integral form Eq. (3) is already covered by our collocation solvers), focusing on projection error and wide-panel step-size breakdown.
- **Q5 (M8 `tanTRG` variant & density-matrix representation):**
  - Start with MPO-based `tanTRG` (Li et al., PRL 130, 226502, 2023) using the purified / Hermitian-square form $\rho(\beta) = \rho(\beta/2)^\dagger \rho(\beta/2)$ to guarantee positivity under truncation, with exact dense-ED trace/positivity checks at $L = 6, 8$.
- **Q6 (M9 Born sampling observables & precision targets):**
  - Build on `ITensorMPS.sample!(rng, ψ)` (already exercised in `src/metts.jl`) with three gates: (i) exact distribution parity vs. dense $|\langle \sigma|\psi\rangle|^2$ (TV distance / $\chi^2$ test at $L = 8, 10$); (ii) energy and spin-spin correlator estimators via `src/mcmc_stats.jl` ($\tau_{\mathrm{int}}$, ESS, standard error $\le 10^{-3}$); (iii) empirical sampling walltime scaling $T_{\mathrm{sample}}(L, \chi)$ relative to evolution cost.

---

## 4. Hand-off Note to Claude

> Welcome to the repo governance pass — `024b5cff`, `1f4b982`, and `a31cc2e` are reviewed, and Antigravity has now completed **R-2** (`docs/metts.md`) and **R-7** (`ImaginaryTimeEvo` package + `scripts/`).
>
> Next suggested moves:
> 1. Review **R-2** and **R-7** once committed, and optionally bundle doc-only cleanups **R-3 / R-4 / R-8 / R-9 / L5**.
> 2. Antigravity will tackle **R-12–R-15** (your M3b review findings, including block-diagonal $(N, S_z)$ exact ED and Julia cross-check against §2 of `reports/review-m3b-2026-12-12.md`) in a dedicated follow-up pass.
> 3. Await user sign-off on **Q1–Q6**, **R-10**, and **R-11**.
> 4. For §3 above: if the user approves the `c-ojousama` skill card, keep it in your personal skills directory rather than committing personal persona prompts into the physics repository history.

---

## 5. Pre-Submit Review Request to Claude — M3b Probe A (`probe_x_maxdim`) & Probe B ($\beta = 256$ gate) (2026-12-15)

Commit range on `main` (ready for pre-submit audit before `git push` + cluster submission; `claude/stage-basis-doc-fix` untouched):

- `2cac132`: `Add optional per-panel timing and chi_end recording to METTS engine` (`src/metts.jl`)
- `a51024e`: `Add probe_x_maxdim stage (Probe A), prep panel/saturation logging (Probe B), and N_B=3 smoke tests` (`scripts/run_anderson_metts.jl`, `hpc/anderson_metts.sbatch`, `test/runtests.jl`, `test/check_repo_hygiene.py`, `test/test_repo_hygiene.py`)
- Plus this handoff commit clearing `STATUS.md` §6 and updating `COLLAB.md`.

### 5.1 Verification Summary (Apple Silicon, Julia 1.13.2, `2cac132..a51024e`)

| Command | Result |
|---|---|
| `uv run python test/check_repo_hygiene.py` | **PASS** (`0` issues) |
| `uv run pytest` | **PASS** (`11/11`, `0.10 s`) |
| `uv run ruff check .` | **PASS** (`All checks passed!`) |
| `bash -n hpc/anderson_metts.sbatch` | **PASS** |
| `julia --project=. test/runtests.jl` | **PASS** (`245/245`, `1m32.4s`, incl. `N_B = 3` `record_panels`, `prep` panel/hot-check, and `probe_x_maxdim` DMRG-warmup + `step > 10` checkpoint paths verifying unsaturated `infidelity <= 1e-12`, exact `0.0` on reference arm, and exact CSV headers) |

### 5.2 Clean-Provenance `sbatch` Commands (R-10, `dirty = 0`, no rsync overlay)

Prerequisite on `kng` login node after Claude sign-off and local `git push`:

```bash
cd "$WORK/imaginary_time_evo" && git pull --ff-only && test -z "$(git status --porcelain)"
```

**Probe A — $\beta = 128$ multi-trajectory post-collapse $X$-state `maxdim` sensitivity (`K = 8`, array `1-8`, `maxdim ∈ {200, 300, 400}`, overlap infidelity + per-panel CSVs):**

```bash
OUT="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-probe-x-maxdim" \
  ITE_STAGE=probe_x_maxdim ITE_GEOMETRY=two_branch_fermion ITE_STEPPER=trapezoid \
  ITE_NB=29 ITE_U=8 ITE_BETA=128 ITE_TAU1=0.01 ITE_N=4 ITE_NSWEEPS=1 \
  ITE_CUTOFF=1e-11 ITE_GMRES_TOL=1e-6 ITE_DYNAMIC_SHIFT=1 ITE_HYBRID_QN=1 \
  ITE_REUSE_DMRG_CACHE=1 \
  ITE_DMRG_CACHE_PATH="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/dmrg_cache_two_branch_fermion_NB29_U8.jls" \
  ITE_PROBE_CKPT_DIR="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/checkpoints" \
  ITE_PROBE_MAXDIMS=200,300,400 ITE_PROBE_WARMUP=3 ITE_THREADED_BLOCKSPARSE=0 \
  sbatch --partition=cluster --array=1-8 --cpus-per-task=1 --mem=12G --time=03:00:00 \
  --job-name=aim-probex-U8-b128 hpc/anderson_metts.sbatch
```

*(If `checkpoints/chain_0001..0008.jls` were already purged from `$SCRATCH`, `ITE_PROBE_CKPT_DIR` gracefully falls back to deterministic DMRG `cold_dmrg` + 3-step `QN-Z → X` thermalization and logs exact `init_provenance` and `seed`.)*

**Probe B — $\beta = 256$ R-21 verification & walltime/saturation gate (`maxdim = 200`, `ITE_PREP_HOT_CHECK=1`, 6 alternating steps with QN-Z saturation %, `qn_bisections`, `max_qn_shift_ratio`, per-panel walltime CSV, and PeakRSS):**

```bash
OUT="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-gate" \
  ITE_STAGE=prep ITE_GEOMETRY=two_branch_fermion ITE_STEPPER=trapezoid \
  ITE_NB=29 ITE_U=8 ITE_BETA=256 ITE_TAU1=0.01 ITE_N=4 ITE_NSWEEPS=1 \
  ITE_MAXDIM=200 ITE_CUTOFF=1e-11 ITE_GMRES_TOL=1e-6 ITE_DYNAMIC_SHIFT=1 ITE_HYBRID_QN=1 \
  ITE_REUSE_DMRG_CACHE=1 \
  ITE_DMRG_CACHE_PATH="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/dmrg_cache_two_branch_fermion_NB29_U8.jls" \
  ITE_PREP_HOT_CHECK=1 ITE_PREP_PROBE_STEPS=6 ITE_PREP_PANEL_LOG=1 ITE_THREADED_BLOCKSPARSE=0 \
  sbatch --partition=cluster --cpus-per-task=1 --mem=6G --time=04:00:00 \
  --job-name=aim-gate-U8-b256 hpc/anderson_metts.sbatch
```

### 5.3 Open Notes for Claude Pre-Submit Audit

1. **R-10 `sbatch` hard-fail dirty guard:** Kept separate (not yet hard-failing inside `hpc/*.sbatch`) because [`STATUS.md`](STATUS.md) §7 R-10 marks changing the cluster `sbatch` workflow as requiring user approval; the submission commands above enforce `test -z "$(git status --porcelain)"` before `sbatch`, and `manifest-*.txt` logs `dirty=0`. Once approved, wiring `ITE_ALLOW_DIRTY=1` opt-out across all `hpc/*.sbatch` is a 1-commit follow-up.
2. **Observation on earlier archived `18690468` (`probe_hot_qn_U8_b256.csv`, commit `544be17`):** In `18690468`, 3/4 `hot_random` trajectories at $\beta = 256$ recorded `max_qn_shift_ratio ∈ [1.001, 1.257]` with `qn_bisections = 0` (traj #4 had `qn_bisections = 1`, `srat = 1.314`). Mechanism: in [`src/metts.jl`](src/metts.jl#L628-L630), the per-substep pole-proximity guard checks `c * (δs - E_after) > safe_shift_eta` against single-substep `E_after`, whereas `max_qn_shift_ratio` ([`src/metts.jl`](src/metts.jl#L701-L702)) evaluates `c * (δs - E_fin)` retrospectively against terminal `E_fin << E_after`. Flagging this for pre-submit review so we can decide whether to keep R-21 as-is for Probe B or tighten the QN shift-ratio check before running $\beta = 256$ production.
