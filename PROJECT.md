# PROJECT.md — Zima2026 reproduction and Telum.jl follow-up programme

**Status:** active plan  
**Owner:** project maintainer  
**Last updated:** 2026-12-03  
**Reference paper:** J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet,
J. Kaye, *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
Logarithmic Grids*, arXiv:2606.02930 (`Zima2026.pdf`).

---

## 1. Purpose and end state

The project has one reference implementation and one forward-looking
implementation:

1. **Reproduce Zima et al. in ITensor** in enough detail to reproduce the
   paper's figures and scaling claims, first on a workstation and then on HPC.
2. **Port the working methods to Telum.jl** and make Telum.jl the runtime for
   all follow-up work.
3. **Use TDVP as a finite-step integrator for Eq. (3)** and compare it with the
   implicit trapezoid and spectral steppers.
4. **Apply the same machinery to tanTRG**, i.e. time evolution of the density
   matrix rather than a pure state.
5. **Add Born-rule sampling** on top of the evolved states/density matrices.

The end state is a reproducible, tested, documented codebase in which the
ITensor implementation is the validated reference and Telum.jl is the
production path for new physics.

### Definition of done

- The paper's figures are regenerated from stored data and scripts, within an
  explicitly documented tolerance.
- Every numerical method has a dense/exact check for small systems and a
  scaling check for larger systems.
- The Telum.jl port passes the same test suite as the ITensor implementation.
- TDVP, tanTRG and Born sampling each have a scoped prototype, validation and
  a written recommendation: production, experimental, or rejected.
- No duplicate notes or duplicate production implementations are left behind.

---

## 2. Guiding principles

1. **Library first.** Before implementing anything, check ITensors.jl,
   ITensorMPS.jl, NDTensors.jl, the Julia standard library and packages already
   in `Project.toml`. Reuse `ITensorMPS.linsolve`, `apply`, `dmrg`, `tdvp`,
   `truncate`, `orthogonalize!` and related APIs. This is the rule in
   [AGENTS.md](AGENTS.md); it applies equally to Telum.jl.
2. **One canonical implementation per method.** A method lives in exactly one
   production file. ITensor and Telum versions may coexist only during the
   migration gate, and the older one is then archived in git history rather
   than kept as a second live path.
3. **One canonical note per topic.** No `linked_docs/`, generated bundles,
   `LINKED_DOCS.md`-style logs, or cloned Markdown files. Update the existing
   note in place.
4. **Physics before performance.** A faster step is irrelevant until it
   reproduces exact imaginary-time evolution on a small system and conserves
   the expected symmetries.
5. **Data is the deliverable.** Every figure must be reproducible from raw
   CSV/JSON plus a plotting script, a commit hash and a parameter file.
6. **HPC is a scale-out step, not a rewrite.** The workstation implementation
   is the oracle; HPC runs the same code with larger parameters and resource
   controls.

---

## 3. Current baseline (updated 2026-12-04)

| Area | State | Evidence |
|---|---|---|
| ITensor environment | Verified: ITensors 0.9.32, ITensorMPS 0.4.2, Julia 1.13.2 (LMU `kng`: 1.13.1) | [README.md](README.md) |
| Implicit trapezoid, Eq. (4) | Production (dense & QN); distributed shifted MPO `H_s` matches paper Fig. 1 at $n=4,8,16$ | [src/trapezoid.jl](src/trapezoid.jl), [docs/trapezoid.md](docs/trapezoid.md) |
| Heun, explicit predictor–corrector | Fig. 2 comparison arm; log-grid breakdown at $\Delta\tau_{\text{crit}} = 2/\Lambda$ verified up to $L=100$ | [src/heun.jl](src/heun.jl), [docs/heun.md](docs/heun.md), [docs/benchmarks.md](docs/benchmarks.md) |
| Spectral Gauss–Legendre step | Dense & $U(1)$ QN-conserving via zero-charge `Stage` index; `S_leg = V \ S` preconditioning, stiffness-guarded `init_guess`, `:quadrature`/`:modal`/Hairer–Wanner `:hw`/`:auto`/`:hw_auto` endpoints, and `eval_stage_mps`/`stage_mode_norms`/`stage_rel_residual` diagnostics (Tests A–E + B2/B3 verified) | [src/spectral.jl](src/spectral.jl), [docs/spectral.md](docs/spectral.md), [test/mps_bench/spectral_heisenberg.jl](test/mps_bench/spectral_heisenberg.jl) |
| Fig. 1 & Fig. 2 driver | Unified $\mathcal{O}(2^N)$-free MPS benchmark ($L=100, \tau_{\max}=1024, P=16$) with cached `v3` TDVP/spectral reference (`refs_cache_v3_n16.jls`), opt-in `ITE_SPECTRAL_INTERIOR` & `ITE_SPECTRAL_DIAG` | [test/fig/compare_heisenberg.jl](test/fig/compare_heisenberg.jl), [docs/benchmarks.md](docs/benchmarks.md) |
| DMRG checks | Verified against dense diagonalization | [test/README.md](test/README.md) |
| HPC paper-scale reproduction | Finalized: single-node EPYC 7352 Fig. 1 (`18438277`, `p6-hw-auto`: `299.58s`, peak `6.93e-4`, final `1.10e-4`) + canonical `v3` Fig. 2 (`18131483`, `th-cl-hua27`); prior ablations & diagnostics archived in `reports/` | [docs/benchmarks_paper_L100.md](docs/benchmarks_paper_L100.md), [cluster_results/](cluster_results/) |
| Telum.jl port | Not started; capability audit required | — |
| TDVP finite-step study | Not started | — |
| tanTRG density-matrix evolution | Not started | — |
| Born sampling | Not started | — |

Resolved gaps & active focus (`2026-12-04`):

- **Resolved (`S_leg` rank-1 stall, QN support, & `H_s` shifting)**: Legendre preconditioning (`S_leg = V \ S`), zero-charge `Stage` QN support, and distributed MPO shift `H_s` resolved early-time stagnation and QN `densitymatrix` cooling lag across all Fig. 1 & Fig. 2 arms (`v3` same-node benchmark in [docs/benchmarks_paper_L100.md](docs/benchmarks_paper_L100.md) §2.1–§3).
- **Finalized (`:hw_auto` same-node Fig. 1 & archived ablations)**: Final single-node Fig. 1 (`18438277`, `th-cl-rome05n1`) establishes `p6-hw-auto` (`299.58 s`, peak `6.93e-4`, final `1.10e-4`) as faster than `Trap n=4 sw=2` (`306.48 s`), `3.14×` faster than `Trap n=16` (`941.68 s`), and `1.18×` faster than `p6-modal` (`353.23 s`) with `2×–11×` lower error than Zima et al. Fig. 1 across $\tau \in [0.125, 512]$ ([docs/benchmarks_paper_L100.md](docs/benchmarks_paper_L100.md) §2.1–§2.2; archived ablations/diagnostics in [reports/paper-L100-phase1-ablations-2026-12-04.md](reports/paper-L100-phase1-ablations-2026-12-04.md)).

---

## 4. Work breakdown

### Phase 0 — Paper contract and plan freeze

**Goal:** turn the PDF into an unambiguous specification before scaling up.

Tasks:

- Build an equation map: every numbered equation used by the code, with the
  exact paper equation number and the corresponding code symbol.
- Build a parameter table: `N`, `τmax`, panel edges, `Δτ`, `p`, `cutoff`,
  `maxdim`, Krylov dimension, sweep count, shift/normalization policy.
- Identify precisely what the paper states versus what is reconstructed
  (especially the spectral collocation details and Fig. 1 settings).
- Digitise or transcribe the paper's reference curves into a machine-readable
  file for comparison; record the digitisation uncertainty.
- Fix acceptance tolerances per figure and per observable.

**Deliverable:** a paper-contract section appended to this plan or a single
canonical `docs/zima2026-contract.md`; no duplicate summaries.

**Gate:** every parameter used in Phase 1 has a paper citation or is marked
"assumption".

### Phase 1 — ITensor reproduction

**Goal:** reproduce the paper's results with ITensor, first on a workstation and
then at paper scale on HPC.

#### 1.1 Production hardening of the existing steppers

- Keep the trapezoid step as the reference integrator: shifted Hamiltonian,
  density-matrix RHS, delegated `linsolve`, QN support.
- Harden the spectral step: document the stage-MPO construction, `p = 1`
  equivalence, order-`2p` convergence, and the dense-only limitation.
- Resolve the `p = 6`, `N = 16` stage-solve bottleneck or document a practical
  `p` ceiling.
- Add a single test entry point that runs the dense checks, QN checks and
  short evolution checks.

**Acceptance:** all tests pass from a clean checkout; `p = 1` agrees with the
trapezoid step to solver tolerance; observed convergence order is consistent
with `2p` until truncation dominates.

#### 1.2 Fig. 1 reproduction

- Reproduce the TDVP, trapezoid and spectral curves for the paper's `N`,
  `τmax`, panel grid and truncation settings.
- Compare overlap error, energy, bond dimension and CPU time.
- Separate algorithmic error from truncation error by repeating selected runs
  at tighter `cutoff`/larger `maxdim`.
- Store raw data and the plotting script; the figure must be regenerable
  without rerunning the evolution.

**Acceptance:** the reproduced figure matches the paper within the tolerance
fixed in Phase 0; every discrepancy is explained by a documented parameter or
implementation difference.

#### 1.3 HPC scale-out

- Port the run driver to the target scheduler (SLURM or equivalent), with
  parameter files, deterministic seeds, checkpoint/restart and per-run logs.
- Measure memory and time versus `N`, bond dimension and panel count; use the
  measurements to size production jobs rather than guessing.
- Keep the workstation and HPC code identical; only parameters and resource
  requests differ.
- Archive raw data, logs and the exact Julia environment (`Manifest.toml`,
  commit hash).

**Acceptance:** a paper-scale run is reproducible from a documented command and
a parameter file; restarting from a checkpoint produces the same state within
solver tolerance.

#### 1.4 Reproduction gate

Tag the repository `zima2026-repro-v1`. From this point, the ITensor code is
frozen as the validated reference; bug fixes are allowed, new physics goes to
Telum.jl.

### Phase 2 — Telum.jl port

**Goal:** make Telum.jl the production runtime without changing the physics.

#### 2.1 Capability matrix

Audit Telum.jl against the features the project actually uses:

| Capability | Required for | Status |
|---|---|---|
| Index/arrow/QN or non-Abelian symmetry | all methods | to verify |
| MPS/MPO construction and canonical form | all methods | to verify |
| MPO–MPS application and MPS sums | RHS construction | to verify |
| Two-site DMRG-style sweep | trapezoid, spectral | to verify |
| Linear solve / GMRES or equivalent | trapezoid, spectral | to verify |
| SVD/QR, truncation, bond-dimension control | every step | to verify |
| Complex tensors and complex MPS | spectral diagonalisation, tanTRG | to verify |
| Checkpointing and threaded/parallel execution | HPC | to verify |

If a capability is missing, decide in this order: (a) use an existing Telum
API, (b) add the smallest upstream-compatible extension, (c) keep that one
method on ITensor temporarily. Do not fork a second tensor library.

#### 2.2 Translation layer and oracle tests

- Write a thin adapter that expresses the algorithm in library-neutral terms
  (apply MPO, solve `(a0 I + a1 H)x = b`, truncate, normalize).
- Reuse the ITensor test vectors as the oracle: same initial state, same
  Hamiltonian, same truncation, compare state, energy and overlap.
- Cross-check one full panel and one full Fig. 1 curve before porting the rest.

#### 2.3 Port order

1. Trapezoid step (smallest surface, already validated).
2. Spectral step (stage MPO, complex shifts, stage solve).
3. Fig. 1 driver and plotting path.
4. HPC driver.

**Acceptance:** Telum and ITensor agree to solver/truncation tolerance on the
full test suite; Telum performance is measured and documented; the Telum path
can run the paper-scale workflow.

#### 2.4 Cutover

- Make Telum.jl the default for new work.
- Keep ITensor only as a tagged reference and for the historical reproduction.
- Remove any temporary parallel production path; do not leave two live copies
  of the same method.

### Phase 3 — TDVP as a finite-step integrator for Eq. (3)

**Goal:** determine whether TDVP is a better finite-step integrator than the
implicit trapezoid/spectral schemes for the evolution equation used in the
paper.

Design notes (from the algorithmic interface audit):

- **Orthogonal paradigm on shared `Telum.jl` sweep infrastructure:** unlike
  implicit global rational steppers (discretize in $\tau$, then solve via
  alternating `linsolve`), TDVP projects the continuous ODE onto the MPS
  tangent space first and integrates via Lie–Trotter projector splitting. At
  the code level, 1-site/2-site TDVP reuses the exact same effective-Hamiltonian
  environments $(L_M, R_M)$ and canonical sweep loop built for Phase 2
  `linsolve`, swapping the local Krylov linear solve and $(L_b, R_b)$ RHS
  projection for a local Krylov exponential (`exponentiate`) plus backward
  1-site/0-site steps.
- **Log-grid stiffness ceiling vs. moderate-step efficiency:** backward
  projector-splitting updates $\exp(+\frac{\Delta\tau}{2}H_{\text{eff}}^{(1)})$
  trigger exponential stiffness blow-up once logarithmic panels exceed the
  inverse active tangent-space bandwidth (as confirmed by the $\Delta\tau = 8.0$
  breakdown in Fig. 2). Phase 3 therefore targets the quantitative crossover in
  $(\Delta\tau, \chi, \text{walltime})$ between implicit rational panels and
  substepped, adaptive, or CBE + 1-site TDVP in moderate-step regimes.

Tasks:

- Pin down Eq. (3) and the exact finite-step objective: imaginary-time TDVP,
  one-site vs two-site (and CBE + 1-site), projector splitting, step size and
  gauge.
- Implement or reuse a TDVP stepper in the Telum.jl runtime on top of the
  shared $(L_M, R_M)$ sweep engine; use `ITensorTDVP` only as a reference
  implementation during validation.
- Compare against trapezoid and spectral on:
  - overlap/energy error vs `Δτ`;
  - bond-dimension growth and truncation error;
  - wall time per unit imaginary time;
  - stability at large `Δτ` and near degeneracies.
- Test both a fixed step and an adaptive/error-controlled step if the library
  supports it.

**Deliverable:** a benchmark note and a recommendation: use TDVP as the
production integrator, use it only for selected regimes, or reject it.

**Gate:** the recommendation is supported by a dense/exact comparison and a
larger-`L` scaling run.

### Phase 4 — tanTRG: time evolution of the density matrix

**Goal:** extend the validated time-evolution machinery from pure states to
density matrices using tanTRG.

Design notes (from the algorithmic interface audit):

- **Half-inverse-temperature purification ($\hat\rho(\beta/2)$) for exact
  positivity:** truncating a bare MPDO $\hat\rho(\beta)$ via SVD—or stepping it
  with non-L-stable rational maps ($R_p(\infty) = (-1)^p$)—can introduce
  negative eigenvalues and corrupt Phase 5 Born probabilities. Vectorizing
  $\hat\rho(\beta/2) = e^{-\beta\hat H_s/2}$ on $\mathcal{H}_P \otimes
  \mathcal{H}_A$ ($d_{\text{eff}} = d^2$, $\tau = \beta/2$, active operator
  $\hat H_s \otimes \hat I_A$) guarantees Hermiticity and positivity
  $\hat\rho(\beta) = \hat\rho(\beta/2)^\dagger \hat\rho(\beta/2) \succeq 0$
  under arbitrary MPS truncation while halving the required evolution span.
- **Natural $SU(2)$-singlet initial state in `Telum.jl`:** whereas pure-state
  benchmarks must replace the $SU(2)$-breaking Néel state with a singlet dimer
  state, the infinite-temperature identity $|\hat I\rangle\!\rangle$ at
  $\beta = 0$ is natively a product of site-local $SU(2)$ singlets ($j = 0$,
  $\chi = 1$), aligning with `Telum.jl`'s global $S_{\text{tot}} = 0$ sector
  from the start while making non-Abelian multiplet compression essential
  against the $d \to d^2$ local scaling ($\chi^3 d^4$ / $\chi^2 d^6$).
- **Head-to-head solver comparison on one purified representation:** because
  $|\hat\rho(\beta/2)\rangle\!\rangle$ obeys the same linear imaginary-time ODE
  $\partial_\tau|\Phi(\tau)\rangle\!\rangle = -(\hat H_s \otimes \hat I_A)
  |\Phi(\tau)\rangle\!\rangle$, `Telum.jl` can benchmark tangent-space `tanTRG`
  (CBE + 1-site/2-site TDVP on logarithmic-to-linear $\beta$ schedules, Li et
  al., *PRL* **130**, 226502, 2023) directly against implicit log-grid
  trapezoid/spectral panels on the identical purified super-MPS.

Tasks:

- Specify the representation: MPDO, purification, or the tanTRG tangent-space
  representation; record the choice and its costs.
- Define the evolution equation, the finite-step scheme and the truncation
  strategy for the density matrix.
- Preserve trace, Hermiticity and positivity where the representation allows
  it; add explicit checks for each.
- Validate against exact density-matrix evolution for small `L` (Liouville
  space or purification).
- Compare cost and accuracy with pure-state evolution for observables that do
  not require the full density matrix, and compare tangent-space `tanTRG`
  stepping against implicit rational log-grid stepping on $|\hat\rho(\beta/2)\rangle\!\rangle$.
- Integrate with the Telum.jl runtime and the common test harness.

**Deliverable:** `src/tantrg.jl` (or the agreed canonical path), a test suite,
and a note documenting the representation, algorithm and limitations.

**Gate:** exact small-system check plus a trace/positivity audit; a clear answer
to "when is tanTRG preferable to pure-state ITE?".

### Phase 5 — Born sampling

**Goal:** sample measurement outcomes from the evolved state or density matrix
and quantify the statistical cost.

Tasks:

- Define the sampling target: computational-basis probabilities, local
  observables, or conditional trajectories.
- Implement exact sampling on small systems and MPS perfect sampling /
  conditional sampling on larger systems.
- For density matrices, specify the measurement model and whether sampling is
  from the purified state or from the mixed state directly.
- Validate the sampler against exact probabilities and check autocorrelation
  between samples.
- Measure the number of samples needed for a target observable error; separate
  sampling error from truncation error.
- Package the sampler as a reusable API with a deterministic seed.

**Deliverable:** `src/born.jl` (or agreed canonical path), tests and a short
user guide with examples.

**Gate:** exact distribution check on small `N`; a scaling statement for the
number of samples versus bond dimension and observable.

---

## 5. Verification strategy

Use a pyramid, not a single large benchmark:

1. **Unit checks:** tensor identities, index arrows, MPO construction, shift
   algebra, Gauss–Legendre nodes/weights, `p = 1` reduction.
2. **Dense/exact checks:** `N ≤ 12` exact diagonalisation; `N = 16` sparse
   Krylov reference; exact density-matrix evolution for tanTRG.
3. **Method checks:** convergence order in `Δτ` and `p`; `p = 1` equals
   trapezoid; QN vs dense agreement; trace/positivity for density matrices.
4. **Integration checks:** one panel, one figure curve, full Fig. 1.
5. **HPC checks:** restart reproducibility, resource scaling, deterministic
   output hashes where feasible.

Every benchmark reports the observable, the reference, the tolerance and the
wall time. A number without an error bar or a reference is not a result.

---

## 6. Data, documentation and repository contract

| Path | Role |
|---|---|
| `PROJECT.md` | this plan; the single project-level instruction |
| `000_Index_MOC.md` | the single map of notes; update it when a new canonical note is created |
| `AGENTS.md` | coding, layout, and folder/naming conventions (including library-first and Phase 2–5 reserved marks/paths) |
| `src/` | production code; one file per method (Phase 2 Telum migration staging in `src/telum/`) |
| `docs/` | formula-level notes; one note per method, benchmark records, and `telum_migration.md` |
| `test/mps_bench/` | correctness and convergence benchmarks (Phase 2 Telum benchmarks in `test/telum/`) |
| `test/fig/` | paper-figure drivers, raw data (`data/`), and consolidated plots (`figures/`) |
| `hpc/` | SLURM scripts and the cluster runbook |
| `env/` | cluster module and instantiate scripts (Phase 2 Telum environment in `env/telum/`) |
| `cluster_results/` | synchronized SLURM job outputs (CSVs, plots) for paper-scale ($L = 100$) runs |
| `reports/` | internal auditing, governance, and document migration records |
| `ref/` | reference/experimental code and investigations; never a second production path |

Rules:

- Follow the folder layout, task-mark tokens, and file naming rules in [`AGENTS.md`](AGENTS.md).
- No duplicate Markdown documents, generated document bundles or log files.
- A new note is allowed only if it covers a genuinely new topic; add it to
  `000_Index_MOC.md` and link it from the relevant note.
- Figures are generated from `test/fig/data/` or `cluster_results/`; do not commit only a PNG.
- Every production module has a docstring and a test entry point.
- Experimental code goes to `ref/` or a feature branch, not to `src/`.
- The benchmark result records live in `docs/benchmarks.md` (benchmark index),
  `docs/benchmarks_pilot_L16.md` ($L = 16$ workstation pilot), and
  `docs/benchmarks_paper_L100.md` ($L = 100$ paper scale); do not duplicate them in
  the test READMEs.

---

## 7. Compute and HPC plan

Execution follows a three-tier routing model documented in [`AGENTS.md`](AGENTS.md)
(calibrated by Apple M4 `16 GiB` vs. Colab High-RAM CPU EPYC 7B12 `50 GiB`
benchmarks):

- **Tier 1 — Local workstation (`Apple M4`, `16 GiB` RAM):** default for all
  `N <= 12` exact checks, single-shot `N = 16` pilots, and any CPU run fitting
  comfortably in `16 GiB` (~2.7x faster per run than Colab CPU, zero setup).
- **Tier 2 — Google Colab (`google-colab-cli`, no queue latency):**
  - **High-RAM CPU (`50 GiB`, `0.26 CU/hr`)**: intermediate-scale prototypes
    exceeding `16 GiB` RAM (dense spectral stage solves, Phase 4 `tanTRG`
    MPDO/purification runs), background/multi-session parameter sweeps, and an
    interactive **`x86_64-linux-gnu` + `MKL` sandbox for Phase 2 (`Telum.jl`)**
    capability audits (`Telum.jl` hard-depends on `MKL`/`HPTT_jll`, whereas the
    workstation is `aarch64-darwin`).
  - **CUDA GPU (`--gpu T4` verified at `1.15 CU/hr`)**: reserved exclusively for
    dense `ITensors`/`NDTensorsCUDAExt` workloads at large bond dimension
    ($\chi \gtrsim 300\text{--}500+$, e.g., high-$\chi$ `tanTRG` in Phase 4,
    long-range/2D-mapped MPOs, or batched Born-sampling contractions in Phase 5);
    not beneficial for small-$\chi$ 1D Heisenberg ($\chi \le 200$) or `Telum.jl`
    (`MKL` CPU-only).
- **Tier 3 — LMU `kng` HPC (`hpc/`):** paper-scale (`N = 100`) and multi-hour
  batch production:
  - **Scheduler:** SLURM-compatible job scripts with parameter files, stdout/
    stderr logs and a run manifest (commit, Julia version, `Manifest.toml`,
    thread/BLAS settings).
  - **Resources:** size jobs from measured memory/time curves; start with a
    single-node scaling study before requesting multi-node runs.
  - **Parallelism:** threads and BLAS first; distributed/MPI only if the library
    path supports it and the scaling study justifies it.
  - **Checkpointing:** state plus step index plus RNG state; restart must
    reproduce the same trajectory within solver tolerance.
  - **Storage:** raw CSV/JSON plus logs; compressed archives for large runs;
    plotting scripts read only the archived data.
  - **Cost control:** short pilot runs at the target `N` before full production;
    kill runs that exceed the memory/time envelope.

Exact target sizes and resource requests are fixed after the Phase 0 paper
audit and the first Phase 1.3 scaling measurement.

---

## 8. Milestones and gates

| Milestone | Depends on | Exit criterion |
|---|---|---|
| M0 Paper contract | — | equation/parameter map and tolerances agreed |
| M1 ITensor production | M0 | dense/QN/convergence tests pass from clean checkout |
| M2 Fig. 1 workstation | M1 | figure matches paper within tolerance |
| M3 HPC reproduction | M2 | paper-scale run reproducible and archived; tag `zima2026-repro-v1` |
| M4 Telum capability matrix | M1 | every required capability classified |
| M5 Telum trapezoid | M4 | parity with ITensor on full test suite |
| M6 Telum spectral + cutover | M5 | parity, performance and Fig. 1 rerun in Telum |
| M7 TDVP finite-step study | M6 | recommendation backed by dense and scaling checks |
| M8 tanTRG | M7 | exact small-system check and trace/positivity audit |
| M9 Born sampling | M8 | exact distribution check and sampling-cost statement |

Phases 3–5 are sequential in the plan because each builds on the previous
runtime and validation harness. The Telum capability audit (M4) can start in
parallel with M1–M3 because it is a read-only investigation.

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Paper defers spectral details | reproduction may not match exactly | mark reconstruction explicitly; digitise curves; test convergence order |
| ~~Spectral stage MPO is dense-only~~ | ~~cannot use QN at scale~~ | **Resolved (2026-11-16):** zero-charge `Stage` index and QN MPO identity channel (`src/spectral.jl`) |
| ~~`p = 6` stage solve stalls at `N = 16`~~ | ~~blocks high-order claims~~ | **Resolved (2026-11-11):** Legendre-basis preconditioning (`S_leg = V \ S`) + rank-2 Legendre–Euler initial guess (`src/spectral.jl`) |
| Telum.jl lacks a required primitive | port stalls | capability matrix first; smallest upstream extension; temporary ITensor fallback for one method only |
| TDVP finite step is unstable | wrong integrator choice | compare one-site/two-site/projector variants; error-controlled step; dense checks |
| tanTRG loses positivity | unphysical density matrix | purification or constrained representation; trace/positivity audits |
| Born sampling is statistically expensive | unusable for large systems | perfect sampling where possible; autocorrelation analysis; variance reduction |
| HPC memory/time overrun | wasted allocation | pilot scaling runs; checkpointing; strict resource envelopes |
| Duplicate implementations/notes | graph and maintenance clutter | single-entity rule; git tags instead of live copies |

---

## 10. Open decisions

These must be answered before the relevant gate; they are intentionally not
guessed in this plan.

1. Which paper figures/tables are in scope for "reproduce the figure", and what
   numerical tolerance counts as success?
2. What are the target `N`, `τmax`, panel count and bond dimension for the HPC
   reproduction?
3. Which HPC system/scheduler and allocation are available?
4. Which Telum.jl repository, version and licence should be pinned?
5. ~~What is the exact definition/numbering of Eq. (3) in the PDF, and should
   TDVP target the ODE or the integral form?~~ **Resolved (2026-11-03):**
   Eq. (3) is the integral form
   `ψ(τ_k) = ψ(τ_{k-1}) - H ∫ ψ(s) ds`; Eq. (2) is the differential form.
   The design choice — TDVP as a finite stepper for the ODE (2) or for the
   integral form (3) — remains open.
6. Which tanTRG variant and density-matrix representation are intended?
7. Which observables and precision targets define success for Born sampling?

Record the answers here or in the Phase 0 contract note; do not create a second
planning document.

---

## 11. Immediate next actions

1. Review consolidated Fig. 1/Fig. 2 plots and benchmark archive, commit updated docs/CSVs/plots, lock the Phase 1 ITensor reproduction gate (`M3`), and tag `zima2026-repro-v1`.
2. Execute the `Telum.jl` capability audit (`M4`, `docs/telum_migration.md`).
3. Begin the isolated `env/telum/` + `src/telum/` trapezoid port (`M5`) only after `M4` gap classification is complete.

### Documentation roadmap (non-binding)

The MOC is an index, not a plan.  If the vault grows, the only justified
additions are:

- `ref/zima2026_paper_map.md` — paper metadata, equation/figure map and
  backlinks to the method notes (reference, not production).
- ~~`ref/docs/0001-delegate-linsolve.md`~~ — delegation record already merged
  into [`ref/custom_linsolver.md`](ref/custom_linsolver.md) §11.

No top-level `Literature/`, `Concepts/` or `Decisions/` folders: the method
notes carry the concepts, and the reference material stays under `ref/`.
