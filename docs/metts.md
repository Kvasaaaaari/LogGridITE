# Minimally Entangled Typical Thermal States (METTS)

`src/metts.jl`, `src/grids.jl`, and `src/mcmc_stats.jl` implement a
solver-agnostic METTS engine on logarithmic imaginary-time grids, together with
the single-impurity Anderson model setup used for Fig. 3 and Appendix D of

> J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye,
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
> Logarithmic Grids*, arXiv:2606.02930.

This note is the formula-level reference for [`src/metts.jl`](../src/metts.jl),
[`src/grids.jl`](../src/grids.jl), and [`src/mcmc_stats.jl`](../src/mcmc_stats.jl).
It is organised as: thermal expectations and detailed balance (§1), collapse
bases and real-orthogonal rotations (§2), hybrid QN-Z / dense-X propagation and
dynamic spectral shifts (§3), the single-impurity Anderson model and dual star
geometries (§4), MCMC diagnostics and checkpointing (§5), implementation map
(§6), and verification status (§7).

**Source tags.**  Every formula and claim is tagged by provenance:

| tag | meaning |
|---|---|
| `[PAPER]` | stated in Zima et al. (arXiv:2606.02930), or White (2009) / Stoudenmire & White (2010) |
| `[RECON]` | our derivation, numerical guard, or architectural choice not stated in the paper |
| `[IMPL]` | current behaviour of this repository, anchored to `file:line` |
| `[UNVERIFIED]` | implemented and locally tested at small $N_B$, but full paper-scale run not yet archived |

---

## 1. Thermal expectations via METTS

For a Hamiltonian $\hat H$ and inverse temperature $\beta = 1/T$, insert an
orthonormal product-state basis $\{|i\rangle\}$ into the canonical or
grand-canonical thermal trace `[PAPER]`:

$$
Z = \operatorname{Tr}\!\left(e^{-\beta\hat H}\right)
  = \sum_i \langle i|e^{-\beta\hat H}|i\rangle
  = \sum_i P(i),
\qquad
P(i) = \bigl\|e^{-\beta\hat H/2}|i\rangle\bigr\|^2 .
\tag{1}
$$

Define the normalised METTS state associated with classical product state
$|i\rangle$:

$$
|\psi(i)\rangle = P(i)^{-1/2}\,e^{-\beta\hat H/2}|i\rangle .
\tag{2}
$$

Any observable $\hat O$ has thermal expectation value

$$
\langle \hat O\rangle_\beta
  = \frac{1}{Z}\operatorname{Tr}\!\left(e^{-\beta\hat H}\hat O\right)
  = \sum_i \frac{P(i)}{Z}\,\langle\psi(i)|\hat O|\psi(i)\rangle .
\tag{3}
$$

Generating a Markov chain of product states $i_0 \to i_1 \to \dots$ with
transition probability given by Born projective collapse of $|\psi(i)\rangle$
onto an orthonormal product basis $\{|j\rangle\}$,

$$
T(i \to j) = \bigl|\langle j|\psi(i)\rangle\bigr|^2
           = \frac{\bigl|\langle j|e^{-\beta\hat H/2}|i\rangle\bigr|^2}{P(i)},
\tag{4}
$$

satisfies detailed balance with respect to the stationary distribution
$\pi(i) = P(i)/Z$ because $\hat H$ is Hermitian:

$$
P(i)\,T(i \to j)
  = \bigl|\langle j|e^{-\beta\hat H/2}|i\rangle\bigr|^2
  = \bigl|\langle i|e^{-\beta\hat H/2}|j\rangle\bigr|^2
  = P(j)\,T(j \to i)
\qquad\text{[PAPER, White 2009]}.
\tag{5}
$$

Each METTS step therefore requires imaginary-time evolution only to
$\tau_{\max} = \beta / 2$ (rather than $\beta$), followed by observable
evaluation $\langle\psi(i)|\hat O|\psi(i)\rangle$ and one Born collapse.

---

## 2. Collapse bases and real-orthogonal rotations

### 2.1 Breaking Z-basis trapping

Collapsing exclusively in the computational ($Z$) basis leaves any operator
that commutes with $\hat H$ conserved along the chain: if $\hat H$ conserves
particle number or $S^z$, $Z$-only collapse traps the Markov chain inside a
single symmetry sector and fails to sample the grand-canonical ensemble.
Alternating or mixing rotated local product bases restores ergodicity across
symmetry sectors `[PAPER, Stoudenmire & White 2010]`.

### 2.2 Real-orthogonal local rotations

When $\hat H$ is real symmetric, complex local collapse rotations (such as
$Y$-basis or Haar $U(d)$ gates) promote the MPS to `ComplexF64`, roughly
quadrupling BLAS contraction cost.  To stay in real `Float64` arithmetic,
`src/metts.jl` restricts local rotations to real orthogonal matrices
$U_j \in O(d_j)$ `[RECON]`, `[IMPL]`:

- **Real Hadamard** (`real_hadamard_matrix(d)`, `src/metts.jl`): for $d=2$,
  $H_2 = \tfrac{1}{\sqrt{2}}\begin{pmatrix}1 & 1\\ 1 & -1\end{pmatrix}$; for
  $d=4$ (`Electron` sites), $H_4 = H_2 \otimes H_2$, satisfying $H_d^T H_d = I_d$
  and mapping computational basis states into equal-weight real superpositions
  across all local occupations (even and odd local fermion parity).
- **Random real orthogonal** (`real_random_orthogonal_matrix(rng, d)`,
  `src/metts.jl`): Mezzadri sign-corrected QR factorisation of an i.i.d.
  Gaussian matrix $G \in \mathbb{R}^{d\times d}$, drawing uniformly from the
  Haar measure on $O(d)$.

Three collapse schedules are implemented (`src/metts.jl`):

| Basis type | Behaviour |
|---|---|
| `AlternatingXZBasis(; z_first = true)` | Alternates pure $Z$-basis steps (odd or even) with full-chain real Hadamard $X$-basis steps `[PAPER, Stoudenmire & White 2010]`, `[IMPL]` |
| `WindowedXZBasis(core_sites; outer_rot_prob = 0.0, z_first = true)` | Alternates pure $Z$-basis steps with partial rotations that always rotate `core_sites` (near the Fermi level) and independently rotate outer bath sites with probability `outer_rot_prob`, reducing bond-dimension spikes from high-$|\varepsilon_j|$ bath modes while keeping grand-canonical ergodicity `[RECON]`, `[IMPL]` |
| `RandomOrthogonalBasis()` | Draws independent Haar $O(d_j)$ rotations per site on every step `[RECON]`, `[IMPL]` |

### 2.3 Conditional Born sampling

Given a normalised state $|\psi\rangle$ and forward local gates
$U = \bigotimes_{j=1}^L U_j$, collapse computes
$|\psi_{\mathrm{rot}}\rangle = U|\psi\rangle$, orthogonalises to site 1, and
draws a classical configuration $s = (s_1,\dots,s_L)$ sequentially from the
exact conditional distribution

$$
p(s_1,\dots,s_L) = \prod_{j=1}^L p(s_j \mid s_1,\dots,s_{j-1})
$$

in $\mathcal{O}(L\chi^2 d)$ time via `ITensorMPS.sample!(rng, ψ_rot)`
(`collapse_metts!`, `src/metts.jl`), then maps the collapsed product state back
to the original basis via $|\phi\rangle = U^T|s\rangle$ `[IMPL]`.

---

## 3. Hybrid QN-Z / dense-X propagation and dynamic spectral shifts

### 3.1 Hybrid symmetry dispatch

Because `AlternatingXZBasis` and `WindowedXZBasis` alternate pure $Z$-basis
product states with rotated product states, `evolve_metts` dispatches each step
according to `hasqns(ϕ)` (`src/metts.jl`) `[RECON]`, `[IMPL]`:

- **Pure $Z$-basis steps:** `collapse_metts!` constructs $|\phi\rangle$ on
  `prob.sites_qn` (when `prob.H_qn !== nothing`) and evolves with the
  block-sparse QN-conserving shifted MPO `prob.H_qn`.  Abelian quantum numbers
  are conserved exactly within the sector of $|\phi\rangle$ while exploiting
  block-sparse tensor contractions.
- **Rotated ($X$ / partial / $O(d)$) steps:** `collapse_metts!` strips QNs to
  `prob.sites_dense`, applies real orthogonal rotations, samples, and evolves
  with the real `Float64` dense MPO `prob.H_dense`, allowing the chain to cross
  all grand-canonical particle-number and total-fermion-parity sectors.

**Separate bond caps (METTS-A, 2026-12-21).**  `TrapezoidPropagator` and
`SpectralPropagator` take `maxdim` for dense steps and `maxdim_qn` for QN-Z
steps (`nothing` = `maxdim`; driver env `ITE_MAXDIM_QN`, unset → `ITE_MAXDIM`).
The cap of a step covers its whole trapezoid substep: the right-hand side
(`apply`, `+`/`truncate`) and `linsolve`.  With `maxdim_qn` unset the chain
CSV values are bit-identical to `main` at `7c2e49d` (`test/runtests.jl`,
"METTS-A").  The aggregate reports the saturation rate per basis
(`maxdim_sat_rate_qn` against `maxdim_qn`, `maxdim_sat_rate_dense` against
`maxdim`) besides the pooled `maxdim_sat_rate`.

**Discarded weight.**  Each chain CSV row carries `truncerr_sum` and
`truncerr_max`: sum and maximum, over the bonds × sweeps of every `linsolve`
call of the step's accepted trapezoid substeps, of the per-bond discarded
weight `spec.truncerr` that ITensors reports for the two-site SVD (relative to
the norm of the two-site tensor; read by
`SolverDiagnostics.TruncationObserver`, no numerical effect).  It contains the
truncation from both `cutoff` and the cap, so it is at most `cutoff` per bond
when no bond reaches the cap.  **Not included:** the truncations of the
right-hand side (`apply(H, ψ; alg = "densitymatrix")` and the `+`/`truncate`
compression in `trapezoid_rhs`, which do not return a spectrum), and substeps
rejected by the QN bisection guard.  `SpectralPropagator` records `NaN`.

### 3.2 Fixed-$\tau_1$ logarithmic panel grid

Unlike the Heisenberg Figs. 1–2 grid (`panel_edges(τmax, P)` with fixed panel
count $P$), Appendix D of Zima et al. fixes the ultraviolet first panel
$[0, \tau_1]$ (default $\tau_1 = 0.01$) and doubles panel widths until
$\tau_{\max} = \beta / 2$ (`panel_edges_by_tau1`, `src/grids.jl`) `[PAPER, App. D]`, `[IMPL]`:

$$
\tau_0 = 0,\quad \tau_1,\quad 2\tau_1,\quad 4\tau_1,\quad \dots,\quad
\tau_{P-1} < \frac{\beta}{2},\quad \tau_P = \frac{\beta}{2} .
\tag{6}
$$

Optional sliver merging (`min_last_ratio > 0`) folds an unusually narrow final
panel into the preceding panel.  For `TrapezoidPropagator`, each panel is
subdivided into $n$ uniform substeps (`panel_grid_by_tau1`); for
`SpectralPropagator`, each panel of width $h_j = \tau_j - \tau_{j-1}$ is solved
as a single $p$-stage collocation step (`panel_widths_by_tau1`, with optional
`qn_substeps` subdivision on QN steps) `[IMPL]`.

### 3.3 Dynamic spectral shift and pole-crossing guards

Both `prob.H_qn` and `prob.H_dense` are pre-shifted by the global ground-state
energy $E_0$ so that $\hat H_s = \hat H - E_0\hat I \succeq 0$.  An individual
METTS trajectory starting from an excited product state $|\phi\rangle$ in a
conserved sector with sector minimum $E_{\min}(\mathrm{sector}) > E_0$ still
satisfies $\langle\psi|\hat H_s|\psi\rangle > 0$ at large $\tau$.  Without an
additional dynamic shift $\delta s$, large panels suffer either:

- slow convergence / $\mathcal{O}(1/z)$ algebraic stalling of Radau IIA
  collocation on excited QN sectors when $h(E_{\min}(\mathrm{sector}) - E_0) \gg 1$, or
- poor scaling of the implicit linear system rhs when $\delta s$ is left fixed
  at $E_0$.

Let $E_{\mathrm{before}} = \langle\psi|\hat H_s|\psi\rangle$ before a substep
of width $\Delta\tau$ (Trapezoid, $c = \Delta\tau/2$) or $h$ (Spectral,
$c = h/2$).  The linear operator $(\hat I + c(\hat H_s - \delta s\,\hat I))$
(Trapezoid) or $(I_p \otimes \hat I + c\,\tilde S \otimes (\hat H_s - \delta s\,\hat I))$
(Spectral, with eigenvalues $\mu_k$ of $\tilde S$) develops a pole whenever
$\lambda - \delta s \le -1/c$ (Trapezoid) or
$\operatorname{Re}(1 + c\mu_k(\lambda - \delta s)) \le 0$ (Spectral).  The
engine handles the two regimes separately (`_trapezoid_substep`,
`_spectral_substep`, `src/metts.jl`) `[RECON]`, `[IMPL]`:

1. **Dense trajectories ($E_0 = 0$ is live in the Hilbert space):** cap the
   dynamic shift so the worst-case $\lambda = 0$ mode remains strictly positive
   definite with margin $1 - \eta_{\mathrm{safe}}$ (`safe_shift_eta = 0.6`):
   $$
   \delta s_{\mathrm{trap}} = \operatorname{clamp}\!\left(E_{\mathrm{before}},\,0,\,\frac{\eta_{\mathrm{safe}}}{c}\right),
   \qquad
   \delta s_{\mathrm{spec}} = \operatorname{clamp}\!\left(E_{\mathrm{before}},\,0,\,\frac{\eta_{\mathrm{safe}}}{c\max_k\operatorname{Re}\mu_k}\right),
   \tag{7}
   $$
   and enforce `check_hpd_shift = true` inside `trapezoid_step` /
   `spectral_step`.
2. **QN-protected $Z$-basis trajectories:** because all eigenstates below
   $E_{\min}(\mathrm{sector})$ are absent from the block, set
   $\delta s = \max(0, E_{\mathrm{before}})$ (keeping $|R(E_{\min})| \ge 1$ so
   trapezoid's non-L-stable $|R(\infty)| = 1$ tail cannot amplify excited modes
   relative to $E_{\min}(\mathrm{sector})$) and apply a post-step **dual pole
   guard** as a cheap early bisection trigger: a substep is bisected
   recursively up to depth 2 (`dt / 2` or `h / 2`, capped at 32 bisections per
   METTS step) whenever **either** (i) energy non-monotonicity
   $E_{\mathrm{after}} > E_{\mathrm{before}} + 10^{-3}$ occurs, **or** (ii) the
   per-substep pole-proximity **lower bound**
   $c_{\mathrm{eff}}\max(0, \delta s - E_{\mathrm{after}}) > \eta_{\mathrm{safe}}$
   triggers.  Because $E_{\mathrm{after}} \ge E_{\mathrm{fin}} \ge
   E_{\min}(\mathrm{sector})$, this per-substep check is strictly a **lower
   bound** on true pole proximity $c_{\mathrm{eff}}(\delta s -
   E_{\min}(\mathrm{sector}))$, **not** a proof of pole safety: high-energy
   `hot_random` `step = 1` trajectories can still pass the per-substep check
   while logging retrospective `max_qn_shift_ratio` $> 1$.  If an energy
   overshoot ($> 10^{-3}$) or a depth-2 crossing
   $c_{\mathrm{eff}}(\delta s - E_{\mathrm{after}}) \ge 1$ persists, or the
   bisection budget is exhausted, the step fails loudly with an error; because
   checkpoint resume replays the saved RNG stream, recovering a chain that
   trips this guard requires re-running with smaller `tau1`, finer `n` /
   `qn_substeps`, or `ITE_QN_DYNAMIC_SHIFT=0`.  Each `evolve_metts` call
   records `qn_bisections` and `max_qn_shift_ratio`
   ($\max c_{\mathrm{eff}}\max(0,\delta s - E_{\mathrm{fin}})$, likewise a
   lower bound on $c_{\mathrm{eff}}(\delta s - E_{\min}(\mathrm{sector}))$).
   Hot-seed `step = 1` straddling is accepted as a burn-in transient, while
   stationary pole safety is audited by `run_stage_aggregate` (**R-22**), which
   flags any post-burn-in (`step > burn_in`) step with
   `max_qn_shift_ratio > safe_shift_eta` (recording `post_bi_max_qn_srat`,
   `post_bi_qn_srat_violations`, and `qn_pole_gate` in `metts_summary.csv`,
   printing an explicit `FAIL` line, and exiting non-zero).

---

## 4. Single-impurity Anderson model and dual star geometries

### 4.1 Hamiltonian and bath discretisation

The particle-hole symmetric single-impurity Anderson model at half-filling
($\varepsilon_d = -U/2$) is `[PAPER, Sec. III & App. D]`

$$
\hat H = \varepsilon_d\,(n_{d\uparrow} + n_{d\downarrow})
       + U\,n_{d\uparrow}n_{d\downarrow}
       + \sum_{j=1}^{N_B}\sum_{\sigma\in\{\uparrow,\downarrow\}}
         \varepsilon_j\,c_{j\sigma}^\dagger c_{j\sigma}
       + \sum_{j=1}^{N_B}\sum_{\sigma\in\{\uparrow,\downarrow\}}
         V_j\,\bigl(d_\sigma^\dagger c_{j\sigma} + c_{j\sigma}^\dagger d_\sigma\bigr) .
\tag{8}
$$

The semi-circular bath spectral density is discretised offline via `adapol`
([`test/mps_bench/generate_adapol_bath.py`](../test/mps_bench/generate_adapol_bath.py))
at $\beta = 1024$ and tolerance $10^{-6}$ into $N_B = 29$ poles frozen in
[`test/mps_bench/bath_semicircular_b1024_tol1e-6.csv`](../test/mps_bench/bath_semicircular_b1024_tol1e-6.csv)
($\sum_{j=1}^{29} V_j^2 = 1$, central zero-energy pole $\varepsilon_{15} = 0$)
`[PAPER, App. D]`, `[IMPL]`.

An exact upper bound on the full many-body spectral width $\Lambda = E_{\max} - E_0$
is computed in $\mathcal{O}(N_B^3)$ time from the $(N_B+1)\times(N_B+1)$
single-particle hopping matrix $h^{(1)}$ (`anderson_spectral_width_bound`,
`test/mps_bench/anderson_common.jl`) `[RECON]`, `[IMPL]`:

$$
E_{\max} \le 2\sum_{\omega_\alpha > 0} \omega_\alpha
           + \max\bigl(0,\;\varepsilon_d,\;2\varepsilon_d + U\bigr),
\qquad
\Lambda \le E_{\max} - E_0 .
\tag{9}
$$

### 4.2 Dual star-geometry representations

[`test/mps_bench/anderson_common.jl`](../test/mps_bench/anderson_common.jl)
implements two exact star-geometry MPS mappings of Eq. (8) `[RECON]`, `[IMPL]`:

| Property | `:two_branch_fermion` (default) | `:electron` (`[PAPER, App. D]` oracle) |
|---|---|---|
| Site ordering | $\text{bath}_\uparrow\,(|\varepsilon|\downarrow) \mid d_\uparrow \mid d_\downarrow \mid \text{bath}_\downarrow\,(|\varepsilon|\uparrow)$ | $\varepsilon < 0\,(\uparrow) \mid d \mid \varepsilon = 0 \mid \varepsilon > 0\,(\uparrow)$ |
| Site type & count | `Fermion`, $L = 2(N_B + 1)$ ($60$ for $N_B = 29$), $d = 2$ | `Electron`, $L = N_B + 1$ ($30$ for $N_B = 29$), $d = 4$ |
| MPO bond dimension $D_H$ | $D_H = 4$ (center $d_\uparrow\text{–}d_\downarrow$ bond $D_H = 3$) | $D_H = 6$ |
| QNs on $Z$-steps | Separate $U(1)_{N_\uparrow} \times U(1)_{N_\downarrow}$ (`NfUp`, `NfDn`) | $U(1)_N \times U(1)_{S^z}$ (`Nf`, `Sz`) |

### 4.3 Double occupancy and Pomeranchuk diagnostic

The primary thermal observable in Zima et al. Fig. 3 is the impurity double
occupancy

$$
D(T) = \langle n_{d\uparrow}\,n_{d\downarrow} \rangle_\beta
\tag{10}
$$

and its relative suppression $1 - D(T)/D(0)$ (where $D(0) = \langle\psi_0|n_{d\uparrow}n_{d\downarrow}|\psi_0\rangle$
is obtained from the DMRG ground state) `[PAPER, Fig. 3]`, `[IMPL]`.

---

## 5. MCMC statistical diagnostics and checkpointing

[`src/mcmc_stats.jl`](../src/mcmc_stats.jl) provides standard Markov-chain error
estimation without external statistics packages `[IMPL]`:

- **Madras–Sokal integrated autocorrelation time** (`autocorrelation_time`):
  uses the convention
  $$
  \tau_{\mathrm{int}} = \frac{1}{2} + \sum_{t=1}^{W} \rho(t),
  \qquad
  N_{\mathrm{eff}} = \frac{N}{2\tau_{\mathrm{int}}},
  \qquad
  \mathrm{SE} = \frac{\hat\sigma}{\sqrt{N_{\mathrm{eff}}}},
  \tag{11}
  $$
  stopping at the smallest lag $W \ge c_{\mathrm{window}}\tau_{\mathrm{int}}(W)$
  ($c_{\mathrm{window}} = 5.0$), so i.i.d. white noise satisfies
  $\tau_{\mathrm{int}} = 0.5$ and $N_{\mathrm{eff}} = N$.
- **Power-of-2 blocking** (`binning_analysis`): computes block-mean standard
  errors for block sizes $b = 1, 2, 4, \dots$ down to `min_bins`.
- **Gelman–Rubin split-$\hat R$** (`split_rhat`): splits each post-burn-in chain
  in half and computes $\hat R = \sqrt{\widehat{\mathrm{var}}^+ / W}$ across all
  $2C$ half-chains to detect metastability or sector trapping.
- **Multi-chain aggregation** (`aggregate_chains`): computes inter-chain
  standard error across $C$ independent chains and 95% confidence intervals with
  exact Student-$t$ quantiles (`student_t_975`, tabulated for $\mathrm{df}\le 30$,
  4-term Cornish–Fisher expansion for $\mathrm{df} > 30$).
- **Resumable checkpointing and dynamic walltime guard** (`run_metts_chain`,
  `src/metts.jl`): writes append-only per-chain CSV rows (including
  `qn_bisections`, `max_qn_shift_ratio`, `truncerr_sum` and `truncerr_max`;
  older 10-column CSVs still parse, with `NaN` weights) and atomic `.jls` checkpoints
  (state + RNG + step counter); on resume after a premature kill, trailing
  CSV rows beyond the last committed checkpoint step (including
  partial/corrupt lines) are scrubbed via atomic rewrite before continuing.
  When driven by `SLURM_JOB_END_TIME`, the chain exits cleanly once elapsed
  time reaches `walltime_limit_s - max(walltime_margin_s, 2 * max_step_s)`.

---

## 6. Implementation map

| Component | File | Key symbols |
|---|---|---|
| Logarithmic panel grids | [`src/grids.jl`](../src/grids.jl) | `panel_edges`, `panel_grid`, `panel_edges_by_tau1`, `panel_widths_by_tau1`, `panel_grid_by_tau1` |
| METTS engine | [`src/metts.jl`](../src/metts.jl) | `METTSProblem`, `TrapezoidPropagator`, `SpectralPropagator`, `AlternatingXZBasis`, `WindowedXZBasis`, `RandomOrthogonalBasis`, `collapse_metts!`, `evolve_metts`, `run_metts_chain` |
| MCMC statistics | [`src/mcmc_stats.jl`](../src/mcmc_stats.jl) | `autocorrelation_time`, `binning_analysis`, `split_rhat`, `student_t_975`, `aggregate_chains` |
| Anderson model helpers | [`test/mps_bench/anderson_common.jl`](../test/mps_bench/anderson_common.jl) | `load_anderson_bath`, `anderson_mpo`, `anderson_spectral_width_bound`, `anderson_exact_thermal`, `build_anderson_metts_problem` |
| Production / cluster driver | [`scripts/run_anderson_metts.jl`](../scripts/run_anderson_metts.jl) | 3-stage `prep` / `metts` / `aggregate` driver (`hpc/anderson_metts.sbatch`) |
| Fig. 3 plotting script | [`scripts/plot_anderson_metts.py`](../scripts/plot_anderson_metts.py) | Reproduces [`test/fig/figures/fig3_anderson_metts_NB29_U8.png`](../test/fig/figures/fig3_anderson_metts_NB29_U8.png) (`.pdf`) directly from archived CSVs |

---

## 7. Verification status

Small-system and unit checks live in [`test/runtests.jl`](../test/runtests.jl),
[`test/mps_bench/metts_heisenberg.jl`](../test/mps_bench/metts_heisenberg.jl),
and [`test/mps_bench/metts_ed_anderson.jl`](../test/mps_bench/metts_ed_anderson.jl)
(summaries belong in [`test/mps_bench/README.md`](../test/mps_bench/README.md)):

| Claim | Check | Status |
|---|---|---|
| `panel_edges_by_tau1` & `panel_grid_by_tau1` sum to $\tau_{\max}$; sliver merge and pole guards reject invalid inputs | `test/runtests.jl` ("Logarithmic grids & pole guards") | **VERIFIED** |
| Madras–Sokal $\tau_{\mathrm{int}}$ on i.i.d. ($\approx 0.5$) and AR(1) ($\phi=0.6$, exact $2.0$); split-$\hat R$ separates mixed vs. trapped chains; Student-$t$ quantiles | `test/runtests.jl` ("MCMC statistical diagnostics") | **VERIFIED** |
| Real Hadamard & Haar $O(d)$ rotations stay `Float64` and orthogonal ($< 10^{-14}$) | `test/runtests.jl` ("Anderson dual-geometry & METTS engine") | **VERIFIED** |
| Dual geometry (`:two_branch_fermion` vs. `:electron`) matches exact block-diagonal $(N, S_z)$ ED (`E0`, `D0`, `D_gc`, `D_parity_gs`, `D_canonical` at $N_B = 3, 4$, cross-checked to $< 10^{-9}$ against NumPy ED in [`reports/review-m3b-2026-12-12.md`](../reports/review-m3b-2026-12-12.md) §2) and preserves excited $Z$-sector flux & energy at $\beta = 1024$ ($N_B = 3$) and $\beta = 256$ ($N_B = 5$) | `test/runtests.jl`, `test/mps_bench/metts_ed_anderson.jl` | **VERIFIED** |
| Atomic `.jls` checkpoint/resume, corrupt-tail CSV scrubbing, dynamic walltime guard, `METTSProblem` site-basis order validation, and QN dynamic-shift dual pole guard (bisection, depth-2 error, and budget exhaustion in both `_trapezoid_substep` and `_spectral_substep`) | `test/runtests.jl` | **VERIFIED** |
| METTS-A: `maxdim_qn` unset reproduces `main` chain values; `maxdim_qn` changes only QN-Z steps; discarded weight 0 without truncation (`cutoff = 0`), `<= cutoff` per bond below the cap, `> 0` at a forced small `maxdim_qn`, unchanged by `diagnostics = true`; new chain/summary CSV columns and per-basis saturation ($N_B = 3$) | `test/runtests.jl` | **VERIFIED** |
| METTS-B: `ref/probe_zx_arms.jl` production arms reproduce the next two steps of an uninterrupted chain (bit for bit from a Z checkpoint in both bases; from an X checkpoint the rebound dense X state agrees to relative `1e-9`, rounding from the fresh site indices), arm plumbing, refined arms change the state, `qn_shift_rule = :clamped` takes effect, CSV header ($N_B = 3$) | `test/runtests.jl` | **VERIFIED** |
| Paper-scale $N_B = 29$ Anderson METTS campaign on LMU `kng` reproducing Zima et al. Fig. 3 | `hpc/anderson_metts.sbatch`, §7.1–§7.7 below | **PARTIAL** ($\beta = 32$ archived in §7.1; clean-provenance $\beta = 128$ in §7.2 and $\beta \in \{2, 8\}$ in §7.3; 5-point curve in [`fig3_anderson_metts_NB29_U8.png`](../test/fig/figures/fig3_anderson_metts_NB29_U8.png); $\beta = 128$ post-collapse $X$-state `maxdim` and $\beta = 256$ gate probes archived in §7.4; $\beta = 256$ production in §7.5, Z/X arm probe in §7.6, $\beta = 256$ time-step and solver checks in §7.7; [`STATUS.md`](../STATUS.md) M3b) |

### 7.1 Archived $N_B = 29, U = 8, \beta = 32$ `kng` campaign (`18658232–18658234`)

First paper-scale Anderson METTS reference run archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b32/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b32/)
(`metts_summary.csv`, `compare_geometry_stepper_U8_b32.csv`, `chains/chain_*.csv`,
`manifest*.txt`).  **Provenance caveat (R-10):** submitted from a `kng` checkout
at `commit = 42bb0335` with `dirty = 13` (rsync overlay prior to `7039818`).

**Setup:** `:two_branch_fermion` ($L = 60$, $D_H = 4$), frozen 29-pole
`adapol` semi-circular bath ($\sum V_j^2 = 1$, $\Gamma_0 = 2$), $U = 8$,
$\varepsilon_d = -4$, $\beta = 32$ ($\tau_{\max} = 16$), `TrapezoidPropagator`
($\tau_1 = 0.01$, $n = 4$, `nsweeps = 1`, `maxdim = 200`, `cutoff = 1e-11`,
`gmres_tol = 1e-6`), `AlternatingXZBasis`, `hybrid_qn = true`, 32 independent
1-core chains (16 `cold_dmrg` + 16 `hot_random`, target 100 steps/chain,
`burn_in = 15`).

**Physics and MCMC summary (`18658232` prep, `18658233_[1-32]` array, `18658234` aggregate):**

| Quantity | Value | Diagnostic / baseline |
|---|---|---|
| DMRG ground state (`14` sweeps, `210.7 s`, `th-cl-hua17`) | $E_0 = -9.607323714043$, $D(0) = 5.936254\times 10^{-2}$ | $\operatorname{var}(H) = 3.965\times 10^{-6}$, $\chi_{\mathrm{gs}} = 200$; `:electron` DMRG gives $D(0) = 5.936131\times 10^{-2}$ ($\Delta = 1.23\times 10^{-6}$); sweep-14 $E_0$ drop is $4.48\times 10^{-5}$ (14-sweep geometric-tail estimate $\approx -2.2\times 10^{-4}$ was later found low by $\approx 1.7\times$ in §7.2; default `ITE_DMRG_NSWEEPS` raised to 24 for future runs) |
| Thermal double occupancy $D(\beta=32)$ | `5.873970e-2 ± 3.502e-5` (95% CI, `N = 2696`) | 1σ inter-chain SE `1.717e-5` vs. pooled SE `1.715e-5` vs. blocking ($b = 4, 8$) `1.72e-5` |
| Pomeranchuk suppression $1 - D(T)/D(0)$ | **`1.0492% ± 0.0590%`** (`1.0492e-2 ± 5.899e-4`) | ~36σ above zero (MCMC statistical CI only; the `1.23e-6` two-branch vs. electron agreement checks dual-geometry consistency rather than DMRG convergence. Follow-up 24-sweep DMRG in §7.2, job `18662807`, shifts $D(0)$ by `-8.57e-7` to `5.9361685e-2`, moving $1 - D(\beta=32)/D(0)$ from `1.0492%` to `1.0478%`, i.e., `-0.00143%` = `0.049σ`, `41×` smaller than the 95% CI) |
| Thermal excitation energy $\langle H\rangle_{\beta=32} - E_0$ | `0.15090 ± 0.00150` (95% CI) | Referenced to 14-sweep $E_0$ (biased low by $\ge 2.32\times 10^{-4}$ measured over sweeps 15–24 in §7.2, $\approx 3.7\times 10^{-4}$ extrapolated, still well inside CI); free $U = 0$ thermal energy $2\sum_{k=1}^{30} |\omega_k|/(e^{\beta|\omega_k|}+1)$ is `0.15182`, where $\omega_k$ are the eigenvalues of the $30\times 30$ single-particle impurity+bath Hamiltonian ($\varepsilon_d = 0$ plus $\varepsilon_j, V_j$ from `bath_semicircular_b1024_tol1e-6.csv`) |
| Mixing and stationarity | `split-R̂(D) = 1.00415`, `split-R̂(E_rel) = 1.00405`, $\tau_{\mathrm{int}} = 0.615$ (max `1.349`), $N_{\mathrm{eff}} = 2332.6$ (`86.5%`) | From committed `chains/*.csv`: ACF $\rho(1) = +0.129$, $\rho(2) = +0.024$, $\rho(3) = -0.002$; blocking SE ($b=4, 8$) `1.72e-5`; odd (`cold_dmrg`) vs. even (`hot_random`) chains agree within `0.06σ` for all `burn_in >= 2` |
| Alternating $Z \leftrightarrow X$ systematic check (`32` paired chains) | `D_Z = 5.87194e-2 ± 2.97e-5` (`0.00%` sat, max $\chi = 140$) vs. `D_X = 5.87592e-2 ± 1.28e-5` (`75.15%` sat at $\chi = 200$) | Paired $\Delta D(Z - X) = -3.98\times 10^{-5} \pm 2.99\times 10^{-5}$ (`-1.33σ`), $\Delta E(Z - X) = +2.47\times 10^{-3} \pm 1.51\times 10^{-3}$ (`+1.64σ`): no `maxdim = 200` bias detected at $\beta = 32$ (95% bound $\lesssim 1.0\times 10^{-4}$); check `maxdim ∈ {200, 300, 400}` before $\beta \in \{128, 256\}$ |
| Walltime, RSS and wall-limit behavior | `100.42 core-h` evolution (`85.0%` `Dense-X`, `15.0%` `QN-Z`, from `chains/*.csv`); from local SLURM logs/`sacct`: `PeakRSS = 1830.5–2227.6 MiB` (`1.79–2.18 GiB`), uncontended Rome `2.86 h`/100 steps vs. Broadwell `hua*` `3.84 h` (`1.34×`) | 4 chains (`1, 2, 5, 30`: `90–98/100` steps in `chains/*.csv`) exited cleanly via `SLURM_JOB_END_TIME` at `wall_limit = 13459–13501 s` (from local SLURM logs) with zero SLURM kills, confirming `SLURM_JOB_END_TIME` is exported on `kng` |

**Same-node geometry & stepper comparison (`18658232`, `th-cl-hua17`, TTFX-stripped, $\beta = 32$, `compare_geometry_stepper_U8_b32.csv`):**

| Geometry | Stepper | Init | Wall time | $\chi_{\mathrm{state}} / \chi_{\mathrm{stage}}$ | $E_{\mathrm{rel}}$ | $D$ |
|---|---|---|---|---|---|---|
| `two_branch_fermion` | `trapezoid_n4_sw1` | `qn_z_cold` | `46.41 s` | `78 / 78` | `3.6201e-2` | `5.98435e-2` |
| `two_branch_fermion` | `radau_p3_sw2` | `qn_z_cold` | `62.60 s` | `88 / 111` | `3.6339e-2` | `5.98572e-2` |
| `two_branch_fermion` | `trapezoid_n4_sw1` | `dense_x_hot` | **`245.64 s`** | `200 / 200` | `1.4923e-1` | `5.90959e-2` |
| `two_branch_fermion` | `radau_p3_sw2` | `dense_x_hot` | `307.29 s` | `200 / 200` | `1.5335e-1` | `5.90901e-2` |
| `electron` | `trapezoid_n4_sw1` | `qn_z_cold` | `77.26 s` | `182 / 182` | `2.7619e-2` | `5.77156e-2` |
| `electron` | `radau_p3_sw2` | `qn_z_cold` | `130.67 s` | `182 / 200` | `2.7631e-2` | `5.77079e-2` |
| `electron` | `trapezoid_n4_sw1` | `dense_x_hot` | `2025.48 s` | `200 / 200` | `1.6267e-1` | `5.85060e-2` |
| `electron` | `radau_p3_sw2` | `dense_x_hot` | `1616.67 s` | `200 / 200` | `1.6881e-1` | `5.84531e-2` |

On the same node, `two_branch_fermion + trapezoid_n4_sw1` runs **`8.25×`**
faster than `electron + trapezoid_n4_sw1` on `dense_x_hot` (`245.64 s` vs.
`2025.48 s`), cuts `qn_z_cold` bond dimension by **`2.33×`** (`78` vs. `182`),
and beats `two_branch_fermion + radau_p3_sw2` by `1.25×` while agreeing on $D$
to `5.8e-6` (`9.9e-5` relative).

---

### 7.2 Archived $N_B = 29, U = 8, \beta = 128$ `kng` campaign (`18662807`, `18670813–18670814`)

Clean-provenance paper-scale campaign archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/)
(`metts_summary.csv`, `probe_maxdim_U8_b128.csv`, `chains/chain_0001.csv`–`chain_0064.csv`,
`manifest*.txt`).  All three stages ran with **`dirty = 0`** and
`precompile_auto = 0`: `prep` (`18662807`, `th-cl-rome01n2`, `commit = 7c12881`,
`sacct` `01:21:49`, closing R-18), `metts` (`18670813_[1-64]`, `commit = 86ef638`,
64 independent 1-core chains, 32 `cold_dmrg` + 32 `hot_random`, target 50
steps/chain, `--time=07:00:00 --mem=4G`, reusing the 24-sweep DMRG cache), and
`aggregate` (`18670814`, `commit = 86ef638`, `burn_in = 10`, `sacct` `00:05:25`).

**Setup:** `:two_branch_fermion` ($L = 60$, $D_H = 4$), frozen 29-pole `adapol`
bath, $U = 8$, $\varepsilon_d = -4$, $\beta = 128$ ($\tau_{\max} = 64$,
`14` panels, `56` trapezoid steps, $\Delta\tau_{\max} = 5.76$ vs. `12` panels /
`48` steps / $\Delta\tau_{\max} = 1.44$ at $\beta = 32$), `TrapezoidPropagator`
($\tau_1 = 0.01$, $n = 4$, `nsweeps = 1`, `maxdim = 200`, `cutoff = 1e-11`,
`gmres_tol = 1e-6`, `dynamic_shift = true`), `AlternatingXZBasis`,
`hybrid_qn = true`, `ITE_DMRG_NSWEEPS = 24` (`dmrg_cutoff = 1e-12`).

#### Production physics & MCMC summary (`18670813_[1-64]`, `18670814`, `metts_summary.csv` & `chains/*.csv`)

| Quantity | Value | Diagnostic / baseline |
|---|---|---|
| Thermal double occupancy $D(\beta=128)$ | `5.931881e-2 ± 9.082e-6` (95% CI, `N = 2558`, `burn_in = 10`) | 1σ inter-chain SE `4.545e-6` (`df = 63`) vs. pooled SE `4.472e-6` vs. blocking `4.601e-6` ($b=4$) / `4.648e-6` ($b=8$) |
| Pomeranchuk suppression $1 - D(T)/D(0)$ | **`0.07222% ± 0.01530%`** (`7.2224e-4 ± 1.5300e-4`, 95% CI) | `9.43σ` above zero (MCMC statistical CI only; referenced to 24-sweep $D(0) = 5.93616855\times 10^{-2}$). Ratio vs. $\beta = 32$ (`1.0478%` using the same 24-sweep $D(0)$) is **`14.51 ± 1.59` (`1σ`)** (`-0.94σ` from pure Fermi-liquid $(128/32)^2 = 16.0$). See paired $Z \leftrightarrow X$ systematic caveat below |
| Thermal excitation energy $\langle H\rangle_{\beta=128} - E_0$ | `0.03381 ± 0.00039` (95% CI, `1σ SE = 1.97e-4`) | Referenced to 24-sweep $E_0 = -9.607556027532$ (remaining sweep-24 tail $\approx 1.4\times 10^{-4}$ from the prep DMRG table below lies within the 95% CI; the `n = 4` time-step bias, about `+3.3e-4`, is not included, §7.6); free $U = 0$ $30\times 30$ bath reference scale (same formula as §7.1 from `bath_semicircular_b1024_tol1e-6.csv`) is `0.034668` (`0.015668` at $\beta = 256$) |
| Mixing, stationarity & `burn_in` validation | `split-R̂(D) = 1.01841` (`metts_summary.csv`), `split-R̂(E_rel) = 1.00335`, $\tau_{\mathrm{int}} = 0.7428$ (max `2.7674`), $N_{\mathrm{eff}} = 1970.45$ (`77.0%`) | From committed `chains/*.csv`: pooled grand-mean ACF (unbiased $(n-k)$/ddof=1 normalization) $\rho(1..4) = +0.2622, +0.0913, +0.0058, -0.0431$ (biased $n$/ddof=0: $+0.2558, +0.0868, +0.0054, -0.0388$). Cold (`odd`, 32 chains) vs. hot (`even`, 32 chains) start `-18.02σ` apart in $E_{\mathrm{rel}}$ at step 1 (`-3.12σ` at step 2, `+0.01σ` at step 3) and agree within `|z| <= 0.53σ` in $D$ and `|z| <= 0.17σ` in $E_{\mathrm{rel}}$ for all `burn_in ∈ [2, 10]`; across all integer `burn_in ∈ [4, 20]`, $D$ has full spread `2.37e-6` (`0.52σ`, min at `burn_in = 18`, max at `burn_in = 10`), validating `burn_in = 10` |
| Alternating $Z \leftrightarrow X$ systematic check (`64` paired chains, `burn_in = 10`, `n_Z = n_X = 1279`) | `D_Z = 5.93106e-2 ± 6.33e-6` (`3.91%` sat at `200`, $\chi$ med `161`, p95 `194`, max `200`) vs. `D_X = 5.93270e-2 ± 4.27e-6` (`100.00%` sat at `200`; `52.75%` across all `3198` steps: `5.50%` Z / `100.00%` X) | **Systematic caveat:** paired $\Delta D(Z - X) = -1.646\times 10^{-5} \pm 5.82\times 10^{-6}$ (`t = -2.83`, `p = 0.0063`, `df = 63`, 95% CI `[-2.81e-5, -4.83e-6]`), consistent across odd (`-1.77σ`) / even (`-2.21σ`) chains and steps `11–30` (`-1.36σ`) / `31–50` (`-2.68σ`), with the same sign as $\beta = 32$ (`-1.33σ`); paired $\Delta E(Z - X) = +7.88\times 10^{-5} \pm 3.53\times 10^{-4}$ (`+0.22σ`). If the offset sits entirely on the 100%-saturated `Dense-X` half of the samples, it shifts the pooled mean $D$ by $\Delta D/2 \approx +8.2\times 10^{-6}$ (`~19%` of $D(0) - D = 4.29\times 10^{-5}$, `1.8σ` of the `4.54e-6` SE; full $Z-X$ gap is `38.4%` of $D(0) - D$). Both `QN-Z` (`1 - D_Z/D(0) = 0.0860% ± 0.0213%`) and `Dense-X` (`0.0584% ± 0.0144%`) independently detect suppression at `> 8σ`. Variance ratio $\operatorname{Var}(D_Z)/\operatorname{Var}(D_X) = 2.77\times$ |
| QN dynamic-shift stability (`3198` steps) | `qn_bis = 0`; `max_qn_shift_ratio = 1.825` on `step = 1`, **`<= 0.3470`** for all `step >= 2` | `31/32` `hot_random` (`even`) chains hit `srat ∈ [1.006, 1.825]` (all `32`: `[0.944, 1.825]`, med `1.343`) strictly on `step = 1` (inferred mechanism: off-half-filling high-energy sectors straddled the trapezoid denominator pole under unclamped $\delta_s = E_{\mathrm{before}}$ while still decreasing $\langle H\rangle$, bypassing the monotonicity guard; logged as **R-21**). No detectable impact on reported observables (strictly inside `burn_in = 10`, with cold/hot agreement `<= 0.53σ` in $D$ and `<= 0.17σ` in $E_{\mathrm{rel}}$ for `burn_in ∈ [2, 10]`); all `1535` QN-Z steps with `step >= 2` recorded lower-bound ratio `<= 0.3470` (p95 `0.2088`, med `0.1038`; `1279` post-burn-in: p95 `0.2007`, med `0.1033`), i.e. no detected straddling (per [`src/metts.jl`](../src/metts.jl#L326) this ratio lower-bounds $c_{\mathrm{eff}}(s - E_{\min}(\text{sector}))$) |
| Walltime, contention, RSS & wall-limit (`chains/*.csv`, plus gitignored local logs & `sacct` outside archive) | `289.27 core-h` total step time (`288.86 h` evolve + `0.41 h` collapse; `88.7%` `Dense-X`, `11.3%` `QN-Z`, from `chains/*.csv`); `63/64` chains hit `50/50` steps | `chain 58` (`th-cl-uv203`, `06:34:28`) exited cleanly at `48/50` steps via `SLURM_JOB_END_TIME` (`wall_limit = 24711 s`, `eff_margin = 1907 s`, zero SLURM kills). Per-task host assignments, elapsed times, and RSS come from gitignored local logs / `sacct` outside the committed archive (only `manifest-metts-18670813_1.txt` is archived per array): Julia `PeakRSS = 1830.4–2380.8 MiB` (`1.79–2.33 GiB`), `sacct .batch MaxRSS = 1538.7–2121.6 MiB` (`1.50–2.07 GiB`). Walltime by host (`sacct`; steady step averages over `step > 2`, i.e. steps `3–50`, `evolve_s + collapse_s`): `rome*` (`n=48`) `3.81–4.81 h` (mean `4.47 h`; lightly loaded `rome06n1` `27–28` averaged `267.5 s/step` matching the `265.9 s` solo probe to `0.6%`, whereas 17-way packed `rome01n2` `10–26` averaged `309.4 s`, `+15.7%`, and 22-way packed `rome06n3` `29–50` averaged `322.4 s`, `+20.6%` from shared L3/memory-bandwidth contention), `dell*` (`n=9`) `4.64–4.92 h` (mean `4.78 h`), `hua*` (`n=5`) `4.34–5.76 h` (mean `5.36 h`), `met-cl-lx022` `4.36 h`, `th-cl-uv203` `6.57 h` (`48/50` steps) |

#### Pre-production prep, 24-sweep DMRG & `maxdim` probe (`18662807`, `th-cl-rome01n2`)

**24-sweep DMRG convergence vs. 14-sweep baseline (`18658232`, from local SLURM logs and committed CSVs):**

| Quantity | 14 sweeps (`18658232`, `hua17`) | 24 sweeps (`18662807`, `rome01n2`) | Difference / diagnostic |
|---|---|---|---|
| $E_0$ | `-9.607323714043` | `-9.607556027532` (local SLURM log) | $\Delta E_0 = -2.323\times 10^{-4}$ over sweeps 15–24 alone, with an $\approx -1.4\times 10^{-4}$ tail still remaining at sweep 24 (total remaining beyond sweep 14 $\approx -3.7\times 10^{-4}$, so the 14-sweep total-tail estimate of `-2.24e-4` was low by $\approx 1.7\times$ as per-sweep decay slowed to ratio $\approx 0.88\text{--}0.90$ across sweeps 15–24); sweep-24 drop `-1.50e-5`, sweep 22→23 blip `-1.91e-5` (`maxerr = 2.97e-10`) |
| $\operatorname{var}(H)$ | `3.965e-6` | `1.240e-6` (local SLURM log) | `3.20×` tighter at $\chi_{\mathrm{gs}} = 200$ (`166.88 s`; $\chi_{\mathrm{gs}}$ saturates `200` from sweep 4 onward) |
| $D(0)$ | `5.93625423e-2` (`metts_summary.csv`) | `5.93616855e-2` (`probe_maxdim_U8_b128.csv`) | $\Delta D(0) = -8.57\times 10^{-7}$ (`-1.44e-5` rel.); shifts $\beta = 32$ suppression from `1.0492%` to `1.0478%` (`-0.00143%`, `0.049σ`). Extrapolating with $\Delta D(0)/\Delta E_0 \approx 3.7\times 10^{-3}$ puts the remaining finite-sweep $D(0)$ systematic at $\lesssim 6\times 10^{-7}$ (`~0.001%` rel.) |

**Single-trajectory `maxdim` & `windowed_xz` sensitivity (`18662807`, `th-cl-rome01n2`, TTFX-stripped, $\beta = 128$, `probe_maxdim_U8_b128.csv`):**

| `maxdim` | Init / basis | Wall time | $\chi_{\mathrm{state}} / \chi_{\mathrm{stage}}$ | $E_{\mathrm{rel}}$ | $D$ | Delta vs. `maxdim = 400` |
|---|---|---|---|---|---|---|
| `200` | `dense_x_hot` | **`473.80 s`** | `200 / 200` | `3.326629e-2` | `5.92339033e-2` | $\Delta D = -3.07\times 10^{-9}$ (`-5.2e-8` rel.), $\Delta E_{\mathrm{rel}} = +4.57\times 10^{-6}$ (`+1.37e-4` rel.) |
| `300` | `dense_x_hot` | `842.60 s` | `300 / 300` | `3.326228e-2` | `5.92339039e-2` | $\Delta D = -2.45\times 10^{-9}$ (`-4.1e-8` rel.), $\Delta E_{\mathrm{rel}} = +5.69\times 10^{-7}$ (`+1.71e-5` rel.) |
| `400` | `dense_x_hot` | `1078.57 s` | **`395 / 395`** | `3.326171e-2` | `5.92339064e-2` | Unsaturated `cutoff = 1e-11` reference (`peak_chi < 400`) |
| `200` | `windowed_xz` | `414.89 s` | `200 / 200` | `3.159415e-2` | `5.92054015e-2` | `12.4%` (`58.9 s`) faster than `dense_x_hot` at `maxdim = 200` (single-sample comparison across two different initial trajectories, $E_{\mathrm{rel}} = 3.16\times 10^{-2}$ vs. $3.33\times 10^{-2}$); still saturates `200` |

- **Decision (`maxdim = 200`, `alternating_xz`):** On this single hot-random
  $X$-basis trajectory, `maxdim = 400` does not saturate
  (`peak_chi = 395 < 400`), providing an exact `cutoff = 1e-11` reference for
  that seed (multi-trajectory post-collapse $X$-state probes in §7.4 reach
  `peak_chi = 400` on `3/12` trajectories in `18690467` and `3/8` in `18715630`).
  Capping at `maxdim = 200` cuts wall time by
  **`2.28×`** (`1078.57 s → 473.80 s`) while shifting $D$ by only `3.07e-9`
  (four orders of magnitude below the `~1e-5` MC precision target). `windowed_xz`
  (`ITE_CORE_WINDOW = 0.1`, `ITE_OUTER_ROT_PROB = 0.25`) saves only `12.4%` in
  this single-trajectory comparison without relieving `maxdim = 200` saturation,
  so standard `alternating_xz` (`hybrid_qn = 1`) is retained. Because this check
  is a single trajectory, full $\beta = 128$ production will still audit
  truncation bias via the paired `QN-Z` vs. `Dense-X` check across all chains.

**6-step probe & same-host (`th-cl-rome01n2`) $\beta = 32 \to 128$ scaling (from local SLURM log, `sacct` host records, and committed $\beta = 32$ `chains/chain_0007.csv`–`chain_0010.csv`, `step > 2`; array logs carry no hostname):**

| Metric | $\beta = 32$ (`rome01n2` per `sacct`, `chains 7–10`, `n = 196` each) | $\beta = 128$ (`18662807`, `rome01n2`, `n = 2` steady steps each: steps 3–6) | Ratio / diagnostic |
|---|---|---|---|
| `QN-Z` steady step (`evolve_s + collapse_s`) | `29.04 s` ($\chi$ med `84`, max `133`) | `51.27 s` ($\chi \in [137, 186]$ across all 3 Z steps) | `1.77×`; `qn_bis = 0`, `max_srat = 0.093` (pole-safe), but $\chi$ approaches `200` |
| `Dense-X` steady step (`evolve_s + collapse_s`) | `178.82 s` (`73.0%` sat at `200`) | `480.50 s` (`100%` sat at `200`) | **`2.69×`** (`90.4%` of evolution walltime; two-point empirical scaling $\propto \beta^{0.71}$ from $\beta = 32, 128$) |
| Balanced step mean (`0.5*(Z + X)`) | `103.93 s` | `265.89 s` | **`2.56×`** (two-point empirical scaling $\propto \beta^{0.68}$) despite only `+16.7%` more grid steps (`48 → 56`) |
| Free $U = 0$ thermal energy ($30\times 30$ $\omega_k$) | `0.151822` | `0.034668` (`0.015668` at $\beta = 256$) | Non-interacting bath reference scale only ($U = 8$ is not expected to equal $U = 0$; the 6 correlated $U = 8$ probe steps span $E_{\mathrm{rel}} \in [6.92\times 10^{-3}, 5.20\times 10^{-2}]$, including cold step 1) |
| Logged `PeakRSS` (`maxdim = 200` 6-step probe) | `1830.5–2227.6 MiB` (`18658233`) | `1868.2 MiB` (printed prior to `maxdim` sweep) | Confirms `--mem=4G` (`2.2×` headroom) for `maxdim = 200` production |

- **Non-linear scaling mechanism & $\beta = 256$ gate:** Going from $\beta = 32$
  to $\beta = 128$ adds only 2 panels (`+8` steps), but increases the largest
  step size `4×` ($\Delta\tau_{\max} = 1.44 \to 5.76$). On those final panels,
  the MPS is already saturated at $\chi = 200$ while the trapezoid linear-system
  condition number grows roughly linearly with $\Delta\tau$, driving extra GMRES
  iterations at full $\mathcal{O}(D_W \chi^3 d^2)$ cost. In the full production
  run on `th-cl-rome01n2` (steady window `step > 2`, i.e. steps `3–50`), packed
  17-way contention (`chains 10–26`: balanced `309.38 s`, `+15.7%` vs. lightly
  loaded `rome06n1` `267.46 s`) lifted the all-18-chain `rome01n2` steady mean
  (`chains 10–26, 56`; `n = 432` Z + `432` X steps) to `Z = 62.24 s`,
  `X = 552.86 s`, balanced `307.55 s` (`2.96×` over $\beta = 32$ `rome01n2`). Do
  not extrapolate
  $\beta = 256$ ($\Delta\tau_{\max} = 11.52$, `60` steps) via $\mathcal{O}(\log\beta)$;
  before a $\beta = 256$ production run, (i) resolve **R-21** (`step = 1`
  unclamped QN shift), (ii) run a dedicated $\beta = 256$ probe measuring both
  GMRES walltime and `QN-Z` saturation (already `3.91%` post-burn-in at
  $\beta = 128$), and (iii) run a multi-trajectory post-collapse $X$-state
  `maxdim ∈ {200, 300, 400}` check to test whether raising `maxdim` eliminates
  the `-2.83σ` paired $Z \leftrightarrow X$ offset observed at $\beta = 128$.

---

### 7.3 Archived $N_B = 29, U = 8, \beta \in \{2, 8\}$ `kng` campaigns (`18685357–18685360`) & five-temperature summary

Clean-provenance campaigns archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b2/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b2/)
and
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b8/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b8/)
(`metts_summary.csv`, `chains/chain_0001.csv`–`chain_0032.csv`, `manifest*.txt`).
Both campaigns ran with **`commit = 6330388`**, **`dirty = 0`**, and
`precompile_auto = 0`, reusing the $\beta$-independent 24-sweep DMRG ground-state
cache generated by `18662807` (§7.2, `dmrg_cache_two_branch_fermion_NB29_U8.jls`)
so $\beta \in \{2, 8, 128\}$ share bit-identical $E_0 = -9.607556027532$ and
$D(0) = 5.936168548294\times 10^{-2}$:

- **$\beta = 2$ ($\tau_{\max} = 1$, `8` panels / `32` steps, $\Delta\tau_{\max} = 0.09$):**
  `metts` array `18685357_[1-32]` (32 chains = 16 `cold_dmrg` + 16 `hot_random`,
  200 steps/chain, `--time=02:30:00 --mem=4G`, 32/32 complete) + `aggregate`
  `18685358` (`burn_in = 15`, `N = 5920`, `sacct` `00:05:45` on `th-cl-hua17`).
- **$\beta = 8$ ($\tau_{\max} = 4$, `10` panels / `40` steps, $\Delta\tau_{\max} = 0.36$):**
  `metts` array `18685359_[1-32]` (32 chains = 16 `cold_dmrg` + 16 `hot_random`,
  150 steps/chain, `--time=04:00:00 --mem=4G`, 32/32 complete) + `aggregate`
  `18685360` (`burn_in = 15`, `N = 4320`, `sacct` `00:11:33` on `th-cl-hua15`).

#### Production physics & MCMC summary (`18685357–18685360`, `metts_summary.csv` & `chains/*.csv`)

| Quantity | $\beta = 2$ (`N = 5920`, `burn_in = 15`, `df = 31`) | $\beta = 8$ (`N = 4320`, `burn_in = 15`, `df = 31`) |
|---|---|---|
| Thermal double occupancy $D(T)$ (`95% CI`) | `3.507462e-2 ± 3.1255e-4` (`1σ` inter-chain `1.5325e-4` vs. pooled `1.2206e-4`, blocking `1.193e-4` / `1.182e-4` at $b=4, 8$; chain ANOVA `F(31, 5888) = 1.678`, summary retains conservative inter-chain SE) | `5.297555e-2 ± 1.4202e-4` (`1σ` inter-chain `6.9636e-5` vs. pooled `6.9547e-5`, blocking `6.755e-5` / `7.232e-5` at $b=4, 8$; chain ANOVA `F(31, 4288) = 1.157`) |
| Pomeranchuk suppression $1 - D(T)/D(0)$ (`95% CI`) | **`40.9137% ± 0.5265%`** (`0.409137 ± 0.005265`, `158.5σ` above zero) | **`10.7580% ± 0.2393%`** (`0.107580 ± 0.002393`, `91.7σ` above zero) |
| Thermal excitation energy $E_{\mathrm{rel}} = \langle H\rangle_\beta - E_0$ (`95% CI`) | `2.70704 ± 0.01750` (`1σ SE = 8.58e-3`; free $U=0$ $30\times 30$ reference per §7.1 formula: `2.787191`) | `0.64989 ± 0.00507` (`1σ SE = 2.49e-3`; free $U=0$ $30\times 30$ reference per §7.1 formula: `0.641831`) |
| Mixing, stationarity & `burn_in` validation | `split-R̂(D) = 1.00045`, `split-R̂(E_rel) = 0.99980`, $\tau_{\mathrm{int}} = 0.5320$ (max `0.7665`), $N_{\mathrm{eff}} = 5632.59$ (`95.1%`); pooled grand-mean ACF (unbiased `(n-k)` and biased `n` agree to 4 d.p.): $\rho(1..4) = +0.0032, -0.0042, +0.0050, +0.0007$. Cold vs. hot $E_{\mathrm{rel}}$: `-20.11σ` (step 1) → `+1.70σ` (step 2) → `-0.45σ` (step 3); post-BI cold vs. hot: $D$ `+1.71σ`, $E_{\mathrm{rel}}$ `-1.57σ` (`F_all(E_rel) = 1.004`). Full integer spread of $D$ across `burn_in ∈ [5, 30]` is `5.57e-5` (`0.36σ`, min `bi=21`, max `bi=16`); even-`burn_in` (`14`/`16`) parity shifts $D$ by `<= 0.03σ` | `split-R̂(D) = 1.00100`, `split-R̂(E_rel) = 0.99960`, $\tau_{\mathrm{int}} = 0.5791$ (max `0.7865`), $N_{\mathrm{eff}} = 3817.34$ (`88.4%`); pooled grand-mean ACF: unbiased `(n-k)` $\rho(1..4) = +0.0498, +0.0074, +0.0071, +0.0138$ (biased `n`: $+0.0494, +0.0073, +0.0069, +0.0134$). Cold vs. hot $E_{\mathrm{rel}}$: `-18.25σ` (step 1) → `-0.36σ` (step 2) → `+0.98σ` (step 3); post-BI cold vs. hot: $D$ `+0.49σ`, $E_{\mathrm{rel}}$ `-2.32σ` (pure sampling contrast: 32-chain ANOVA `F_all(E_rel) = 1.010`, `F_Z = 0.952`, `F_X = 0.997`). Full integer spread of $D$ across `burn_in ∈ [5, 30]` is `2.98e-5` (`0.43σ`, min `bi=18`, max `bi=23`); even-`burn_in` (`14`/`16`) parity shifts $D$ by `<= 0.13σ` |
| Alternating $Z \leftrightarrow X$ null check (`0.00%` sat on both bases) | `n_Z = 2944`, `n_X = 2976` (`92 Z + 93 X`/chain): `D_Z = 3.52903e-2 ± 2.93e-4` (`1σ`, $\chi$ med `13`, p95 `16`, max `18`) vs. `D_X = 3.48613e-2 ± 7.69e-5` (`1σ`, $\chi$ med `28`, p95 `30`, max `31`); paired $\Delta D(Z - X) = +4.290\times 10^{-4} \pm 2.982\times 10^{-4}$ (`t = +1.44`, `p = 0.160`, 95% CI `[-1.79e-4, +1.04e-3]`), $\Delta E(Z - X) = -3.16\times 10^{-3} \pm 1.72\times 10^{-2}$ (`t = -0.18`, `p = 0.855`); $\operatorname{Var}(D_Z)/\operatorname{Var}(D_X) = 10.99\times$ (`D_Z ∈ [0.0067, 0.0931]`, skew `1.87`, vs. `D_X ∈ [0.0199, 0.0445]`) | `n_Z = 2144`, `n_X = 2176` (`67 Z + 68 X`/chain): `D_Z = 5.28894e-2 ± 1.25e-4` (`1σ`, $\chi$ med `32`, p95 `43`, max `56`) vs. `D_X = 5.30605e-2 ± 4.22e-5` (`1σ`, $\chi$ med `83`, p95 `88`, max `92`); paired $\Delta D(Z - X) = -1.711\times 10^{-4} \pm 1.225\times 10^{-4}$ (`t = -1.40`, `p = 0.172`, 95% CI `[-4.21e-4, +7.87e-5]`), $\Delta E(Z - X) = -6.49\times 10^{-3} \pm 4.72\times 10^{-3}$ (`t = -1.38`, `p = 0.178`); $\operatorname{Var}(D_Z)/\operatorname{Var}(D_X) = 7.23\times$ |
| QN dynamic-shift stability | `qn_bis = 0` (`6400` steps); `step = 1` lower-bound ratio `odd ∈ [0.0026, 0.0954]`, `even ∈ [0.0035, 0.1121]` (med `0.0105`); `step >= 2` (`n = 3168`, identical post-BI `n = 2944`) `<= 0.1300` (p95 `0.1007`, med `0.0046`) — no detected straddling (lower bound per [`src/metts.jl`](../src/metts.jl#L326)) | `qn_bis = 0` (`4800` steps); `step = 1` lower-bound ratio `odd ∈ [0.0121, 0.1037]`, `even ∈ [0.1128, 0.4943]` (med `0.3339`); `step >= 2` (`n = 2368`) `<= 0.2775` (p95 `0.1192`, med `0.0263`; post-BI `n = 2144`: p95 `0.1189`, med `0.0261`) — no detected straddling (lower bound per [`src/metts.jl`](../src/metts.jl#L326)) |
| Walltime & RSS (`chains/*.csv`, plus gitignored local logs & `sacct` outside archive) | `13.72 core-h` step time (`13.56 h` evolve + `0.16 h` collapse; `36.5%` `Dense-X`, `63.5%` `QN-Z`); `sacct` sum `16.86 core-h` (`rome*` `n=31`: `28.30–33.68 min`, mean `31.08 min`; `hua17` `n=1`: `47.98 min`; agg `855.4 MiB`); Julia `PeakRSS = 1506.9–1647.7 MiB` (`1.47–1.61 GiB`), `sacct .batch MaxRSS = 1103.7–1378.0 MiB` (`1.08–1.35 GiB`) | `30.48 core-h` step time (`30.32 h` evolve + `0.16 h` collapse; `59.3%` `Dense-X`, `40.7%` `QN-Z`); `sacct` sum `33.32 core-h` (`rome*` `n=23`: `50.90–60.40 min`, mean `57.46 min`; `dell*` `n=6`: `69.72–74.23 min`, mean `71.76 min`; `hua*` `n=3`: `79.93–84.58 min`, mean `82.38 min`; agg `1053.1 MiB`); Julia `PeakRSS = 1619.5–2003.7 MiB` (`1.58–1.96 GiB`), `sacct .batch MaxRSS = 1254.3–1677.8 MiB` (`1.22–1.64 GiB`) |

- **Unsaturated $Z \leftrightarrow X$ validation & variance reduction:** At both
  $\beta = 2$ and $\beta = 8$ (`0.00%` `maxdim = 200` saturation in both bases),
  paired $\Delta D(Z - X)$ is consistent with zero with opposite signs
  (`t = +1.44, p = 0.160` at $\beta = 2$; `t = -1.40, p = 0.172` at $\beta = 8$).
  While this initially pointed toward `100%` `Dense-X` saturation at
  $\beta = 128$, the multi-trajectory `maxdim` probes in §7.4 (`18715630`,
  `18690467`) subsequently showed that the **single-step `Dense-X` observable
  shift** from `maxdim = 200` truncation (`+9.85e-9` vs. `1.65e-5`, kernel-level
  bound $\lesssim 10^{-6}$ per transition) does not account for the `-2.83σ`
  offset, leaving `QN-Z` truncation (`3.91%` sat at $\beta = 128$), finite-step
  trapezoid discretization/shift asymmetry (**R-23(5)**), or sampling
  fluctuation (`p = 0.0063`) as the remaining candidate causes.  Meanwhile,
  $X$-basis collapses cut single-sample variance
  of $D$ by **`10.99×`** at $\beta = 2$ and **`7.23×`** at $\beta = 8$
  (vs. `2.77×` at $\beta = 128$) because every $X$-basis product state places
  the impurity in an equal-weight occupation superposition with
  $D(\tau = 0) = 1/4$, eliminating the right-skewed $Z$-collapse tail.
- **Low-$\chi$ `QN-Z` overhead crossover:** At $\beta = 2$, `QN-Z` ($\chi$ med
  `13`) runs **`1.71×` slower** than `Dense-X` ($\chi$ med `28`) on `th-cl-rome01n1`
  (`chain 2`, `8.52 s` vs. `4.99 s`, steady steps `3–200`) because ITensor
  `BlockSparse` sector dispatch plus the per-substep `inner(res.state', H, res.state)`
  monotonicity guard ([`src/metts.jl`](../src/metts.jl#L600-L603)) outweighs
  dense BLAS contractions at $\chi \lesssim 30$.  By $\beta = 8$ ($\chi_X$ med
  `83` vs. $\chi_Z$ med `32`), $\mathcal{O}(\chi^3)$ GEMM scaling overtakes
  dispatch overhead and `QN-Z` becomes faster (`1.54×` on `rome01n2`, `chains 26, 27, 29`,
  steady steps `3–150`, rising to `6.16×` at $\beta = 32$, `chains 7–10`, and
  `8.88×` at $\beta = 128$, `chains 10–26, 56`).

#### Unified five-temperature Pomeranchuk curve ($\beta \in \{2, 8, 32, 128, 256\}$, `NB = 29, U = 8`)

Reproduced in [`test/fig/figures/fig3_anderson_metts_NB29_U8.png`](../test/fig/figures/fig3_anderson_metts_NB29_U8.png)
([`.pdf`](../test/fig/figures/fig3_anderson_metts_NB29_U8.pdf)) via
[`scripts/plot_anderson_metts.py`](../scripts/plot_anderson_metts.py).  In panel (b)
the Z-only and X-only markers are drawn at $0.90\,T$ and $1.11\,T$ for visibility; all
three points of one $\beta$ have the same temperature, so compare only the pooled
points with the $T^2$ line.  All suppression percentages below use the consistent 24-sweep DMRG ground-state
reference $D(0) = 5.93616855\times 10^{-2}$ (`18662807`, §7.2); for $\beta = 32$,
the archived `metts_summary.csv` uses the 14-sweep $D(0) = 5.936254\times 10^{-2}$
(`1.0492%`, a `-0.0014%` = `0.049σ` difference) and `E_rel` shifted to 24-sweep
$E_0$ is `0.15113` (archived raw `0.15090`):

| $\beta$ ($T = 1/\beta$) | Grid (`P / steps / Δτ_max`) | Samples (`C`, `N`) | $D(T)$ (`95% CI`) | $1 - D(T)/D(0)$ (`95% CI`, 24-sw $D(0)$) | $E_{\mathrm{rel}}$ (`95% CI`, 24-sw $E_0$) | `Z / X` $\chi$ med (`sat%`) | Paired $t(Z - X)$ | `rome01n1` steady `step > 2` (`Z / X / bal`) |
|---|---|---|---|---|---|---|---|---|
| `2` (`0.500000`) | `8 / 32 / 0.09` | `32`, `5920` | `3.50746e-2 ± 3.13e-4` | **`40.9137% ± 0.5265%`** (`158.5σ`) | `2.70704 ± 0.01750` | `13 (0.0%) / 28 (0.0%)` | `+1.44` (`p=0.160`) | `8.52 / 4.99 / 6.76 s` (`n=1`) |
| `8` (`0.125000`) | `10 / 40 / 0.36` | `32`, `4320` | `5.29755e-2 ± 1.42e-4` | **`10.7580% ± 0.2393%`** (`91.7σ`) | `0.64989 ± 0.00507` | `32 (0.0%) / 83 (0.0%)` | `-1.40` (`p=0.172`) | `15.70 / 24.22 / 19.96 s` (`n=1`) |
| `32` (`0.031250`) | `12 / 48 / 1.44` | `32`, `2696` | `5.87397e-2 ± 3.50e-5` | **`1.0478% ± 0.0590%`** (`36.2σ`) | `0.15113 ± 0.00150` | `84 (0.0%) / 200 (75.1%)` | `-1.33` (`p=0.192`) | `35.73 / 207.40 / 121.57 s` (`n=1`) |
| `128` (`0.0078125`) | `14 / 56 / 5.76` | `64`, `2558` | `5.93188e-2 ± 9.08e-6` | **`0.0722% ± 0.0153%`** (`9.43σ`) | `0.03381 ± 0.00039` | `161 (3.9%) / 200 (100.0%)` | **`-2.83`** (`p=0.0063`) | `60.79 / 533.83 / 297.31 s` (`n=5`) |
| `256` (`0.00390625`, §7.5) | `15 / 60 / 11.52` | `64`, `2531` | `5.93533e-2 ± 4.95e-6` | **`0.0142% ± 0.0083%`** (`3.40σ`) | `0.01515 ± 0.00021` | `210 (0.3%, cap 300) / 200 (100.0%)` | `-1.02` (`p=0.31`) | — |

- **Kondo Pomeranchuk crossover:** Consecutive suppression ratios (`1σ` propagated
  inter-chain SEs) progress smoothly from the Fermi-liquid $T^2$ regime into the
  local-moment regime:
  - $\beta = 256 \to 128$: **`5.1 ± 1.6`** (`+0.7σ` from $(256/128)^2 = 4$, §7.5),
  - $\beta = 128 \to 32$: **`14.51 ± 1.59`** (`-0.94σ` from $(128/32)^2 = 16.0$;
    empirical low-$T$ scale $1 - D(T)/D(0) \approx (T / T_*)^2$ gives
    $T_* \approx 0.29\text{–}0.31$),
  - $\beta = 32 \to 8$: **`10.27 ± 0.31`** (departing from $T^2$ as $T = 0.125$
    enters the Kondo crossover),
  - $\beta = 8 \to 2$: **`3.80 ± 0.05`** (flattening toward the local-moment
    minimum of $D(T)$ where thermal fluctuations destroy Kondo screening while
    $U = 8$ still suppresses double occupancy by `40.9%`).
- **Two-regime walltime scaling (`rome01n1`, steady `step > 2`, gitignored
  `sacct` host map + committed `chains/*.csv`: `b2` ch `2`, `b8` ch `31`,
  `b32` ch `6`, `b128` ch `7–9, 59, 61`):** From $\beta = 2 \to 32$, `Dense-X`
  step time jumps `41.6×` (`4.99 → 24.22 → 207.40 s`) driven primarily by rapid
  bond-dimension growth ($\chi_X = 28 \to 83 \to 200$); from $\beta = 32 \to 128$
  (where $\chi_X$ is already pinned at `200`), `Dense-X` still rises another
  `2.57×` on `rome01n1` (`207.40 → 533.83 s`, matching the `2.69×` solo probe
  on `rome01n2` in §7.2) due to growing $\Delta\tau_{\max}$ (`1.44 → 5.76`)
  increasing GMRES conditioning.

---

### 7.4 Archived $N_B = 29, U = 8$ diagnostic probes: $\beta = 128$ post-collapse $X$-state `maxdim` (`18715630`, `18690467`) and $\beta = 256$ gate (`18715632`, `18690468`)

Four clean-provenance (`dirty = 0`, `precompile_auto = 0`, `julia = 1.13.1`,
`threads = 1`, `blas = 1`, `mkl = 1`) diagnostic runs test the two gates listed
at the end of §7.2, reusing the 24-sweep DMRG cache from `18662807`
($E_0 = -9.607556027532$, $D(0) = 5.936168548294\times 10^{-2}$).

#### Probe A — $\beta = 128$ multi-trajectory post-collapse $X$-state `maxdim` sensitivity (`18715630_[1-8]`, baseline `18690467_[1-12]`)

Archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-probe-x-maxdim/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-probe-x-maxdim/)
(`probe_x_maxdim_U8_b128_task1..8.csv`, `*_paired.csv`, `*_panels_md200.csv`,
`*_panels_md400.csv`, `manifest-probe_x_maxdim-18715630_1.txt`, `sacct.txt`),
with earlier 3-step-warmup `post_x` baseline `18690467_[1-12]` archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-maxdim-probe/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-maxdim-probe/)
(`probe_maxdim_U8_b128_traj0001..0012.csv`, `manifest-prep-18690467_1.txt`, `sacct.txt`).

- **Provenance & resources (`18715630_[1-8]`):** `commit = f56c633`, `dirty = 0`,
  `threaded_blocksparse = 0`, `stage = probe_x_maxdim`, `maxdim ∈ {200, 300, 400}`,
  `nsweeps = 1`, `n = 4`, `cutoff = 1e-11`, `gmres_tol = 1e-6`.  All `8/8` array
  tasks completed (`sacct.txt`: `cip-cl-compute6` tasks `1–2`, `cip-cl-computea`
  `3–4`, `cip-cl-computeb` `5`, `th-cl-edger731` `6–8`; task-1 manifest CPU:
  `Intel Xeon E5-2650 v3 @ 2.30GHz`); elapsed `01:01:10–01:08:59` (`3670–4139 s`,
  sum `8.60 core-h`); `.batch MaxRSS = 2159608K–2489336K` (`2109.0–2431.0 MiB` =
  `2.06–2.37 GiB`); Julia `max_rss_mib = 2359.5–2755.3 MiB` (`2.30–2.69 GiB`).
  All `8/8` tasks loaded step-50 production checkpoints from `18670813`
  (`init_provenance = checkpoint:chain_0001..0008.jls:step=50:qn_z_to_x`);
  per **R-23(3)–(4)**, the parent `QN-Z` evolution before the $X$-collapse ran
  at reference `maxdim = 400` and the CSV `seed` column records the task seed
  (`20260601 + 7919 * task_id`) rather than the checkpoint's internal RNG.

**Paired `maxdim` sensitivity vs. `maxdim = 400` reference (`18715630_[1-8]`, `K = 8` step-50 `qn_z_to_x` states):**

| `maxdim` | Sat (`peak_chi = maxdim`) | `wall_s` mean (`[min, max]`, ratio of means vs. `200`) | $\Delta D$ vs. `400` (`mean ± 1σ SE`, `max |ΔD|`) | $\Delta E_{\mathrm{rel}}$ vs. `400` (`mean ± 1σ SE`, `[min, max]`) | Overlap infidelity $1 - |\langle\psi_\chi|\psi_{400}\rangle|^2$ (`mean`, `med`, `[min, max]`) |
|---|---|---|---|---|---|
| `200` | `8/8` (`200`) | `653.92 s` (`[629.53, 681.88]`, `1.000×`) | `+9.85e-9 ± 8.50e-9` (`t = +1.16`, 95% CI `[-1.02e-8, +2.99e-8]`, `max 4.50e-8`, `5/8` pos.) | `+3.87e-6 ± 4.07e-7` (`t = +9.49`, `[+1.92e-6, +5.57e-6]`, `8/8` pos.) | `2.30e-7`, `2.19e-7`, `[9.66e-8, 3.76e-7]` |
| `300` | `8/8` (`300`) | `1121.14 s` (`[1063.75, 1202.40]`, `1.714×`, per-task `1.655–1.795×`) | `+1.01e-9 ± 8.09e-10` (`t = +1.25`, `max 3.87e-9`) | `+4.69e-7 ± 6.26e-8` (`t = +7.48`, `[+1.93e-7, +7.21e-7]`) | `7.70e-9`, `7.21e-9`, `[3.67e-9, 1.27e-8]` |
| `400` | `3/8` (`400` on tasks `1, 6, 7`; `[363, 393]` on `2–5, 8`) | `1450.85 s` (`[1345.41, 1596.36]`, `2.219×`, per-task `2.041–2.395×`) | `0` (ref) | `0` (ref) | `0` (ref) |

- **Consistency with `18690467_[1-12]` (`commit = e661bf3`, `dirty = 0`, `K = 12` 3-step DMRG warmup `post_x`, `met-cl-lx022/024` & `th-cl-rome01n1/n2`, `sacct` `00:57:48–01:15:29`, `.batch MaxRSS = 2257.7–2500.1 MiB`):**
  `post_x_md200_sw1 − post_x_md400_sw1` gave $\Delta D = +1.39\times 10^{-8} \pm 5.55\times 10^{-9}$ (`max |ΔD| = 4.53e-8`) and $\Delta E_{\mathrm{rel}} = +3.39\times 10^{-6} \pm 2.58\times 10^{-7}$; `post_x_md300_sw1 − post_x_md400_sw1` gave $\Delta D = +8.37\times 10^{-10} \pm 7.66\times 10^{-10}$ and $\Delta E_{\mathrm{rel}} = +4.25\times 10^{-7} \pm 3.12\times 10^{-8}$; `post_x_md200_sw1 − post_x_md200_sw2` gave $\Delta D = +1.43\times 10^{-8} \pm 1.72\times 10^{-8}$ (`max |ΔD| = 1.62e-7`) and $\Delta E_{\mathrm{rel}} = +1.34\times 10^{-6} \pm 3.98\times 10^{-7}$; `post_x_md400_sw1` saturated `3/12` trajectories (`chi ∈ [337, 400]`, `qn_z_parent` `chi ∈ [154, 219]`).
- **Diagnostic vs. §7.2 `-2.83σ` $Z \leftrightarrow X$ offset:** Relative to the
  observed $\beta = 128$ production gap $|\Delta D(Z - X)| = 1.646\times 10^{-5}$
  (`18670813`, §7.2), the **single-step `Dense-X` observable shift** from
  `maxdim = 200` truncation in `18715630` (`+9.85e-9`, `max |ΔD| = 4.50e-8`) is
  `1671×` smaller in the mean (`366×` at the worst trajectory), and single-step
  `nsweeps = 1` vs. `2` in `18690467` (`+1.43e-8`) is `1150×` smaller.  For the
  Markov-kernel effect on the next $Z$-collapse distribution, the trace distance
  $\sqrt{1 - F}$ (`4.7e-4` mean, $\sqrt{\overline{1 - F}} = 4.8\times 10^{-4}$,
  max `6.1e-4`) times the single-sample $D_Z$ range `1.58e-3` (`18670813`,
  `step > 10`) yields a kernel-level bound of $\lesssim 10^{-6}$ per transition
  (`~15×` below `1.65e-5`, not `1671×`).  Probe A does not test `QN-Z`
  truncation (`3.91%` saturated at $\beta = 128$).  Remaining candidate causes
  of the `-2.83σ` paired $Z \leftrightarrow X$ offset are `QN-Z` truncation,
  finite-step trapezoid discretization/shift asymmetry (testable via an
  `ITE_N = 8` arm, **R-23(5)**), or a `p = 0.0063` sampling fluctuation
  (tested in §7.6).
- **Per-panel cost distribution (`*_panels_md200.csv`, `*_panels_md400.csv`):**
  At `maxdim = 200` (mean panel sum `653.50 s`), `chi_end` hits `200` on panel
  `12` ($\tau_{\mathrm{end}} = 20.48$, $\Delta\tau = 2.56$); panels `12–14`
  account for `538.13 s` (`82.3%`: `144.15 + 196.22 + 197.76 s`; panels `13–14`
  alone `60.3%`).  At `maxdim = 400` (mean panel sum `1449.34 s`), panels
  `12–14` take `1300.76 s` (`89.7%`: `249.38 + 464.33 + 587.05 s`; panel `14`
  alone `40.5%`, `chi_end ∈ [363, 400]`).

#### Probe B — $\beta = 256$ R-21 transient & walltime/saturation gate (`18715632`, baseline `18690468`)

Archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-gate/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-gate/)
(`probe_steps_panels_U8_b256.csv`, `probe_hot_qn_U8_b256.csv`,
`manifest-prep-18715632_0.txt`, `sacct.txt`), with earlier `th-cl-rome01n2`
probe `18690468` archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256/)
(`probe_hot_qn_U8_b256.csv`, `probe_maxdim_U8_b256_postx.csv`,
`manifest-prep-18690468_0.txt`, `sacct.txt`, `slurm-18690468.log`).

- **Provenance & resources (`18715632`):** `commit = f56c633`, `dirty = 0`,
  `threaded_blocksparse = 0`, `stage = prep`, $\beta = 256$ ($\tau_{\max} = 128$,
  `15` panels, `60` trapezoid steps, $\Delta\tau_{\max} = 11.52$), `maxdim = 200`,
  `nsweeps = 1`, `n = 4`, `hot_check = 8` (fresh `ITE_BASE_SEED` vs. `18690468`),
  `panel_log = 1`.  Host: `cip-cl-compute7` (`Intel Xeon E5-2650 v3 @ 2.30GHz`);
  `sacct.txt`: `COMPLETED`, elapsed `01:30:25` (`5425 s`), `.batch MaxRSS =
  1628588K` (`1590.4 MiB` = `1.55 GiB`).  Earlier `18690468` (`commit = e661bf3`,
  `dirty = 0`, `th-cl-rome01n2`, `hot_check = 4`, `maxdim_probe = 200,300`
  `post_x`) finished in `01:19:05`, `.batch MaxRSS = 2383728K` (`2327.9 MiB` =
  `2.27 GiB`; Julia `PeakRSS = 2171.5 MiB` after the 6-step `maxdim = 200` probe
  and `2597.0 MiB` after the `maxdim = 300` arm in `slurm-18690468.log`).

**6-step alternating $\beta = 256$ timing & saturation (`maxdim = 200`, `18715632` `probe_steps_panels_U8_b256.csv` & `18690468` `slurm-18690468.log`; `18715632` times are panel sums = evolution only, while `18690468`/`18662807` are step totals — the difference is `< 0.3%`, `0.4–1.7 s` in Probe A):**

| Metric | `18715632` (`cip-cl-compute7`, Xeon E5-2650 v3; panel sums, evolution only) | `18690468` (`th-cl-rome01n2`, EPYC 7352; step totals) | Scaling vs. $\beta = 128$ same-CPU baseline |
|---|---|---|---|
| Warmup steps `1` (`QN-Z`) / `2` (`Dense-X`) incl. TTFX | `164.86 s` (`p1 = 50.01 s`, `chi_end = 185`) / `870.27 s` (`p1 = 28.95 s`, `chi_end = 200`) | `786.62 s` combined (2 steps, `slurm-18690468.log`) | `p1` drops to `0.56–1.08 s` on steady steps `3–6` |
| Steady `QN-Z` (steps `3, 5`) | `114.64 s`, `121.02 s` (mean **`117.83 s`**); **`2/2` sat `200`** (step `3` at `p15`: `176 → 200`; step `5` at `p14`: `143 → 200 → 200`; `p14–p15` = `48.4%–50.7%`) | **`75.05 s`** mean (`1.46×` vs. `18662807` `51.27 s`; `qn_bis = 0`, `max_srat = 0.116`) | `QN-Z` saturates `maxdim = 200` at $\beta = 256$ (`18690468` `qn_z_parent` at `md=300` reached `peak_chi = 222`, vs. `3.91%` sat at $\beta = 128$) |
| Steady `Dense-X` (steps `4, 6`) | `842.15 s`, `846.31 s` (mean **`844.23 s`**); `2/2` sat from `p12`; `p13–p15` = `67.9%` / `67.8%` (`p14 = 198.30 / 195.98 s`, `p15 = 190.71 / 190.03 s`) | **`599.55 s`** mean (`1.25×` vs. `18662807` `480.50 s`) | **`1.29×`** on E5-2650 v3 (`844.23 s` vs. `18715630` `cip-cl-compute6` tasks `1–2` `652.87 s`; `1.291×` vs. all-8 `653.92 s`); **`1.25×`** on `rome01n2` (`18690468` vs. `18662807`) |
| Steady balanced (`0.5*(Z + X)`) | **`481.03 s`** (`X/Z = 7.16×`) | **`337.30 s`** (`X/Z = 7.99×`) | `1.27×` on `rome01n2` (`337.30 s` vs. `265.89 s`): once $\chi$ is pinned at `200`, late-panel walltime plateaus (`p13–p15 ≈ 183–198 s` on E5-2650 v3) rather than growing as $\beta^{0.71}$ |
| Single-traj `post_x` `200` vs. `300` (`18690468`) | — | `659.40 s` vs. `1272.99 s` (`1.93×`), $\Delta D = +6.80\times 10^{-8}$, $\Delta E_{\mathrm{rel}} = +9.51\times 10^{-6}$ | Consistent in order of magnitude with $\beta = 128$ Probe A |

- **Hot-random step-1 QN shift check (`18715632` `probe_hot_qn_U8_b256.csv`, `n = 8`, `chain_id = 2..16`; baseline `18690468`, `n = 4`):**
  Across the `8` fresh hot seeds in `18715632`, `max_qn_shift_ratio` spans
  `0.8714–1.9384` (med `1.4463`), with **`7/8` exceeding `1.0`** and `8/8 > 0.8`;
  `qn_bisections = [1, 0, 0, 1, 0, 0, 2, 1]` (total `5` across `4/8` trajectories;
  `3/4` zero-bisection trajectories still recorded `max_qn_shift_ratio ∈
  [1.3067, 1.5240]`), `peak_chi_state = 200` on `8/8`, `time_s ∈ [156.01, 338.88]`
  (mean `246.84 s`, sum `1974.74 s`), `E_rel ∈ [1.52e-2, 1.33e-1]`,
  `D ∈ [5.8811e-2, 5.9904e-2]`.  This reproduces the behavior observed in
  `18690468` (`4/4` hot step-1 trajectories recorded `max_qn_shift_ratio ∈
  [1.0007, 1.3137]`, `qn_bis = 0` on `3/4` and `1` on traj `4`, while the 6-step
  cold-start probe stayed at `qn_bis = 0`, `max_srat = 0.116`).  Both the
  per-substep $E_{\mathrm{after}}$ guard and the retrospective $E_{\mathrm{fin}}$
  ratio are lower bounds on pole proximity (§3.3); hot-seed step-1 straddling
  is accepted as a burn-in transient, and stationary pole safety is now enforced
  by the `run_stage_aggregate` post-burn-in gate (§3.3), which passes on the
  archived $\beta = 128$ campaign (`18670813`, `burn_in = 10`,
  `safe_shift_eta = 0.6`: `post_bi_max_qn_srat = 0.3470`, `0` violations).

---

### 7.5 Archived $N_B = 29, U = 8, \beta = 256$ `kng` campaign (`18814823–18814824`)

Archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-zmdqn300/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-zmdqn300/)
(`metts_summary.csv`, `chains/chain_0001.csv`–`chain_0064.csv`, `manifest*.txt`,
`sacct.txt`).  `commit = fe29218`, `dirty = 0`, commands in
[`COLLAB.md`](../COLLAB.md) §8.  Settings as in §7.2 (`tau1 = 0.01`, `n = 4`,
`nsweeps = 1`, `cutoff = 1e-11`, `gmres_tol = 1e-6`, two substeps per QN-Z step,
50 steps, `burn_in = 10`, 32 cold + 32 hot chains, 24-sweep DMRG cache of
`18662807`), except $\beta = 256$ (`15` panels, `60` trapezoid steps,
$\Delta\tau_{\max} = 11.52$) and `maxdim_qn = 300` for QN-Z (`maxdim = 200` for
dense X).  All numbers below were recomputed from the committed chain CSVs.

| Quantity | Value | Diagnostic / baseline |
|---|---|---|
| Double occupancy $D(\beta = 256)$ | `5.935326e-2 ± 4.95e-6` (95% CI, `N = 2531`) | 1σ inter-chain SE `2.48e-6` (pooled `2.29e-6`) |
| Suppression $1 - D(T)/D(0)$ | **`0.0142% ± 0.0083%`** (95% CI) | `3.4σ` above zero, statistical error only.  $D(0) - D = 8.4\times 10^{-6}$; the remaining finite-sweep error of $D(0)$ ($\lesssim 6\times 10^{-7}$, §7.2) is up to `7%` of it and would lower the suppression |
| Ratio to $\beta = 128$ | `5.1 ± 1.6` (1σ) | $T^2$ law: `4` (`0.7σ`).  $T_* = T / \sqrt{1 - D/D(0)}$ = `0.33 ± 0.05` (`0.29` at $\beta = 128$) |
| Excitation energy $E_{\mathrm{rel}}$ | `0.01515 ± 0.00021` (95% CI) | $U = 0$ bath scale `0.015668`.  Not included: $E_0$ tail $\approx 1.4\times 10^{-4}$ (§7.2), time-step bias (`+1.6e-4` for `n` 4 → 8, `+2.1e-4` extrapolated, §7.7) |
| Mixing | `split-R̂ = 1.0257`, $\tau_{\mathrm{int}} = 0.78$ (max `2.46`), $N_{\mathrm{eff}} = 1898$ | Cold vs. hot $E_{\mathrm{rel}}$: `-22.9σ` at step 1, `-0.3σ` at step 11 (`3.7σ` once, at step 4); post-burn-in $D$: `-0.05σ`.  Pooled $D$ moves by at most `1.5e-6` (`0.6σ`) for `burn_in` in `{5, 10, 15, 20, 25, 30}` |
| Paired $\Delta D(Z - X)$ | `-3.4e-6 ± 3.4e-6` (1σ, `t = -1.02`, 95% CI `[-1.01e-5, +3.3e-6]`) | $D_Z$ = `5.935132e-2 ± 3.5e-6`, $D_X$ = `5.935475e-2 ± 2.4e-6`; $\Delta E(Z - X)$ = `+1.3e-4 ± 1.7e-4` (`t = +0.80`) |
| Saturation, post-burn-in | QN-Z `4/1266` (`0.32%`) at `300`; dense X `100%` at `200` | All steps: QN-Z `2.27%`.  `907/1266` QN-Z steps reach $\chi \ge 200$, so the separate cap was needed |
| Discarded weight per bond, post-burn-in | QN-Z max `1.8e-11`; dense X median `2.4e-9`, max `8.6e-9` | Largest value of the run `5.4e-7`, QN-Z step 1 of a hot chain (burn-in) |
| QN pole gate (R-22) | PASS, max ratio `0.368`, `0` violations | Max post-burn-in QN-Z $E_{\mathrm{rel}}$ = `0.040 < 0.069 = 0.4/c_{\mathrm{last}}`, so no pole was crossed after burn-in.  `12` bisections, all at step 1 |
| Resources | `366 core-h` step time (`87%` dense X); elapsed `3.23–9.44 h` per chain | `.batch MaxRSS` `1.49–2.13 GiB` (`--mem=4G`).  Heterogeneous nodes, so no timing comparison |

- **Four incomplete chains.**  Chains 58, 59, 63 and 64 (all on `th-cl-rome07n4`)
  stopped at the walltime guard after `46, 48, 39, 38` steps; `29` of `3200` steps
  are missing.  Using only the 60 complete chains gives
  `5.935408e-2 ± 2.5e-6` (`+0.3σ`).  They were not resumed: 1 % more samples
  would not change the error bar.
- **The gate does not test time-step accuracy.**  At ratio $r$ the trapezoid factor
  $(1 + r)/(1 - r)$ exceeds $e^{2r}$, by `3.7%` at $r = 0.368$.  The time-step
  error of this $D$ is checked in §7.7.

---

### 7.6 Archived $\beta = 128$ Z/X arm probe (`18814825`, METTS-B)

Question: does a numerical setting of the QN-Z or dense-X step explain the
$\beta = 128$ offset $\Delta D(Z - X) = -1.65\times 10^{-5}$ (`t = -2.83`, §7.2)?
[`ref/probe_zx_arms.jl`](../ref/probe_zx_arms.jl) takes the step-50 checkpoints of
chains 1–16 of `18670813`, repeats the next Z step and the following X step with
one setting changed, and compares with the production arm on the same initial
state.  Archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-probe-zx-arms/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-probe-zx-arms/)
(`commit = fe29218`, `dirty = 0`; `112/112` arms `ok`; elapsed `0.31–1.14 h`,
`.batch MaxRSS <= 1.62 GiB`).

Criterion fixed before the run: attribute the offset to a setting if its mean
paired $|\Delta D| \ge 5\times 10^{-6}$ with $|t| \ge 3$.

| Arm vs. production (`K = 16`) | $\Delta D$ (mean ± 1σ SE) | `t` | $\Delta E_{\mathrm{rel}}$ (mean ± 1σ SE) | Infidelity vs. production (mean, max) |
|---|---|---|---|---|
| Z, `maxdim_qn` 200 → 400 | `-4.6e-10 ± 7.3e-10` | `-0.63` | `-3.6e-8 ± 1.5e-8` | `3.9e-9`, `1.1e-8` |
| Z, `n` 4 → 8 | `-2.0e-7 ± 2.9e-7` | `-0.70` | `+5.2e-5 ± 1.6e-5` | `8.0e-6`, `7.0e-5` |
| Z, both (reference) | `-2.0e-7 ± 2.9e-7` | `-0.70` | `+5.1e-5 ± 1.6e-5` | `8.0e-6`, `7.0e-5` |
| Z, clamped shift | `0` | — | `0` | `0` (identical in `16/16`: the clamp never binds) |
| X, `n` 4 → 8 (reference) | `-1.0e-6 ± 7.9e-7` | `-1.30` | **`+6.1e-4 ± 4.2e-5`** (`t = 14.5`) | `3.2e-4`, `5.7e-4` |

- **No arm meets the criterion.**  The largest direct shift, X with `n = 8`, is `16×`
  smaller than the offset.  With the X `maxdim` result of §7.4, no tested setting
  shifts $D$ of a given initial state enough to explain it.
- **Not excluded: the effect of the X time step on the next collapse.**  The probe
  keeps the initial state fixed, but a changed final state also changes the
  probabilities of the next product state.  Bounding this as in §7.4 (trace distance
  $\sqrt{1 - F}$ times the single-sample $D$ range of the next basis) gives
  $\lesssim 1\times 10^{-7}$ for `maxdim_qn`, $\lesssim 7\times 10^{-6}$ for Z with
  `n = 8`, but `2.8e-5` (mean) for X with `n = 8`, above the offset.  The tighter
  variance bound $2\sqrt{1 - F}\,\sigma_D$ ($\sigma_D$: single-sample standard deviation
  in the next basis; Cauchy–Schwarz) gives `8.0e-6` for that arm, `1.1e-5` after the
  factor `4/3` of §7.7.  So one transition can account for at most about two thirds of
  the offset; accumulation over many steps is not bounded.
- **Saturated Z states were not sampled.**  The 16 production Z arms have peak
  $\chi$ `147–194`, below the cap of `200` that `3.91%` of the $\beta = 128$ Z steps
  reach.  At $\beta = 256$, where `maxdim_qn = 300` leaves `0.32%` saturated, the
  offset is compatible with zero (§7.5).
- **Status of the offset: unexplained, statistical fluctuation possible**
  (`p = 0.0063`).  `t(Z - X)` is `-1.40, -1.33, -2.83, -1.02` at
  $\beta = 8, 32, 128, 256$: always negative, so a small common cause is not ruled
  out.
- **Energy is biased by the time step.**  `n = 8` raises $E_{\mathrm{rel}}$ of the
  dense-X step in `16/16` cases, by `1.8%`.  Averaged over both bases this is
  about `+3.3e-4`, comparable to the 95% CI (`3.9e-4`) of $E_{\mathrm{rel}}$ in §7.2,
  which therefore understates the error.  The same average for $D$ is `-6e-7`
  (`0.13σ`), which leaves the $\beta = 128$ suppression unchanged.

---

### 7.7 Archived $\beta = 256$ time-step check (`18850238`) and solver check (`18850237`)

Both ran at `commit = fe29218`, `dirty = 0`, from the step-50 checkpoints of
`18814823` with the production settings of §7.5.  Commands and the decision rule,
written before the run, are in [`COLLAB.md`](../COLLAB.md) §9.

#### Time-step check (32 chains, `probe_zx_arms`)

Archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-probe-zx-arms/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-probe-zx-arms/)
(`224/224` arms `ok`; elapsed `0.94–2.30 h`, maximum `.batch MaxRSS` `1.85 GiB`).

| Arm vs. production (`K = 32`) | $\Delta D$ (mean ± 1σ SE) | `t` | $\Delta E_{\mathrm{rel}}$ (mean ± 1σ SE) | Infidelity (mean, max) | Next-collapse bound $2\sqrt{1 - F}\,\sigma_D$ (mean) |
|---|---|---|---|---|---|
| Z, `n` 4 → 8 | `+2.6e-9 ± 2.0e-7` | `+0.01` | `+4.7e-5 ± 2.2e-5` | `3.3e-5`, `7.6e-4` | `4.0e-7` |
| X, `n` 4 → 8 | `-6.0e-7 ± 2.0e-7` | `-2.96` | `+2.7e-4 ± 1.4e-5` | `2.9e-4`, `5.3e-4` | `3.7e-6` |
| Z, `maxdim_qn` 300 → 400 | `-2.0e-9 ± 2.3e-9` | `-0.85` | `-6.7e-8 ± 2.9e-8` | `3.2e-9`, `1.8e-8` | `7.7e-9` |
| Z, clamped shift | `0` | — | `0` | `0` (identical in `32/32`) | `0` |

- **The suppression stands under the rule.**  The Z/X average of $\Delta D$ is
  $m = -3.0\times 10^{-7} \pm 1.3\times 10^{-7}$, so the extrapolated shift is
  $b = \tfrac43 m = -4.0\times 10^{-7} \pm 1.8\times 10^{-7}$.  It has the sign that
  increases the suppression: $D(0) - D$ goes from $8.4\times 10^{-6}$ to
  $8.8\times 10^{-6}$ and its significance from `3.4σ` to **`3.6σ`** (`3.3σ` if the
  full finite-sweep tail of $D(0)$, $6\times 10^{-7}$, is subtracted; threshold `3σ`).
  Corrected $1 - D/D(0)$ = `0.0149% ± 0.0084%` (95% CI).  The value of §7.5
  remains the measured one.
- **Not covered.**  Initial states are fixed.  Through changed collapse probabilities
  the X time step can shift the mean of the next Z samples by at most `3.7e-6`
  (`4.9e-6` with the factor `4/3`), below $D(0) - D$ (bound of §7.6; the looser range
  bound of §7.4 gives `1.2e-5`).  This covers one transition, not the stationary
  distribution of the chain; only chains run with `n = 8` would test that.  The factor
  `4/3` assumes second order, which two step sizes cannot test.
- **Energy.**  `n = 8` raises $E_{\mathrm{rel}}$ of the X step in `32/32` cases, by
  `1.9%` (`1.8%` at $\beta = 128$, §7.6).  The Z/X average is `+1.6e-4`, or
  `+2.1e-4` extrapolated to zero step, as large as the 95% CI (`2.1e-4`) of
  $E_{\mathrm{rel}}$ in §7.5.

#### Solver check (2 chains, dense-X step, `probe_solver_diag`)

Archived in
[`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-solver-diag/`](../cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b256-solver-diag/)
(elapsed `2.58` and `2.81 h`, maximum `.batch MaxRSS` `2.18 GiB`).  Differences are relative to
the largest budget (`krylovdim = 40`, `nsweeps = 2`); values are chain 1 / chain 2.

| `krylovdim`, `nsweeps` | Local solves at the `krylovdim` limit | $\Delta D$ | $\Delta E_{\mathrm{rel}}$ | Infidelity |
|---|---|---|---|---|
| `10`, `1` (production) | `13.5%` / `13.3%` | `-1.7e-8` / `+8.7e-9` | `+9.8e-7` / `+1.5e-8` | `3.1e-7` / `2.3e-7` |
| `20`, `1` | `5.3%` / `5.4%` | `-1.9e-8` / `-5.1e-9` | `+8.2e-7` / `-2.0e-8` | `3.0e-7` / `2.3e-7` |
| `40`, `1` | `0%` | `-2.3e-8` / `-4.4e-9` | `+8.3e-7` / `-1.3e-8` | `3.0e-7` / `2.3e-7` |
| `10`, `2` | `9.1%` / `8.5%` | `-1.8e-10` / `+9.0e-9` | `+5.6e-8` / `-1.2e-8` | `5.5e-8` / `2.3e-8` |

- **The production solver budget is sufficient for $D$.**  In the last two panels
  ($\Delta\tau$ = `10.24`, `11.52`) `58–61%` of the local solves stop at
  `krylovdim = 10` (at most `42%` in the last two panels at $\beta = 128$, `18760390`),
  but the resulting error of $D$ is at most `1.7e-8`, about `500×` below
  $D(0) - D$.
- The global residual of the production arm (`3.1e-3` / `1.9e-3`) changes by less than
  `10%` with a larger budget, so it is not set by the local solver.  Only two chains
  were tested.
