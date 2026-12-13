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
   $\delta s = \max(0, E_{\mathrm{before}})$ and apply a post-step
   energy-monotonicity guard: exact imaginary-time evolution cannot raise
   energy, so if $E_{\mathrm{after}} > E_{\mathrm{before}} + 10^{-3}$
   (signalling a pole overshoot when $E_{\mathrm{before}} - E_{\min}(\mathrm{sector}) > 1/c$),
   the substep is bisected recursively up to depth 2 (`dt / 2` or `h / 2`,
   capped at 16 bisections per METTS step).  If the energy increase persists
   at depth 2, the step fails loudly with an error instead of accepting a
   pole-corrupted state; because checkpoint resume replays the saved RNG
   stream, recovering a chain that trips this guard requires re-running with
   smaller `tau1`, finer `n` / `qn_substeps`, or `ITE_QN_DYNAMIC_SHIFT=0`.
   Each `evolve_metts` call records `qn_bisections` and
   `max_qn_shift_ratio` ($\max c_{\mathrm{eff}}\max(0,\delta s - E_{\mathrm{fin}})$),
   which is a lower bound on the pole proximity
   $c_{\mathrm{eff}}(\delta s - E_{\min}(\mathrm{sector}))$ since
   $E_{\mathrm{fin}} \ge E_{\min}(\mathrm{sector})$ (actual pole safety is
   enforced by the energy-monotonicity guard).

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
  `qn_bisections` and `max_qn_shift_ratio`) and atomic `.jls` checkpoints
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
| Atomic `.jls` checkpoint/resume, corrupt-tail CSV scrubbing, dynamic walltime guard, and `METTSProblem` site-basis order validation | `test/runtests.jl` | **VERIFIED** |
| Paper-scale $N_B = 29$ Anderson METTS campaign on LMU `kng` reproducing Zima et al. Fig. 3 | `hpc/anderson_metts.sbatch`, §7.1–§7.2 below | **PARTIAL** ($\beta = 32$ archived in §7.1; $\beta = 128$ full 64-chain clean-provenance campaign archived in §7.2; $\beta \in \{2, 8, 256\}$ pending; [`STATUS.md`](../STATUS.md) M3b) |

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
| Thermal excitation energy $\langle H\rangle_{\beta=128} - E_0$ | `0.03381 ± 0.00039` (95% CI, `1σ SE = 1.97e-4`) | Referenced to 24-sweep $E_0 = -9.607556027532$ (remaining sweep-24 tail $\approx 1.4\times 10^{-4}$ from the prep DMRG table below lies within the 95% CI); free $U = 0$ $30\times 30$ bath reference scale (same formula as §7.1 from `bath_semicircular_b1024_tol1e-6.csv`) is `0.034668` (`0.015668` at $\beta = 256$) |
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

- **Decision (`maxdim = 200`, `alternating_xz`):** `maxdim = 400` never saturates
  (`peak_chi = 395 < 400`), providing an exact `cutoff = 1e-11` reference on the
  hot-random $X$-basis trajectory. Capping at `maxdim = 200` cuts wall time by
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
