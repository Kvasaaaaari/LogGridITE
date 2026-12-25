# METTS for the Anderson impurity model

Minimally entangled typical thermal states (METTS) sample a thermal average with pure
states, each evolved in imaginary time only to $\beta/2$.  This note describes the
METTS engine of this repository and its main application: the double occupancy $D(T)$
of the single-impurity Anderson model with 29 bath sites, down to $\beta = 256$.  It
follows the calculation of Fig. 3 and Appendix D, for $U = 8$ only, of

> J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye,
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
> Logarithmic Grids*, arXiv:2606.02930.

**Results in brief** ($U = 8$, half filling; errors are 95 % confidence intervals):

- $D(T)$ lies below its ground-state value $D(0)$ at all five temperatures.  The
  relative suppression $1 - D(T)/D(0)$ falls from `40.91% ± 0.53%` at $\beta = 2$ to
  `0.0142% ± 0.0083%` at $\beta = 256$ (§7.1).
- From $\beta = 32$ to $256$ the suppression is compatible with $T^2$.  At higher
  temperature it grows more slowly.
- At $\beta = 256$ the suppression is `3.4` standard errors above zero.  It passes the
  time-step rule fixed before the check (`3.6σ` after correction), and the solver and
  bond-dimension errors measured are far smaller (§8).
- One discrepancy is unexplained: at $\beta = 128$ the samples from Z steps and from X
  steps differ by `2.8σ` (§8.6).

**How to read this note.**  §1–§5 give the method, §6–§7 the runs and results,
§8 the accuracy, §9 the cost, §10 what is open, and §11–§12 the code map and the
tests.  Settings, full diagnostics and archive paths of every cluster job are in
[`metts_runs.md`](metts_runs.md), cited below as "runs §k".

**Source tags.**

| tag | meaning |
|---|---|
| `[PAPER]` | stated in Zima et al. (arXiv:2606.02930), or White (2009) / Stoudenmire & White (2010) |
| `[RECON]` | our derivation, numerical guard, or architectural choice not stated in the paper |
| `[IMPL]` | current behaviour of this repository |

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

## 2. Collapse bases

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

## 3. Propagation of one METTS step

### 3.1 QN-Z steps and dense-X steps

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

The rest of this note calls these **QN-Z steps** and **dense-X steps**.

**Separate bond caps.**  `TrapezoidPropagator` and `SpectralPropagator` take `maxdim`
for dense steps and `maxdim_qn` for QN-Z steps (`nothing` = `maxdim`; driver variable
`ITE_MAXDIM_QN`, unset → `ITE_MAXDIM`).  The cap covers the whole trapezoid substep:
the right-hand side (`apply`, `+`/`truncate`) and `linsolve`.  With `maxdim_qn` unset
the chain CSV values are bit-identical to `main` at `7c2e49d`.  The aggregate reports
the saturation rate per basis (`maxdim_sat_rate_qn` against `maxdim_qn`,
`maxdim_sat_rate_dense` against `maxdim`) besides the pooled `maxdim_sat_rate`.

**Discarded weight.**  Each chain CSV row carries `truncerr_sum` and `truncerr_max`:
the sum and the maximum, over all bonds and sweeps of every `linsolve` call in the
accepted trapezoid substeps, of the discarded weight `spec.truncerr` that ITensors
reports for the two-site SVD (relative to the norm of the two-site tensor; read by
`SolverDiagnostics.TruncationObserver`, no numerical effect).  It contains the
truncation from both `cutoff` and the cap, so it is at most `cutoff` per bond when no
bond reaches the cap.  **Not included:** the truncations of the right-hand side
(`apply(H, ψ; alg = "densitymatrix")` and the `+`/`truncate` compression in
`trapezoid_rhs`, which do not return a spectrum), and substeps rejected by the pole
guard of §3.3.  `SpectralPropagator` records `NaN`.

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

### 3.3 Dynamic spectral shift and pole guard

Both MPOs are shifted by the ground-state energy, $\hat H_s = \hat H - E_0\hat I
\succeq 0$.  A trajectory in a conserved sector with $E_{\min}(\mathrm{sector}) > E_0$
still has $\langle\psi|\hat H_s|\psi\rangle > 0$ at large $\tau$.  Without a further
shift $\delta s$, large panels suffer from slow algebraic convergence of Radau IIA
collocation when $h(E_{\min}(\mathrm{sector}) - E_0) \gg 1$, or from a badly scaled
right-hand side of the implicit system.

Let $E_{\mathrm{before}}$, $E_{\mathrm{after}}$ be $\langle\hat H_s\rangle$ before and
after a substep, $E_{\mathrm{fin}}$ its value at the end of the trajectory, and $c$
half the substep width ($\Delta\tau/2$ for the trapezoid, $h/2$ for the spectral
step).  The operator $\hat I + c(\hat H_s - \delta s\,\hat I)$ (trapezoid) or
$I_p \otimes \hat I + c\,\tilde S \otimes (\hat H_s - \delta s\,\hat I)$ (spectral,
$\mu_k$ the eigenvalues of $\tilde S$) has a pole when an eigenvalue $\lambda$ of
$\hat H_s$ satisfies $\lambda - \delta s \le -1/c$, or
$\operatorname{Re}(1 + c\mu_k(\lambda - \delta s)) \le 0$.  The engine treats the two
kinds of step differently (`_trapezoid_substep`, `_spectral_substep`,
[`src/metts.jl`](../src/metts.jl)) `[RECON]`, `[IMPL]`.

**Dense steps: the shift is clamped.**  The ground state ($\lambda = 0$) is in the
Hilbert space, so the shift is capped such that this mode stays positive definite with
margin $1 - \eta_{\mathrm{safe}}$ (`safe_shift_eta = 0.6`):

$$
\delta s_{\mathrm{trap}} = \operatorname{clamp}\!\left(E_{\mathrm{before}},\,0,\,\frac{\eta_{\mathrm{safe}}}{c}\right),
\qquad
\delta s_{\mathrm{spec}} = \operatorname{clamp}\!\left(E_{\mathrm{before}},\,0,\,\frac{\eta_{\mathrm{safe}}}{c\max_k\operatorname{Re}\mu_k}\right),
\tag{7}
$$

and `check_hpd_shift = true` is enforced inside `trapezoid_step` / `spectral_step`.

**QN-Z steps: the shift is free, and a guard follows.**  States below
$E_{\min}(\mathrm{sector})$ are absent from the block, so
$\delta s = \max(0, E_{\mathrm{before}})$.  This keeps $|R(E_{\min})| \ge 1$, so the
trapezoid, whose amplification factor $R$ tends to $|R(\infty)| = 1$, cannot amplify
excited modes relative to the sector minimum.  After each substep it is checked
whether

1. the energy rose: $E_{\mathrm{after}} > E_{\mathrm{before}} + 10^{-3}$, or
2. the pole came close: $c_{\mathrm{eff}}\max(0, \delta s - E_{\mathrm{after}}) > \eta_{\mathrm{safe}}$.

Here $c_{\mathrm{eff}} = c$ for the trapezoid and
$c_{\mathrm{eff}} = c\max_k\operatorname{Re}\mu_k$ for the spectral step, as in Eq. (7).
Either one bisects the substep, up to depth 2 and at most 32 bisections per METTS
step.  If the energy rise or a crossing
$c_{\mathrm{eff}}(\delta s - E_{\mathrm{after}}) \ge 1$ persists at depth 2, or the
budget is used up, the step stops with an error.  A resumed chain replays the saved
random numbers, so such a chain must be rerun with a smaller `tau1`, a finer `n` /
`qn_substeps`, or `ITE_QN_DYNAMIC_SHIFT=0`.

**The guard is not a proof of pole safety.**  Since
$E_{\mathrm{after}} \ge E_{\mathrm{fin}} \ge E_{\min}(\mathrm{sector})$, check 2 is a
lower bound on the true proximity $c_{\mathrm{eff}}(\delta s - E_{\min}(\mathrm{sector}))$.
The recorded `max_qn_shift_ratio`
($\max c_{\mathrm{eff}}\max(0, \delta s - E_{\mathrm{fin}})$) is a tighter lower bound,
and high-energy random initial states can exceed 1 there at step 1 although every
substep passed.  This is accepted during burn-in.  After burn-in,
`run_stage_aggregate` requires `max_qn_shift_ratio <= safe_shift_eta` for every step
(**pole gate**, R-22): it writes `post_bi_max_qn_srat`, `post_bi_qn_srat_violations`
and `qn_pole_gate` to `metts_summary.csv`, prints `FAIL` and exits non-zero on a
violation.

---

## 4. The Anderson impurity model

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

### 4.2 Two star geometries

[`test/mps_bench/anderson_common.jl`](../test/mps_bench/anderson_common.jl)
implements two exact star-geometry MPS mappings of Eq. (8) `[RECON]`, `[IMPL]`:

| Property | `:two_branch_fermion` (default) | `:electron` (`[PAPER, App. D]` oracle) |
|---|---|---|
| Site ordering | $\text{bath}_\uparrow\,(|\varepsilon|\downarrow) \mid d_\uparrow \mid d_\downarrow \mid \text{bath}_\downarrow\,(|\varepsilon|\uparrow)$ | $\varepsilon < 0\,(\uparrow) \mid d \mid \varepsilon = 0 \mid \varepsilon > 0\,(\uparrow)$ |
| Site type & count | `Fermion`, $L = 2(N_B + 1)$ ($60$ for $N_B = 29$), $d = 2$ | `Electron`, $L = N_B + 1$ ($30$ for $N_B = 29$), $d = 4$ |
| MPO bond dimension $D_H$ | $D_H = 4$ (center $d_\uparrow\text{–}d_\downarrow$ bond $D_H = 3$) | $D_H = 6$ |
| QNs on $Z$-steps | Separate $U(1)_{N_\uparrow} \times U(1)_{N_\downarrow}$ (`NfUp`, `NfDn`) | $U(1)_N \times U(1)_{S^z}$ (`Nf`, `Sz`) |

### 4.3 Double occupancy

The primary thermal observable in Zima et al. Fig. 3 is the impurity double
occupancy

$$
D(T) = \langle n_{d\uparrow}\,n_{d\downarrow} \rangle_\beta
\tag{10}
$$

and its relative suppression $1 - D(T)/D(0)$ (where $D(0) = \langle\psi_0|n_{d\uparrow}n_{d\downarrow}|\psi_0\rangle$
is obtained from the DMRG ground state) `[PAPER, Fig. 3]`, `[IMPL]`.

---

## 5. Statistics and checkpointing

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

## 6. Production runs

### 6.1 Settings

All production runs use $N_B = 29$, $U = 8$, $\varepsilon_d = -4$, the two-branch
fermion geometry ($L = 60$), and the settings below.

| Setting | Value |
|---|---|
| Propagator | `TrapezoidPropagator`, $\tau_1 = 0.01$, `n = 4` substeps per panel, dynamic shift on |
| Local solver | `nsweeps = 1`, `krylovdim = 10`, `gmres_maxiter = 1`, `gmres_tol = 1e-6` |
| Truncation | `cutoff = 1e-11`, `maxdim = 200`; at $\beta = 256$ also `maxdim_qn = 300` |
| Collapse | `AlternatingXZBasis`, `hybrid_qn = true` |
| Chains | independent 1-core chains, half started cold (`cold_dmrg`), half hot (`hot_random`) |

The temperature sets the length of the grid and, through the last panel, the largest
step $\Delta\tau_{\max}$:

| $\beta$ | Panels / steps / $\Delta\tau_{\max}$ | Chains × steps | Burn-in | Samples $N$ | Jobs | Record |
|---|---|---|---|---|---|---|
| 2 | `8 / 32 / 0.09` | `32 × 200` | 15 | 5920 | `18685357`, `18685358` | runs §3 |
| 8 | `10 / 40 / 0.36` | `32 × 150` | 15 | 4320 | `18685359`, `18685360` | runs §3 |
| 32 | `12 / 48 / 1.44` | `32 × 100` | 15 | 2696 | `18658232`–`18658234` | runs §1 |
| 128 | `14 / 56 / 5.76` | `64 × 50` | 10 | 2558 | `18662807`, `18670813`, `18670814` | runs §2 |
| 256 | `15 / 60 / 11.52` | `64 × 50` | 10 | 2531 | `18814823`, `18814824` | runs §5 |

A few chains stopped early at the walltime guard: 4 at $\beta = 32$, 1 at
$\beta = 128$ and 4 at $\beta = 256$.  Their samples are used.  The $\beta = 32$ run
was submitted from a checkout with uncommitted changes (`dirty = 13`, R-10); all
others have `dirty = 0`.

### 6.2 Ground-state reference

The reference is a 24-sweep DMRG at $\chi = 200$ (`18662807`, runs §2):
$E_0 = -9.607556027532$, $D(0) = 5.936168548294\times 10^{-2}$,
$\operatorname{var}(H) = 1.24\times 10^{-6}$.

It is not fully converged in sweeps.  The estimated remaining change is
$\approx -1.4\times 10^{-4}$ in $E_0$ and $\lesssim 6\times 10^{-7}$ in $D(0)$.  Both
matter only at the lowest temperatures (§7.2, §8.5).  The archived $\beta = 32$ summary
still uses an older 14-sweep reference ($D(0) = 5.936254\times 10^{-2}$); this note
converts it to the 24-sweep values.

---

## 7. Results

### 7.1 Double occupancy

![Double occupancy and its suppression against temperature](../test/fig/figures/fig3_anderson_metts_NB29_U8.png)

*Fig. 3 of this repository, made by
[`scripts/plot_anderson_metts.py`](../scripts/plot_anderson_metts.py) from the archived
CSVs ([PDF](../test/fig/figures/fig3_anderson_metts_NB29_U8.pdf)).  In panel (b) the Z-only and X-only markers are drawn at $0.90\,T$ and $1.11\,T$
for visibility; all three points of one $\beta$ have the same temperature, so compare
only the pooled points with the $T^2$ line.*

| $\beta$ | $T$ | $D(T)$ (95 % CI) | $1 - D(T)/D(0)$ (95 % CI) | Above zero |
|---|---|---|---|---|
| 2 | `0.5` | `3.50746e-2 ± 3.13e-4` | `40.9137% ± 0.5265%` | `158.5σ` |
| 8 | `0.125` | `5.29755e-2 ± 1.42e-4` | `10.7580% ± 0.2393%` | `91.7σ` |
| 32 | `0.03125` | `5.87397e-2 ± 3.50e-5` | `1.0478% ± 0.0590%` | `36.2σ` |
| 128 | `0.0078125` | `5.93188e-2 ± 9.08e-6` | `0.0722% ± 0.0153%` | `9.43σ` |
| 256 | `0.00390625` | `5.93533e-2 ± 4.95e-6` | `0.0142% ± 0.0083%` | `3.40σ` |

`σ` is the standard error between chains.  It contains no systematic error; those are
in §8.

**Low temperature: compatible with $T^2$.**  A Fermi liquid has
$1 - D(T)/D(0) \approx (T/T_*)^2$.  The ratios of consecutive points test this (`1σ`
errors):

| From → to | Ratio of suppressions | $T^2$ law |
|---|---|---|
| $\beta = 256 \to 128$ | `5.1 ± 1.6` | `4` |
| $\beta = 128 \to 32$ | `14.51 ± 1.59` | `16` |
| $\beta = 32 \to 8$ | `10.27 ± 0.31` | `16` |
| $\beta = 8 \to 2$ | `3.80 ± 0.05` | `16` |

The first two agree with $T^2$ within `1σ`.  The scale is $T_* \approx 0.29$–$0.31$ from
$\beta = 32$ and $128$, and `0.33 ± 0.05` from $\beta = 256$.

**Higher temperature: slower than $T^2$.**  The last two ratios are far below 16.  We
read this as the crossover out of the Kondo regime: heating destroys the screening of
the impurity spin and localises the electron, which lowers $D$ (a Pomeranchuk-type
effect; the paper does not use this term).  At $\beta = 2$ the suppression is already
`40.9%`.

### 7.2 Energy

| $\beta$ | $E_{\mathrm{rel}} = \langle\hat H\rangle_\beta - E_0$ (95 % CI) | Same quantity at $U = 0$ |
|---|---|---|
| 2 | `2.70704 ± 0.01750` | `2.787191` |
| 8 | `0.64989 ± 0.00507` | `0.641831` |
| 32 | `0.15113 ± 0.00150` | `0.15182` |
| 128 | `0.03381 ± 0.00039` | `0.034668` |
| 256 | `0.01515 ± 0.00021` | `0.015668` |

The $U = 0$ column gives only the scale of the bath energy; the two columns are not
expected to agree.

**At $\beta = 128$ and $256$ the quoted intervals understate the error.**  Two known
corrections are not included, and both would raise $E_{\mathrm{rel}}$: the unconverged
tail of $E_0$ ($\approx 1.4\times 10^{-4}$, §6.2) and the time step (§8.2).  The
time-step shift alone is about as large as the interval.

### 7.3 Sampling quality

| $\beta$ | split-$\hat R$ of $D$ | $\tau_{\mathrm{int}}$ (mean, max) | $N_{\mathrm{eff}}$ | $\operatorname{Var}(D_Z)/\operatorname{Var}(D_X)$ |
|---|---|---|---|---|
| 2 | `1.00045` | `0.532`, `0.767` | `5633` of `5920` | `10.99` |
| 8 | `1.00100` | `0.579`, `0.787` | `3817` of `4320` | `7.23` |
| 32 | `1.00415` | `0.615`, `1.349` | `2333` of `2696` | `3.81` |
| 128 | `1.01841` | `0.743`, `2.767` | `1970` of `2558` | `2.77` |
| 256 | `1.0257` | `0.778`, `2.465` | `1898` of `2531` | `2.37` |

Successive samples are nearly independent ($\tau_{\mathrm{int}} = 0.5$ means fully
independent), somewhat less so at low temperature.  Cold and hot chains start
`9–23σ` apart in energy and agree within a few steps, well inside the burn-in.  Any
burn-in between 5 and 25 steps gives the same $D$ within one standard error.

X steps give less noise than Z steps.  Every X product state puts the impurity in an
equal-weight superposition of its four occupations, with $D = 1/4$ at $\tau = 0$, which
removes the skewed tail of the Z samples.

### 7.4 Comparison with the paper

The table compares the suppression $s = 1 - D(T)/D(0)$ with Fig. 3 of the paper at
$U = 8$.  The paper prints no table, so its values were read from the vector graphics of
the figure (arXiv v1).  Both columns give 95 % CIs of the sampling error.

| $\beta$ | Paper | This work | Difference |
|---|---|---|---|
| 2 | `39.57% ± 0.40%` | `40.91% ± 0.53%` | `4.1σ` |
| 8 | `10.15% ± 0.15%` | `10.76% ± 0.24%` | `4.3σ` |
| 32 | `0.936% ± 0.031%` | `1.048% ± 0.059%` | `3.3σ` |
| 128 | `0.0537% ± 0.0056%` | `0.0722% ± 0.0153%` | `2.3σ` |
| 256 | `0.0124% ± 0.0029%` | `0.0142% ± 0.0083%` | `0.4σ` |

The shape of the curve and the $T^2$ law agree, and the scale $T_*$ agrees within about
`15%`.  Our suppression is
nevertheless larger at every temperature, and at $\beta = 2$, $8$ and $32$ the
difference is not statistical.

**Settings.**  Bath, $\varepsilon_d = -U/2$, first panel `0.01`, `n = 4`, one sweep and
Krylov dimension 10 are the same.  The paper covers $U \in \{8, 10, 12, 15\}$ down to
$\beta = 1024$ with about 50 000 to 15 000 samples per point; we have $U = 8$ down to
$\beta = 256$ with 5920 to 2531.  The scaling collapse with $T_K(U)$ is therefore not
reproduced.

> **Status of the explanation: inferred, not confirmed.**  The paper does not state its
> collapse basis or its ensemble.  Asking the authors is item R-50 in
> [`STATUS.md`](../STATUS.md) §7.

**Suspected cause: a fixed particle number.**  Write $N = N_\uparrow + N_\downarrow$ and
$M = N_\uparrow - N_\downarrow$.

- *A Z collapse cannot change $N$ or $M$.*  $\hat H$ conserves both, so the evolved state
  has the same $N$ and $M$ as its product state, and so has every occupation pattern it
  can collapse to.  A chain that collapses only in Z keeps the values of its first state
  forever.  The paper starts each chain from a product state sampled from the ground
  state, which has $N = 30$, $M = 0$.  With Z collapses only, it would sample the
  **canonical** average of this one sector.
- *An X collapse changes them.*  An X product state is a superposition of all
  occupations, so the next Z collapse can end in another sector.  Our alternating chains
  sample the **grand canonical** average over all sectors (§2).

**Why the fixed sector has a larger $D$.**  In the grand canonical average most of the
weight lies in sectors with $M \ne 0$: $\langle M^2\rangle$ is `14.0`, `10.8` and `8.0` at
$\beta = 2$, $8$, $32$.  A net spin polarises the impurity like a magnetic field, and two
electrons of equal spin cannot share the impurity orbital, so $D$ falls.  By spin
symmetry the leading effect is quadratic,

$$
D(M) \approx D_{M=0} - \kappa M^2, \qquad
D_{M=0} - D_{\mathrm{gc}} \approx \kappa\,\langle M^2\rangle .
$$

Fixing $M = 0$ removes the states with $M \ne 0$, which raises $D$ and lowers $s$: the
sign seen in the table.  Fixing $N = 30$ as well adds less than `10%`, because $U$
suppresses the charge response of the impurity.  The effect vanishes for $T \to 0$, where
only the ground-state sector is left, and for an infinite bath, where one unit of $M$
costs nothing.  The bath fit replaces a grand canonical continuum, so the grand canonical
average is the one that represents the original impurity model.

**Check without MPS.**  [`ref/anderson_sector_dqmc.py`](../ref/anderson_sector_dqmc.py)
computes both averages for the same 29-site bath by determinant quantum Monte Carlo.  It
agrees with exact diagonalisation at $N_B = 3$ ($\beta = 2$, $8$).  Errors are `1σ`; data in
[`anderson_sector_dqmc.csv`](../test/fig/data/anderson_sector_dqmc.csv).

| $\beta$ | $D_{\mathrm{sector}} - D_{\mathrm{gc}}$ | $M = 0$ only, any $N$ | $\kappa\langle M^2\rangle$ | $D_{\mathrm{paper}} - D_{\mathrm{ours}}$ | Left unexplained |
|---|---|---|---|---|---|
| 2 | `(8.9 ± 0.1)e-4` | `8.1e-4` | `8.1e-4` | `(8.0 ± 2.0)e-4` | `-0.5σ` |
| 8 | `(3.4 ± 0.1)e-4` | `3.2e-4` | `3.0e-4` | `(3.6 ± 0.8)e-4` | `+0.3σ` |
| 32 | `(4.4 ± 0.4)e-5` | `4.4e-5` | `4.0e-5` | `(6.6 ± 2.0)e-5` | `+1.1σ` |

$\kappa$ comes from the sectors $M = 0$ and $|M| = 2$ at $N = 30$; $|M| = 4$ gives the
same value within `3%`.

- At $\beta = 2$ and $8$ a fixed sector would account for the whole difference.  Our
  suppression moved to that sector is `39.41%` and `10.19%`, against `39.57%` and
  `10.15%` in the paper.
- At $\beta = 32$ it would account for about two thirds (`0.974%` against `0.936%`).  The
  rest is `1.1σ`, so the point is compatible with the explanation but tests it weakly.
- $\beta = 128$ and $256$ were not computed.
- Halving the Monte Carlo time step from `0.1` to `0.05` changes the first column by less
  than `5%` at $\beta = 2$ and $8$; at $\beta = 32$ only `0.1` was run.
- Chains started from a random field and from a field constant in time agree within
  `1.5σ` at every $\beta$.  At $\beta = 32$ this needs about 20 warm-up sweeps (30 were
  used).

A Z-only chain of our own code, started in the ground-state sector, would test the
mechanism inside METTS, but not what the paper did.

---

## 8. Accuracy

The suppression at $\beta = 256$ is $D(0) - D = 8.4\times 10^{-6}$, so every error of
$D$ has to be compared with this number.  §8.1–§8.4 take the error sources one by one,
§8.5 collects them, and §8.6 treats the open discrepancy between Z and X samples.

Most checks repeat a single METTS step from a stored production state with one setting
changed.  They measure the **direct** shift of $D$ for a fixed initial state.  They do
not measure how a changed final state alters the next collapse and thereby the chain;
§8.2 bounds this for one transition.

### 8.1 Bond dimension

| $\beta$ | $\chi$ median Z / X | At the cap Z / X (after burn-in) |
|---|---|---|
| 2 | `13 / 28` | `0% / 0%` |
| 8 | `32 / 83` | `0% / 0%` |
| 32 | `84 / 200` | `0% / 75.1%` |
| 128 | `161 / 200` | `3.9% / 100%` |
| 256 | `210 / 200` | `0.3%` (cap 300) `/ 100%` |

Dense-X steps sit at the cap of 200 at low temperature, yet the cap has almost no
effect on $D$:

| Change of cap | $\beta$ | States | $\Delta D$ of the smaller cap (mean ± 1σ) | Jobs |
|---|---|---|---|---|
| dense X, 200 vs. 400 | 128 | 8 | `+9.9e-9 ± 8.5e-9` | `18715630` |
| dense X, 200 vs. 400 | 128 | 12 | `+1.4e-8 ± 5.5e-9` | `18690467` |
| dense X, 200 vs. 300 | 256 | 1 | `+6.8e-8` | `18690468` |
| QN-Z, 200 vs. 400 | 128 | 16 | `+4.6e-10 ± 7.3e-10` | `18814825` |
| QN-Z, 300 vs. 400 | 256 | 32 | `+2.0e-9 ± 2.3e-9` | `18850238` |

At $\beta = 256$, `72%` of the QN-Z steps (`907` of `1266`) reach $\chi \ge 200$, which is
why they have a cap of their own.  The largest discarded weight per bond after burn-in
is `1.8e-11` for QN-Z and `8.6e-9` for dense X.

The dense-X check at $\beta = 256$ is a single trajectory, and the QN-Z states probed at
$\beta = 128$ ($\chi$ `147–194`) did not include a saturated one.

### 8.2 Time step

The step probes repeat a step with `n = 8` instead of the production value `n = 4`:

| $\beta$ | Step | States | $\Delta D$, `n` 4 → 8 (mean ± 1σ) | $\Delta E_{\mathrm{rel}}$ (mean ± 1σ) |
|---|---|---|---|---|
| 128 (`18814825`) | QN-Z | 16 | `-2.0e-7 ± 2.9e-7` | `+5.2e-5 ± 1.6e-5` |
| 128 (`18814825`) | dense X | 16 | `-1.0e-6 ± 7.9e-7` | `+6.1e-4 ± 4.2e-5` |
| 256 (`18850238`) | QN-Z | 32 | `+2.6e-9 ± 2.0e-7` | `+4.7e-5 ± 2.2e-5` |
| 256 (`18850238`) | dense X | 32 | `-6.0e-7 ± 2.0e-7` | `+2.7e-4 ± 1.4e-5` |

**The suppression at $\beta = 256$ stands.**  The rule was fixed before the run
([`COLLAB.md`](../COLLAB.md) §9.2): average the Z and X shifts, extrapolate to zero step
with the factor $4/3$ of a second-order method, and require at least `3σ` afterwards.
The extrapolated shift is $-4.0\times 10^{-7} \pm 1.8\times 10^{-7}$.  It makes the
suppression slightly larger: `0.0149% ± 0.0084%`, or `3.6σ`; `3.3σ` if the full
remaining error of $D(0)$ is subtracted as well.  The value quoted in §7.1 is the
measured, uncorrected one.  At $\beta = 128$ the same average is `-6e-7` (`0.13σ`) and
changes nothing.

**The energy is biased.**  Halving the step raises $E_{\mathrm{rel}}$ of every dense-X
step tested, by `1.8%` at $\beta = 128$ and `1.9%` at $\beta = 256$.  Averaged over both
bases this is `+3.3e-4` and `+1.6e-4` (`+2.1e-4` extrapolated at $\beta = 256$), against
95 % intervals of `3.9e-4` and `2.1e-4`.

**What a fixed initial state cannot show.**  A state changed by the finer step also has
different collapse probabilities.  If $F$ is the fidelity between the two final states
and $\sigma_D$ the standard deviation of a single sample in the next basis, the mean of
the next sample moves by at most $2\sqrt{1 - F}\,\sigma_D$ (Cauchy–Schwarz).  For the
dense-X step this gives:

| $\beta$ | Bound, mean over states | With the factor $4/3$ | Compare with |
|---|---|---|---|
| 128 | `8.0e-6` | `1.1e-5` | Z–X offset `1.65e-5` (§8.6) |
| 256 | `3.7e-6` | `4.9e-6` | $D(0) - D$ = `8.4e-6` |

One transition therefore cannot remove the suppression at $\beta = 256$.  The bound does
not cover the accumulated effect on the stationary distribution of the chain.  Only
chains run entirely with `n = 8` would test that.  The factor $4/3$ is also assumed, not
tested: that needs a third step size.

### 8.3 Local solver

Each two-site solve stops after at most 10 Krylov vectors.  In the last panels many
solves hit this limit: `36–42%` in the last three at $\beta = 128$, `58–61%` in the last
two at $\beta = 256$.  The effect on $D$ is still negligible.  Against the largest budget
tested (`krylovdim = 40`, two sweeps), two states at each temperature give
$|\Delta D| \le 5.4\times 10^{-8}$ at $\beta = 128$ (`18760390`,
[`reports/m7-cost-audit-2026-12-17.md`](../reports/m7-cost-audit-2026-12-17.md)) and
$|\Delta D| \le 1.7\times 10^{-8}$ at $\beta = 256$ (`18850237`, runs §7), about 500 times
below $D(0) - D$.

The global residual of the implicit system ($10^{-3}$) hardly changes with the budget,
so it is not set by the local solver.

### 8.4 Pole gate

After burn-in the largest pole ratio (§3.3) is `0.130`, `0.278`, `0.347` and `0.368` at
$\beta = 2, 8, 128, 256$, below the limit of `0.6`.  The $\beta = 32$ run predates this
column, so the gate cannot be evaluated there (R-49).  Hot chains exceed 1 at step 1 for
$\beta \ge 128$; this lies in the burn-in.  At $\beta = 256$ the largest QN-Z energy after
burn-in also shows directly that no pole was crossed (runs §5).

The gate says nothing about time-step accuracy.  At ratio $r$ the trapezoid factor
$(1 + r)/(1 - r)$ exceeds $e^{2r}$, by `3.7%` at $r = 0.368$.

### 8.5 Error budget at $\beta = 256$

| Source | Size in $D$ | Share of $D(0) - D$ | Effect on the suppression |
|---|---|---|---|
| Statistics (`1σ`) | `2.5e-6` | `29%` | either sign |
| Remaining sweeps in $D(0)$ | $\lesssim$ `6e-7` | $\lesssim$ `7%` | lowers it |
| Time step, direct (`n = 4`, extrapolated) | `4.0e-7 ± 1.8e-7` | `5%` | correcting raises it |
| Dense-X cap 200 (one state, vs. 300) | `7e-8` | `0.8%` | — |
| Local solver | $\le$ `1.7e-8` | `0.2%` | — |
| QN-Z cap 300 | `2e-9` | `0.02%` | — |
| Time step through the next collapse, one transition (next Z sample) | $\le$ `4.9e-6` | $\le$ `58%` | unknown sign, upper bound |
| Time step, accumulated over the chain | not measured | — | — |

The statistical error dominates the measured terms.  `3.4σ` establishes that a
suppression is present, but its size is known only to about `±60%` (95 % CI).

### 8.6 The Z–X offset at $\beta = 128$

Samples after Z and after X collapses must have the same mean.  The paired difference
over chains tests this:

| $\beta$ | $D_Z - D_X$ (mean ± 1σ) | $t$ | $p$ |
|---|---|---|---|
| 2 | `+4.3e-4 ± 3.0e-4` | `+1.44` | `0.160` |
| 8 | `-1.7e-4 ± 1.2e-4` | `-1.40` | `0.172` |
| 32 | `-4.0e-5 ± 3.0e-5` | `-1.33` | `0.192` |
| 128 | `-1.65e-5 ± 5.8e-6` | **`-2.83`** | `0.0063` |
| 256 | `-3.4e-6 ± 3.4e-6` | `-1.02` | `0.31` |

At $\beta = 128$ the offset is `38%` of $D(0) - D = 4.29\times 10^{-5}$.  The suppression
itself does not depend on it: Z samples alone give `0.0860% ± 0.0213%` and X samples alone
`0.0584% ± 0.0144%`, each more than `8σ` above zero.  If the whole offset came from the
X samples, the pooled $D$ would be off by `8.2e-6` (`1.8σ`).

**No tested setting explains it.**  The criterion, fixed before the main probe
(`18814825`), was a mean shift of at least `5e-6` with $|t| \ge 3$:

| Setting changed | $\lvert\Delta D\rvert$ (mean) | Job |
|---|---|---|
| dense-X cap 200 → 400 | `9.9e-9` | `18715630` |
| dense-X sweeps 1 → 2 | `1.4e-8` | `18690467` |
| QN-Z cap 200 → 400 | `4.6e-10` | `18814825` |
| QN-Z clamped shift | `0` (the clamp never binds) | `18814825` |
| QN-Z `n` 4 → 8 | `2.0e-7` | `18814825` |
| dense-X `n` 4 → 8 | `1.0e-6` | `18814825` |

The largest is 16 times smaller than the offset.  Through the next collapse, the X time
step could account for at most about two thirds of it in one transition (§8.2).

**Status: unexplained.**  A statistical fluctuation is possible ($p = 0.0063$), and the
offset is compatible with zero at $\beta = 256$.  But the difference is negative at all
four temperatures from $\beta = 8$ on, so a small common cause is not ruled out.

---

## 9. Cost

Steady step times (evolution plus collapse) on one node type, `th-cl-rome01n1`
(runs §3), and the total step time of each campaign:

| $\beta$ | QN-Z step | Dense-X step | Campaign | Share of dense X |
|---|---|---|---|---|
| 2 | `8.52 s` | `4.99 s` | `13.72 core-h` | `36.5%` |
| 8 | `15.70 s` | `24.22 s` | `30.48 core-h` | `59.3%` |
| 32 | `35.73 s` | `207.40 s` | `100.60 core-h` | `84.8%` |
| 128 | `60.79 s` | `533.83 s` | `289.27 core-h` | `88.7%` |
| 256 | — | — | `366 core-h` | `87%` |

The campaigns ran on mixed nodes, so their totals are not a benchmark.

- **Up to $\beta = 32$ the bond dimension sets the cost.**  The median $\chi$ of
  dense-X steps grows from 28 to 200 and the step time by `41.6×`.
- **From $\beta = 32$ to $128$ the dense-X step still slows by `2.57×`** although the
  median $\chi$ is at the cap.  The cause is not separated: there are more steps per
  trajectory (48 → 56), more of them are saturated (`75%` → `100%`), and the larger
  $\Delta\tau$ makes the linear systems harder.  The Krylov limit is not the cause; it
  makes the step cheaper.
- **From $\beta = 128$ to $256$ the growth is small:** `1.25×` on `rome01n2`
  (`480.50 s → 599.55 s`) and `1.29×` on Xeon E5-2650 v3 (runs §4).
- **At small $\chi$ QN-Z steps are the slower ones.**  At $\beta = 2$ the overhead of
  block-sparse tensors and of the energy guard exceeds the dense contractions; from
  $\beta = 8$ on the order is reversed.

**Why this geometry and stepper.**  Compared on one node at $\beta = 32$
(`th-cl-hua17`, runs §1), the two-branch fermion geometry is `8.25×` faster than the
electron geometry for the dense-X trajectory (`245.64 s` against `2025.48 s`) and
`1.66×` for the QN-Z one (`46.41 s` against `77.26 s`).  With this geometry the trapezoid
is `1.25×` faster than Radau IIA with $p = 3$ on the dense-X trajectory, and the two agree
on $D$ to `5.8e-6`.  Raising the dense-X cap from 200 to 400 costs `2.2×` at
$\beta = 128$ (runs §4) without a relevant change of $D$.

---

## 10. Open points

1. **Z–X offset at $\beta = 128$:** unexplained (§8.6).
2. **Time step over a whole chain:** untested at both low temperatures.  It needs
   chains run with `n = 8` (§8.2), which would also test one candidate for the offset.
3. **Order of the time-step error:** the factor $4/3$ needs a third step size.
4. **Energy at $\beta = 128$ and $256$:** quote it only together with the time-step and
   $E_0$ corrections (§7.2).
5. **Dense-X cap at $\beta = 256$:** checked on one trajectory only (§8.1).
6. **Difference from the paper:** our suppression is larger; a fixed particle number in
   the paper would explain it within the errors at $\beta = 2$, $8$ and $32$, but this is
   not confirmed (§7.4, R-50).
7. **Driver issues R-49** ([`STATUS.md`](../STATUS.md) §7): among them, the pole gate
   reports `PASS` when no row carries the ratio.

---

## 11. Implementation map

| Component | File | Key symbols |
|---|---|---|
| Logarithmic panel grids | [`src/grids.jl`](../src/grids.jl) | `panel_edges`, `panel_grid`, `panel_edges_by_tau1`, `panel_widths_by_tau1`, `panel_grid_by_tau1` |
| METTS engine | [`src/metts.jl`](../src/metts.jl) | `METTSProblem`, `TrapezoidPropagator`, `SpectralPropagator`, `AlternatingXZBasis`, `WindowedXZBasis`, `RandomOrthogonalBasis`, `collapse_metts!`, `evolve_metts`, `run_metts_chain` |
| MCMC statistics | [`src/mcmc_stats.jl`](../src/mcmc_stats.jl) | `autocorrelation_time`, `binning_analysis`, `split_rhat`, `student_t_975`, `aggregate_chains` |
| Anderson model helpers | [`test/mps_bench/anderson_common.jl`](../test/mps_bench/anderson_common.jl) | `load_anderson_bath`, `anderson_mpo`, `anderson_spectral_width_bound`, `anderson_exact_thermal`, `build_anderson_metts_problem` |
| Production / cluster driver | [`scripts/run_anderson_metts.jl`](../scripts/run_anderson_metts.jl) | 3-stage `prep` / `metts` / `aggregate` driver (`hpc/anderson_metts.sbatch`) |
| Single-step probes | [`ref/probe_zx_arms.jl`](../ref/probe_zx_arms.jl), [`ref/probe_solver_diag.jl`](../ref/probe_solver_diag.jl) | time-step, bond-cap and solver checks of §8 |
| Ensemble check | [`ref/anderson_sector_dqmc.py`](../ref/anderson_sector_dqmc.py) | determinant Monte Carlo, grand canonical against fixed $(N_\uparrow, N_\downarrow)$ (§7.4) |
| Fig. 3 plotting script | [`scripts/plot_anderson_metts.py`](../scripts/plot_anderson_metts.py) | Reproduces [`test/fig/figures/fig3_anderson_metts_NB29_U8.png`](../test/fig/figures/fig3_anderson_metts_NB29_U8.png) (`.pdf`) directly from archived CSVs |

---

## 12. Verification status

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
| Paper-scale $N_B = 29$ campaign on LMU `kng`, Fig. 3 of Zima et al. | `hpc/anderson_metts.sbatch`; results in §7, records in [`metts_runs.md`](metts_runs.md) | **PARTIAL**: five temperatures done; open points in §10 |
