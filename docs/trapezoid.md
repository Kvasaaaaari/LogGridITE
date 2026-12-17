# The implicit trapezoid step

`trapezoid_step` advances an MPS by one step of the implicit trapezoid rule
for imaginary-time evolution.  The method is Eq. (4) of

> J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye,
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
> Logarithmic Grids*, arXiv:2606.02930.

This note is the formula-level reference for
[`src/trapezoid.jl`](../src/trapezoid.jl).  It is organised as: problem and
conventions (§1), derivation (§2), the linear system the solver is handed
(§3), stability and the logarithmic grid (§4), algorithm (§5), implementation
map (§6), and what is and is not verified (§7).

**Source tags.**  Every formula and every claim is tagged; the tag says who
asserts it:

| tag | meaning |
|---|---|
| `[PAPER]` | stated in the paper; the equation or appendix is named |
| `[RECON]` | our reconstruction — a derivation, a motivation or a choice that the paper does not state |
| `[IMPL]` | current behaviour of this repository, anchored to `file:line` |
| `[UNVERIFIED]` | asserted somewhere in the project, but no stored run establishes it |
| `[F5]`, `[F8]` | finding number in [`reports/audit-2026-11-02.md`](../reports/audit-2026-11-02.md) |

The audit's claim matrix is the arbiter for "does the paper say this": a
`[PAPER]` tag means the paper says it, not that our code reproduces it.

---

## 1. The problem and the conventions

### 1.1 Imaginary time is a spectral filter

With $\hat H=\sum_i E_i|v_i\rangle\langle v_i|$ and
$|\psi(0)\rangle=\sum_i a_i|v_i\rangle$, the solution of

$$
\frac{d}{d\tau}|\psi(\tau)\rangle = -\hat H|\psi(\tau)\rangle
\tag{1}
$$

is

$$
|\psi(\tau)\rangle=\sum_i e^{-E_i\tau}a_i|v_i\rangle
\qquad\text{[PAPER, Eq. (1)]}.
$$

After normalisation, eigenvector $i$ carries weight
$e^{-(E_i-E_0)\tau}|a_i|^2$.  Only two numbers set the difficulty:

$$
\Lambda=E_{\max}-E_0
\quad\text{(fastest rate)},\qquad
\beta=\tau_{\max}
\quad\text{(longest time)} .
$$

Every statement about cost is a statement about $\Lambda\beta$.
A step that is *explicit* must resolve the fastest rate, $\Delta\tau\lesssim
1/\Lambda$, which needs $N_\tau\gtrsim\Lambda\beta$ steps `[PAPER, App. A]`, `[RECON]`.  The
logarithmic grid is the observation that the solution is self-similar in
$\log\tau$: on a panel at distance $\tau$ from the origin, the natural step is
a fraction of $\tau$ itself.

### 1.2 Why the step must be implicit

For an explicit method the step is limited by *stability*, and the limit is a
property of the spectrum, not of the accuracy requested.  On a grid whose step
grows like $\tau$, that limit is violated as soon as $\tau\gtrsim1/\Lambda$ —
in the first or second panel.  The requirement is therefore not a better
explicit method but a method whose amplification factor is bounded on the
whole right half-plane, i.e. **A-stable** `[PAPER, App. A]`.  The trapezoid
rule is the simplest such method; §4 proves the property, and §4.2 collects
the thresholds that make the explicit alternatives fail.

### 1.3 The spectral shift $\hat H_s=\hat H-E_0\hat I$

The paper shifts the Hamiltonian so that the ground-state energy is zero,
i.e. so that $\hat H$ is positive semidefinite `[PAPER]`.  Two separate
statements are involved, and only the second is a numerical one.

**(i) The exact solution is invariant.**  $e^{-\tau(\hat H-s\hat I)}
=e^{s\tau}e^{-\tau\hat H}$ is the same state up to a scalar, for any $s$.
With $s=E_0$ the ground state has zero decay rate and excited components decay
as $e^{-\tau\lambda}$, $\lambda=E-E_0\in[0,\Lambda]$.

**(ii) The discrete step is not invariant, and without the shift it has a
pole.**  For a mode of $\hat H$ with eigenvalue $E$, one step multiplies by

$$
g=\frac{1-\Delta\tau E/2}{1+\Delta\tau E/2},
\qquad\text{pole at } E=-\frac{2}{\Delta\tau}.
$$

For the antiferromagnetic Heisenberg model $\hat H$ is negative definite and
$E_0$ is its most negative eigenvalue, so the pole enters the spectrum as soon
as $\Delta\tau>2/|E_0|$.  The first panel of the benchmark grid
($\tau_{\max}=10$, $P=4$) already has $\Delta\tau=1.25>2/4.258=0.47$; a
completely unshifted (`shift = 0` on bare $\hat H$) run is therefore expected
to diverge `[RECON]`.  No completely unshifted (`shift = 0`) control run is
stored `[F8]`, so the pole divergence remains an analysis rather than a
measurement; for the separate comparison between an **unshifted MPO** $\hat H$
with scalar `shift = E0` (including the `add_cutoff`-compensated control
`compare_trapezoid_unsh-fix_n16.csv`, Job `18090801`) and the distributed
shifted MPO $\hat H_s$, see [`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §2.

With the shift, $\lambda=E-E_0\in[0,\Lambda]$ and the pole is never reached:

$$
a_0\hat I+a_1\hat H=\hat I+\tfrac{\Delta\tau}{2}(\hat H-E_0\hat I)
\quad\Longrightarrow\quad
\text{eigenvalues}=1+\tfrac{\Delta\tau}{2}\lambda\ \ge 1
$$

`[IMPL]` — [`src/trapezoid.jl:241-244`](../src/trapezoid.jl#L241-L244) passes
`a0 = 1 - c*shift` and `a1 = c` with `c = Δτ/2`, so the shifted form is what
the solver sees, and `shift = E0` is a calling convention, not something the
code infers.  Alternatively, constructing an explicitly shifted MPO
$\hat H_s = \hat H - (E_0/L)\sum_{j=1}^L \hat I_j$ (`heisenberg_mpo(sites; shift = E0)`)
and passing `shift = 0.0` keeps $D_H = 5$ and avoids $\mathcal{O}(c|E_0|)$
cancellation inside `trapezoid_rhs` (mandatory for unbiased QN `densitymatrix`
addition on $L = 100$).

### 1.4 Notation

| symbol | meaning |
|---|---|
| $\hat H$, $\hat H_s$ | Hamiltonian MPO; shifted operator $\hat H-E_0\hat I$ |
| $E_0$, $E_{\max}$ | ground-state and largest eigenvalue of $\hat H$ |
| $\Lambda$ | $\Lambda=E_{\max}-E_0$, the spectral width of $\hat H_s$ |
| $\lambda$ | eigenvalue of $\hat H_s$, $\lambda\in[0,\Lambda]$ |
| $\tau$, $\beta$ | imaginary time; $\beta=\tau_{\max}$ |
| $\Delta\tau_k$, $h$ | $k$-th step; panel width $h=\tau_b-\tau_a$ |
| $c$ | $c=\Delta\tau/2$, the trapezoid coefficient |
| $s$ | the shift; $s=E_0$ is the convention for Heisenberg |
| $P$, $n$ | number of panels; number of uniform steps per panel |
| $N_\tau$ | total number of grid points, $N_\tau=nP+1$ |
| $g(z)$, $R(z)$ | amplification factor of the trapezoid; of Heun |
| $\chi$, $D$, $d$, $L$ | MPS bond dimension, MPO bond dimension, local dimension, chain length |
| $\epsilon_{\mathrm{disc}}$ | relative discarded weight (the code's `cutoff`) |
| $m_K$ | GMRES Krylov dimension (the code's `krylovdim`) |

Index conventions, used only where an explicit contraction is needed: MPS bond
indices $\alpha_j$, MPO bond indices $a_j$, physical indices $s_j\in
\{1,\dots,d\}$.  The MPO tensor $W^{[j]s_js_j'}_{a_{j-1}a_j}$ carries the ket
index at prime level 0 and the bra index at prime level 1, which is the
convention of ITensor's `OpSum`/`MPO`.

**Two naming warnings.**  $p$ (Gauss stages, see [`spectral.md`](spectral.md))
and $P$ (panels) are distinguished only by case and must not appear in the same
formula.  And $c$ is $\Delta\tau/2$ *only*; a Legendre coefficient always
carries an index, $c_\mu$.  The full paper-to-code ledger is Appendix B.

---

## 2. From the ODE to Eq. (4)

### 2.1 Integral form

Integrating (1) over one interval and using
$|\psi(\tau_k)\rangle=e^{-\Delta\tau_k\hat H}|\psi(\tau_{k-1})\rangle$ gives

$$
|\psi^{(k)}\rangle-|\psi^{(k-1)}\rangle
=-\int_{\tau_{k-1}}^{\tau_k}\hat H|\psi(\tau)\rangle\,d\tau ,
\qquad \Delta\tau_k=\tau_k-\tau_{k-1}
\qquad\text{[PAPER, Eq. (3)]}.
\tag{2}
$$

### 2.2 Trapezoid rule applied to the integral

Approximate the integral in (2) by the trapezoid rule on its two endpoints:

$$
\int_{\tau_{k-1}}^{\tau_k}\hat H|\psi\rangle\,d\tau
\approx\frac{\Delta\tau_k}{2}\left(\hat H|\psi^{(k)}\rangle
+\hat H|\psi^{(k-1)}\rangle\right).
$$

Rearranging gives the implicit trapezoid (Crank–Nicolson) step

$$
\left(\hat I+\frac{\Delta\tau_k}{2}\hat H\right)|\psi^{(k)}\rangle
=
\left(\hat I-\frac{\Delta\tau_k}{2}\hat H\right)|\psi^{(k-1)}\rangle
\qquad\text{[PAPER, Eq. (4)]}.
\tag{3}
$$

Both a Taylor expansion of $|\psi\rangle$ and the quadrature of (2) lead to
(3) at this order; the integral form is what makes the defect statement of
§2.3 sharp, because the quadrature error is then a property of the integrand,
whose variation is set by the spectrum.

### 2.3 Local defect and second order

Insert the exact solution into (3).  For one mode of $\hat H_s$ with
eigenvalue $\lambda$ on the panel $[\tau_a,\tau_b]$, with
$h=\tau_b-\tau_a$ and $\mu=\lambda h$, the defect is

$$
E_{[\tau_a,\tau_b]}(\lambda)
=e^{-\lambda(\tau_a+\tau_b)/2}
\left[\mu\cosh\frac{\mu}{2}-2\sinh\frac{\mu}{2}\right]
\qquad\text{[PAPER, App. A]}.
\tag{4}
$$

Expanding the bracket,

$$
\mu\cosh\frac{\mu}{2}-2\sinh\frac{\mu}{2}
=\frac{\mu^3}{12}+O(\mu^5)
\quad\Longrightarrow\quad
E=\frac{\mu^3}{12}+O(\mu^5),
\tag{5}
$$

so the local defect is third order and the global error second order — the
same statement as "trapezoid is a second-order method", obtained without a
Taylor remainder.

For large $\mu$ the bracket is $\approx\frac{\mu}{2}e^{\mu/2}$ and
$E\approx\frac{\mu}{2}e^{-\lambda\tau_a}$: the defect *decays* once the mode
has decayed.  Between those limits $E$ stays bounded; for the adjacent dyadic
panels $\tau_a=h$, $\tau_b=2h$ used in Appendix A of the paper,

$$
E(\mu)=e^{-3\mu/2}\left[\mu\cosh\frac{\mu}{2}-2\sinh\frac{\mu}{2}\right],
\qquad \max E\approx0.04 \text{ at } \mu\approx2.1
\qquad\text{[PAPER, App. A]}.
\tag{6}
$$

This boundedness is the reason a fixed number of steps per panel is legitimate
(§4.3).

---

## 3. The linear system handed to the solver

Write $c=\Delta\tau_k/2$ and $s$ for the shift.  Equation (3) becomes

$$
\underbrace{\left[(1-cs)\hat I+c\hat H\right]}_{a_0\hat I+a_1\hat H}|x\rangle
=
\underbrace{(1+cs)|\psi\rangle-c\hat H|\psi\rangle}_{|b\rangle},
\qquad
a_0=1-cs,\quad a_1=c,
\tag{7}
$$

i.e. the library contract $(a_0\hat I+a_1\hat H)|x\rangle=|b\rangle$
`[PAPER, App. B]`, `[IMPL]`
[`src/trapezoid.jl:241-253`](../src/trapezoid.jl#L241-L253).

Three structural facts matter downstream:

1. **The system is nonsingular for every $\Delta\tau$.**  By (7) its
   eigenvalues are $1+\frac{\Delta\tau}{2}\lambda\ge1$, so the conditioning
   degrades only as $1+\frac{\Delta\tau}{2}\Lambda$ — linearly in the step, and
   only through the spectral width `[RECON]`.
2. **$|b\rangle$ is one forward-Euler step of size $\Delta\tau/2$.**  Indeed
   $(1+cs)|\psi\rangle-c\hat H|\psi\rangle
   =(\hat I-\frac{\Delta\tau}{2}\hat H_s)|\psi\rangle$.  The paper uses
   this vector as the initial guess of the iterative solve `[PAPER, App. B]`;
   in the code, `init_guess = :auto` (default) uses `copy(ψ)` on stiff steps
   (`c * spectral_width > 1.0` when `spectral_width` is provided, else
   `c * abs(shift) > 1.0` for `shift != 0`, or `c * Hψ_norm / nψ > 0.5` for
   `shift == 0`) and uses `copy(b)` otherwise (see §5) `[IMPL]`
   [`src/trapezoid.jl:203-204`](../src/trapezoid.jl#L203-L204),
   [`src/trapezoid.jl:217-233`](../src/trapezoid.jl#L217-L233).
3. **The operator is Hermitian but the solve is not a Krylov solve of the full
   vector.**  $\hat H$ is Hermitian, hence so is $a_0\hat I+a_1\hat H$ for real
   $a_0,a_1$; the MPS solve nevertheless works in a sequence of local bases
   and is only *locally* a linear solve.  That is the subject of Appendix A.

---

## 4. Stability

### 4.1 Amplification factor and A-stability

One step multiplies a mode of $\hat H_s$ with eigenvalue $\lambda$ by

$$
g(z)=\frac{1-z/2}{1+z/2},\qquad z=\Delta\tau\,\lambda .
\tag{8}
$$

Since $\left|1-\frac z2\right|^2-\left|1+\frac z2\right|^2=-2\operatorname{Re}z$,

$$
|g(z)|\le1\quad\Longleftrightarrow\quad \operatorname{Re}z\ge0 ,
$$

so on the shifted spectrum $\lambda\ge0$ the step never amplifies:
$\lVert|\psi^{(k)}\rangle\rVert\le\lVert|\psi^{(k-1)}\rangle\rVert$ for every $\Delta\tau$
`[PAPER, App. A]`.

**Definition.**  A method is *A-stable* if its stability region contains the
closed right half-plane $\operatorname{Re}z\ge0$ `[PAPER, App. A]`.  The
trapezoid rule is A-stable by the display above; no explicit method is, since
the stability function of an explicit method is a polynomial, unbounded on
that half-plane `[PAPER, App. A]`.

**What A-stability does not give.**  $g(z)\to-1$ as $z\to\infty$: the
trapezoid rule is A-stable but not L-stable, so the stiffest modes are not
damped, they alternate in sign.  In imaginary time this is harmless, and §4.3
explains why: a mode is stiff only after it has decayed.

### 4.2 The ways a step can fail

All four schemes below are diagonal in the eigenbasis of $\hat H_s$, so each
failure is a statement about a scalar $g$.  Because $\hat H_s$ has a real,
non-negative spectrum, only the positive real axis matters; imaginary-axis
statements are irrelevant here `[RECON]`.

| scheme | amplification | stability condition | on the logarithmic grid |
|---|---|---|---|
| forward Euler | $1-z$ | $z\le2$, i.e. $\Delta\tau\le2/\Lambda$ | fails once $\Delta\tau\Lambda>2$, from the first or second panel `[PAPER, App. A]` |
| Heun (predictor–corrector) | $1-z+\frac{z^2}{2}$ | $0\le z\le2$, i.e. $\Delta\tau\le2/\Lambda$ | fails; see [`heun.md`](heun.md) |
| trapezoid, no shift | Eq. (8) with $z=\Delta\tau E$ | pole at $E=-2/\Delta\tau$; diverges if $\lvert E_0\rvert\ge2/\Delta\tau$ | expected to fail; bare `shift=0` pole run not measured `[F8]` (unshifted-MPO + scalar `shift=E0` control `unsh-fix n=16` in [`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §2) |
| trapezoid, shifted | Eq. (8), $z=\Delta\tau(E-E_0)\ge0$ | none | stable for any $\Delta\tau$ |

The first two rows are the reason the paper needs an implicit method at all;
the third row is the reason the shift is not cosmetic.

### 4.3 The logarithmic grid

The grid used by the benchmarks has $P$ panels with endpoints

$$
0,\ \frac{\tau_{\max}}{2^{P-1}},\ \frac{\tau_{\max}}{2^{P-2}},\ \dots,\ \tau_{\max},
\qquad n \text{ uniform steps per panel}
\qquad\text{[IMPL]}.
\tag{9}
$$

Panel $j$ has width $h_j\asymp\tau_j$ (`[IMPL]`
[`test/mps_bench/heisenberg_common.jl:87-94`](../test/mps_bench/heisenberg_common.jl#L87-L94)), so the dimensionless step seen by a
mode is $\mu=\lambda h_j\asymp\lambda\tau_j$.  Two regimes follow, and they
cover the whole spectrum:

* **Active modes**, $\lambda\tau_j\lesssim1$: then $\mu\lesssim1$, where by
  (5) the defect is $\mu^3/12$ — third order locally.
* **Inactive modes**, $\lambda\tau_j\gg1$: their amplitude is already
  $e^{-\lambda\tau_j}\ll1$, so their (bounded, by (6)) defect contributes
  nothing.  This is also why L-stability is unnecessary: the modes that the
  trapezoid fails to damp are precisely the ones that no longer matter.

Hence the relative accuracy per panel is set by $n$ alone, not by the panel
index, and $P=O(\log(\Lambda\beta))$ panels with $n$ steps each give a global
error $O(n^{-2})$ `[PAPER]`; the argument that turns the bounded local
defect into a uniform global bound is `[RECON]`.

**Our grid versus the paper's.**  The paper's Anderson/METTS runs start from a
panel $[0,0.01]$ `[PAPER, App. D]`, narrow enough to resolve the fastest rate
at $\tau=0$ `[RECON]`.
This repository uses a geometric grid whose first panel is
$\tau_{\max}/2^{P-1}$ `[IMPL]`
[`test/mps_bench/heisenberg_common.jl:63-70`](../test/mps_bench/heisenberg_common.jl#L63-L70):

| | paper (Anderson/METTS) | this repository |
|---|---|---|
| first panel | $[0,0.01]$ `[PAPER, App. D]` | $[0,\tau_{\max}/2^{P-1}]$, e.g. $[0,1.25]$ at $\tau_{\max}=10$, $P=4$ |
| subsequent panels | doubling `[PAPER]` | doubling |
| steps per panel | $n=4$ | $n=4$ (default) |
| $\epsilon_{\mathrm{disc}}$ | $10^{-10}$ | $10^{-10}$ |

The widths differ by two orders of magnitude at the first panel, which is why
the Heun comparison in this repository never crosses its threshold (see
[`heun.md`](heun.md)) and why the recorded $n$-convergence is limited by
truncation rather than by the discretisation (see §7).

---

## 5. Algorithm

One call of `trapezoid_step` performs three operations `[PAPER, App. B]`,
`[IMPL]` [`src/trapezoid.jl:11-39`](../src/trapezoid.jl#L11-L39).

1. **A1 — build the right-hand side (`_trapezoid_rhs_with_norm`).**
   $|b\rangle=(\hat I-\frac{\Delta\tau}{2}\hat H_s)|\psi\rangle$, by one
   MPO–MPS product and one compressed MPS sum (§6.2).  Pre-shifting the MPO
   via $\hat H_s = \hat H - (E_0/L)\sum_{j=1}^L \hat I_j$ (`shift = 0.0`) avoids
   $\mathcal{O}(c|E_0|)$ cancellation in both `apply` and QN `"densitymatrix"`
   addition; when `shift != 0` on `"densitymatrix"`, `add_cutoff` is tightened
   to $\max\!\big(10^{-15},\,\text{cutoff} / \max(1, \text{trace\_scale})\big)$
   with $\text{trace\_scale} = (1+c\cdot\text{shift})^2\|\psi\|^2 + c^2\|\hat H\psi\|^2$
   [`src/trapezoid.jl:120-128`](../src/trapezoid.jl#L120-L128) (note that the
   `1e-15` hard floor caps further scaling once $c|E_0| \gg 10^{2.5}$ at
   `cutoff = 1e-10`).
2. **A2 — solve** $(a_0\hat I+a_1\hat H)|x\rangle=|b\rangle$ with the
   two-site DMRG-style solver (`ITensorMPS.linsolve`).  With `init_guess = :auto`,
   the solver uses `copy(ψ)` on stiff steps (`c * spectral_width > 1.0` when
   `spectral_width` is passed—keeping pre-shifted `H_s` stiff at late times—or
   `c * abs(shift) > 1.0` when `shift != 0`, or `c * ||H_s ψ|| / ||ψ|| > 0.5`
   otherwise) and `copy(b)` in the non-stiff regime
   [`src/trapezoid.jl:217-233`](../src/trapezoid.jl#L217-L233).
3. **A3 — post-process.**  Optionally normalise and, for the
   Anderson/METTS protocol, shift by the energy of the new state for the next
   step `[PAPER, App. D]`.

With $\chi$ fixed, one step costs

$$
O\!\left(L\,D^2 d\chi^3 + L\,D^3 d^2\chi^2 + L\,d^3\chi^3\right)
+ O\!\left(N_{\mathrm{sw}}\,L\,\big[m_K\,(D\chi^3d^2 + D^2\chi^2d^3) + d^3\chi^3\big]\right)
\tag{10}
$$

`[RECON]`: the first term is A1, the `densitymatrix` application
$\hat H|\psi\rangle$ that forms $b$ ($\approx 7$ two-site matvecs per site at
$d = 2$, $D = 5$, so not negligible); the second is A2, $N_{\mathrm{sw}}$
two-site sweeps in which ITensorMPS applies the projected operator
sequentially (left environment, two MPO tensors, right environment;
$O(D\chi^3d^2 + D^2\chi^2d^3)$ per application), the local GMRES does $m_K$
applications and every bond ends in a two-site SVD.  The paper's empirical
statement is stronger than this count: the solve cost is approximately
*independent of $\Delta\tau$* `[PAPER, App. B]`.  Measured in this repository
(`trapezoid_step(...; diagnostics = true)`, L = 16 Heisenberg and L = 8
Hubbard, [`reports/m7-cost-audit-2026-12-17.md`](../reports/m7-cost-audit-2026-12-17.md)
§4) it is not: the unconstrained $m_K$ grows with $\Delta\tau\,\Lambda$
(sublinearly), and with the default `krylovdim = 10` and one GMRES cycle the
local solves hit that ceiling on late panels; a second sweep restores the
local residual.  Combined with (9) the step count is $nP=O(\log\tau_{\max})$,
giving the $O(\log\tau_{\max})$ total cost quoted in the paper's
introduction (up to the slow growth of $m_K$), versus $O(\tau_{\max})$ for a
fixed-step explicit or TDVP evolution `[PAPER, introduction]`.

---

## 6. Implementation map

### 6.1 Functions

| item | location | role |
|---|---|---|
| module and A1/A2/A3 summary | [`src/trapezoid.jl:1-41`](../src/trapezoid.jl#L1-L41) | the three operations, and the "no solver is reimplemented" statement |
| `_trapezoid_rhs_with_norm` & `trapezoid_rhs` | [`src/trapezoid.jl:94-146`](../src/trapezoid.jl#L94-L146) | `(H, ψ, Δτ; shift, maxdim, cutoff, alg, add_alg)`; guards `Δτ > 0`; returns `(; rhs, Hψ_norm)` internally or `rhs::MPS` |
| $c=\Delta\tau/2$ & MPO–MPS product | [`src/trapezoid.jl:102-106`](../src/trapezoid.jl#L102-L106) | `Δτ > 0` check, `apply(H, ψ; alg, maxdim, cutoff)` and `(1 + c*shift)*ψ` |
| `add_alg` default | [`src/trapezoid.jl:112-114`](../src/trapezoid.jl#L112-L114) | `directsum` dense, `densitymatrix` for QN |
| direct sum + truncation | [`src/trapezoid.jl:116-119`](../src/trapezoid.jl#L116-L119) | the direct sum of §6.2 |
| density-matrix addition & `add_cutoff` guard | [`src/trapezoid.jl:120-128`](../src/trapezoid.jl#L120-L128) | the QN path; tightens `add_cutoff` by trace scale when `shift != 0` |
| `trapezoid_step` signature | [`src/trapezoid.jl:192-208`](../src/trapezoid.jl#L192-L208) | includes `init_guess = :auto`, `spectral_width = nothing`, `Δτ > 0` guard |
| `b, Hψ_norm = _trapezoid_rhs_with_norm(...)` | [`src/trapezoid.jl:215`](../src/trapezoid.jl#L215) | A1 |
| `init_guess` stiffness guard | [`src/trapezoid.jl:217-233`](../src/trapezoid.jl#L217-L233) | `:auto` switches from `copy(b)` to `copy(ψ)` on `c*spectral_width > 1`, `c*\|shift\| > 1`, or `c*\|\|Hψ\|\|/\|\|ψ\|\| > 0.5` |
| `linsolve` call | [`src/trapezoid.jl:241-253`](../src/trapezoid.jl#L241-L253) | A2, with `1 - c*shift`, `c` |
| optional `normalize!` & return | [`src/trapezoid.jl:255-259`](../src/trapezoid.jl#L255-L259) | A3; `(; state, rhs, info=(; nsweeps, maxlinkdim))` |

### 6.2 Which library call does what

| operation | call | note |
|---|---|---|
| $|b\rangle=(1+cs)|\psi\rangle-c\hat H|\psi\rangle$ | `apply(H, ψ; alg="densitymatrix", maxdim, cutoff)` then `+` | order matters: pre-shifted `H_s` (`shift = 0`) avoids `c*\|E0\|` cancellation |
| sum of two MPSs | `+` with `alg="directsum"` then `truncate` | dense path `[IMPL, :116-119]`; the bond space is the direct sum, then compressed |
| sum, QN-safe | `+` with `alg="densitymatrix"` | QN path `[IMPL, :120-128]`; scales `add_cutoff` when `shift != 0` (`directsum` unavailable for QN links) |
| $(a_0\hat I+a_1\hat H)|x\rangle=|b\rangle$ | `ITensorMPS.linsolve(H, b, x0, a0, a1; ...)` | Appendix A; `x0` chosen by `init_guess` |
| normalisation | `normalize!(x)` | A3 |
| diagnostics | `maxlinkdim(x)` | returned in `info` |

### 6.3 Minimal call

```julia
using ITensors, ITensorMPS
include("src/solver_diagnostics.jl"); include("src/trapezoid.jl"); using .Trapezoid

sites = siteinds("S=1/2", 10)          # the chain of test/mps_bench/heisenberg_common.jl
os = OpSum()
for j in 1:9
    os += 0.5, "S+", j, "S-", j+1
    os += 0.5, "S-", j, "S+", j+1
    os += 1.0, "Sz", j, "Sz", j+1
end
H = MPO(os, sites)
ψ = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:10])

res = trapezoid_step(H, ψ, 0.1;
                     shift = -4.258035207283,  # E0 of this chain, see test/mps_bench/README.md
                     maxdim = 200, cutoff = 1e-10,
                     nsweeps = 1, krylovdim = 10)
ψ = res.state
```

For the Anderson/METTS protocol, update `shift` after each step with the
energy of the new state and normalise `[PAPER, App. D]`; see Appendix A.

### 6.4 QN-conserving versus dense indices

Both work `[IMPL]`.  The only difference is the addition in A1: for
QN-conserving MPSs the link indices of $|\psi\rangle$ and $\hat H|\psi\rangle$
need not have matching directions, so `directsum` is unavailable and the
density-matrix addition is used instead
[`src/trapezoid.jl:112-128`](../src/trapezoid.jl#L112-L128).  The solve itself
is QN-compatible because `linsolve` builds its local right-hand side with
`dag(prime(b[k], "Link"))`, which flips index arrows; using `conj` instead
would be correct only for dense indices.  The machinery is documented in
[`ref/itensor_symmetry.md`](../ref/itensor_symmetry.md).

---

## 7. Verification status and caveats

Statuses are the audit's, not mine: `MATCH` means the claim was checked
against code or a formula, `UNVERIFIED` means it is asserted without a stored
run, `NOT MEASURED` means no run exists.

| claim | how it was checked | status |
|---|---|---|
| the code solves (3) / Eq. (4) of the paper | `_trapezoid_rhs_with_norm` builds `b=(1+c s)ψ-cHψ`; `linsolve(H,b,x0,1-c s,c)` | MATCH |
| the $n$-steps-per-panel grid of the paper is what the benchmarks use | `panel_grid`, [`heisenberg_common.jl:95-102`](../test/mps_bench/heisenberg_common.jl#L95-L102) | MATCH |
| one step agrees with the dense solution of the same linear system | Test A | recorded; table is print-only `[F5]` |
| QN and dense indices agree | Test A2 (`\|ΔE\| = 8.4e-12` at $N=8$); distributed shifted MPO `H_s` at $L=100$ (`18090799–18090801`, finalized `18438277`) | **RESOLVED** (`2026-11-20`; [`paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §2, [`benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §2.1) |
| the evolved state converges as $O(n^{-2})$ | Test C (`N=8,10`); $L=100$ QN `H_s` (`9.24e-4 -> 2.22e-4 -> 8.86e-5` at $\tau=64$ for $n=4,8,16$) | MATCH (`2026-11-20` on $L=100$ with `H_s`) |
| a second sweep changes the result only at the truncation floor | old benchmark note | **UNVERIFIED** — no stored output `[F5]` |
| an unshifted step diverges | bare `shift=0` pole run not stored `[F8]`; unshifted-MPO (`H` + scalar `shift=E0`, `add_cutoff` compensated `compare_trapezoid_unsh-fix_n16.csv`, Job `18090801`) measured in [`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §2 | **NOT MEASURED** (bare `shift=0` `[F8]`); unshifted-MPO control measured (`2026-11-20`) |
| the solve cost is approximately independent of $\Delta\tau$ | paper, App. B | not measured here |
| the overlap-error metric saturates near $1.5\times10^{-8}$ | double-precision argument | `[RECON]` |

Caveats that follow from the code rather than from the paper:

1. **`cutoff` is a relative discarded weight.**  ITensor discards singular
   values until $\sum_{\text{discarded}}s_i^2\le
   \epsilon_{\mathrm{disc}}\sum_i s_i^2$; this is the paper's "discarded
   weight" `[PAPER, App. B]`, `[IMPL]`.
2. **`nsweeps` counts full sweeps.**  `nsweeps=1` is one forward plus one
   backward pass; the paper's "one DMRG-style sweep per step" is this default
   `[PAPER, App. B]`, `[IMPL]`.
3. **`gmres_maxiter` counts Krylov cycles**, following KrylovKit's `maxiter`:
   `maxiter=1` is one subspace of size `krylovdim`, `maxiter=2` adds a
   restart.
4. **The shift is not enforced.**  `shift=0.0` is the default, so a call
   without `shift` silently solves the unshifted problem.  For a negative
   definite $\hat H$ that is the case analysed in §1.3.
5. **The overlap error is not a distance.**  $\sqrt{1-|\langle
   a|b\rangle|^2}$ saturates at $\sim10^{-8}$ in double precision; a value at
   that level means "indistinguishable", not "wrong".
6. **Positivity guard on `Δτ` (`[IMPL]`).**  Both `_trapezoid_rhs_with_norm`
   ([`src/trapezoid.jl:102`](../src/trapezoid.jl#L102)) and `trapezoid_step`
   ([`src/trapezoid.jl:208`](../src/trapezoid.jl#L208)) enforce `Δτ > 0` via
   `ArgumentError`.
7. **Late-time `init_guess = :auto` with pre-shifted `H_s` (`shift == 0.0`).**
   Pass `spectral_width = Λ` when using a pre-shifted MPO $\hat H_s$ so `:auto`
   evaluates `c * spectral_width > 1.0` continuously
   ([`src/trapezoid.jl:222-223`](../src/trapezoid.jl#L222-L223)).  If
   `spectral_width` is omitted and `shift == 0.0`, `:auto` falls back to
   `c * Hψ_norm / nψ > 0.5`
   ([`src/trapezoid.jl:226-229`](../src/trapezoid.jl#L226-L229)), which can
   flip back to `copy(b)` near the ground state as $\|\hat H_s|\psi\rangle\|\to 0$.
8. **What is *not* covered here.**  The higher-order variant is
   [`spectral.md`](spectral.md); the explicit comparison arm is
   [`heun.md`](heun.md); the recorded numbers are in
   [`test/mps_bench/README.md`](../test/mps_bench/README.md#implicit-trapezoid-step-trapezoid_heisenbergjl)
   and the Fig. 1 benchmarks in [`benchmarks_paper_L100.md`](benchmarks_paper_L100.md).

---

## Appendix A. What the delegated solver must do

The linear algebra is not reimplemented: `trapezoid_step` calls
`ITensorMPS.linsolve` `[IMPL, :241-253]`.  This appendix states the contract
the solver has to satisfy, in the minimum needed to read the algorithm.  The
full formulas — mixed-canonical form, environments, projected operator,
projected right-hand side, GMRES recurrences, SVD split — are in
[`ref/custom_linsolver.md`](../ref/custom_linsolver.md) §3–§7, which
also documents the reference implementation that used to live in `src/`.

**Basis.**  At bond $(j,j+1)$ the iterate is put in mixed-canonical form,
$x=\sum\Theta^{s_js_{j+1}}_{\alpha\gamma}
|X_L^\alpha\rangle|s_js_{j+1}\rangle|X_R^\gamma\rangle$, with $|X_L\rangle$
left-orthonormal, $|X_R\rangle$ right-orthonormal.  The identity term of
$a_0\hat I+a_1\hat H$ is then *exactly* $a_0\Theta$, so no identity MPO is
needed.

**Projected operator.**  $\mathcal M^{[j]}(\Theta)$ is the two-site
contraction of $\Theta$ with the MPO tensors $W^{[j]},W^{[j+1]}$ and the
environments $L^{[j]},R^{[j+2]}$, and the local operator is
$a_0\Theta+a_1\mathcal M^{[j]}(\Theta)$.

**Right-hand side.**  $|b\rangle$ must be projected into the *same* basis as
the current iterate, and re-projected whenever the basis changes during the
sweep — the basis moves with $x$, the right-hand side does not.  This is the
one non-obvious requirement, and the reason a generic MPS solver cannot be
reused unchanged.

**Local solve.**  The local problem is non-symmetric, so the solver is GMRES,
not CG; `krylovdim` and `gmres_maxiter` control it, and a local Krylov space
often becomes invariant ("happy breakdown"), in which case the local residual
drops to machine precision early.

**Truncation.**  Each local solution is SVD-split, the centre moves by one
site, and the discarded weight is capped by `cutoff`/`maxdim` — the same
compression as two-site DMRG, which is what makes the sweep affordable.

**One sweep.**  A forward pass followed by a backward pass; `nsweeps` counts
both.  One sweep is what the paper uses; it does not converge the global
system to machine precision, only to the truncation floor.

**QN.**  Contracted indices must have opposite arrows, hence the
`dag(prime(..., "Link"))` construction in `ReducedConstantTerm` — see
[`ref/custom_linsolver.md`](../ref/custom_linsolver.md) §5.1.

**What is *not* reimplemented.**  `src/trapezoid.jl` defines no solver: it
builds $|b\rangle$, sets $(a_0,a_1)$, forwards `nsweeps`/`maxdim`/`cutoff` to
`linsolve` and `krylovdim`/`maxiter`/`tol` to KrylovKit, and applies A3.

---

## Appendix B. Symbol ledger: paper, this note, code

Renames made in this pass, kept here so that a future consistency check
against the paper or the code does not have to reconstruct them.  Code
identifiers are unchanged (the repository is not modified in this pass); the
last column says what to do if they are ever aligned.

| quantity | paper | this note | code | action if renamed |
|---|---|---|---|---|
| Hamiltonian | $\hat H$ | $\hat H$ | `H::MPO` | — |
| shifted operator | $\hat H-E_0\hat I$ | $\hat H_s$ | `heisenberg_mpo(sites; shift = E0)` (production `H_s`) or scalar `shift` keyword | — |
| shift | $E_0$ | $s$ | `shift` | keep: it is a keyword, not an energy |
| spectral width | — | $\Lambda=E_{\max}-E_0$ | — | document only |
| step / panel width | $\Delta\tau_k$, $h$ | same | `Δτ`, `h` | — |
| trapezoid coefficient | — | $c=\Delta\tau/2$ | `c` | — |
| panel endpoints | $a,b$ | $\tau_a,\tau_b$ | local $x\in[-1,1]$ | avoid `a`, `b`: they clash with $a_0,a_1$ |
| panels, steps per panel | $P$, $n$ | $P$, $n$ | `P`, `n` | — |
| grid points | $N$ | $N_\tau$ | — | avoid `N`: it is the chain length in the paper |
| chain length | $L$ | $L$ | `length(H)` | — |
| amplification | $g$ | $g(z)$ | — | Heun's is $R(z)$ |
| dimensionless step | $\mu$ | $z=\Delta\tau\lambda$; $\mu=\lambda h$ in (4)–(6) | — | the paper uses $\mu$ in both roles |
| Krylov dimension | — | $m_K$ | `krylovdim` | avoid `m` |
| Legendre order | $m$ | $\mu$ | `m` (`spectral.jl`) | rename to `mu`, or annotate `spectral.jl:1` |
| Legendre coefficients | — | $c_\mu$ | `c` / `|c_m⟩` | rename to `c_mu` |
| Gauss stages | $p$ | $p$ | `p` | keep, but never beside $P$ |
| nodes and weights | $x_i,w_i$ | same | `rule.x`, `rule.w` | — |
| matrices | — | $V_{i\mu}$, $S_{i\mu}$, $Q$ | `rule.V`, `rule.S` (no `Q`) | `Q` is documentation only |
| discarded weight | — | $\epsilon_{\mathrm{disc}}$ | `cutoff` | avoid `c` |

The two conventions worth enforcing in review: $c$ alone always means
$\Delta\tau/2$, and $p$/$P$ never share a formula.
