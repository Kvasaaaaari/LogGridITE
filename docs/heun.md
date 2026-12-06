# The explicit Heun (predictor–corrector) step

`heun_step` advances an MPS by one step of Heun's explicit second-order
predictor–corrector method for imaginary-time evolution.  It serves as the
explicit comparison arm for Fig. 2 of J. P. Zima, E. M. Stoudenmire,
S. R. White, O. Parcollet, and J. Kaye, *Fast Tensor Network Imaginary Time
Evolution by Implicit Stepping on Logarithmic Grids*, arXiv:2606.02930, and is
**not** a production stepper for late-time logarithmic grids.  This note is the
formula-level reference for [`src/heun.jl`](../src/heun.jl): role in the paper
and conventions (§1), derivation from the trapezoid rule (§2), stability and
why it fails on the logarithmic grid (§3), the MPS algorithm and method
comparison (§4), implementation map (§5), verification status and caveats (§6),
and the incremental symbol ledger (Appendix A).

**Source tags** (same as [`trapezoid.md`](trapezoid.md) and [`spectral.md`](spectral.md)):
`[PAPER]` stated in arXiv:2606.02930 · `[RECON]` our algebraic derivation or
design choice · `[IMPL]` current repository behaviour (`file:line`) ·
`[UNVERIFIED]` asserted without a stored output · `[F#]` finding in
[`reports/audit-2026-11-02.md`](../reports/audit-2026-11-02.md).

---

## 1. Role in the paper, statement vs reconstruction, and conventions

### 1.1 Narrative order in the paper: why Heun is the Fig. 2 control

In Zima et al., the methods appear in a specific logical sequence:

1. **Method section, Eqs. (1)–(4):** the imaginary-time Schrödinger ODE Eq. (2) is integrated over $[\tau_{k-1},\tau_k]$ to the exact integral equation Eq. (3), and approximating that integral by the two-endpoint trapezoid rule gives the **implicit trapezoid step Eq. (4)** (`[PAPER, Eqs. (1)–(4)]`; see [`trapezoid.md`](trapezoid.md) §2).
2. **Main text, Fig. 2 (explicit control at the same order):** to demonstrate that an *implicit* solver is mandatory on a logarithmic grid, the paper does not compare Eq. (4) against first-order forward Euler in Fig. 2; instead, it introduces **Heun's method** as the *"second-order explicit predictor–corrector version of the trapezoid rule"* `[PAPER, Method & Fig. 2]`.  Because both Heun and the implicit trapezoid rule are globally second-order ($O(\Delta\tau^2)$), Heun's blow-up on the doubling panels of Fig. 2 isolates a pure **stability failure** (lack of A-stability) rather than a first-order accuracy artefact `[RECON]`.
3. **Appendix A (stability threshold and the gap filled here):** when Appendix A proves algebraically why explicit methods fail on a logarithmic grid, it writes out the amplification factor $1 - \Delta\tau\lambda$ and stability limit $\Delta\tau \le 2/\Lambda$ for **forward Euler**, states that any explicit method has a polynomial stability function (hence cannot be A-stable), and proves A-stability of the implicit trapezoid rule — but **never prints the Heun predictor–corrector formulas or Heun's stability polynomial** `[PAPER, App. A]`.  Section 3 below bridges Fig. 2 and Appendix A by showing that Heun's polynomial $R(z) = 1 - z + \tfrac12 z^2$ has the **exact same positive-real-axis stability threshold $\Delta\tau_{\mathrm{crit}} = 2/\Lambda$** as forward Euler `[RECON]`.

### 1.2 What is in the paper versus what is reconstructed

| item | source |
|---|---|
| Heun named as the second-order explicit predictor–corrector version of the trapezoid rule | `[PAPER, Method]` |
| Fig. 2 comparison showing Heun failing on the logarithmic grid while implicit trapezoid remains stable | `[PAPER, Fig. 2]` |
| forward-Euler threshold $\Delta\tau \le 2/\Lambda$ and the theorem that no explicit (polynomial) method is A-stable | `[PAPER, App. A]` |
| explicit predictor–corrector equations (2)–(3) and operator polynomial (4) for $\hat H_s = \hat H - s\hat I$ | `[RECON]` (§2) |
| Heun stability polynomial $R(z) = 1 - z + \tfrac12 z^2$ and proof that its real-axis limit is also $\Delta\tau_{\mathrm{crit}} = 2/\Lambda$ | `[RECON]` (§3.1) |
| two-`apply`, three/four-`_add` MPS decomposition reusing $\hat H\lvert\psi\rangle$, with dense (`directsum`) and QN (`densitymatrix`) paths | `[IMPL]` (§4–§5) |

### 1.3 Notation

Base symbols ($\hat H$, $\hat H_s = \hat H - s\hat I$, $E_0, E_{\max}$, $\Lambda = E_{\max}-E_0$, $\lambda \in [0,\Lambda]$, $\Delta\tau$, $z = \Delta\tau\lambda$, $P, n, \chi, D, d, L, \epsilon_{\mathrm{disc}}$) follow [`trapezoid.md`](trapezoid.md) §1.4.  In [`src/heun.jl`](../src/heun.jl), the shifted operator $\hat H_s$ is written $\hat A = \hat H - s\hat I$ in comments and docstrings, and the step argument `dtau` is bound locally to `h = dtau` `[IMPL]`; this note keeps $\hat H_s$ and $\Delta\tau$ in numbered equations for consistency with [`trapezoid.md`](trapezoid.md) and notes $\hat A$ / $h$ where referencing the code.

---

## 2. From the implicit trapezoid rule Eq. (4) to Heun

On a single step $[\tau_{k-1},\tau_k]$ of size $\Delta\tau = \tau_k - \tau_{k-1}$, the integral form of $\frac{d}{d\tau}|\psi\rangle = -\hat H_s|\psi\rangle$ (`[PAPER, Eqs. (2)–(3)]`) approximated by the two-endpoint trapezoid quadrature is

$$
|\psi^{(k)}\rangle
= |\psi^{(k-1)}\rangle
- \frac{\Delta\tau}{2}\,\hat H_s\Bigl(|\psi^{(k-1)}\rangle + \underbrace{|\psi^{(k)}\rangle}_{\text{unknown}}\Bigr)
\qquad\text{[PAPER, Eq. (4)]} .
\tag{1}
$$

Moving the unknown $|\psi^{(k)}\rangle$ to the left-hand side yields the implicit trapezoid linear system $(\hat I + \tfrac{\Delta\tau}{2}\hat H_s)|\psi^{(k)}\rangle = (\hat I - \tfrac{\Delta\tau}{2}\hat H_s)|\psi^{(k-1)}\rangle$ of [`trapezoid.md`](trapezoid.md) Eq. (3).  **Heun's method** instead replaces the unknown $|\psi^{(k)}\rangle$ inside the right-hand side of (1) by a first-order forward-Euler prediction $|\tilde\psi^{(k)}\rangle$, turning (1) into a two-stage explicit Runge–Kutta (predictor–corrector) step `[PAPER, Method]`, `[RECON]`, `[IMPL]` [`src/heun.jl:8-10`](../src/heun.jl#L8-L10):

$$
\text{Predictor (forward Euler):}\qquad
|\tilde\psi^{(k)}\rangle
= \left(\hat I - \Delta\tau\,\hat H_s\right)|\psi^{(k-1)}\rangle ,
\tag{2}
$$

$$
\text{Corrector (trapezoid average):}\qquad
|\psi^{(k)}\rangle
= |\psi^{(k-1)}\rangle
- \frac{\Delta\tau}{2}\,\hat H_s\Bigl(|\psi^{(k-1)}\rangle + |\tilde\psi^{(k)}\rangle\Bigr) .
\tag{3}
$$

Substituting the predictor (2) into the corrector (3) gives the single-step quadratic operator polynomial `[RECON]`, `[IMPL]` [`src/heun.jl:10`](../src/heun.jl#L10):

$$
\boxed{
|\psi^{(k)}\rangle
= \left(\hat I - \Delta\tau\,\hat H_s + \frac{\Delta\tau^2}{2}\,\hat H_s^2\right)|\psi^{(k-1)}\rangle ,
\qquad \hat H_s = \hat H - s\hat I \ (\equiv \hat A) .
}
\tag{4}
$$

Comparing (4) against the Taylor expansion of the exact propagator $e^{-\Delta\tau\hat H_s} = \hat I - \Delta\tau\hat H_s + \tfrac{\Delta\tau^2}{2}\hat H_s^2 - \tfrac{\Delta\tau^3}{6}\hat H_s^3 + O(\Delta\tau^4)$ shows that the local truncation error is $\tfrac16\Delta\tau^3\hat H_s^3|\psi^{(k-1)}\rangle = O(\Delta\tau^3)$ (twice the magnitude of the implicit trapezoid defect $\tfrac{1}{12}\Delta\tau^3\hat H_s^3$ in [`trapezoid.md`](trapezoid.md) Eq. (5)), so the global error on a uniform grid is **second order, $O(\Delta\tau^2)$**, using only MPO–MPS products and no linear solve `[RECON]`.

---

## 3. Stability and failure on the logarithmic grid

### 3.1 Amplification polynomial and why its threshold matches Appendix A

For an eigenstate $|v\rangle$ of $\hat H_s$ with eigenvalue $\lambda = E - s \ge 0$ (assuming the ground-state shift $s = E_0$, so $\lambda \in [0,\Lambda]$ with $\Lambda = E_{\max} - E_0$), one Heun step (4) multiplies $|v\rangle$ by the second-order Taylor polynomial of $e^{-z}$ (`z = \Delta\tau\lambda \ge 0$) `[RECON]`, `[IMPL]` [`src/heun.jl:20`](../src/heun.jl#L20):

$$
R(z) = 1 - z + \frac{z^2}{2},
\qquad
R(z) - e^{-z} = \frac{z^3}{6} + O(z^4) .
\tag{5}
$$

Compare the three steppers on the positive real axis $z = \Delta\tau\lambda \ge 0$ (`[PAPER, App. A]`, `[RECON]`):

- **Forward Euler (`[PAPER, App. A]`):** $R_{\mathrm{FE}}(z) = 1 - z$ decreases linearly from $R_{\mathrm{FE}}(0)=1$ to $R_{\mathrm{FE}}(2)=-1$, and $|R_{\mathrm{FE}}(z)| > 1$ for $z > 2$.
- **Heun (`[RECON]`):** $R(z) = 1 - z + \tfrac12 z^2 = 1 + \tfrac12 z(z-2)$ is a parabola that stays positive on $\mathbb R$, drops from $R(0)=1$ to its minimum $R(1) = \tfrac12$, returns to $R(2) = +1$, and grows quadratically ($R(z) \sim +\tfrac12 z^2 \to +\infty$) for $z > 2$.
- **Implicit trapezoid (`[PAPER, App. A]`):** $g(z) = \frac{1-z/2}{1+z/2}$ satisfies $|g(z)| \le 1$ for all $\operatorname{Re} z \ge 0$ (A-stable).

Because $R(z) \ge \tfrac12 > -1$ for all $z\in\mathbb R$, the condition $|R(z)| \le 1$ on $z \ge 0$ reduces to $R(z) - 1 = \tfrac12 z(z-2) \le 0$, giving the conditional stability interval `[RECON]`, `[IMPL]` [`src/heun.jl:22-24`](../src/heun.jl#L22-L24):

$$
\boxed{
0 \le z \le 2
\quad\Longleftrightarrow\quad
\Delta\tau \le \Delta\tau_{\mathrm{crit}}
= \frac{2}{\Lambda}
= \frac{2}{E_{\max} - E_0}
\ (\text{for } s = E_0) .
}
\tag{6}
$$

Thus adding the corrector step (3) raises the accuracy from first to second order, but **does not enlarge the real-axis stability interval at all**: Heun's $\Delta\tau_{\mathrm{crit}} = 2/\Lambda$ is identical to the forward-Euler threshold proved in Appendix A of the paper, and like every explicit Runge–Kutta method (whose stability function is a non-constant polynomial), Heun is **not A-stable** ($R(z)\to +\infty$ as $|z|\to\infty$) `[PAPER, App. A]`, `[RECON]`.  (If the Hamiltonian is unshifted and has negative eigenvalues $E < 0$, then $z = \Delta\tau E < 0$ where $R(z) = 1 + |z| + \tfrac12|z|^2 > 1$ amplifies those modes at *every* step size $\Delta\tau > 0$ `[RECON]`.)

### 3.2 Behaviour on the logarithmic grid and the Test C phenomenon `[F9]`

On a logarithmic grid whose panel widths double ($h_j \asymp \tau_j$), the substep $\Delta\tau_j = h_j/n$ grows exponentially with the panel index $j$.  Once $\Delta\tau_j > 2/\Lambda$, every eigenmode with $\lambda > 2/\Delta\tau_j$ has $R(\Delta\tau_j\lambda) > 1$ and is amplified rather than damped by (4) `[PAPER, App. A]`, `[RECON]`.

In [`test/mps_bench/heun_heisenberg.jl:133-174`](../test/mps_bench/heun_heisenberg.jl#L133-L174) (Test C: $N=10$ open Heisenberg chain, $\tau_{\max}=10$, $P=4$, $n=4$), the exact spectrum has $E_0 = -4.258035207283$ and $E_{\max} = 2.25$, so $\Lambda = E_{\max} - E_0 = 6.508035207283$ and

$$
\Delta\tau_{\mathrm{crit}} = \frac{2}{\Lambda} = 0.307312 .
$$

Two subtle points explain what happens in Test C:

1. **Why every step on the $N=10, P=4$ benchmark grid is already above $\Delta\tau_{\mathrm{crit}}$ (`[F9]`).**  As noted in [`trapezoid.md`](trapezoid.md) §4.3, the paper's Anderson/METTS grid starts from a narrow first panel $[0, 0.01]$ where $\Delta\tau \ll \Delta\tau_{\mathrm{crit}}$ `[PAPER, App. D]`, whereas `panel_grid(10.0, 4, 4)` in [`heisenberg_common.jl:95-102`](../test/mps_bench/heisenberg_common.jl#L95-L102) has panel widths $\{1.25, 1.25, 2.5, 5.0\}$ and substeps $\Delta\tau \in \{0.3125, 0.3125, 0.625, 1.25\}$.  Even the smallest step $\Delta\tau_1 = 0.3125$ slightly exceeds $\Delta\tau_{\mathrm{crit}} = 0.307312$, so Test C in `heun_heisenberg.jl` demonstrates instability when all steps exceed the threshold, while the $N=16, P=8$ Fig. 2 driver ([`compare_heisenberg.jl:591-645`](../test/fig/compare_heisenberg.jl#L591-L645), $\Delta\tau_{\mathrm{crit}} = 0.187587$) starts below $\Delta\tau_{\mathrm{crit}}$ ($\Delta\tau_1 \in \{0.0098, 0.0195, 0.0391, 0.0781\}$ for $n=16,8,4,2$) and records the exact threshold crossings $\tau_{\mathrm{crit}} = 0.9375, 1.5625, 2.8125, 5.3125$ in [`test/fig/data/compare_heun_thresholds.csv`](../test/fig/data/compare_heun_thresholds.csv) `[IMPL]`.
2. **Why the state norm decays at first and only explodes in panels 3–4 (`[RECON]`).**  During panels 1 and 2 (steps 1–8, $\Delta\tau = 0.3125$), the stiffest mode has $z_{\max} = \Delta\tau\Lambda = 2.0338$, giving $R(z_{\max}) \approx 1.034$: the top of the spectrum grows by only $3.4\%$ per step while the bulk of the Néel initial state ($0 < z < 2$, where $\tfrac12 \le R(z) < 1$) decays, so $\|\psi\|$ initially *decreases*.  In panel 3 (steps 9–12, $\Delta\tau = 0.625$, $z_{\max} = 4.068 \Rightarrow R(z_{\max}) \approx 5.20$) and panel 4 (steps 13–16, $\Delta\tau = 1.25$, $z_{\max} = 8.135 \Rightarrow R(z_{\max}) \approx 26.0$), the amplified high-energy components multiply by $5\times$ to $26\times$ per step, overtaking the state and driving $\|\psi\|$ to $1.22\times 10^6$ at step 15 (where the loop aborts at `nrm > 1e6`), whereas `trapezoid_step` on the identical 16 steps stays bounded at $\|\psi\| = 0.299$ `[IMPL]`.

---

## 4. Algorithm and comparison across steppers

### 4.1 Operations in one call of `heun_step`

Rather than squaring the MPO $\hat H_s^2$ as in (4) (which would square the MPO bond dimension from $D$ to $D^2$), `heun_step` evaluates the nested predictor–corrector form (2)–(3) and **reuses the vector $\hat H|\psi\rangle$** (`Hpsi`) in both the predictor and the corrector `[IMPL]` [`src/heun.jl:101-116`](../src/heun.jl#L101-L116):

1. **A1 — forward-Euler predictor (2).**  Compute `Hpsi = apply(H, psi; alg, maxdim, cutoff)` and `pred = _add((1 + h * shift) * psi, (-h) * Hpsi; ...)` for $|\tilde\psi\rangle = (1+\Delta\tau s)|\psi\rangle - \Delta\tau\hat H|\psi\rangle$ (1 MPO–MPS product + 1 compressed MPS sum).
2. **A2 — predictor action and Hamiltonian sum.**  Compute `Hpred = apply(H, pred; alg, maxdim, cutoff)` and `Hsum = _add(Hpsi, Hpred; ...)` for $\hat H|\psi\rangle + \hat H|\tilde\psi\rangle$ (1 MPO–MPS product + 1 compressed MPS sum).
3. **A3 — trapezoid corrector (3).**  When `shift == 0`, advance `state = _add(psi, (-0.5 * h) * Hsum; ...)` (1 compressed MPS sum); when `shift != 0`, form `base = _add((1 + 0.5 * h * shift) * psi, (0.5 * h * shift) * pred; ...)` and then `state = _add(base, (-0.5 * h) * Hsum; ...)` (2 compressed MPS sums).
4. **A4 — optional normalisation.**  If `normalize_state = true`, call `normalize!(state)` (default `false`).

### 4.2 Cost scaling and comparison with Trapezoid and Spectral

One call of `heun_step` performs **2 MPO–MPS applications (`apply`) and 3 (`shift == 0`) or 4 (`shift != 0`) compressed MPS additions (`_add`)** (5 or 6 SVD/density-matrix compressions in total, each truncated at `maxdim, cutoff`), with no linear solve `[IMPL]`.  At bond dimension $\chi$, one step costs `[RECON]`

$$
O\!\left(L\,D\,\chi^3 d^2\right) ,
$$

which is cheaper by a factor of $O(m_K)$ than one sweep of `trapezoid_step`.  However, because stability restricts $\Delta\tau \le 2/\Lambda$, reaching imaginary time $\beta = \tau_{\max}$ requires $N_\tau \gtrsim \tfrac12\Lambda\beta = O(\Lambda\beta)$ steps instead of $O(\log(\Lambda\beta))$ steps `[PAPER, App. A]`, `[RECON]`:

| property | Explicit Heun (`src/heun.jl`) | Implicit Trapezoid (`src/trapezoid.jl`) | Spectral Collocation (`src/spectral.jl`) |
|---|---|---|---|
| linear solve per step/panel | none | 1 on $L$ sites (`linsolve`) | 1 on $L+1$ sites (`linsolve`, stage dim $p$) |
| MPO `apply` + MPS `+` per call | 2 `apply` + 3–4 `_add` | 1 `apply` + 1 `+` (for RHS) | 1–2 `apply` + 1–2 `+` (init + endpoint) |
| classical order | $2$ | $2$ | $2p$ |
| amplification factor ($z=\Delta\tau\lambda$ or $h\lambda$) | $1 - z + \tfrac12 z^2$ | $\dfrac{1-z/2}{1+z/2}$ | $(p,p)$ Padé $N_p(-z)/N_p(z)$ |
| A-stable / real-axis limit | **no** ($z \le 2$, $\Delta\tau \le 2/\Lambda$) | **yes** ($\operatorname{Re} z \ge 0$) | **yes** ($\operatorname{Re} z \ge 0$) |
| QN-conserving indices (`hasqns`) | supported (`_add` auto-switches) | supported | supported (zero-charge `Stage` QN) |
| role in this repository | Fig. 2 explicit failure control | primary production stepper | high-order panel stepper |

---

## 5. Implementation map

### 5.1 Functions and locations in [`src/heun.jl`](../src/heun.jl)

| item | location | role |
|---|---|---|
| module header & library check | [`src/heun.jl:1-35`](../src/heun.jl#L1-L35) | equations (2)–(5), real-axis threshold $\Delta\tau \le 2/\Lambda$, `AGENTS.md` library check |
| `_add(a, b; maxdim, cutoff, add_alg)` | [`src/heun.jl:47-56`](../src/heun.jl#L47-L56) | defaults to `directsum` + `truncate` (dense) or `densitymatrix` (`hasqns(a)`) |
| `heun_step` docstring & signature | [`src/heun.jl:58-93`](../src/heun.jl#L58-L93) | `(H, psi, dtau; shift=0.0, maxdim=200, cutoff=1e-10, alg="densitymatrix", ...)` |
| `dtau > 0` guard & `h = dtau` | [`src/heun.jl:94-95`](../src/heun.jl#L94-L95) | rejects non-positive steps |
| `Hpsi`, `pred` ($\lvert\tilde\psi\rangle$) | [`src/heun.jl:102-103`](../src/heun.jl#L102-L103) | A1: `apply(H, psi)` then `_add((1+h*shift)*psi, (-h)*Hpsi)` |
| `Hpred`, `Hsum` ($\hat H\lvert\psi\rangle + \hat H\lvert\tilde\psi\rangle$) | [`src/heun.jl:106-107`](../src/heun.jl#L106-L107) | A2: `apply(H, pred)` then `_add(Hpsi, Hpred)` |
| `base`, `state` (corrector) | [`src/heun.jl:108-113`](../src/heun.jl#L108-L113) | A3: 1 `_add` (`shift == 0`) or 2 `_add` via `base` (`shift != 0`) |
| optional `normalize!` & return | [`src/heun.jl:114-118`](../src/heun.jl#L114-L118) | A4; returns `(; state, predictor = pred, info = (; dtau = h, shift, maxlinkdim))` |

### 5.2 Which library call does what

| operation | call | note |
|---|---|---|
| MPO–MPS product $\hat H\lvert\psi\rangle$, $\hat H\lvert\tilde\psi\rangle$ | `apply(H, psi; alg="densitymatrix", maxdim, cutoff)` | called twice per step (A1 and A2) |
| compressed MPS sum (dense) | `truncate(+(a, b; alg="directsum"); maxdim, cutoff)` | default in `_add` when `!hasqns(a)` `[IMPL, :48-50]` |
| compressed MPS sum (QN-safe) | `+(a, b; alg="densitymatrix", maxdim, cutoff)` | default in `_add` when `hasqns(a)` (`directsum` is unavailable for QNs) `[IMPL, :48,51-52]` |
| state normalisation | `normalize!(state)` | only when `normalize_state = true` |

### 5.3 Minimal call

```julia
using ITensors, ITensorMPS
include("src/heun.jl"); using .Heun

sites = siteinds("S=1/2", 10; conserve_qns = true)  # both dense and QN work
os = OpSum()
for j in 1:9
    os += 0.5, "S+", j, "S-", j+1
    os += 0.5, "S-", j, "S+", j+1
    os += 1.0, "Sz", j, "Sz", j+1
end
H = MPO(os, sites)
ψ = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:10])

# Stable step requires dtau <= 2 / (Emax - E0) ≈ 0.3073 for N = 10
res = heun_step(H, ψ, 0.1;
                shift = -4.258035207283,
                maxdim = 64, cutoff = 1e-10)
ψ = res.state
```

---

## 6. Verification status and caveats

Statuses follow [`reports/audit-2026-11-02.md`](../reports/audit-2026-11-02.md) §2–§3; the recorded numbers live in [`test/mps_bench/README.md`](../test/mps_bench/README.md#explicit-heun-step-heun_heisenbergjl) and [`benchmarks_paper_L100.md`](benchmarks_paper_L100.md).

| claim | how it was checked | status |
|---|---|---|
| Heun is not A-stable; real-axis threshold is $\Delta\tau_{\mathrm{crit}} = 2/\Lambda$ | §3.1 Eq. (5)–(6); $R(z)=1-z+z^2/2 \in [\tfrac12,1]$ on $[0,2]$ | MATCH (formula level) |
| one step ($\Delta\tau = 0.1$) agrees with dense polynomial $R(\Delta\tau\hat H_s)\lvert\psi_0\rangle$ | Test A in `heun_heisenberg.jl` (`overlap_error = 4.215e-8`, matching norms `8.383933439888e-1`) | recorded; print-only `[F4]`, `[F5]` |
| QN and dense indices agree after one Heun step | Test A in `heun_heisenberg.jl` ($\lvert\Delta E\rvert = 3.1\times 10^{-15}$) | recorded; print-only `[F4]`, `[F5]` |
| global error on a uniform grid ($\tau=1$, $n=4,8,16,32$) is $O(\Delta\tau^2)$ | Test B in `heun_heisenberg.jl` (last two log-ratios `2.29`, `2.07`) | recorded; print-only `[F4]`, `[F5]` |
| Heun fails on the logarithmic grid once $\Delta\tau$ crosses $2/\Lambda$ | Test C in `heun_heisenberg.jl` ($N=10, P=4$, all steps $>\Delta\tau_{\mathrm{crit}}$ `[F9]`); Fig. 2 in `compare_heisenberg.jl` ($N=16, P=8$, $n=2,4,8,16$) | **RESOLVED** in `compare_heisenberg.jl` — threshold crossings recorded in `compare_heun_thresholds.csv` (§3.2) |

### Caveats from the implementation

1. **Three (`shift == 0`) or four (`shift != 0`) `_add` compressions per step `[IMPL]`.**  `heun_step` folds the scalar shift into the linear combination coefficients `(1 + h*shift)*psi` in the predictor and `(1 + 0.5*h*shift)*psi + (0.5*h*shift)*pred` in the corrector [`src/heun.jl:102-113`](../src/heun.jl#L102-L113), avoiding separate `Hpsi - shift*psi` additions and skipping the `base` addition altogether when `shift == 0`.
2. **Test B prints three convergence ratios; the benchmark README quotes the last two `[IMPL]`.**  [`heun_heisenberg.jl:128-130`](../test/mps_bench/heun_heisenberg.jl#L128-L130) loops over $n \in (4,8,16,32)$ and prints three ratios ($4\to 8$, $8\to 16$, $16\to 32$); [`test/mps_bench/README.md:167`](../test/mps_bench/README.md#L167) reports the asymptotic pair `2.29, 2.07` ($8\to 16$ and $16\to 32$).
3. **`normalize_state = false` by default `[IMPL]`.**  Because `heun_step` does not normalise unless requested, Test C tracks the raw norm $\|\psi^{(k)}\rangle\|$ directly to detect blow-up (`nrm > 1e6`) [`heun_heisenberg.jl:151-155`](../test/mps_bench/heun_heisenberg.jl#L151-L155).

---

## Appendix A. Incremental symbol ledger

Base symbols follow [`trapezoid.md`](trapezoid.md) Appendix B.  Only additions and divergences in [`src/heun.jl`](../src/heun.jl) are listed below:

| quantity | paper | this note | code (`src/heun.jl`) | note / divergence |
|---|---|---|---|---|
| shifted Hamiltonian | $\hat H - E_0\hat I$ | $\hat H_s = \hat H - s\hat I$ | `A` (in comments); `Hpsi`, `Hpred`, `Hsum`, `base` | `heun.jl` writes `A = H - shift*I`; prose uses $\hat H_s$ to avoid clashing with Butcher / stage matrices |
| time step | $\Delta\tau_k$ | $\Delta\tau$ | `dtau` (assigned to local `h = dtau`) | in `heun.jl`, `h` is the single step $\Delta\tau$, whereas in `spectral.jl` `h` is the panel width |
| predictor state | — | $\lvert\tilde\psi^{(k)}\rangle$ | `pred` (returned as `.predictor`) | called $\|\psi_*\rangle$ or $\|\tilde\psi\rangle$ in comments |
| stability polynomial | — (FE $1-\mu$ in App. A) | $R(z) = 1 - z + \tfrac12 z^2$ | `R(z)` / `R` (`heun_heisenberg.jl:84`) | $z = \Delta\tau\lambda \ge 0$; stable on $z\in[0,2]$ |
| critical step size | $2/\Lambda$ (for FE, App. A) | $\Delta\tau_{\mathrm{crit}} = 2/\Lambda$ | `h_crit = 2 / (Emax - E0)` | identical for Heun and forward Euler on a real spectrum |
