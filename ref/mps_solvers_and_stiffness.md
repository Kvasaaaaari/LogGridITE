# MPS Linear Solvers, Parameter Sizing (`nsweeps`, `krylovdim`), Stiffness, and Bond-Dimension Growth

> [!NOTE]
> **Status: Non-Production Investigation & Pedagogical Reference**  
> This note analyzes the algorithmic structure, accuracy/parameter scaling, stiffness behavior, and bond-dimension ($\chi$) dynamics of the MPS solvers used in this repository (`ITensorMPS.linsolve` in [`src/trapezoid.jl`](../src/trapezoid.jl) and [`src/spectral.jl`](../src/spectral.jl), compared against `ITensorMPS.tdvp` and explicit `heun`).  
> Formula-level derivations of the underlying implementations live in [`custom_linsolver.md`](custom_linsolver.md), [`docs/trapezoid.md`](../docs/trapezoid.md), and [`docs/spectral.md`](../docs/spectral.md).

---

## 1. Error Budget & Parameter Estimation (`nsweeps`, `krylovdim`)

### 1.1 Four-Part Error Budget

After a single implicit step or panel, the distance between the computed MPS $|\psi_{\text{num}}\rangle$ and the exact imaginary-time evolution $|\psi_{\text{exact}}\rangle$ splits into four competing scales:

$$
\varepsilon_{\text{tot}}
\;\lesssim\;
\underbrace{\varepsilon_{\text{time}}(\Delta\tau, p)}_{\text{ODE discretization}}
\;+\;
\underbrace{\varepsilon_{\text{trunc}}(\texttt{cutoff}, \texttt{maxdim})}_{\text{MPS SVD compression}}
\;+\;
\underbrace{\varepsilon_{\text{sweep}}(\texttt{nsweeps}, x_0)}_{\text{outer alternating optimization}}
\;+\;
\underbrace{\varepsilon_{\text{Krylov}}(\texttt{krylovdim}, \texttt{maxiter})}_{\text{inner local GMRES solve}} .
$$

Sizing `nsweeps` and `krylovdim` properly means pushing the algebraic solver errors below the irreducible discretization/compression floor:

$$
\varepsilon_{\text{Krylov}} \;\ll\; \varepsilon_{\text{sweep}} \;\lesssim\; \min\!\big(\varepsilon_{\text{time}},\, \varepsilon_{\text{trunc}}\big).
$$

For this project's Heisenberg benchmark (`cutoff = 1e-10`), a single SVD truncation with discarded-weight threshold $\epsilon_{\text{disc}} = 10^{-10}$ limits state distance to $\sim \sqrt{\epsilon_{\text{disc}}} = 10^{-5}$ (accumulating to overlap error $\sim 10^{-4}$ across a 16-panel trajectory). Local algebraic residuals $\eta_{\text{loc}} \lesssim 10^{-7}\text{--}10^{-6}$ are therefore sufficient unless $\chi$ is pushed to much tighter `cutoff`.

---

### 1.2 Estimating `krylovdim` (Inner Local GMRES Convergence)

At active bond $(j, j+1)$, two-site `ITensorMPS.linsolve` (`krylovdim = m_K`, `maxiter = 1`) solves the projected local linear system $A_{\text{loc}} \Theta = b_{\text{eff}}$ of tensor dimension $D_{\text{loc}} = \chi_L d^2 \chi_R$ (or $\chi_L p d \chi_R$ on the `(Stage, Site 1)` bond in `Spectral`).

#### Case A: `Trapezoid` (Hermitian Positive Definite)

With spectral shift $s = E_0$, $\hat H_s = \hat H - E_0\hat I \succeq 0$. Because the left/right mixed-canonical environment bases $X_L, X_R$ are orthonormal, the local operator

$$
A_{\text{loc}}^{\text{trap}}
= \hat I + \frac{\Delta\tau}{2}\,\mathcal{H}_{s,\text{eff}},
\qquad
\sigma\!\big(\mathcal{H}_{s,\text{eff}}\big) \subset [\lambda_{\min,\text{eff}},\, \lambda_{\max,\text{eff}}] \subseteq [0, \Lambda],
$$

is **Hermitian symmetric positive definite (SPD)** with effective local condition number

$$
\kappa_{\text{loc}}^{\text{trap}}
= \frac{1 + \frac{\Delta\tau}{2}\lambda_{\max,\text{eff}}}{1 + \frac{\Delta\tau}{2}\lambda_{\min,\text{eff}}}
\;\le\; 1 + \frac{\Delta\tau}{2}\Lambda_{\text{loc}} .
$$

Here $\Lambda_{\text{loc}} = \lambda_{\max,\text{eff}} - \lambda_{\min,\text{eff}}$ is the excitation width visible inside the *local* environment subspace $X_L \otimes \mathbb{C}^{d^2} \otimes X_R$ (typically $\mathcal{O}(J\text{--}\text{few } J)$ at low $\chi$, growing toward $\Lambda$ only insofar as the MPS links resolve high-energy multi-spin excitations).

Because $A_{\text{loc}}^{\text{trap}}$ is SPD, GMRES reduces to MINRES and obeys the Chebyshev square-root residual bound after $k$ Krylov steps:

$$
\frac{\|r_k\|_2}{\|r_0\|_2}
\;\le\;
2\left(\frac{\sqrt{\kappa_{\text{loc}}} - 1}{\sqrt{\kappa_{\text{loc}}} + 1}\right)^k
\;\approx\;
2\exp\!\left(-\frac{2k}{\sqrt{\kappa_{\text{loc}}}}\right).
$$

To reduce the local residual by a factor $\eta_{\text{loc}}$, the required Krylov dimension scales as

$$
m_K^{\text{trap}}
\;\gtrsim\;
\frac{1}{2}\sqrt{\kappa_{\text{loc}}^{\text{trap}}}\,\ln\!\left(\frac{2}{\eta_{\text{loc}}}\right).
$$

- **Small steps** ($\frac{\Delta\tau}{2}\Lambda_{\text{loc}} \lesssim 3$, $\kappa_{\text{loc}} \lesssim 4$): $\sqrt{\kappa_{\text{loc}}} \le 2 \implies m_K \approx 7\text{--}10$ reaches $\eta_{\text{loc}} \sim 10^{-6}\text{--}10^{-8}$ in one cycle (`maxiter = 1`).
- **Large late-time steps** ($\Delta\tau \gg 1$): once $|\psi\rangle$ is near the ground state, $b_{\text{eff}}$ is predominantly supported on the smallest eigenvalues where $A_{\text{loc}} \approx 1$, while high-$\lambda_{\text{eff}}$ components have negligible weight in the residual (provided `init_guess` is not contaminated!). Even if $\kappa_{\text{loc}} \sim 30\text{--}100$, one or two sweeps with `krylovdim = 10` drive the smooth modes to the `cutoff` floor.

#### Case B: `Spectral` Option 1 (Non-Hermitian Coupled Stage System)

In [`src/spectral.jl`](../src/spectral.jl#L543-L545), the local operator at physical bonds is

$$
A_{\text{loc}}^{\text{spec}}
= I_p \otimes I_{\text{loc}} + \frac{h}{2}\tilde S \otimes \mathcal{H}_{s,\text{eff}},
\qquad \tilde S = V^{-1}S,
$$

where $\tilde S$ is similar to $Q = S V^{-1} = 2 A_{\mathrm{RK}}$. Two properties make its inner Krylov solve strictly harder than `Trapezoid`:

1. **Non-normal, complex-spectrum $p \times p$ coupling:** $\tilde S$ is non-symmetric; for all $p \ge 2$ its eigenvalues $\lambda_k^{\text{RK}}$ occur in complex-conjugate pairs in $\operatorname{Re} z > 0$, with eigenvector matrix condition number growing rapidly with $p$ ($\operatorname{cond}_2(U) = 46$ at $p=4$, $603$ at $p=6$, $8140$ at $p=8$; [`docs/spectral.md`](../docs/spectral.md#L308-L315)). Under the non-normal GMRES bound,

   $$
   \frac{\|r_k\|_2}{\|r_0\|_2}
   \;\le\;
   \operatorname{cond}_2(X_{\text{loc}}) \cdot \min_{q_k(0)=1} \max_{z \in \sigma(A_{\text{loc}}^{\text{spec}})} |q_k(z)|,
   $$

   two penalties appear simultaneously:
   - the eigenvalues $1 + \frac{h}{2}\lambda_k^{\text{RK}}\lambda_{\text{eff}}$ fan out into a **2D complex wedge** in the right half-plane (destroying real-interval Chebyshev $\sqrt{\kappa}$ scaling and pushing convergence closer to $\mathcal{O}(\kappa)$ in the worst complex directions), and
   - the prefactor $\operatorname{cond}_2(X_{\text{loc}})$ can require several initial Arnoldi steps just to overcome transient non-normal growth before monotonic residual decay sets in.
2. **Step-size multiplier $h = n \Delta\tau$:** On the same logarithmic panel of width $h$, `Spectral` faces a temporal multiplier **$n$ times larger** than `Trapezoid` ($4\times$ to $16\times$ larger $h\Lambda_{\text{loc}}$ per solve), plus $p$ coupled stage modes per local vector.

Consequently, `Spectral` typically needs **`krylovdim` roughly $1.5\times\text{--}2.5\times$ larger than `Trapezoid`** (`15–25` vs. `10` for `p = 4..6`), increasing with $p$.

---

### 1.3 Estimating `nsweeps` (Outer Alternating Subspace Convergence)

Why is a single sweep (`nsweeps = 1`) often inadequate even when every local `gmres_solve` converges to `1e-12`?

At bond $(j, j+1)$, the projected equation $A_{\text{loc}}\Theta = b_{\text{eff}}$ is only exact *given the current left and right environment bases* $X_L^{[1..j-1]}(x)$ and $X_R^{[j+2..L]}(x)$.

- **Sweep 1 lag:** During the first forward pass ($j = 1 \to L-1$), all right environments $R^{[j+2]}, R_b^{[j+2]}$ still come from the **initial guess $x_0$**. If the true solution $|x\rangle$ differs significantly from $x_0$ (either in entanglement structure or because $x_0$ carries spurious stiff modes), the forward pass optimizes against stale right bases and only the backward pass sees updated left bases.
- **Role of `init_guess`:**
  - When `x0` is uncontaminated (`copy(ψ)` in `Trapezoid` on stiff steps, or `copy(rhs)` in `Spectral`), the tangent-space rotation $\|X_{\text{new}} - X_{\text{old}}\|$ per step is bounded by the physical change over $\Delta\tau$, so **`nsweeps = 2`** (two forward–backward sweeps) reliably converges `Trapezoid` to the truncation floor (verified in the $L=100$ QN campaign: `max_chi = 108`, `err = 7.6e-5`).
  - Conversely, when `x0` multiplies $\hat H_s |\psi\rangle$ by $c = h/2$ in the stiff regime ($c|E_0| \gg 1$), `x0` injects an $\mathcal{O}(c\Lambda)$ spurious high-energy component across the entire chain. Cleaning both the local amplitudes and the right/left environment subspaces takes multiple full sweeps; stopping at `nsweeps = 1` leaves residual high-energy entanglement locked into the MPS.
- **Why `Spectral` requires larger `nsweeps` (`3–4` vs. `1–2`):**
  1. Each `Spectral` panel bridges a full width $h = n\Delta\tau$, requiring larger spatial basis rotation than one `Trapezoid` substep.
  2. In Option 1, the `Stage` site sits at position `1` while all physical entanglement lies across sites `2..L+1`. If `init` begins near `rhs` (where the `Stage` bond `(Stage, Site 1)` has rank $1$), the remaining $p-1$ Legendre coefficient states $|c_1\rangle,\dots,|c_{p-1}\rangle$ must be discovered and propagated across all $L$ physical bonds via 2-site sweeps — a global subspace construction across the whole chain that inherently needs **`nsweeps >= 3–4`**.

---

## 2. Understanding MPS Linear Solvers & Multi-MPS Decoupling

### 2.1 DMRG-Style Linear Solver (`ITensorMPS.linsolve` / `ref/custom_linsolver.jl`)

Whereas ground-state DMRG minimizes the Rayleigh quotient $\frac{\langle x|\hat H|x\rangle}{\langle x|x\rangle}$ by solving a sequence of local *eigenproblems* $\mathcal{H}_{\text{eff}}\Theta = E\Theta$, `ITensorMPS.linsolve` enforces a sequence of alternating two-site **Galerkin residual-orthogonality conditions** (`docs/trapezoid.md`, [`ref/custom_linsolver.md`](custom_linsolver.md)),

$$
P_{\mathcal{T}_{(j,j+1)}}\!\Big((a_0 \hat I + a_1 \hat H)|x\rangle - |b\rangle\Big) = 0 ,
$$

where $P_{\mathcal{T}_{(j,j+1)}}$ projects onto the active two-site tensor space at bond $(j, j+1)$.  For a Hermitian positive-definite (SPD) operator such as shifted `Trapezoid`, this local Galerkin condition is equivalent to minimizing the operator energy norm $\frac{1}{2}\langle x|A|x\rangle - \operatorname{Re}\langle x|b\rangle$ (equivalently $\|x - x^\star\|_A$) over the local two-site subspace; for a **non-Hermitian** operator such as coupled `Spectral`, however, Galerkin projection does **not** minimize any global residual norm $\|Ax - b\|_2$ (nor guarantee monotonic decrease of $\|Ax - b\|_2$ across sweeps).  Concretely, each sweep step performs:

1. Maintain $|x\rangle$ in mixed-canonical gauge around bond $(j, j+1)$ so the environment bases $|X_L^\alpha\rangle$ and $|X_R^\gamma\rangle$ are strictly orthonormal.
2. Contract the **operator environments** $L^{[j]}, R^{[j+2]}$ (`ProjMPO`) to represent the local linear map $A_{\text{loc}}(\Theta) = a_0\Theta + a_1 L^{[j]} W^{[j]} \Theta W^{[j+1]} R^{[j+2]}$.
3. Contract the **overlap environments** $L_b^{[j]}, R_b^{[j+2]}$ (`ReducedConstantTerm`, built from $\langle X_L|b\rangle$ and $\langle X_R|b\rangle$) to project the fixed RHS $|b\rangle$ into the *current* basis of $|x\rangle$: $b_{\text{eff}} = (X_L^\dagger \otimes I_{s_j s_{j+1}} \otimes X_R^\dagger)|b\rangle$.
4. Solve $A_{\text{loc}}\Theta = b_{\text{eff}}$ via restarted GMRES (`KrylovKit`), SVD-truncate $\Theta = U S V$ (`maxdim`, `cutoff`), and sweep.

Notice the key structural constraint of this approach: **any auxiliary index appended to $|x\rangle$ shares the SVD bond budget `maxdim` with the physical sites.**

### 2.2 Comparing MPS Solvers in This Repository

| Solver / Method | Local Update Problem | Aux / Stage Representation | Typical Bond Dim $\chi$ (Transient / Asymptotic, $L=100$) | Panel Cost Scaling (per panel) | Stability & Limitation |
|---|---|---|---|---|---|
| **Explicit Heun** ([`src/heun.jl`](../src/heun.jl)) | Direct MPO–MPS apply + sum | None ($L$ sites) | $\chi_{\text{state}}$ ($\lesssim 108$) | $\mathcal{O}(n L D_H \chi_{\text{state}}^3)$ | Conditionally stable: blows up for $\Delta\tau > 2/\Lambda \approx 0.02904$ |
| **Log-Grid 2-Site TDVP** (`ITensorMPS.tdvp`) | Local $\exp(-\Delta\tau H_{\text{eff}})\Theta$ + backward $\exp(+\Delta\tau H_{\text{loc}})C$ | None ($L$ sites, fixed manifold) | $\chi_{\text{state}}$ | $\mathcal{O}(n m_K L D_H \chi_{\text{state}}^3)$ | Tangent-space projector splitting breaks down at large steps ($dt = 2.0$, $dt\Lambda \approx 138$) |
| **Implicit Trapezoid** ([`src/trapezoid.jl`](../src/trapezoid.jl)) | 2-site GMRES on SPD $I + \frac{\Delta\tau}{2}H_s$ | None ($L$ sites) | `3..115` / `108` | $\mathcal{O}(n N_{\text{sw}} m_K L D_H \chi_{\text{state}}^3)$ | A-stable (not L-stable); requires `init_guess = :auto` in stiff regime |
| **Spectral Option 1** ([`src/spectral.jl`](../src/spectral.jl)) | 2-site GMRES on non-normal $(I_p + \frac{h}{2}\tilde S \otimes H_s)$ | 1 extra `Stage` site of dim $p$ ($L+1$ sites) | **`200` (capped)** / `109` | $\mathcal{O}\!\big(N_{\text{sw}} m_K L (D_H+1) (r_{\text{mode}}\chi_{\text{state}})^3\big)$ | A-stable, order $2p$; shared bond $\chi_{\text{stage}} \sim r_{\text{mode}}\chi_{\text{state}}$ hits `maxdim = 200` in transient $\tau \in [4, 64]$ |

### 2.3 Multi-MPS / Decoupled Stage Architectures (Why Cubic vs. Linear Matters)

In Option 1, encoding $|\Psi\rangle = \sum_{\mu=0}^{p-1} |\mu\rangle \otimes |c_\mu\rangle$ on a single chain forces all $p$ Legendre coefficient states to coexist across the same physical bonds. If $r_{\text{mode}} \in [1, p]$ linearly independent spatial modes have non-negligible weight during the transient ($\tau \in [4, 64]$), the shared bond dimension inflates to $\chi_{\text{stage}} \sim r_{\text{mode}} \chi_{\text{state}}$, inflating the 2-site contraction cost by **$r_{\text{mode}}^3$** ($8\times$ even for $r_{\text{mode}} = 2$, matching our empirical finding that $(200/108)^3 \approx 6.3\times$ and the 5 `chi_stage = 200` panels consume ~56–62% of total `Spectral` CPU time).

If instead the $p$ stages are kept as $p$ separate length-$L$ MPSs (so each stays near $\chi_{\text{state}}$), the cubic penalty drops from $(r_{\text{mode}}\chi_{\text{state}})^3$ to **$p\,\chi_{\text{state}}^3$**. Three mathematical routes exist, each with distinct conditioning trade-offs:

1. **Full Nodal Diagonalization (`Option 2`, rejected in [`src/spectral.jl`](../src/spectral.jl#L77-L80)):**
   Diagonalize $Q = S V^{-1} = U \Lambda U^{-1}$ to obtain $p$ decoupled complex systems $(\hat I + \frac{h}{2}\lambda_k \hat H_s)|\phi_k\rangle = (U^{-1}\mathbf 1)_k |\psi_a\rangle$ (only $p/2$ solves needed for even $p$ and real $\hat H$ via complex conjugation).
   *Fatal flaw for large $p$*: $U$ is severely non-orthogonal ($\operatorname{cond}_2(U) = 46, 603, 8140$ for $p=4,6,8$), so reconstructing $|\psi_b\rangle$ or $|\psi_i\rangle$ via compressed MPS sums amplifies truncation noise by $\operatorname{cond}_2(U)$.
2. **Real Schur Block-Decoupling ($Q = Z T Z^T$, orthogonal $Z$ — evaluated as `solver = :schur` in [`src/spectral.jl#L562-L622`](../src/spectral.jl#L562-L622)):**
   Because $Z$ is real orthogonal ($\operatorname{cond}_2(Z) = 1$), transforming stages by $Z$ introduces **zero conditioning loss**. For real $Q$, $T$ is quasi-upper-triangular with $2\times 2$ diagonal blocks (one per complex-conjugate eigenvalue pair). However, $L = 100$ cluster benchmarking ([`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §1) **falsified this scheme in compressed MPS**: forming the upper-triangular block couplings $-c T_{12}\hat H_s|y_2\rangle$ via `apply(H, y_k)` re-introduces $\mathcal{O}(c\Lambda)$ cancellation noise inside block RHS vectors (`err = 6.80e-2` at $\tau=1$, `χ_state = 200`, `558.52 s`), making single-system `:coupled` with `:hw_auto` / `:modal` strictly faster and cleaner.
3. **Multi-MPS Block-Jacobi / Block-Gauss–Seidel / Coupled Stage Sweeps:**
   Maintain $p$ independent length-$L$ MPSs $|c_0\rangle,\dots,|c_{p-1}\rangle$ and iterate outer block sweeps (updating $|c_\mu\rangle$ with `linsolve` against the RHS minus off-diagonal couplings $\frac{h}{2}\sum_{\nu \ne \mu}\tilde S_{\mu\nu}\hat H_s |c_\nu\rangle$, or optimizing $p$ local tensors simultaneously per site pair). Each MPS strictly stays at $\chi_{\text{state}}$, though outer iteration count depends on how strongly $\tilde S_{\mu\nu}$ couples stiff modes when $h\Lambda \gg 1$.

---

## 3. Stiffness in Imaginary-Time Evolution and Implicit MPS Solvers

### 3.1 Physical & Mathematical Origin of Stiffness

An evolution system $\frac{d|\psi\rangle}{d\tau} = -\hat H_s |\psi\rangle$ is **stiff** when its eigenvalue spectrum spans widely separated timescales:

$$
\kappa_{\text{spec}} = \frac{\Lambda}{\Delta_{\text{gap}}} \gg 1,
\qquad
\Lambda = E_{\max} - E_0,
\qquad
\Delta_{\text{gap}} = E_1 - E_0 .
$$

For the $L=100$ spin-$1/2$ Heisenberg chain (`benchmarks_paper_L100.md` §1):
- **Fastest rate:** $\Lambda = 68.8777$, corresponding to local high-energy spin-flip excitations with decay time $\tau_{\text{fast}} = 1/\Lambda \approx 0.0145$.
- **Slowest rate:** the finite-size gap $\Delta_{\text{gap}} \sim \pi v / L \sim \mathcal{O}(10^{-2})$, governing global ground-state convergence out to $\tau_{\max} = 1024$.
- **Stiffness product:** $\Lambda \tau_{\max} \approx 7.05 \times 10^4$.

**The core paradox of stiffness:** For $\tau \gg \tau_{\text{fast}} \approx 0.015$, every high-energy component $e^{-\lambda \tau}$ has already decayed to zero, so the true physical state $|\psi(\tau)\rangle$ moves smoothly on the slow timescale $\mathcal{O}(\tau)$. Nevertheless, **the operator $\hat H_s$ still possesses eigenvalues of size $\Lambda \approx 69$**. Therefore:
- **Stability-limited methods** (explicit Euler, RK4, explicit Heun) are governed by the *dead* eigenvalue $\Lambda$: for Heun, $R_{\text{Heun}}(z) = 1 - z + \frac{1}{2}z^2$ exceeds $1$ as soon as $z = \Delta\tau\,\Lambda > 2 \implies \Delta\tau_{\text{crit}} = 2/\Lambda \approx 0.02904$, regardless of how smooth $|\psi(\tau)\rangle$ is.
- **Tangent-space splitting stiffness (2-site TDVP):** Even though local unitaries/exponentials $e^{-dt H_{\text{eff}}}$ do not blow up linearly, 2-site TDVP splits $\hat H = \hat H_L + \hat H_R$ along the curved, low-rank MPS tangent manifold. When $dt\,\Lambda \gg 1$ (`dt = 2.0`, `dt * Λ ≈ 138` in Fig. 2), non-commuting local projection steps cease to approximate $e^{-dt\hat H_s}$, causing sharp projector breakdown even while $|\psi(\tau)\rangle$ is smooth (`err` jumps from `~1e-3` at `dt = 1.0` to `0.27–0.64` at `dt = 2.0`).

### 3.2 Stiffness Traps Specific to Implicit MPS Solvers

Implicit A-stable schemes remove the explicit step-size explosion ($|R(z)| \le 1$ for all $z = \Delta\tau\lambda \ge 0$), **but stiffness resurfaces in five subtler tensor-network forms**:

1. **A-stability without L-stability ($|R(\infty)| = 1$ vs. $0$):**
   - Both `Trapezoid` ($R_{\text{trap}}(z) = \frac{1-z/2}{1+z/2} \to -1$) and $p$-stage Gauss–Legendre `Spectral` ($R_p(z) \to (-1)^p$) are **A-stable but not L-stable** (unlike Backward Euler or Radau IIA, where $R(\infty) = 0$).
   - Consequently, if early panels ($h\Lambda \lesssim 1$) already damped high-energy modes, large late panels leave them near zero; **however**, if SVD truncation (`cutoff`/`maxdim`) or incomplete `linsolve` sweeps inject even a small $10^{-3}$ spurious high-energy residual at some large step $h$, the A-stable non-L-stable propagator **cannot damp it** — it merely flips its sign by $(-1)$ or $(-1)^p$ while carrying it forward.
2. **Stiff Initial Guess & RHS Amplification (`c * abs(shift) > 1`):**
   - In exact arithmetic, $(I + c\hat H_s)^{-1}(I - c\hat H_s)|\psi\rangle$ maps high-energy modes cleanly with factor $R(z) = \pm 1$.
   - Inside a truncated MPS solver, forming $|b\rangle = (I - c\hat H_s)|\psi\rangle$ (or the unguarded Legendre–Euler guess previously used in `src/spectral.jl`) applies an **unbounded operator of norm $\sim c\Lambda \gg 1$**. Any tiny SVD error $\delta\psi$ in $|\psi\rangle$ gets amplified to $\mathcal{O}(c\Lambda\,\delta\psi)$ inside $|b\rangle$ or `init`.
   - Feeding that amplified vector as `x0` into `linsolve` forces finite-sweep DMRG (`nsweeps = 1..3`) to strip an artificial $\mathcal{O}(c\Lambda)$-tall high-energy entanglement cloud while solving an operator of condition number $\kappa \sim c\Lambda$:
     - In `Trapezoid`, setting `init_guess = :auto` (switching `x0` from `copy(b)` to uncontaminated `copy(ψ)` when $c|s| > 1$ on unshifted `H`, or when $c\|\hat H_s\psi\|/\|\psi\| > 0.5$ on shifted `H_s`; [`src/trapezoid.jl#L215-L221`](../src/trapezoid.jl#L215-L221)) eliminated the `maxdim = 200` lock-in and cut overlap error `20×`.
     - `init_guess = :auto` in [`_resolve_init_mode`](../src/spectral.jl#L344-L360) and [`_build_block_init`](../src/spectral.jl#L379-L402) applies the matching policy to `spectral_step` (`:rhs` when $c|s| > 1, \chi > 1$; `:damped` when $c|s| > 1, \chi = 1$). On $L = 100$, the `init` arm (`18043159`) cut walltime `640.57 s -> 530.45 s` and eliminated the $\tau = 8$ error jump (`2.01e-2 -> 5.32e-3`).
3. **Stiff Cancellation in Endpoint Evaluation:**
   - Evaluating $|\psi_b\rangle = |\psi_a\rangle + (h s)|c_0\rangle - h\hat H|c_0\rangle$ ([`_quadrature_endpoint`](../src/spectral.jl#L330-L340)) forms two canceling terms of norm $\mathcal{O}(h|E_0|) \sim 10^2\text{--}10^3$ via `apply(H, c0)` and MPS addition before cancellation, amplifying truncation errors on `maxdim`-saturated panels (confirmed in `init`, which still peaked at `1.83e-2` at $\tau = 32$).
   - Direct modal evaluation ([`_modal_endpoint`](../src/spectral.jl#L303-L318), $\sum_{\mu=0}^{p-1}|c_\mu\rangle$ at $x=+1$) + `_use_modal_endpoint` ([`src/spectral.jl#L368-L376`](../src/spectral.jl#L368-L376)) resolved this bottleneck on $L=100$: `modal` (`p=6`, `18043160`) cut transient peak error to `3.41e-3` across $\tau \in [4, 128]$ (`437.95 s`, `peak χ_stage = 161`), and `fast` (`p=4`, `2/10`, `18043161`) ran in `218.72 s`, prompting the refined `_use_modal_endpoint` threshold (`c|s| > 100` or `χ_stage >= maxdim` at $p \le 5$).
4. **Local GMRES Over-Solving (`tol = 1e-12` vs. `1e-6`) and Hybrid 2-Site/1-Site Polishing ([`_solve_stage_system`](../src/spectral.jl#L406-L445)):**
   - Default `KrylovKit` tolerance `tol = 1e-12` drives every local 2-site GMRES problem far past the global MPS truncation floor (`cutoff = 1e-10`), wasting inner matrix-vector products on early/late panels where truncation already sets the error scale.
   - Round-2 $L=100$ cluster runs confirmed that relaxing `gmres_tol = 1e-6` (`modal-tol6`, `18087299`) cuts walltime `437.95 s -> 309.27 s` (`1.42×`) with identical 3–4 digit accuracy (`peak χ_stage = 161`, `1.01e-4` final).
   - Pairing a bond-expanding 2-site pass with 1-site DMRG polishing (`2×2s + 1×1s` with `tol_sweep1 = 1e-4` and `gmres_tol = 1e-6`, `modal-hyb`, `18087301`) further eliminates redundant final-sweep two-site SVDs: walltime drops to **`220.96 s`**, **`peak χ_stage = 145`** (`2.79e-3` transient peak, `1.05e-4` final). Local $L=16$ prototyping showed `1×2s + 2×1s` fails at `1.96e-2` while `2×2s + 1×1s` holds `1.71e-4` (`3.14 s` vs `5.04 s`), proving $p=6$ needs at least two 2-site sweeps before locking bond dimensions for 1-site polishing.
   - Finally, combining the updated `:auto` threshold (`c|s| > 100` or `χ_stage >= maxdim`) with `tol = 1e-6` (`fast-v2`, `18087302`) hits **`181.11 s`** (**`3.54×`** vs Base `p=4`, **`2.29×`** vs `Trapezoid n=4`), removing the $\tau = 2.0$ premature-switch spike (`3.14e-2 -> 5.44e-3`) and reducing `χ_stage = 200` saturation to one panel ($\tau = 8$).
5. **Unshifted-MPO Incoherent Density-Matrix Trace Inflation in QN `Trapezoid` ([`src/trapezoid.jl#L102-L129`](../src/trapezoid.jl#L102-L129)):**
   - Because `ITensorMPS` `directsum` is unavailable for `conserve_qns = true` MPSs, `trapezoid_rhs` falls back to `+(ψscaled, (-c) * Hψ; alg = "densitymatrix")`, which forms $\rho_n = \operatorname{Tr}_L(\rho_1) + \operatorname{Tr}_L(\rho_2)$ **without cross-term interference** (`ITensorMPS/src/abstractmps.jl:1424-1449`).
   - When evolving unshifted `H` (`shift = E0 = -44.13` at $L=100$), canceling $\mathcal{O}(c|E_0|)$ terms inflate $\operatorname{Tr}(\rho_n) \approx 1 + 2(c|E_0|)^2 \sim 1.5\times 10^4\text{--}2.5\times 10^5$ across $\tau = 64\text{--}128$. Because both $\operatorname{Tr}(\rho_n)$ and the cooling signal weight $c^2\sigma_H^2(\tau)$ scale as $c^2$, `c^2` cancels out: every substep projects out a fraction $\sim 2\epsilon_{\mathrm{disc}}E_0^2/\sigma_H^2(\tau)$ of cooling directions, accumulating proportionally to step count $n$ and causing the $\tau \in [5, 128]$ cooling lag and `n=16 > n=8 > n=4` error inversion.
   - Hardware-matched $L=100$ cluster runs on identical node `th-cl-262h03n4` proved that **distributed MPO shifting (`heisenberg_mpo(sites; shift = E0)`, `shift = 0.0`)** is required:
     - **`unsh-fix n=16`** (`18090801`, unshifted `H` with `add_cutoff` trace-scale compensation only): exposes `apply(H, ψ)` dynamic-range noise (`||Hψ|| ≈ 44.13`) directly in `b`, locking `χ = 200` from $\tau = 512$, slowing runtime **`2.16×`** (`3510.87 s`), and degrading final error to `9.38e-4`.
     - **`sh n=16`** (`18090800`, distributed shifted MPO `H_s`): stays at `χ = 109 -> 100`, finishes in **`1621.71 s`**, and cuts error by **`78–79×`** over `v1` at $\tau = 64, 128$ (`8.86e-5`, `1.04e-4`), restoring monotonic $O(n^{-2})$ convergence ([`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §2).

---

## 4. Mechanism of Bond-Dimension ($\chi$) Growth and Collapse (`Trapezoid` vs. `Spectral`)

In the $L=100$ QN Heisenberg campaign (`docs/benchmarks_paper_L100.md`, starting from the $\chi = 1$ Néel state at `cutoff = 1e-10`, `maxdim = 200`), `Trapezoid` and `Spectral` exhibit markedly different bond-dimension trajectories despite tracking the same physical evolution:
- **`Trapezoid (n=4)` (`compare_trapezoid_n4.csv`):** `1 -> 3` ($\tau \le 0.06$) $\to$ `15` ($\tau=1$) $\to$ `59` ($\tau=8$) $\to$ **peak `115`** ($\tau=48$) $\to$ relaxes to **`108`** ($\tau=96..1024$).
- **`Spectral (p=4, 6)` (`compare_spectral_p{4,6}.csv`):** `5 -> 31/34` ($\tau=1$) $\to$ `64/95` ($\tau=2$) $\to$ **`200` ceiling** ($\tau=4..64$) $\to$ collapses to **`109`** (`state_maxlinkdim = 101`, $\tau=512..1024$).

Three distinct mechanisms govern this behavior:

### 4.1 Physical Entanglement Growth and Transient Overshoot (Exact Trajectory)

1. **Quasi-local singlet dressing ($\tau \lesssim 1$):** The Néel state $|\uparrow\downarrow\uparrow\downarrow\dots\rangle$ is a $\chi = 1$ product state with zero entanglement entropy ($S = 0$) and broad energy support. At small $\tau$, $e^{-\tau\hat H} \approx \hat I - \tau\hat H + \frac{\tau^2}{2}\hat H^2 - \dots$ spreads correlations over an imaginary-time distance $\ell_{\text{corr}}(\tau)$ bounded by local Heisenberg couplings, dressing bonds into short-range singlets ($\chi: 1 \to 3 \to 15$).
2. **Critical logarithmic growth ($\tau \sim 1 \dots L/v$):** The 1D spin-$1/2$ antiferromagnetic Heisenberg chain is gapless ($c = 1$ Luttinger liquid / $SU(2)_1$ CFT with spinon velocity $v = \pi J/2 \approx 1.57$). As $\tau$ increases, imaginary time cools excitations down to energy scale $\sim 1/\tau$, extending the correlation length $\xi(\tau) \sim v\tau$ until finite-size saturation at $\xi \sim L$:
   $$S(\tau) \sim \frac{c_{\text{eff}}}{6}\ln\big(\min(v\tau,\, L)\big) \implies \chi_{\text{exact}}(\tau) \sim \exp\!\big(S(\tau)\big)$$
   saturation around $v\tau \sim L \iff \tau \sim 60\text{--}100$ directly matches the observed saturation scale in `Trapezoid`.
3. **Why $\chi(\tau)$ temporarily overshoots $\chi_{\text{gs}}$ (`115` at $\tau=48$ vs. `108` at $\tau=1024$):** At intermediate $\tau$, $|\psi(\tau)\rangle = \alpha_0|\psi_{\text{gs}}\rangle + \sum_{k\ge 1}\alpha_k(\tau)|\psi_k\rangle$ is a coherent superposition of the ground state and long-wavelength low-lying spinon excitations. Because the Schmidt rank of a superposition scales additively across distinct many-body states, $\chi$ rises slightly above the pure ground-state requirement before $e^{-(E_k-E_0)\tau}$ filters out those excited modes and drops $\chi$ back to `108`.

### 4.2 Why `Trapezoid` and `Spectral` Diverge During the Transient ($\chi_{\text{state}}$ vs. $\chi_{\text{stage}}$)

- **Single-state representation (`Trapezoid`):** Each solve updates one physical MPS $|\psi(\tau+\Delta\tau)\rangle$, so $\chi_{\text{trap}}(\tau) \approx \chi_{\text{state}}(\tau)$.
  - *(Failure mode in archived dense run):* Feeding `x0 = copy(b)` with `nsweeps = 1` in the stiff regime ($\frac{\Delta\tau}{2}\Lambda \gg 1$) injected a broad high-energy excited superposition; because `Trapezoid` is not L-stable ($R_{\text{trap}}(\infty) = -1$), that artificial entanglement never decayed and pinned $\chi = 200$.
  - *(Dense vs. QN tail):* Without `conserve_qns = true`, rounding/truncation noise scatters into $S^z_{\text{tot}} \ne 0$ sectors, inflating the small singular-value tail relative to exact block-sparse sectors.
- **Multi-mode extended representation (`Spectral` Option 1):** Solving $|\Psi\rangle = \sum_{\mu=0}^{p-1} |\mu\rangle \otimes |c_\mu\rangle$ forces all $p$ Legendre coefficient MPSs to share the same physical bond dimensions, giving the joint Schmidt-rank bound
  $$\chi_{\text{stage}}(\tau) \;\le\; \sum_{\mu=0}^{p-1} \chi\!\big(|c_\mu\rangle\big) \;\sim\; r_{\text{mode}}(\tau)\,\chi_{\text{state}}(\tau) .$$
  This explains all three regimes of `Spectral`'s $\chi_{\text{stage}}$ curve:
  1. **Early phase ($\tau \le 2$):** Physical $\chi_{\text{state}}$ is small ($3\text{--}20$) and panel width $h$ is small ($\le 1$), so `chi_stage` ($5 \to 64$ or $95$) is $\sim 2\text{--}5\times$ larger than `Trapezoid` yet remains below `200`.
  2. **Transient multi-mode peak ($\tau \in [4, 64]$):** Under quadrature endpoint updates, truncated $|c_0\rangle$ errors are amplified by $-h\hat H_s$ and re-fed into the next panel, pushing $\chi_{\text{stage}}$ straight into `maxdim = 200` (`baseline` and `init`). Eliminating this feedback with `endpoint = :modal` at $p = 6$ (`modal` arm, `18043160`) kept $\chi_{\text{stage}} \le 161$ across the entire trajectory — proving that the `maxdim = 200` saturation itself was partly feedback-driven rather than purely intrinsic physical multi-mode rank.
  3. **Rank-1 ground-state collapse ($\tau \ge 256$):** Once excited modes decay and $\hat H_s|\psi_{\text{gs}}\rangle = 0$, the exact panel trajectory becomes constant in shifted time ($|\psi(\tau)\rangle \approx |\psi_{\text{gs}}\rangle$), sending $|c_0\rangle \to |\psi_{\text{gs}}\rangle$ and $|c_{\mu\ge 1}\rangle \to 0$. Active mode count collapses to $r_{\text{mode}} = 1$, and `chi_stage` drops cleanly from `200` to `109` (`state_maxlinkdim = 101`). *(The collapse itself is basis independent: nodal copies $\sum_i |i\rangle \otimes |\psi_{\text{gs}}\rangle$ are also rank $1$ on the stage bond. Preconditioning by $V^{-1}$ matters for Galerkin consistency of the truncated sweep; see [`algorithm_tutorial.md`](algorithm_tutorial.md) §4.2 and §5.3.)*

### 4.3 Mechanical Enabler: Two-Site SVD Adaptivity vs. One-Site Rank Freezing

In both `Trapezoid` and `Spectral`, `ITensorMPS.linsolve` performs two-site sweeps (`Θ = x[j] * x[j+1]` followed by `svd(Θ; maxdim, cutoff)`). Forming the two-site tensor expands the effective bond space by up to a factor of $d = 2$ (or $p$ on `(Stage, Site 1)`), allowing the solver to **both grow $\chi$ organically** as excitations/modes enter (`1 -> 115` / `200`) and **shrink $\chi$ automatically** (`115 -> 108` / `200 -> 109`) whenever trailing Schmidt weights fall below `cutoff`—without requiring manual bond-padding or subspace-expansion heuristics needed in purely 1-site DMRG/TDVP.

