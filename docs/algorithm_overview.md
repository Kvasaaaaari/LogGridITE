# Algorithmic Overview: Implicit Log-Grid Imaginary-Time Evolution with MPS

> **Status:** Concise review overview (for explicit Butcher tableaux, block-MPO channel matrices, and full multi-index environment recurrences, see the companion pedagogical tutorial in [`../ref/algorithm_tutorial.md`](../ref/algorithm_tutorial.md)).  
> **Audience:** Researchers familiar with tensor networks (TNs), numerical linear algebra (NLA), and ordinary differential equations (ODEs).  
> **Goal:** Explain *why* this algorithmic route is structured the way it is—how each design layer is forced by a concrete mathematical or low-rank compression limitation of the layer before it, and how the Abelian MPS formulation directly specifies a non-Abelian $SU(2)$ solver architecture on `Telum.jl`.

---

## 1. Imaginary-Time Evolution as a Sliding Spectral Filter

Integrating the imaginary-time Schrödinger equation $\partial_\tau |\psi(\tau)\rangle = -\hat H |\psi(\tau)\rangle$ on an $L$-site lattice projects an initial state $|\psi_0\rangle = \sum_n \alpha_n |E_n\rangle$ toward the ground state of a Hermitian Hamiltonian $\hat H$ with spectrum $E \in [E_0, E_{\max}]$. Because physical observables depend only on the normalized ray $|\psi(\tau)\rangle / \|\psi(\tau)\|$, shifting $\hat H \mapsto \hat H_s = \hat H - E_0\hat I$ multiplies the exact continuous trajectory by a harmless scalar $e^{E_0\tau}$ while rendering the excitation spectrum non-negative:

$$
|\psi(\tau)\rangle = \alpha_0 |E_0\rangle + \sum_{n \ge 1} \alpha_n\,e^{-\tau\lambda_n}\,|E_n\rangle,
\qquad
\lambda_n = E_n - E_0 \in [0, \Lambda],
\quad
\Lambda = E_{\max} - E_0.
$$

The propagator $e^{-\tau\lambda}$ acts as a **low-pass energy filter** whose active cutoff slides downward as $\lambda_{\mathrm{act}}(\tau) \sim 1/\tau$: ultraviolet modes ($\lambda \sim \Lambda$) vary rapidly near $\tau = 0$ and vanish exponentially once $\tau \gg \Lambda^{-1}$, whereas infrared modes ($\lambda \ll \Lambda$) relax slowly throughout. Uniform steps $\Delta\tau \sim \Lambda^{-1}$ therefore waste $\mathcal{O}(\Lambda\beta)$ steps resolving already-dead modes. For any $q$-th order integrator on a panel $[\tau_{j-1}, \tau_j]$ of width $h_j$, the worst-case local truncation error over $\lambda \ge 0$, $\sup_{\lambda \ge 0} (h_j\lambda)^{q+1} e^{-\tau_{j-1}\lambda} = ((q+1)/e)^{q+1}(h_j/\tau_{j-1})^{q+1}$ (peaking at $\lambda_* = (q+1)/\tau_{j-1}$), is equidistributed across panels precisely when $h_j \asymp \tau_{j-1}$. Anchoring an ultraviolet startup panel $[0, \tau_1]$ at $\tau_1 \lesssim \mathcal{O}(\Lambda^{-1})$ (where the finite bandwidth caps $\lambda \le \Lambda$) and growing subsequent panel widths geometrically ($h_j = \tau_j - \tau_{j-1} \asymp \tau_j$) therefore spans $[0, \beta]$ in only

$$
P = \mathcal{O}\!\big(\log(\Lambda\beta)\big)
$$

panels. Across this logarithmic grid, however, the dimensionless spectral product $z_{\max} = h_j \Lambda \asymp \beta\Lambda$ grows exponentially to $10^2\text{–}10^5$. Because $\hat H_s$ has real $\lambda \ge 0$, linear stability is governed entirely by each integrator's scalar amplification factor $R(z)$ ($z = \Delta\tau\lambda \ge 0$) along the positive real axis.

---

## 2. Implicit Time Stepping on Logarithmic Grids

### 2.1 Explicit Ceiling vs. Implicit Rational A-Stability

In any $s$-stage **explicit** Runge–Kutta (RK) method (Forward Euler, explicit predictor–corrector Heun, classical RK4), the strictly lower-triangular Butcher matrix is nilpotent ($A_{\mathrm{RK}}^s = 0$), forcing $R(z) = 1 - z + \cdots + c_s z^s$ to be a **polynomial of degree $\le s$**. Every non-constant polynomial diverges as $|R(z)| \to \infty$ when $z \to +\infty$—for example, both Forward Euler ($1 - z$) and second-order Heun ($1 - z + \tfrac{1}{2}z^2$) violate $|R(z)| \le 1$ at the exact same threshold $z > 2$ ($\Delta\tau_{\mathrm{crit}} = 2/\Lambda$). Once a logarithmic grid steps past $\mathcal{O}(\Lambda^{-1})$, floating-point or truncation roundoff continually seeds tiny amplitudes in high-energy modes that $|R(z)|^k$ blows up super-exponentially.

Moving to an **implicit** step replaces the polynomial with a rational stability function. For the linear autonomous equation $\partial_\tau |\psi\rangle = -\hat H_s |\psi\rangle$, the $2$-stage implicit trapezoid rule (Crank–Nicolson) and the $1$-stage Gauss–Legendre implicit midpoint rule produce the **exact same discrete linear map** ($c = \Delta\tau / 2$):

$$
\left(\hat I + c\,\hat H_s\right)|\psi^{(k)}\rangle = \left(\hat I - c\,\hat H_s\right)|\psi^{(k-1)}\rangle,
\qquad
R_1(z) = \frac{1 - z/2}{1 + z/2} = e^{-z} - \frac{z^3}{12} + \mathcal{O}(z^4).
$$

Because $|1 - z/2| \le |1 + z/2|$ for all $\operatorname{Re} z \ge 0$, the step is **A-stable** ($|R_1(z)| \le 1$ on $[0, \infty)$), removing the step-size ceiling altogether and establishing the $p = 1$ base case of §3.

### 2.2 Why the Energy Shift Is Mandatory—and the L-Stability Subtlety

Discretization destroys continuous shift invariance ($R_1(\Delta\tau(E - s)) \ne e^{s\Delta\tau} R_1(\Delta\tau E)$), constraining the shift $s$ to a **safe-shift window** $E_0 \le s < E_0 + 2/\Delta\tau$ on two counts:

1. **Pole avoidance and ground-state dominance:** The eigenvalues of $\hat I + c(\hat H - s\hat I)$ are $1 + \tfrac{\Delta\tau}{2}(E - s)$, so the operator stays Hermitian positive definite (pole-free) if and only if $s < E_0 + 2/\Delta\tau$—on an unshifted Hamiltonian with $E_0 \propto -L < 0$ ($s = 0$), the pole at $E = -2/\Delta\tau$ enters the spectrum as soon as $\Delta\tau \ge 2/|E_0| \propto L^{-1}$. Conversely, undershifting below $E_0$ ($s < E_0$, so $z_0 = \Delta\tau(E_0 - s) > 0$) preserves positive definiteness but breaks ground-state dominance once $z_0 z_{\max} \ge 4$: because $|R_1(z)|$ rebounds toward $1$ for $z > 2$, the highest-energy mode eventually decays slower than $|E_0\rangle$ and the normalized state drifts toward the top of the spectrum. Choosing $s = E_0$ ($z_0 = 0$) uniquely guarantees $|R_1(0)| = 1 > |R_1(z)|$ for all $\Delta\tau > 0$ (while an adaptive Rayleigh-quotient shift stays safe whenever $\langle\hat H\rangle - E_0 < 2/\Delta\tau$).
2. **Dynamic-range preservation:** Absorbing $-E_0$ into the operator itself—rather than subtracting $\mathcal{O}(c|E_0|) \gg 1$ vectors inside the right-hand side—prevents severe catastrophic cancellation of the bulk ground-state energy (a constraint that sharpens further under compressed MPS addition in §4.3).

| Scheme / Regime                                          | Scalar Factor $R(\Delta\tau\lambda)$                       | Limit $z \to +\infty$             | Behaviour on Logarithmic Grids ($h_j \asymp \tau_j$)                            |
| -------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------- |
| Explicit $s$-stage RK (Euler, Heun, RK4)                 | Polynomial $1 - z + \dots + c_s z^s$                       | $\pm\infty$                       | Blows up once $\Delta\tau > C_s / \Lambda$                                      |
| Implicit Trapezoid, unshifted $\hat H$ ($E_0 < 0$)       | $\dfrac{1 - \Delta\tau E / 2}{1 + \Delta\tau E / 2}$       | $-1$, pole at $E = -2/\Delta\tau$ | Diverges once $\Delta\tau \ge 2/E_0$; amplifies $E < 0$ at all $\Delta\tau > 0$ |
| Implicit Trapezoid, shifted $\hat H_s$ ($\lambda \ge 0$) | $\dfrac{1 - z/2}{1 + z/2}$ ($z = \Delta\tau\lambda \ge 0$) | $-1$ (A-stable, not L-stable)     | Bounded ($R_1(z)\le 1$) across arbitrary panel widths                           |

Notably, $R_1(\infty) = -1 \ne 0$: the trapezoid rule lacks asymptotic **L-damping**. On a logarithmic panel ($h_j \asymp \tau_{j-1}$) **in exact linear arithmetic**, this is harmless: active modes ($\lambda\tau_{j-1} \lesssim 1$) see $\lambda h_j \lesssim 1$ and remain accurate, while stiff modes ($\lambda\tau_{j-1} \gg 1$) were already suppressed to $e^{-\lambda\tau_{j-1}} \ll 1$ by narrower early panels, so flipping the sign of $\approx 0$ changes nothing. As §§4–5 will show, **low-rank SVD truncation breaks eigenmode independence** by scattering small residuals back into stiff sectors, turning $|R(\infty)| = 1$ into a live numerical constraint.

---

## 3. Higher-Order Panels: Gauss–Legendre Collocation

Subdividing each panel $[\tau_a, \tau_b]$ of width $h = \tau_b - \tau_a$ into $n$ trapezoid substeps converges only as $\mathcal{O}(n^{-2})$, requiring many sequential linear solves for high precision. Because $e^{-\tau\hat H_s}|\psi_a\rangle$ is analytic, polynomial collocation on each panel achieves geometric convergence $e^{-\alpha p}$ in the stage order $p$.

Mapping $[\tau_a, \tau_b]$ affinely to $x \in [-1, 1]$ ($\tau(x) = \tau_a + \tfrac{h}{2}(x+1)$), expanding $|\psi(\tau(x))\rangle \approx \sum_{\mu=0}^{p-1} P_\mu(x)|c_\mu\rangle$ in orthogonal Legendre polynomials, and enforcing the Volterra integral equation $|\psi(\tau)\rangle = |\psi_a\rangle - \int_{\tau_a}^\tau \hat H_s|\psi(\tau')\rangle\,d\tau'$ at the $p$ Gauss–Legendre quadrature nodes $\{x_i, w_i\}_{i=1}^p$ ($P_p(x_i) = 0$) produces $(V \otimes \hat I + \tfrac{h}{2}S \otimes \hat H_s)\mathbf{c} = \mathbf{1}_p \otimes |\psi_a\rangle$, where $V_{i\mu} = P_\mu(x_i)$ and $S_{i\mu} = \int_{-1}^{x_i} P_\mu(x')\,dx'$. Eliminating the well-conditioned Vandermonde matrix $V$ ($\operatorname{cond}_2(V) \le 5.3$ for $p \le 10$) on the right or on the left yields two complementary views:

1. **Nodal IRK view ($\boldsymbol{\psi} = (V \otimes \hat I)\mathbf{c}$):** Yields $(I_p \otimes \hat I + \tfrac{h}{2}Q \otimes \hat H_s)\boldsymbol{\psi} = \mathbf{1}_p \otimes |\psi_a\rangle$, where $Q = S V^{-1} = 2 A_{\mathrm{RK}}$ is twice the **dense** Butcher matrix of $p$-stage Gauss–Legendre IRK. This equivalence immediately establishes **classical superconvergent order $2p$** and **$(p,p)$ diagonal Padé A-stability**, $R_p(z) = N_p(-z)/N_p(z)$ with $|R_p(z)| \le 1$ on $\operatorname{Re} z \ge 0$ and asymptotic phase $R_p(\infty) = (-1)^p$.
2. **Basis-consistent Legendre modal view (left-multiplying by $V^{-1} \otimes \hat I$):** Places **both domain and codomain in the orthogonal Legendre modal basis** ($V^{-1}\mathbf{1}_p = \mathbf{e}_1 = (1, 0, \dots, 0)^T$):

$$
\left(A \otimes \hat I + B \otimes \hat H_s\right)\mathbf{c} = \mathbf{e}_1 \otimes |\psi_a\rangle,
\qquad
A = I_p,
\quad
B = \frac{h}{2}\tilde S,
\quad
\tilde S = V^{-1}S.
$$

   Because $P_p(x_i) = 0$ kills the degree-$p$ integration spillover at Gauss nodes, $\tilde S$ collapses into a **sparse rational tridiagonal matrix** whose symmetric part in the Legendre $L^2$-weight metric $W = \operatorname{diag}(2, \tfrac{2}{3}, \dots, \tfrac{2}{2p-1})$ satisfies $W\tilde S + (W\tilde S)^T = \operatorname{diag}(4, 0, \dots, 0) \succeq 0$ (the modal image of the classical Gauss–Legendre algebraic stability identity $BA_{\mathrm{RK}} + A_{\mathrm{RK}}^T B = \mathbf{b}\mathbf{b}^T$ via $V^T(2B)V = W$). Note that this coercivity holds in the *$W$-weighted* inner product—not in the unweighted Euclidean inner product, where $\operatorname{Sym}(I_p + \tfrac{z}{2}\tilde S)$ turns indefinite at large $z$ unless one rescales to orthonormal Legendre polynomials $\hat P_\mu = \sqrt{(2\mu+1)/2}\,P_\mu$ ($\tilde S_{\mathrm{ortho}} = W^{1/2}\tilde S W^{-1/2}$, for which $\operatorname{Sym}(I_p + \tfrac{z}{2}\tilde S_{\mathrm{ortho}}) \succeq I_p$).

Once $\mathbf{c} = (|c_0\rangle, \dots, |c_{p-1}\rangle)^T$ is solved, the panel right endpoint $\tau_b = \tau(+1)$ admits three completions (with the quadrature and Hairer–Wanner forms reducing at $p = 1$ identically to §2.2):

- **Quadrature single-slice update (`:quadrature`):** Orthogonality $\int_{-1}^1 P_\mu(x)\,dx = 2\delta_{\mu 0}$ collapses the $p$-node RK sum into a single mode slice, $|\psi_b^{\mathrm{quad}}\rangle = |\psi_a\rangle - h\hat H_s|c_0\rangle$, preserving full order $2p$ and Padé $[p/p]$ stability ($|R_p(\infty)| = 1$) without summing $p$ states, though applying $h\hat H_s$ post-solve magnifies truncation noise by $\mathcal{O}(h\Lambda)$.
- **Hairer–Wanner stiffness-free update (`:hw`):** Eliminating $h\hat H_s|c_0\rangle$ via $\tilde S^{-1}$ yields $|\psi_b^{\mathrm{HW}}\rangle = (-1)^p|\psi_a\rangle + 2\sum_{\mu \equiv p-1\,(\mathrm{mod}\,2)} |c_\mu\rangle$, which is algebraically identical to the exact order-$2p$ Padé $[p/p]$ quadrature update without applying $\hat H_s$ or scaling residuals by $h$.
- **Modal direct-evaluation update (`:modal`):** Evaluating $|\psi_b^{\mathrm{modal}}\rangle = \sum_{\mu=0}^{p-1} P_\mu(+1)|c_\mu\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ forfeits quadrature superconvergence (classical order $2p \to p - 1$; inconsistent at $p = 1$ and $A_0$-stable at $p = 2$), but achieves **asymptotic L-damping** $R_p^{\mathrm{modal}}(z) = \mathcal{O}(1/z) \to 0$ as $z \to +\infty$ while avoiding any $\mathcal{O}(h\Lambda)$ multiplication by $\hat H_s$.
- **Opt-in stiffly accurate alternative (`:radau_iia`):** Pinning the rightmost collocation node to $x_p = +1$ (Radau IIA) adds a single rank-$1$ corner entry $\tilde S_{\mathrm{Radau}} = \tilde S_{\mathrm{GL}} + \tfrac{1}{2p-1}\mathbf e_p \mathbf e_p^T$, making the direct modal sum $|\psi_b^{\mathrm{modal}}\rangle \equiv |\psi_b^{\mathrm{quad}}\rangle$ identically order $2p - 1$ and L-stable ($R_p^{\mathrm{Radau}}(z) \sim (-1)^{p-1}p/z$). On $L=100$ chains, Radau IIA cuts pure-`:modal` peak error $3.7\times$ and beats Gauss–Legendre at $p=4$, whereas `:hw_auto` Gauss–Legendre ($p=6$) remains the overall default because even-$p$ `:hw` bypasses the dominant $|c_0\rangle$ $\mathcal{O}(\sqrt{L\epsilon_{\mathrm{disc}}})$ truncation defect via its uncorrupted $|\psi_a\rangle$ anchor on early high-decay panels before switching to `:modal` at large $h\Lambda$.

---

## 4. Mapping onto the MPS Manifold

### 4.1 Entanglement Dynamics, Truncation Mode-Mixing, and Why Implicit Beats TDVP on Log Grids

Exponential Hilbert-space growth $\mathbb{C}^{d^L}$ rules out dense panel solves past small clusters, whereas finite correlation spreading $\xi(\tau) \sim v\tau$ from a low-entanglement initial state keeps $|\psi(\tau)\rangle$ compressible on the low-rank MPS manifold $\mathcal{M}_\chi$ under an MPO $\hat H_s$ of small bond dimension $D_H$. Three manifold effects govern the algorithm:

1. **Transient entanglement hump $\chi(\tau)$:** At intermediate $\tau$, $|\psi(\tau)\rangle$ is a coherent superposition of $|E_0\rangle$ and low-lying excitations; because Schmidt ranks add across superposed states, $\chi(\tau)$ peaks above the ground-state rank $\chi_{\mathrm{gs}}$ before relaxing back down once $e^{-\tau\lambda_1} \ll 1$.
2. **Truncation floor and ultraviolet re-injection:** SVD truncation at relative discarded weight $\epsilon_{\mathrm{disc}}$ imposes an $\mathcal{O}(\sqrt{\epsilon_{\mathrm{disc}}})$ state accuracy floor and does not commute with $\hat H_s$, scattering small residuals back into stiff high-energy modes $\lambda \sim \Lambda$. Under $|R_p(\infty)| = 1$, wide late panels ($h\Lambda \gg 1$) cannot damp these re-injected modes, and $-h\hat H_s|c_0\rangle$ amplifies them by $\mathcal{O}(h\Lambda)$ unless controlled (§5.3).
3. **Why global implicit discretization beats tangent-space projector splitting on log grids:** Standard TDVP avoids linear solves via local Krylov exponentials on $T_{|\psi\rangle}\mathcal{M}_\chi$, but Lie–Trotter projector splitting alternates forward two-site steps with **backward** single-site steps $\exp(+\tfrac{\Delta\tau}{2}H_{\mathrm{eff}}^{(1)})$. Once wide logarithmic panels exceed the inverse active bandwidth ($\Delta\tau\Lambda_{\mathrm{eff}} \gg 1$), the positive exponent amplifies truncation mismatches exponentially, causing abrupt stiffness breakdown.

### 4.2 Coupled Stage-MPS vs. Classical Stage Decoupling

Decoupling the $p \times p$ stage operator into $p$ single-MPS solves fails under compression: **eigenvalue diagonalization** of non-symmetric $Q$ produces complex conjugate eigenvalues for all $p \ge 2$ (forcing complex MPS arithmetic even for real $\hat H_s$) and exponentially growing eigenvector condition numbers $\operatorname{cond}_2(U)$ that magnify truncation noise upon reconstruction; **orthogonal real Schur decoupling** ($\tilde S = Z T Z^T$) stays real and orthogonal in exact arithmetic, but back-substituting upper-triangular couplings $-\tfrac{h}{2}T_{km}\hat H_s|y_m\rangle$ through compressed MPO–MPS products re-injects $\mathcal{O}(h\Lambda)$ cancellation noise down the cascade.

Instead, prepending a single boundary `Stage` index $\mu \in \{0, \dots, p-1\}$ packs all modes into **one real $(L+1)$-site Stage-MPS** $|\Psi\rangle = \sum_{\mu=0}^{p-1}|\mu\rangle \otimes |c_\mu\rangle$, while $\hat{\mathcal{M}} = A \otimes \hat I + B \otimes \hat H_s$ prepends a single identity channel to the physical MPO ($D_H \mapsto D_H + 1$). Its bond dimension $\chi_{\mathrm{stage}}(\tau) \sim r_{\mathrm{mode}}(\tau)\chi_{\mathrm{state}}(\tau)$ rises when multiple Legendre modes are active at intermediate $\tau$, then **collapses automatically to single-state rank** ($r_{\mathrm{mode}} \to 1$, $|c_{\mu \ge 1}\rangle \to 0$) as $|\psi(\tau)\rangle \to |E_0\rangle$.

### 4.3 Abelian $U(1)$ Symmetry and Distributed MPO Shifting

Scaling up under Abelian $U(1)$ conservation requires: (i) a **zero-charge `Stage` index** and zero-charge MPO identity channel so all $|c_\mu\rangle$ share the symmetry sector of $|\psi_a\rangle$, and (ii) **distributing the energy shift locally across the MPO**, $\hat H_s = \hat H - \sum_{n=1}^L \tfrac{E_0}{L}\hat I_n$ (keeping $D_H$ unchanged). In block-sparse $U(1)$ arithmetic where MPS sums use incoherent density-matrix addition, an unshifted MPO inflates the trace by $\mathcal{O}(c^2 E_0^2) \gg 1$ and buries the cooling signal beneath $\epsilon_{\mathrm{disc}}$; local MPO shifting eliminates this completely.

---

## 5. Alternating Local Linear Solvers on MPS (`linsolve`)

### 5.1 Dual-Environment Galerkin Sweeps

Solving $\hat{\mathcal{A}}|x\rangle = (a_0\hat I + a_1\hat{\mathcal{M}})|x\rangle = |b\rangle$ on $\mathcal{M}_\chi$ via global Krylov iteration fails: exact Arnoldi steps multiply bond dimension exponentially ($\chi \mapsto D_{\mathcal{M}}^k\chi$), whereas truncating intermediate Krylov vectors destroys orthogonality and stalls on stiff panels. We instead sweep across bonds in mixed-canonical gauge $|x\rangle = \sum \Theta_{\alpha\gamma}^{s_j s_{j+1}} |X_L^\alpha\rangle|s_j s_{j+1}\rangle|X_R^\gamma\rangle$, enforcing local Galerkin orthogonality $\hat P_{j,j+1}(\hat{\mathcal{A}}|x\rangle - |b\rangle) = 0$:

$$
\big(a_0\,I_{\mathrm{loc}} + a_1\,\mathcal{M}_{\mathrm{eff}}^{[j,j+1]}\big)\Theta = b_{\mathrm{eff}}^{[j,j+1]}.
$$

Orthonormality of $|X_{L,R}\rangle$ reduces $a_0\hat I$ to $a_0\Theta$ without an identity MPO. Unlike ground-state DMRG, the sweep must recursively update **two distinct environment pairs**:

1. **Operator environments $(L^{[j]}, R^{[j+2]})$** contracting $\langle x|\hat{\mathcal{M}}|x\rangle$ around bond $(j, j+1)$ to form $\mathcal{M}_{\mathrm{eff}}^{[j,j+1]}(\Theta)$;
2. **Moving-basis overlap environments $(L_b^{[j]}, R_b^{[j+2]})$** contracting $\langle X_{L,R}|b\rangle$ to continuously re-project the *fixed* right-hand side $|b\rangle$ (which carries its own distinct bond dimensions) onto $|x\rangle$'s evolving canonical basis.

Each local Krylov solution $\Theta$ is split by SVD (truncated to $\epsilon_{\mathrm{disc}}$ and $\chi_{\max}$) to shift the canonical center and adapt bond ranks organically.

### 5.2 Local Solver Classes and Modal Basis Alignment

- **HPD Trapezoid vs. Non-Hermitian Spectral Krylov:** Single-stage shifted trapezoid yields a **Hermitian Positive Definite (HPD)** local operator $I_{\mathrm{loc}} + c\mathcal{H}_{s,\mathrm{eff}} \succeq I_{\mathrm{loc}}$ ($\kappa \le 1 + c\Lambda$), eligible for short-recurrence CG/MINRES as well as GMRES. Coupled $p$-stage collocation is **non-Hermitian** due to $\tilde S$, requiring local GMRES. Because standard MPS SVD and Krylov routines operate in the unweighted Euclidean inner product—where $\operatorname{Sym}(I_p + \tfrac{h}{2}\tilde S \otimes \hat H_s)$ becomes indefinite at large $h\Lambda$—$W$-metric coercivity guarantees right-half-plane spectrum (nonsingularity) but does not separate the unweighted Euclidean field of values from the origin; only rescaling to the orthonormal Legendre basis $\tilde S_{\mathrm{ortho}} = W^{1/2}\tilde S W^{-1/2}$ restores strict Euclidean right-half-plane coercivity—though empirically $\tilde S_{\mathrm{ortho}}$ downweights higher modes by $1/\sqrt{2\mu+1}$ during unweighted MPS SVD truncation and degrades trajectory peak error $2.6\text{–}3.5\times$, so unnormalized $\tilde S$ is retained in production.
- **Why left-$V^{-1}$ modal alignment prevents rank-$1$ stagnation:** When higher modes $|c_{\mu \ge r}\rangle$ fall below $\epsilon_{\mathrm{disc}}$, SVD at `(Stage, Site 1)` truncates the stage bond to rank $r < p$ with modal singular vectors $U^{[0]} \in \mathbb{R}^{p \times r}$. Because $L^{[1]}$ applies $(U^{[0]})^\dagger$ symmetrically to both bra and ket legs, passing the unpreconditioned nodal-row / modal-column operator $V \otimes \hat I + \tfrac{h}{2}S \otimes \hat H_s$ creates an inconsistent Petrov–Galerkin mismatch $(U^{[0]})^\dagger V U^{[0]}$ that stalls high-$p$ solves at rank $1$. In the consistent modal form $\tilde S = V^{-1}S$, $(U^{[0]})^\dagger \tilde S U^{[0]}$ reduces to the exact degree-$(r-1)$ leading principal submatrix, preserving $W$-metric coercivity and nonsingularity at every truncated rank $r$; since that block equals $\tilde S_r$, a rank-$r$ truncation is exactly $r$-stage Gauss–Legendre collocation (dense reduced-operator check, no alternating sweep: [`ref/stage_basis_toy.py`](../ref/stage_basis_toy.py)). The rank collapse of §4.2 itself is basis independent; modal alignment is needed for this Galerkin consistency, not for the collapse.

### 5.3 Stiffness–Truncation Coupling Controls and Sweep Efficiency

To prevent stiff panels ($c\Lambda \gg 1$) from amplifying SVD noise across finite sweeps ($N_{\mathrm{sweep}} \sim 1\text{–}4$): (i) **stiffness-guarded initial guesses** switch from Euler / Legendre–Euler seeds at $c\Lambda_{\mathrm{eff}} \lesssim 1$ to uncontaminated $|\psi_a\rangle$ (or damped Euler when $\chi = 1$) at $c\Lambda_{\mathrm{eff}} \gg 1$, avoiding $\mathcal{O}(c\Lambda)$ noise injection; (ii) **adaptive stiffness-free endpoint selection** replaces post-solve $-h\hat H_s|c_0\rangle$ with the exact order-$2p$ Hairer–Wanner completion (`:hw`) across early-to-mid panels and falls back to the $\mathcal{O}(1/z)$ L-damped modal sum $\sum_\mu |c_\mu\rangle$ (`:hw_auto` / `:auto`) on late stiff or $\chi_{\max}$-saturated panels; (iii) **relaxed inner Krylov tolerances** ($\sim 10^{-6}$ vs. $10^{-12}$) avoid over-solving below the $\sqrt{\epsilon_{\mathrm{disc}}}$ truncation floor; and (iv) **hybrid two-site + one-site sweeps** establish bond ranks via two-site SVDs before finishing with cheaper fixed-rank single-site polishing.

---

## 6. Scaling Beyond Abelian MPS: Non-Abelian $SU(2)$ and `Telum.jl`

### 6.1 Complexity Wall and Wigner–Eckart Multiplet Compression

With panel counts at $\mathcal{O}(\log(\Lambda\beta))$ and stage/sweep counts $\mathcal{O}(1)$, per-panel cost is dominated by bulk contractions:

$$
\mathcal{C}_{\mathrm{panel}} = \mathcal{O}\!\Big(N_{\mathrm{sweep}}\,m_K\,\big(D_{\mathcal{M}}\,L\,\chi^3 d^2 + D_{\mathcal{M}}^2\,L\,\chi^2 d^3\big) + N_{\mathrm{sweep}}\,L\,\chi^3 d^3\Big),
$$

with a subleading left `(Stage, Site 1)` boundary term $\mathcal{O}\big(N_{\mathrm{sweep}}\,m_K\,(D_{\mathcal{M}} p d \chi^2 + D_{\mathcal{M}} p d^2 \chi + p^2 d \chi)\big)$ (since $\chi_{-1} = 1$). Here $\chi$ is the bond dimension of the MPS being solved for: $\chi_{\mathrm{state}}$ for trapezoid, but $\chi_{\mathrm{stage}} \sim r_{\mathrm{mode}}\chi_{\mathrm{state}}$ for coupled spectral panels (§4.2), whose $\chi^3$ terms therefore carry an extra factor $\sim r_{\mathrm{mode}}^3$ (measured $(\chi_{\mathrm{stage}}/\chi_{\mathrm{state}})^3 = 2.4\text{–}6.4$ at $L = 100$; [`reports/m7-cost-audit-2026-12-17.md`](../reports/m7-cost-audit-2026-12-17.md) §2.5). Abelian engines (`ITensors.jl`) conserve only $S^z_{\mathrm{tot}}$, storing all $2j + 1$ magnetic sublevels of each spin-$j$ multiplet separately. For $SU(2)$-invariant Hamiltonians, the **Wigner–Eckart theorem** (`Telum.jl`) factorizes symmetric tensors into reduced multiplet blocks $T_q^{\mathrm{red}}$ tensored with Clebsch–Gordan fusion trees $C_q$ ($T = \bigoplus_q T_q^{\mathrm{red}} \otimes C_q$), compressing bond dimension from magnetic states $\chi_{U(1)} = \sum_q (2j_q + 1)m_q$ to **multiplets** $\chi_{SU(2)} = \sum_q m_q$ and directly attacking the $\chi^3$ ceiling (an architectural target whose net speedup over fusion-tree overhead must be verified empirically once ported).

Full $SU(2)$ symmetry, however, imposes strict physical boundaries: (i) anisotropic or symmetry-breaking fields drop back to $U(1)/\mathbb{Z}_2$; and (ii) vacuum ($j = 0$) MPS boundary legs enforce a global singlet $S_{\mathrm{tot}} = 0$, **ruling out $S^z$-only product states such as the Néel state** (which spans $S_{\mathrm{tot}} = 0, \dots, L/2$). Runs must start from genuine $SU(2)$ singlets (e.g., nearest-neighbor singlet-dimer states), narrowing the active bandwidth $\Lambda_{S=0} < \Lambda_{\mathrm{full}}$ and requiring matched singlet initial states for step-by-step parity against Abelian oracles.

### 6.2 Target Architecture Specification on `Telum.jl` Primitives

Unlike the empirically benchmarked Abelian `ITensorMPS.jl` stack above, the non-Abelian `Telum.jl` engine represents the **planned target architecture** rather than an already-benchmarked production backend. Because `Telum.jl` provides low-level symmetric tensors (`TLArray`) without `OpSum`, element-wise `setindex!`, or built-in `linsolve`, §§2–5 translate directly into three `Telum.jl` engineering specifications:

1. **Algebraic MPO and Stage-MPO assembly (`oplus`):** Construct distributed-shift $\hat H_s$ and the $(L+1)$-site stage operator $A \otimes \hat I + B \otimes \hat H_s$ purely via symmetry-preserving direct sums (`oplus`) and tensor products around a trivial-irrep ($j = 0$, multiplicity $p$) `Stage` leg, preserving non-Abelian fusion closure without `setindex!`.
2. **Isolated-namespace dual environments and Krylov wrapper:** Because `Telum.jl` pairs contracted legs by string tags rather than unique integer IDs, assign separate bond-tag namespaces to $|x\rangle$ and $|b\rangle$ inside $(L, R)$ and $(L_b, R_b)$ to prevent space collisions when multiplet ranks differ, and expose reduced-block operations to local CG/GMRES via a lightweight vector-space interface.
3. **Multiplet-degeneracy-weighted truncation:** Weight two-site SVD discarded weight by multiplet dimension, $\sum_{\mathrm{trunc}}(2j_q + 1)\sigma_{q,\alpha}^2 / \sum_{\mathrm{all}}(2j_q + 1)\sigma_{q,\alpha}^2 \le \epsilon_{\mathrm{disc}}$, while retaining the modal $\tilde S$ formulation, stiffness-guarded seeds, and adaptive endpoint controls unchanged.

### 6.3 Forward Horizon

Once this non-Abelian effective-operator sweep and implicit logarithmic-grid engine is established on `Telum.jl`, the same symmetric runtime underpins finite-step tangent-space (TDVP) comparisons on shared $(L, R)$ environments, purified finite-temperature density-matrix evolution (`tanTRG`, where $d \mapsto d^2$ makes multiplet compression doubly critical), and Born-rule sampling.

---

## Further Reading in This Repository

- **Expanded Pedagogical Tutorial:** [`../ref/algorithm_tutorial.md`](../ref/algorithm_tutorial.md) — explicit Butcher tableaux, closed-form tridiagonal $\tilde S$, Stage-MPO channel matrices, and full multi-index $(L, R) / (L_b, R_b)$ contraction recurrences.
- **Canonical Method Notes:** [`trapezoid.md`](trapezoid.md) (implicit trapezoid), [`heun.md`](heun.md) (explicit Heun stability), and [`spectral.md`](spectral.md) (Gauss–Legendre collocation and modal endpoints).
- **Migration & Benchmarks:** [`telum_migration.md`](telum_migration.md) (`Telum.jl` capability & porting spec) and [`benchmarks_paper_L100.md`](benchmarks_paper_L100.md) ($L=100$ reproduction record).
