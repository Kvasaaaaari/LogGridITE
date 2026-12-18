# Pedagogical Tutorial: Implicit Log-Grid Imaginary-Time Evolution with MPS

> **Status:** Reference pedagogical tutorial (non-production expanded companion to [`../docs/algorithm_overview.md`](../docs/algorithm_overview.md)).  
> **Audience:** Researchers with working familiarity with tensor networks (TNs), numerical linear algebra (NLA), and ordinary differential equations (ODEs).  
> **Goal:** Provide a self-contained conceptual and structural derivation of implicit logarithmic-grid imaginary-time evolution on Matrix Product States (MPS)—showing how each algorithmic layer is forced by a concrete mathematical or low-rank compression bottleneck of the layer before it, and how the Abelian MPS formulation directly specifies a non-Abelian $SU(2)$ solver architecture on `Telum.jl`.

---

## 1. The Problem: Imaginary-Time Evolution as a Spectral Filter

### 1.1 Continuous Formulation and Energy-Shift Gauge Freedom

Given a time-independent Hermitian Hamiltonian $\hat H$ on an $L$-site lattice with eigenvalues $E_0 \le E_1 \le \dots \le E_{\max}$, imaginary-time evolution (ITE) integrates the Wick-rotated Schrödinger equation from an initial state $|\psi(0)\rangle = |\psi_0\rangle$:

$$
\frac{\partial}{\partial\tau}|\psi(\tau)\rangle = -\hat H\,|\psi(\tau)\rangle,
\qquad \tau \in [0, \beta].
$$

Physical expectation values depend only on the normalized ray $|\psi(\tau)\rangle / \|\psi(\tau)\|$. In exact continuous evolution, shifting the Hamiltonian by any real scalar $s \in \mathbb{R}$,

$$
\hat H_s = \hat H - s\hat I,
\qquad
e^{-\tau\hat H_s}|\psi_0\rangle = e^{s\tau}\,e^{-\tau\hat H}|\psi_0\rangle,
$$

multiplies the state vector by a nonzero scalar factor $e^{s\tau}$ without altering the physical state. Choosing the ground-state shift $s = E_0$ makes $\hat H_s$ positive semidefinite with shifted excitation spectrum

$$
\lambda = E - E_0 \in [0, \Lambda],
\qquad
\Lambda = E_{\max} - E_0.
$$

In continuous mathematics this shift merely prevents exponential overflow or underflow of the norm; as §2 and §4 will show, once time is discretized and states are compressed into tensor networks, this seemingly cosmetic gauge choice becomes a strict mathematical and numerical necessity.

### 1.2 The Sliding Low-Pass Filter Picture

Expanding $|\psi_0\rangle = \sum_n \alpha_n |E_n\rangle$ in the eigenbasis of $\hat H_s$ gives the exact trajectory

$$
|\psi(\tau)\rangle = \sum_n \alpha_n\,e^{-\tau\lambda_n}\,|E_n\rangle
= \alpha_0 |E_0\rangle + \sum_{n \ge 1} \alpha_n\,e^{-\tau\lambda_n}\,|E_n\rangle.
$$

For every $\tau > 0$, the propagator $e^{-\tau\lambda}$ acts as a smooth **low-pass spectral filter** with active cutoff scale $\lambda_{\mathrm{act}}(\tau) \sim 1/\tau$:

- **Ultraviolet (high-energy) modes ($\lambda \sim \Lambda$):** evolve on fast timescales $\delta\tau \sim \Lambda^{-1}$ near $\tau = 0$, but are suppressed below machine precision ($e^{-\tau\lambda} \ll 1$) once $\tau \gg \Lambda^{-1}$.
- **Infrared (low-energy) modes ($\lambda \ll \Lambda$):** vary slowly at early times and govern the asymptotic relaxation toward the ground-state manifold at large $\tau$.

### 1.3 Why Logarithmic Panel Grids Are Natural—and the Scalar Stability Lens

A uniform step size $\Delta\tau$ dictated by the ultraviolet bandwidth $\Lambda^{-1}$ expends $\mathcal{O}(\Lambda\beta)$ steps marching to large $\beta$, even though all modes faster than $1/\tau$ have already vanished. To see quantitatively why panel widths should scale with **elapsed imaginary time** $\tau_{j-1}$, consider a $q$-th order one-step integrator on panel $j = [\tau_{j-1}, \tau_j]$ of width $h_j = \tau_j - \tau_{j-1}$. On an eigenmode of energy $\lambda \ge 0$ whose exact amplitude has already decayed to $e^{-\tau_{j-1}\lambda}$, the leading local truncation error scales with the $(q+1)$-th derivative of $e^{-\tau\lambda}$ at $\tau = \tau_{j-1}$:

$$
e_{\mathrm{loc}}(\lambda;\, \tau_{j-1}, h_j)
\;\sim\; h_j^{q+1}\,\left|\frac{d^{q+1}}{d\tau^{q+1}} e^{-\tau\lambda}\right|_{\tau = \tau_{j-1}}
= (h_j\lambda)^{q+1}\,e^{-\tau_{j-1}\lambda}.
$$

Taking the worst-case supremum over the entire positive spectrum $\lambda \ge 0$ (differentiating with respect to $\lambda$ gives the maximum at the instantaneous active energy scale $\lambda_* = (q + 1)/\tau_{j-1}$) yields

$$
\sup_{\lambda \ge 0} (h_j\lambda)^{q+1}\,e^{-\tau_{j-1}\lambda}
= \left(\frac{q + 1}{e}\right)^{q+1} \left(\frac{h_j}{\tau_{j-1}}\right)^{q+1}.
$$

Equalizing this worst-case spectral error across all panels therefore requires the **dimensionless ratio $h_j / \tau_{j-1} = \mathrm{const}$**—that is, panel widths must grow linearly with elapsed imaginary time ($h_j \asymp \tau_{j-1} \asymp \tau_j$). Only at the very start ($\tau_0 = 0$), where $\lambda_* = (q+1)/\tau_0$ would formally diverge, does the finite lattice spectral bandwidth $\Lambda$ cap $\lambda \le \Lambda$, dictating an initial ultraviolet panel $[0, \tau_1]$ with $\tau_1 \lesssim \mathcal{O}(\Lambda^{-1})$.

Concretely, anchoring a short ultraviolet startup panel $[0, \tau_1]$ at $\tau_1 \lesssim \mathcal{O}(\Lambda^{-1})$ and partitioning $[\tau_1, \beta]$ into geometric (e.g., dyadic) panels $[\tau_{j-1}, \tau_j]$ with $\tau_j = r\,\tau_{j-1}$ ($r > 1$, so $h_j = \tau_j - \tau_{j-1} = (1 - r^{-1})\tau_j \asymp \tau_j$) spans the entire interval $[0, \beta]$ in only

$$
P = 1 + \left\lceil \frac{\ln(\beta / \tau_1)}{\ln r} \right\rceil = \mathcal{O}\!\big(\log(\Lambda\beta)\big)
$$

panels. On late panels, however, the dimensionless spectral product $z_{\max} = h_j \Lambda \asymp \beta\Lambda$ grows **exponentially** across the grid and routinely reaches $10^2\text{–}10^5$.

Because $\hat H_s$ is Hermitian with real spectrum $\lambda \ge 0$, any one-step linear time integrator maps each eigenmode $|E_n\rangle$ by a scalar **stability (amplification) function** $R(z)$ evaluated at $z = \Delta\tau\,\lambda \ge 0$:

$$
|\psi^{(k)}\rangle = R(\Delta\tau\hat H_s)\,|\psi^{(k-1)}\rangle
\quad \Longleftrightarrow \quad
\alpha_n^{(k)} = R(\Delta\tau\,\lambda_n)\,\alpha_n^{(k-1)}.
$$

Before any spatial MPS approximation enters, survival on a logarithmic grid requires $|R(z)| \le 1$ across the entire positive real half-line $z \in [0, \infty)$.

---

## 2. Implicit Time Stepping on Logarithmic Grids

### 2.0 General $s$-Stage Runge–Kutta Update Rule and Butcher Tableau

For a general autonomous ODE $\dot u = f(u)$ advanced from $\tau_{k-1}$ to $\tau_k = \tau_{k-1} + \Delta\tau$, an **$s$-stage Runge–Kutta (RK)** method defines $s$ internal stage states $\{|Y_i\rangle\}_{i=1}^s$ at intermediate nodes $\tau_{k-1} + c_i\Delta\tau$ and combines their slopes $|K_j\rangle \equiv f(|Y_j\rangle)$ into the next step $|\psi^{(k)}\rangle$:

$$
|Y_i\rangle = |\psi^{(k-1)}\rangle + \Delta\tau \sum_{j=1}^{s} a_{ij}\,|K_j\rangle
\quad (i = 1, \dots, s),
\qquad
|\psi^{(k)}\rangle = |\psi^{(k-1)}\rangle + \Delta\tau \sum_{j=1}^{s} b_j\,|K_j\rangle.
$$

All coefficients $(a_{ij}, b_j, c_i)$ are packaged in the **Butcher tableau**, where row $i$ encodes the internal stage equation for $|Y_i\rangle$ and the bottom row encodes the final update weights $b_j$:

$$
\begin{array}{c|c}
\mathbf{c} & A_{\mathrm{RK}} \\
\hline
           & \mathbf{b}^T
\end{array}
\qquad \equiv \qquad
\begin{array}{c|ccc}
c_1 & a_{11} & \cdots & a_{1s} \\
\vdots & \vdots & \ddots & \vdots \\
c_s & a_{s1} & \cdots & a_{ss} \\
\hline
    & b_1 & \cdots & b_s
\end{array}.
$$

Specializing to our linear imaginary-time generator $f(|\psi\rangle) = -\hat H_s|\psi\rangle$ ($|K_j\rangle = -\hat H_s|Y_j\rangle$) and moving all unknown stage vectors to the left-hand side gives

$$
|Y_i\rangle + \Delta\tau \sum_{j=1}^{s} a_{ij}\,\hat H_s|Y_j\rangle = |\psi^{(k-1)}\rangle
\quad \Longleftrightarrow \quad
\sum_{j=1}^{s}\big(\delta_{ij}\hat I + \Delta\tau\,a_{ij}\hat H_s\big)|Y_j\rangle = |\psi^{(k-1)}\rangle
\qquad (i = 1, \dots, s).
$$

Stacking the $s$ stage states into $\mathbf{Y} = (|Y_1\rangle, \dots, |Y_s\rangle)^T$ and the $s$ copies of the right-hand side into $\mathbf{1}_s \otimes |\psi^{(k-1)}\rangle$ turns these coupled equations into the $s \times s$ Kronecker-product block linear system

$$
\big(I_s \otimes \hat I + \Delta\tau\,A_{\mathrm{RK}} \otimes \hat H_s\big)\mathbf{Y} = \mathbf{1}_s \otimes |\psi^{(k-1)}\rangle,
\qquad
|\psi^{(k)}\rangle = |\psi^{(k-1)}\rangle - \Delta\tau \sum_{j=1}^{s} b_j\,\hat H_s|Y_j\rangle.
$$

On a single eigenmode $\hat H_s|E_n\rangle = \lambda_n|E_n\rangle$ with dimensionless step $z = \Delta\tau\lambda_n$, solving for the scalar stage vector $\mathbf{y} = (I_s + z A_{\mathrm{RK}})^{-1}\mathbf{1}_s$ and substituting into the completion sum yields the universal RK **stability function**

$$
R(z) = 1 - z\,\mathbf{b}^T\!\left(I_s + z A_{\mathrm{RK}}\right)^{-1}\mathbf{1}_s.
$$

The entire architectural divide between explicit stepping (§2.1), implicit trapezoid/midpoint (§2.2), and high-order Gauss–Legendre collocation (§3.3) is governed by the sparsity structure of $A_{\mathrm{RK}}$.

### 2.1 Why Explicit Runge–Kutta Methods Hit a Hard Wall

In **explicit** RK schemes, $A_{\mathrm{RK}}$ is strictly lower triangular ($a_{ij} = 0$ for $j \ge i$), so each stage $|Y_i\rangle$ depends only on previously computed slopes $|K_1\rangle, \dots, |K_{i-1}\rangle$ and requires only matrix–vector products:

$$
\text{Forward Euler ($s=1$):}\quad
\begin{array}{c|c}
0 & 0 \\
\hline
  & 1
\end{array}
\qquad\qquad
\text{Explicit Heun / RK2 ($s=2$):}\quad
\begin{array}{c|cc}
0 & 0 & 0 \\
1 & 1 & 0 \\
\hline
  & \tfrac{1}{2} & \tfrac{1}{2}
\end{array}
$$

In Heun's predictor–corrector step, a forward-Euler prediction $|\tilde\psi^{(k)}\rangle = (\hat I - \Delta\tau\hat H_s)|\psi^{(k-1)}\rangle$ substitutes for the unknown endpoint inside the trapezoid quadrature rule, yielding the degree-$2$ truncated Taylor polynomial of $e^{-\Delta\tau\hat H_s}$:

$$
|\psi^{(k)}\rangle
= |\psi^{(k-1)}\rangle - \frac{\Delta\tau}{2}\hat H_s\!\left(|\psi^{(k-1)}\rangle + |\tilde\psi^{(k)}\rangle\right)
= \left(\hat I - \Delta\tau\hat H_s + \frac{\Delta\tau^2}{2}\hat H_s^2\right)|\psi^{(k-1)}\rangle,
$$

whose omitted remainder $-\frac{1}{6}(\Delta\tau\hat H_s)^3 + \dots$ is the $\mathcal{O}(\Delta\tau^3)$ local truncation error (global order $2$). More generally, any explicit $s$-stage RK method of classical order $s$ reproduces the degree-$s$ Taylor expansion $\sum_{m=0}^{s}(-z)^m/m!$ on linear autonomous systems—matching $e^{-z}$ accurately near $z = 0$ while inevitably diverging as $z^s/s!$ at large $z$.

Comparing stability functions along $z = \Delta\tau\lambda \ge 0$ exposes a universal obstruction:

- **Forward Euler ($s = 1$, order $1$):** $R_{\mathrm{FE}}(z) = 1 - z$, so $|R_{\mathrm{FE}}(z)| \le 1 \iff 0 \le z \le 2$.
- **Explicit Heun ($s = 2$, order $2$):** $R_{\mathrm{Heun}}(z) = 1 - z + \tfrac{1}{2}z^2 = 1 + \tfrac{1}{2}z(z-2)$. Raising accuracy from first to second order **does not widen the positive-real stability interval at all**: $R_{\mathrm{Heun}}(z) > 1$ for every $z > 2$, enforcing the exact same critical step $\Delta\tau_{\mathrm{crit}} = 2/\Lambda$.
- **Classical RK4 ($s = 4$, order $4$):** $R_{\mathrm{RK4}}(z) = 1 - z + \tfrac{z^2}{2} - \tfrac{z^3}{6} + \tfrac{z^4}{24}$ extends the threshold only to $z_{\mathrm{crit}} \approx 2.7853$.
- **General explicit ceiling:** Because $A_{\mathrm{RK}}$ is nilpotent ($A_{\mathrm{RK}}^s = 0$), the stability function $R(z) = 1 - z\,\mathbf{b}^T(I_s + z A_{\mathrm{RK}})^{-1}\mathbf{1} = \sum_{m=0}^{s} (-z)^m \mathbf{b}^T A_{\mathrm{RK}}^{m-1}\mathbf{1}$ (with $m=0$ term $1$) is a non-constant **polynomial of degree at most $s$**. Every non-constant polynomial diverges as $|R(z)| \to \infty$ when $z \to +\infty$. Explicit methods are therefore bounded by $\Delta\tau \le C_s / \Lambda$ and unconditionally blow up once a logarithmic grid steps past $\mathcal{O}(\Lambda^{-1})$—even when the offending high-energy modes carry $10^{-16}$ physical amplitude, because floating-point or truncation roundoff seeds them anew at each step and $|R(z)|^k$ amplifies them super-exponentially.

### 2.2 The Implicit Rational Leap and Linear-Autonomous Coincidence

Allowing nonzero diagonal or upper-triangular entries in $A_{\mathrm{RK}}$ replaces the polynomial $R(z)$ with a **rational function** $P(z)/Q(z)$ whose denominator $Q(z) = \det(I_s + z A_{\mathrm{RK}})$ can balance growth at infinity. The two simplest second-order implicit tableaux are the $2$-stage Lobatto IIIA **trapezoid rule** (Crank–Nicolson) and the $1$-stage Gauss–Legendre **implicit midpoint rule**:

$$
\text{Implicit Trapezoid:}\quad
\begin{array}{c|cc}
0 & 0 & 0 \\
1 & \tfrac{1}{2} & \tfrac{1}{2} \\
\hline
  & \tfrac{1}{2} & \tfrac{1}{2}
\end{array}
\qquad\qquad
\text{Implicit Midpoint ($p=1$ GL):}\quad
\begin{array}{c|c}
\tfrac{1}{2} & \tfrac{1}{2} \\
\hline
  & 1
\end{array}
$$

Reading the general summation rule of §2.0 directly off each tableau shows how the entries translate into stage updates:

- **Implicit Trapezoid ($s = 2$):** Row 1 ($c_1 = 0$, $a_{11} = a_{12} = 0$) sets $|Y_1\rangle = |\psi^{(k-1)}\rangle$; Row 2 ($c_2 = 1$, $a_{21} = a_{22} = \tfrac{1}{2}$) sets $|Y_2\rangle = |\psi^{(k-1)}\rangle - \tfrac{\Delta\tau}{2}\hat H_s(|Y_1\rangle + |Y_2\rangle)$; and the bottom row ($b_1 = b_2 = \tfrac{1}{2}$) matches Row 2 identically, giving $|\psi^{(k)}\rangle = |\psi^{(k-1)}\rangle - \tfrac{\Delta\tau}{2}\hat H_s(|\psi^{(k-1)}\rangle + |Y_2\rangle) = |Y_2\rangle$ (the *stiffly accurate* property $a_{sj} = b_j$).
- **Implicit Midpoint ($s = 1$):** Row 1 ($c_1 = \tfrac{1}{2}$, $a_{11} = \tfrac{1}{2}$) gives $|Y_1\rangle = |\psi^{(k-1)}\rangle - \tfrac{\Delta\tau}{2}\hat H_s|Y_1\rangle$, i.e., $(\hat I + c\hat H_s)|Y_1\rangle = |\psi^{(k-1)}\rangle$ with $c = \Delta\tau/2$; the bottom row ($b_1 = 1$) then updates $|\psi^{(k)}\rangle = |\psi^{(k-1)}\rangle - \Delta\tau\hat H_s|Y_1\rangle$.

For general nonlinear non-autonomous ODEs $\dot u = f(\tau, u)$ these are distinct integrators. For our linear autonomous generator $f(u) = -\hat H_s u$, however, both tableaux collapse to the identical discrete linear system:

$$
\left(\hat I + \frac{\Delta\tau}{2}\hat H_s\right)|\psi^{(k)}\rangle
= \left(\hat I - \frac{\Delta\tau}{2}\hat H_s\right)|\psi^{(k-1)}\rangle.
$$

Indeed, rewriting the midpoint completion via $c\hat H_s|Y_1\rangle = |\psi^{(k-1)}\rangle - |Y_1\rangle$ gives $|\psi^{(k)}\rangle = 2|Y_1\rangle - |\psi^{(k-1)}\rangle$; left-multiplying by $(\hat I + c\hat H_s)$ yields $(\hat I + c\hat H_s)|\psi^{(k)}\rangle = (2\hat I - (\hat I + c\hat H_s))|\psi^{(k-1)}\rangle = (\hat I - c\hat H_s)|\psi^{(k-1)}\rangle$. Its scalar amplification factor is the $(1,1)$ diagonal Padé approximant to $e^{-z}$:

$$
R_{1}(z) = \frac{1 - z/2}{1 + z/2},
\qquad
R_{1}(z) - e^{-z} = -\frac{z^3}{12} + \mathcal{O}(z^4).
$$

Because $|1 - z/2| \le |1 + z/2|$ throughout the entire closed right half-plane $\operatorname{Re} z \ge 0$, the method is **A-stable**: $|R_1(z)| \le 1$ for every $\Delta\tau > 0$ and every $\lambda \ge 0$, removing the step-size ceiling completely. Moreover, its linear-autonomous identity with $1$-stage Gauss–Legendre makes §2 the $p = 1$ base case of §3.

### 2.3 The Safe-Shift Window $E_0 \le s < E_0 + 2/\Delta\tau$ and Cancellation Control

Although continuous evolution is invariant under energy shifts (§1.1), the rational map $R_1(\Delta\tau E)$ is **not** shift-invariant: $R_1(\Delta\tau(E - s)) \ne e^{s\Delta\tau} R_1(\Delta\tau E)$. For a general shift $s$, the eigenvalues of the left-hand operator $\hat I + c(\hat H - s\hat I)$ are $1 + \frac{\Delta\tau}{2}(E - s)$, confining safe implicit stepping to a strict **dominance-and-positivity window**:

$$
E_0 \;\le\; s \;<\; E_0 + \frac{2}{\Delta\tau}.
$$

Leaving this window—or applying the shift naively—breaks implicit stepping in three ways:

1. **Upper boundary ($s \ge E_0 + 2/\Delta\tau$, discrete pole crossing):** The step factor $g(\Delta\tau(E - s)) = \frac{1 - c(E - s)}{1 + c(E - s)}$ hits a pole at $E - s = -2/\Delta\tau$ and turns the left-hand operator singular (then indefinite) once $s \ge E_0 + 2/\Delta\tau$. For typical antiferromagnetic lattice Hamiltonians with extensive negative ground-state energy $E_0 \propto -L < 0$, an unshifted run ($s = 0$) violates this ceiling as soon as $\Delta\tau \ge 2/|E_0| \propto L^{-1}$ (and amplifies negative-energy modes at every $\Delta\tau > 0$).
2. **Lower boundary ($s < E_0$, silent loss of ground-state dominance):** Overshifting below $E_0$ keeps $\hat I + c(\hat H - s\hat I)$ Hermitian positive definite ($z_0 = \Delta\tau(E_0 - s) > 0$), yet breaks ground-state projection on wide panels. Because $|R_1(z)|$ drops from $1$ at $z = 0$ to $0$ at $z = 2$ and then *rises back toward $1$* for $z > 2$, the ground state dominates the top of the spectrum ($|R_1(z_0)| > |R_1(z_{\max})|$ for $z_0 < 2 < z_{\max}$) if and only if

$$
\frac{1 - z_0/2}{1 + z_0/2} > \frac{z_{\max}/2 - 1}{z_{\max}/2 + 1}
\quad \Longleftrightarrow \quad
z_0\,z_{\max} = \Delta\tau^2(E_0 - s)(E_{\max} - s) < 4.
$$

   For any fixed $s < E_0$, wide logarithmic panels inevitably cross $z_0 z_{\max} \ge 4$, causing the stiffest excited mode to decay *slower* than $|E_0\rangle$ so the normalized trajectory silently drifts toward $|E_{\max}\rangle$. Setting $s = E_0$ ($z_0 = 0$) uniquely guarantees unconditional ground-state dominance $|R_1(0)| = 1 > |R_1(z)|$ at arbitrarily large $\Delta\tau$ (while an adaptive Rayleigh-quotient shift $s = \langle\hat H\rangle$ stays inside the window whenever $\langle\hat H\rangle - E_0 < 2/\Delta\tau$).
3. **Dynamic-range cancellation (numerical conditioning):** Even when $s = E_0$ is supplied as a scalar parameter inside $(1 - cs)\hat I + c\hat H$, forming the right-hand side $((1 + cs)\hat I - c\hat H)|\psi\rangle$ on large lattices with $c|E_0| \gg 1$ subtracts two giant vectors of norm $\mathcal{O}(c|E_0|)$ whose leading ground-state components cancel to leave an $\mathcal{O}(1)$ state. Pre-shifting the operator $\hat H_s = \hat H - E_0\hat I$ keeps every intermediate norm governed solely by active excitation energies rather than the extensive bulk offset $E_0$.

### 2.4 Failure-Mode Summary and Why Lack of L-Stability Works in Exact Arithmetic

| Regime / Scheme                                      | Amplification Factor $R(\Delta\tau\lambda)$                                    | Asymptotic Limit ($z \to +\infty$)    | Behaviour on Logarithmic Grids ($h_j \asymp \tau_j$)                                  |
| ---------------------------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------- | ------------------------------------------------------------------------------------- |
| Explicit $s$-stage RK (Euler, Heun, RK4)             | Degree-$s$ polynomial $1 - z + \dots$                                          | $\pm\infty$                           | Unconditionally unstable once $\Delta\tau > C_s / \Lambda$                            |
| Implicit Trapezoid on unshifted $\hat H$ ($E_0 < 0$) | $\dfrac{1 - \Delta\tau E / 2}{1 + \Delta\tau E / 2}$ ($E \in [E_0, E_{\max}]$) | $-1$, but pole at $E = -2/\Delta\tau$ | Diverges once $\Delta\tau \ge 2/E_0$; amplifies $E < 0$ modes at all $\Delta\tau > 0$ |
| Implicit Trapezoid, overshifted ($s < E_0$)          | $\dfrac{1 - \Delta\tau(E-s)/2}{1 + \Delta\tau(E-s)/2}$                         | $-1$ (HPD, but $z_0 > 0$)             | Silently drifts to $E_{\max}\rangle$ once $\Delta\tau^2(E_0 - s)(E_{\max} - s) \ge 4$ |
| Implicit Trapezoid on shifted $\hat H_s$ ($s = E_0$) | $\dfrac{1 - z/2}{1 + z/2}$ ($z = \Delta\tau\lambda \ge 0$)                     | $-1$ (A-stable, not L-stable)         | Bounded ($R_1(z)\le 1$) with unconditional ground-state dominance ($R_1(0) = 1$)      |

Notice that $R_1(z) \to -1$ as $z \to +\infty$: the trapezoid rule is **A-stable**, not **L-stable** ($R(\infty) \ne 0$), so a single wide step does not damp modes with $\Delta\tau\lambda \gg 1$—it flips their sign with unit modulus. Why does this not ruin accuracy on late logarithmic panels?

On panel $j$ ($[\tau_{j-1}, \tau_j]$ with $h_j \asymp \tau_{j-1}$), every eigenmode $\lambda$ belongs to one of two regimes:

- **Active infrared modes ($\lambda\tau_{j-1} \lesssim 1$):** automatically satisfy $z = \lambda h_j \lesssim 1$, where $R_1(z) = e^{-z} + \mathcal{O}(z^3)$ tracks the exact exponential accurately.
- **Stiff ultraviolet modes ($\lambda\tau_{j-1} \gg 1$):** experienced $z \lesssim 1$ on *earlier* narrow panels where $\tau_k \lesssim \lambda^{-1}$ and were already damped to $e^{-\lambda\tau_{j-1}} \ll 1$ before panel $j$ began. Multiplying an already-vanished amplitude $10^{-16}$ by $(-1)$ leaves it at $10^{-16}$.

Crucially, this argument relies on **eigenmode decoupling in exact linear algebra**: once a high-energy mode decays, nothing re-excites it. In §§4–5, low-rank tensor-network truncation will couple eigenmodes and scatter small errors back into stiff sectors, turning $|R(\infty)| = 1$ from an academic footnote into a central algorithmic constraint.

---

## 3. Higher-Order Panels: Gauss–Legendre Collocation

### 3.1 Why Second Order per Panel Is Still Expensive

Subdividing each logarithmic panel $[\tau_a, \tau_b]$ of width $h = \tau_b - \tau_a$ into $n$ uniform trapezoid substeps ($\Delta\tau = h/n$) reduces discretization error only algebraically as $\mathcal{O}(n^{-2})$. Achieving $10^{-5}\text{–}10^{-8}$ trajectory accuracy across $P \sim 16$ panels requires $n \sim 16\text{–}64$ substeps per panel—hundreds of sequential implicit solves. Because $e^{-\tau\hat H_s}|\psi_a\rangle$ is analytic in $\tau$, replacing algebraic $h/n$-refinement with high-order polynomial collocation on each panel achieves **geometric ("spectral") convergence** $e^{-\alpha p}$ in the stage order $p$.

### 3.2 Volterra Integral Collocation in the Legendre Basis

Map the panel $[\tau_a, \tau_b]$ affinely onto the reference interval $x \in [-1, 1]$ via

$$
\tau(x) = \tau_a + \frac{h}{2}(x + 1),
\qquad
d\tau = \frac{h}{2}\,dx,
$$

and rewrite $\partial_\tau|\psi\rangle = -\hat H_s|\psi\rangle$ as the Volterra integral equation

$$
|\psi(\tau(x))\rangle = |\psi_a\rangle - \frac{h}{2}\int_{-1}^{x} \hat H_s\,|\psi(\tau(x'))\rangle\,dx',
\qquad |\psi_a\rangle \equiv |\psi(\tau_a)\rangle.
$$

Approximate the trajectory on $[-1, 1]$ by a vector-valued polynomial of degree at most $p - 1$. Let $\{x_i, w_i\}_{i=1}^p$ denote the $p$-point **Gauss–Legendre quadrature** nodes and weights on $[-1, 1]$—the roots $P_p(x_i) = 0$, computed to machine precision as the eigenvalues and doubled squared first-row eigenvector components of the $p \times p$ symmetric tridiagonal Golub–Welsch Jacobi matrix ($\beta_k = k/\sqrt{4k^2 - 1}$). Because any polynomial in $\mathcal{P}_{p-1}([-1, 1])$ is uniquely determined by its values $|\psi_j\rangle \equiv |\psi(\tau(x_j))\rangle$ at the $p$ distinct Gauss nodes, the **same** degree-$(p-1)$ collocation polynomial admits two natural basis representations—the **orthogonal Legendre (modal) basis** $\{P_\mu(x)\}_{\mu=0}^{p-1}$ ($\int_{-1}^1 P_\mu(x) P_\nu(x)\,dx = \frac{2}{2\mu+1}\delta_{\mu\nu}$) and the **Lagrange (nodal) interpolation basis** $\{\ell_j(x)\}_{j=1}^p$:

$$
|\psi(\tau(x))\rangle
\;\approx\; \underbrace{\sum_{\mu=0}^{p-1} P_\mu(x)\,|c_\mu\rangle}_{\text{Legendre (modal) expansion}}
\;=\; \underbrace{\sum_{j=1}^{p} \ell_j(x)\,|\psi_j\rangle}_{\text{Lagrange (nodal) interpolation}},
\qquad
\ell_j(x) = \prod_{\substack{m=1 \\ m \ne j}}^{p} \frac{x - x_m}{x_j - x_m},
\quad \ell_j(x_i) = \delta_{ij}.
$$

Evaluating this identity at $x = x_i$ yields $|\psi_i\rangle = \sum_{\mu=0}^{p-1} P_\mu(x_i)|c_\mu\rangle = \sum_{\mu=0}^{p-1} V_{i\mu}|c_\mu\rangle$, so the Legendre Vandermonde matrix $V_{i\mu} = P_\mu(x_i)$ is precisely the **change-of-basis matrix** converting modal Legendre coefficients $\mathbf{c}$ to Lagrange nodal values $\boldsymbol{\psi}$ (and $\ell_j(x) = \sum_{\mu=0}^{p-1} P_\mu(x)(V^{-1})_{\mu j}$). Enforcing the Volterra equation at the $p$ interior collocation nodes $x_1, \dots, x_p$ yields the $p \times p$ block linear system

$$
\left(V \otimes \hat I + \frac{h}{2}\,S \otimes \hat H_s\right)\mathbf{c} = \mathbf{1}_p \otimes |\psi_a\rangle,
\qquad
\mathbf{c} = \begin{pmatrix} |c_0\rangle \\ \vdots \\ |c_{p-1}\rangle \end{pmatrix},
\quad
\mathbf{1}_p = \begin{pmatrix} 1 \\ \vdots \\ 1 \end{pmatrix},
$$

where $V, S \in \mathbb{R}^{p \times p}$ are assembled algebraically without numerical quadrature using $(2\mu + 1)P_\mu = \frac{d}{dx}(P_{\mu+1} - P_{\mu-1})$ and $P_{\mu+1}(-1) = P_{\mu-1}(-1)$:

$$
V_{i\mu} = P_\mu(x_i),
\qquad
S_{i\mu} = \int_{-1}^{x_i} P_\mu(x')\,dx' =
\begin{cases}
x_i + 1, & \mu = 0, \\[4pt]
\dfrac{P_{\mu+1}(x_i) - P_{\mu-1}(x_i)}{2\mu + 1}, & 1 \le \mu \le p - 1.
\end{cases}
$$

### 3.3 Two Equivalent Formulations: Nodal IRK vs. Basis-Consistent Legendre Modal Form

Because the $p$ Gauss nodes are distinct, the Legendre Vandermonde matrix $V$ is nonsingular (and remarkably well-conditioned: $\operatorname{cond}_2(V) \le 5.3$ for all $p \le 10$). Starting from the raw mixed-basis equation $(V\otimes\hat I + \frac{h}{2}S\otimes\hat H_s)\mathbf{c} = \mathbf{1}_p\otimes|\psi_a\rangle$ (nodal rows, modal columns), we can **eliminate $V$ either on the right or on the left**:

- **Right-elimination** inserts $(V^{-1}\otimes\hat I)(V\otimes\hat I)$ on the right to change unknowns to nodal states $\boldsymbol{\psi} = (V\otimes\hat I)\mathbf{c}$, putting both rows and columns at the Gauss nodes with stage matrix $Q = S V^{-1}$.
- **Left-elimination** multiplies the equations on the left by $V^{-1}\otimes\hat I$ while keeping modal unknowns $\mathbf{c}$, transforming the rows into the Legendre basis with stage matrix $\tilde S = V^{-1}S$ and right-hand side $(V^{-1}\mathbf{1}_p)\otimes|\psi_a\rangle = \mathbf{e}_1\otimes|\psi_a\rangle$.

Because $\tilde S = V^{-1} Q V$ is a similarity transform, both views share the exact same eigenvalues and Padé stability function $R_p(z)$, while differing in non-normality, conditioning, and truncated-MPS Galerkin behavior (analysed systematically in the companion NLA review, Chapter 7):

#### 1. Nodal View ($p$-Stage Gauss–Legendre Implicit Runge–Kutta)

Defining the nodal stage states $|\psi_i\rangle = |\psi(\tau(x_i))\rangle = \sum_{\mu=0}^{p-1} V_{i\mu}|c_\mu\rangle$ ($\boldsymbol{\psi} = (V \otimes \hat I)\mathbf{c}$) transforms the collocation equation into

$$
\left(I_p \otimes \hat I + \frac{h}{2}\,Q \otimes \hat H_s\right)\boldsymbol{\psi} = \mathbf{1}_p \otimes |\psi_a\rangle,
\qquad
Q = S V^{-1} = 2 A_{\mathrm{RK}}.
$$

Expressing the Lagrange basis polynomials $\ell_j(x) = \sum_{\mu=0}^{p-1} P_\mu(x)(V^{-1})_{\mu j}$ ($\ell_j(x_i) = \delta_{ij}$) shows that $Q_{ij} = \int_{-1}^{x_i} \ell_j(x')\,dx' = 2 a_{ij}^{\mathrm{RK}}$ is twice the classical Butcher matrix of the **$p$-stage Gauss–Legendre IRK** method on $[0, 1]$ ($c_i^{\mathrm{RK}} = \frac{1+x_i}{2}$, $b_j^{\mathrm{RK}} = \frac{w_j}{2}$). For $p = 2$ ($x_{1,2} = \mp 1/\sqrt{3}$), the Butcher tableau is **fully dense**, coupling all stages simultaneously:

$$
\text{2-Stage Gauss–Legendre ($p=2$, order $4$):}\qquad
\begin{array}{c|cc}
\tfrac{1}{2} - \tfrac{\sqrt{3}}{6} & \tfrac{1}{4} & \tfrac{1}{4} - \tfrac{\sqrt{3}}{6} \\[4pt]
\tfrac{1}{2} + \tfrac{\sqrt{3}}{6} & \tfrac{1}{4} + \tfrac{\sqrt{3}}{6} & \tfrac{1}{4} \\[4pt]
\hline
  & \tfrac{1}{2} & \tfrac{1}{2}
\end{array}
$$

Notice that $Q = 2 A_{\mathrm{RK}}$ is real and non-symmetric with complex conjugate eigenvalues $\mu_{1,2}(Q) = \frac{1}{2} \pm \frac{i}{2\sqrt{3}}$ ($\operatorname{tr} Q = 1$, $\det Q = 1/3$). By the Butcher–Kuntzmann theorem, $p$-point Gauss quadrature exactness up to degree $2p - 1$ endows the nodal RK completion $|\psi_b\rangle = |\psi_a\rangle - h\sum_{j=1}^p b_j^{\mathrm{RK}}\hat H_s|\psi_j\rangle$ with **superconvergent classical order $2p$** (local error $\mathcal{O}(h^{2p+1})$) and the **$(p, p)$ diagonal Padé** stability function ($z = h\lambda \ge 0$):

$$
R_p(z) = 1 - z\,\mathbf{b}^T\!\left(I_p + \frac{z}{2}Q\right)^{-1}\mathbf{1}_p
= \frac{N_p(-z)}{N_p(z)},
\qquad
N_p(z) = \sum_{k=0}^{p} \frac{p!\,(2p - k)!}{(2p)!\,k!\,(p - k)!}\,z^k.
$$

Since $N_p(z)$ has strictly positive coefficients, all poles lie in $\operatorname{Re} z < 0$ and $|N_p(-iy)| = |N_p(iy)|$ on the imaginary axis: **every $p$-stage Gauss–Legendre panel is A-stable** ($|R_p(z)| \le 1$ for $\operatorname{Re} z \ge 0$), with asymptotic sign flip $\lim_{z\to+\infty} R_p(z) = (-1)^p$.

#### 2. Basis-Consistent Legendre Modal View

In the raw collocation form $(V \otimes \hat I + \frac{h}{2}S \otimes \hat H_s)\mathbf{c} = \mathbf{1}_p \otimes |\psi_a\rangle$, the column index $\mu$ lives in the orthogonal Legendre modal basis while the row index $i$ lives at the Gauss nodes. Left-multiplying by $V^{-1} \otimes \hat I$ (using $V^{-1}\mathbf{1}_p = \mathbf{e}_1 = (1, 0, \dots, 0)^T$ since $P_0(x) \equiv 1$) maps **both domain and codomain into the same Legendre modal basis**:

$$
\left(A \otimes \hat I + B \otimes \hat H_s\right)\mathbf{c} = \mathbf{e}_1 \otimes |\psi_a\rangle,
\qquad
A = I_p,
\quad
B = \frac{h}{2}\,\tilde S,
\quad
\tilde S = V^{-1} S.
$$

*(If an unshifted operator $\hat H$ is passed with scalar shift $s$, $\hat H_s = \hat H - s\hat I$ simply regroups into $A = I_p - \frac{h}{2}s\tilde S$ and $B = \frac{h}{2}\tilde S$.)* Remarkably, because $P_p(x_i) = 0$ vanishes at every Gauss node, $S_{i, p-1} = -\frac{V_{i, p-2}}{2p - 1}$ has no degree-$p$ spillover, so $\tilde S = V^{-1} S$ collapses from a dense matrix into an **exact rational tridiagonal spectral integration matrix**:

$$
\tilde S = V^{-1} S =
\begin{pmatrix}
1 & -\tfrac{1}{3} & 0 & \cdots & 0 \\[4pt]
1 & 0 & -\tfrac{1}{5} & \ddots & \vdots \\[4pt]
0 & \tfrac{1}{3} & 0 & \ddots & 0 \\[4pt]
\vdots & \ddots & \ddots & \ddots & -\tfrac{1}{2p-1} \\[4pt]
0 & \cdots & 0 & \tfrac{1}{2p-3} & 0
\end{pmatrix}_{p \times p}.
$$

Moreover, in the Legendre $L^2$-weight metric $W = \operatorname{diag}\!\big(2, \frac{2}{3}, \frac{2}{5}, \dots, \frac{2}{2p-1}\big)$, all off-diagonal entries of $W\tilde S$ become skew-symmetric, leaving $W\tilde S + (W\tilde S)^T = \operatorname{diag}(4, 0, \dots, 0) \succeq 0$—the exact Legendre-modal image of the classical Gauss–Legendre algebraic stability identity $BA_{\mathrm{RK}} + A_{\mathrm{RK}}^T B = \mathbf{b}\mathbf{b}^T$ (with $B = \operatorname{diag}(\mathbf{b})$ and $V^T(2B)V = W$). Thus $I_p + \frac{z}{2}\tilde S$ is strictly coercive in the **$W$-weighted inner product** for all $z \ge 0$, proving all eigenvalues lie in $\operatorname{Re}\mu > 0$ (nonsingularity for every $z \ge 0$).

> **Important metric distinction (weighted $W$ vs. unweighted Euclidean inner product):** Because $W \ne I_p$, $W$-metric coercivity does **not** make $\operatorname{Sym}(I_p + \frac{z}{2}\tilde S)$ positive definite in the **unweighted Euclidean inner product** used by standard MPS SVD and Krylov GMRES! Indeed, $\lambda_{\min}(\operatorname{Sym}(\tilde S)) < 0$ for every $p \ge 2$ (e.g., $-0.1009$ at $p = 2$ and $-0.1331$ at $p \ge 4$), so the unweighted symmetric part turns indefinite at large $z$. Rescaling to **orthonormal** Legendre polynomials $\hat P_\mu(x) = \sqrt{(2\mu + 1)/2}\,P_\mu(x)$ applies the diagonal similarity transform $\tilde S_{\mathrm{ortho}} = W^{1/2}\tilde S W^{-1/2}$, which satisfies $\tilde S_{\mathrm{ortho}} + \tilde S_{\mathrm{ortho}}^T = \operatorname{diag}(2, 0, \dots, 0) \succeq 0$ and therefore yields $\operatorname{Sym}(I_p + \frac{z}{2}\tilde S_{\mathrm{ortho}}) \succeq I_p$ directly in the unweighted Euclidean inner product.

### 3.4 Three Endpoint Completions and the $p = 1$ Unification Check

Because all $p$ Gauss–Legendre roots lie strictly in the **interior** of the reference interval ($-1 < x_1 < \dots < x_p < +1$), neither panel boundary is a collocation node. Solving the $p$-stage linear system therefore produces the interior polynomial coefficients $\mathbf{c}$ (equivalently the interior nodal states $|\psi(\tau(x_i))\rangle$), **not** the right-endpoint state $|\psi_b\rangle = |\psi(\tau_b)\rangle = |\psi(\tau(+1))\rangle$ needed to initialize the next panel $[\tau_b, \tau_c]$. Reconstructing $|\psi_b\rangle$ from $\mathbf{c}$ admits three completions that cleanly separate post-solve operator amplification from asymptotic L-stability:

1. **Quadrature (single-slice) completion:** Because $\int_{-1}^{1} P_\mu(x)\,dx = 2\delta_{\mu 0}$, all modes $\mu \ge 1$ integrate to zero across $[-1, 1]$, and $(V^{-1})_{0j} = w_j / 2 = b_j^{\mathrm{RK}}$ implies $|c_0\rangle = \sum_{j=1}^p b_j^{\mathrm{RK}}|\psi_j\rangle$. Evaluating the Volterra integral at $x = +1$ therefore collapses the $p$-stage RK sum into a **single mode slice** $\mu = 0$:

$$
|\psi_b^{\mathrm{quad}}\rangle = |\psi_a\rangle - h\,\hat H_s\,|c_0\rangle.
$$

   In exact arithmetic this preserves full classical order $2p$ and Padé $[p/p]$ stability ($|R_p(\infty)| = 1$); on a truncated MPS manifold, however, applying $h\hat H_s$ *after* the linear solve multiplies truncation/GMRES noise in $|c_0\rangle$ by $\mathcal{O}(h\Lambda)$.
2. **Hairer–Wanner stiffness-free completion (`:hw`):** Inverting $(I_p\otimes\hat I + \tfrac{h}{2}\tilde S\otimes\hat H_s)\mathbf{c} = \mathbf{e}_1\otimes|\psi_a\rangle$ via $\tilde S^{-1}$ eliminates $h\hat H_s|c_0\rangle$ algebraically in favor of a pure parity sum over solved Legendre modes (*Solving ODEs II*, Eq. IV.8.2b in the modal basis):

$$
|\psi_b^{\mathrm{HW}}\rangle
= (-1)^p|\psi_a\rangle + 2\sum_{\substack{0\le\mu\le p-1 \\ \mu\equiv p-1\pmod 2}} |c_\mu\rangle
= (-1)^p|\psi_a\rangle + |\psi(+1)\rangle - (-1)^p|\psi(-1)\rangle.
$$

   This is **algebraically identical** to $|\psi_b^{\mathrm{quad}}\rangle$ (retaining exact superconvergent order $2p$ and $(p,p)$ Padé stability with $|R_p(\infty)| = 1$), while completely avoiding $\hat H_s$ multiplication and $h$-scaling of residuals $|\delta c_0\rangle$—neatly isolating non-L-stability ($|R_p(\infty)| = 1$) from post-solve $h\hat H_s$ error magnification.
3. **Modal (direct polynomial) completion (`:modal`):** Evaluating the degree-$(p-1)$ Legendre expansion directly at $x = +1$ where $P_\mu(+1) = 1$ gives

$$
|\psi_b^{\mathrm{modal}}\rangle = \sum_{\mu=0}^{p-1} P_\mu(+1)\,|c_\mu\rangle = \sum_{\mu=0}^{p-1} |c_\mu\rangle,
\qquad
R_p^{\mathrm{modal}}(z) = \mathbf{1}_p^T\!\left(I_p + \frac{z}{2}\tilde S\right)^{-1}\mathbf{e}_1.
$$

   Extrapolating the interior collocation polynomial to the boundary forfeits Gauss quadrature superconvergence—reducing classical global order from $2p$ to $p - 1$ (and rendering $p = 1$ inconsistent since $R_1^{\mathrm{modal}}(z) = (1 + z/2)^{-1} = 1 - \frac{z}{2} + \mathcal{O}(z^2)$ steps only halfway, while $p = 2$ is $A_0$-stable along $z \ge 0$ rather than fully A-stable on $i\mathbb{R}$). In exchange, because $\tilde S$ is invertible, $R_p^{\mathrm{modal}}(z) = \mathcal{O}(1/z) \to 0$ as $z \to +\infty$, adding **strong asymptotic L-damping** alongside zero $\hat H_s$ multiplication (§5.4).

Finally, setting $p = 1$ gives $V = [1]$, $S = [1]$, $\tilde S = [1]$, so $(\hat I + \frac{h}{2}\hat H_s)|c_0\rangle = |\psi_a\rangle$ and both $|\psi_b^{\mathrm{quad}}\rangle = |\psi_a\rangle - h\hat H_s|c_0\rangle$ and the $p=1$ Hairer–Wanner formula $|\psi_b^{\mathrm{HW}}\rangle = 2|c_0\rangle - |\psi_a\rangle$ recover the implicit trapezoid / midpoint step of §2.2 identically.

*Remark (Stiffly accurate Radau IIA alternative vs. `:hw` anchoring):* If one instead pins the rightmost collocation node to $x_p = +1$ ($p$-stage **Radau IIA** collocation), the Legendre modal integration matrix changes only in its bottom-right entry, $\tilde S_{\mathrm{Radau}} = \tilde S_{\mathrm{GL}} + \frac{1}{2p-1}\mathbf e_p \mathbf e_p^T$, making the direct modal sum $|\psi_b^{\mathrm{modal}}\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ algebraically identical to $|\psi_b^{\mathrm{quad}}\rangle$ at order $2p - 1$ with $(p+1)\times$ stronger L-stability ($R_p^{\mathrm{Radau}}(z) \sim (-1)^{p-1}p/z$, reducing to Backward Euler at $p = 1$). On large chains ($L=100$), however, subtracting the two completions exposes an important MPS truncation asymmetry: $|\psi_b^{\mathrm{modal}}\rangle - |\psi_b^{\mathrm{HW}}\rangle = \pm(\sum_{\mu=0}^{p-1}(-1)^\mu|c_\mu\rangle - |\psi_a\rangle)$. On early high-decay panels ($\|\psi_b\|/\|\psi_a\| \ll 1$), `:modal` directly inherits the $\mathcal{O}(\sqrt{L\epsilon_{\mathrm{disc}}})$ coupled-MPS truncation defect in the dominant $|c_0\rangle$ mode, whereas even-$p$ `:hw` anchors directly to the uncorrupted $|\psi_a\rangle$ and skips $|c_0\rangle$. Consequently, Radau IIA cuts pure-`:modal` peak error $3.7\times$ and outperforms Gauss–Legendre at $p=4$, while adaptive Gauss–Legendre (`p = 6`, `:hw_auto`) remains the $L=100$ default by pairing `:hw` on early panels with `:modal` once $h\Lambda$ enters the stiff regime (`docs/benchmarks_paper_L100.md` §2.4).

---

## 4. Mapping onto the MPS Manifold

### 4.1 From $\mathbb{C}^{d^L}$ to $\mathcal{M}_\chi$: Entanglement Dynamics and Truncation Mode-Mixing

On an $L$-site chain of local Hilbert dimension $d$, exact state vectors live in $\mathbb{C}^{d^L}$, putting dense matrix solves out of reach past $L \approx 16\text{–}20$. Physically, however, local Hamiltonians admit compact Matrix Product Operator (MPO) representations of small virtual bond dimension $D_H$ ($\hat H_s = W^{[1]} W^{[2]} \cdots W^{[L]}$), and imaginary-time evolution starting from a low-entanglement initial state spreads spatial correlations over a finite correlation scale $\xi(\tau) \sim v\tau$. Throughout $\tau \in [0, \beta]$, the state remains compressible as a Matrix Product State (MPS) on the low-rank manifold $\mathcal{M}_\chi$:

$$
|\psi\rangle = \sum_{s_1,\dots,s_L} x^{[1]s_1} x^{[2]s_2} \cdots x^{[L]s_L}\,|s_1 s_2 \cdots s_L\rangle,
\qquad x^{[j]s_j} \in \mathbb{C}^{\chi_{j-1} \times \chi_j}.
$$

Projecting linear ODE stepping onto the nonlinear manifold $\mathcal{M}_\chi$ introduces three phenomena absent in §2–§3:

1. **Transient entanglement hump $\chi(\tau)$:** Even though imaginary time cools the system toward an area-law (or logarithmically entangled critical) ground state of bond dimension $\chi_{\mathrm{gs}}$, $\chi(\tau)$ typically **overshoots $\chi_{\mathrm{gs}}$ at intermediate imaginary times** before relaxing downward. Starting from a $\chi = 1$ product state, early evolution ($\tau \lesssim \Lambda^{-1}$) dresses short-range bonds; at intermediate $\tau$, $|\psi(\tau)\rangle = \alpha_0|E_0\rangle + \sum_{k \ge 1}\alpha_k e^{-\tau\lambda_k}|E_k\rangle$ is a coherent superposition of the ground state and low-lying collective excitations. Because the Schmidt rank of a coherent superposition scales additively across distinct eigenstates, $\chi(\tau)$ peaks at intermediate $\tau$ and drops back to $\chi_{\mathrm{gs}}$ only after $e^{-\tau\lambda_1} \ll 1$ filters out the lowest excitations.
2. **SVD truncation floor and high-energy mode re-injection:** Every compressed MPS operation truncates singular values $\sigma_r$ below a relative discarded-weight threshold $\epsilon_{\mathrm{disc}}$ ($\sum_{r > \chi} \sigma_r^2 / \sum_r \sigma_r^2 \le \epsilon_{\mathrm{disc}}$) or a hard cap $\chi_{\max}$, setting a per-step state accuracy floor of $\mathcal{O}(\sqrt{\epsilon_{\mathrm{disc}}})$. Crucially, spatial SVD truncation does **not** commute with $\hat H_s$: discarding small singular vectors scatters $\mathcal{O}(\sqrt{\epsilon_{\mathrm{disc}}})$ amplitude back across the entire energy spectrum—including ultraviolet modes $\lambda \sim \Lambda$ that exact continuous filtering had already killed! Because $|R_p(\infty)| = 1$ for Padé quadrature schemes, freshly injected high-energy truncation residuals are never damped on wide late panels ($h\Lambda \gg 1$), and applying $-h\hat H_s|c_0\rangle$ in the quadrature endpoint magnifies them by $\mathcal{O}(h\Lambda)$, artificially inflating bond dimensions unless guarded (§5.4).
3. **Why global implicit discretization is chosen over tangent-space projector splitting (TDVP):** In standard MPS dynamics, the Time-Dependent Variational Principle (TDVP) projects the ODE onto the local tangent space, $\partial_\tau|\psi\rangle = -\hat P_{T_{|\psi\rangle}\mathcal{M}_\chi}\hat H_s|\psi\rangle$, and integrates local effective Hamiltonians via Krylov matrix exponentials without solving linear systems. However, Lie–Trotter decomposition of the tangent-space projector alternates forward two-site updates $\exp(-\frac{\Delta\tau}{2}H_{\mathrm{eff}}^{(2)})$ with **backward** single-site updates $\exp(+\frac{\Delta\tau}{2}H_{\mathrm{eff}}^{(1)})$. Once logarithmic panels grow wider than the inverse active tangent-space bandwidth ($\Delta\tau\,\Lambda_{\mathrm{eff}} \gg 1$), the positive exponent in the backward step amplifies truncation mismatches exponentially, causing abrupt stiffness breakdown on wide log-grid panels. Global implicit Padé discretization avoids operator splitting altogether.

### 4.2 Coupled Stage-MPS Representation and Block-MPO Channel Matrices

To solve the $p$-stage panel system $(A \otimes \hat I + B \otimes \hat H_s)\mathbf{c} = \mathbf{e}_1 \otimes |\psi_a\rangle$ on $\mathcal{M}_\chi$, classical NLA suggests decoupling the $p \times p$ stage matrix into $p$ independent single-state solves $(a_k\hat I + b_k\hat H_s)|y_k\rangle = |r_k\rangle$. Under MPS compression, both standard decoupling factorizations fail:

- **Eigenvalue diagonalization ($Q = U \operatorname{diag}(\mu_1,\dots,\mu_p) U^{-1}$):** As seen already at $p = 2$ (§3.3), non-symmetric $Q$ has complex conjugate eigenvalues for every $p \ge 2$, forcing complex MPS tensors and complex Krylov arithmetic ($\sim 2\text{–}4\times$ memory and FLOP overhead) even when $\hat H_s$ and $|\psi_a\rangle$ are purely real. Worse, the eigenvector matrix $U$ becomes severely non-normal as $p$ grows ($\operatorname{cond}_2(U) \approx 46$ at $p=4$, $603$ at $p=6$, $8.1 \times 10^3$ at $p=8$), so reconstructing $|\psi_b\rangle$ by compressed MPS sums magnifies $\mathcal{O}(\sqrt{\epsilon_{\mathrm{disc}}})$ truncation errors by $\operatorname{cond}_2(U)$.
- **Orthogonal real Schur decoupling ($\tilde S = Z T Z^T$, $Z^T Z = I_p$):** Transforming into the real quasi-upper-triangular Schur basis keeps arithmetic real and orthogonal ($\operatorname{cond}_2(Z) = 1$), reducing the solve to $1 \times 1$ and $2 \times 2$ diagonal blocks solved from $p$ down to $1$. However, back-substitution requires forming block right-hand sides $|r_k\rangle - \frac{h}{2}\sum_{m > k} T_{km}\hat H_s|y_m\rangle$ via explicit compressed MPO–MPS products; on wide panels ($h\Lambda \gg 1$), subtracting $\mathcal{O}(h\Lambda)$ compressed vectors re-injects severe cancellation error down the cascade.

Instead, we keep all $p$ Legendre coefficient states coupled inside a **single real $(L+1)$-site Stage-MPS** by prepending a boundary `Stage` index $\mu \in \{0, \dots, p-1\}$ at site $0$:

$$
|\Psi\rangle = \sum_{\mu=0}^{p-1} |\mu\rangle_{\mathrm{stage}} \otimes |c_\mu\rangle
= \sum_{\mu, s_1, \dots, s_L} x^{[0]\mu} x^{[1]s_1} \cdots x^{[L]s_L}\,|\mu, s_1, \dots, s_L\rangle.
$$

Given the $L$-site Hamiltonian MPO $\hat H_s = W^{[1]} W^{[2]} \cdots W^{[L]}$ (where $W^{[1]}$ is a $1 \times D_1$ operator row, $W^{[n]}$ is $D_{n-1} \times D_n$, and $W^{[L]}$ is a $D_{L-1} \times 1$ operator column), the coupled operator $\hat{\mathcal{M}} = A \otimes \hat I + B \otimes \hat H_s$ is represented **exactly** on sites $0, 1, \dots, L$ by prepending one identity channel of bond dimension $1$:

$$
M^{[0]} = \begin{pmatrix} \hat A & \hat B \end{pmatrix}_{1 \times 2},
\qquad
M^{[1]} = \begin{pmatrix} \hat I_1 & 0_{1 \times D_1} \\[2pt] 0 & W^{[1]}_{1 \times D_1} \end{pmatrix}_{2 \times (1 + D_1)},
$$

$$
M^{[n]} = \begin{pmatrix} \hat I_n & 0_{1 \times D_n} \\[2pt] 0_{D_{n-1} \times 1} & W^{[n]}_{D_{n-1} \times D_n} \end{pmatrix}_{(1 + D_{n-1}) \times (1 + D_n)} \quad (2 \le n \le L-1),
\qquad
M^{[L]} = \begin{pmatrix} \hat I_L \\[2pt] W^{[L]}_{D_{L-1} \times 1} \end{pmatrix}_{(1 + D_{L-1}) \times 1}.
$$

Direct block multiplication verifies $M^{[0]} M^{[1]} \cdots M^{[L]} = \hat A \otimes \hat I_{1\dots L} + \hat B \otimes \hat H_s$ with bulk MPO bond dimension increased by **only $+1$** ($D_H \mapsto D_H + 1$, rather than $p D_H$). Meanwhile, the Stage-MPS bond dimension satisfies

$$
\chi_{\mathrm{stage}}(\tau) \le \sum_{\mu=0}^{p-1} \chi\!\big(|c_\mu\rangle\big) \sim r_{\mathrm{mode}}(\tau)\,\chi_{\mathrm{state}}(\tau),
$$

where $r_{\mathrm{mode}}(\tau) \in [1, p]$ counts the number of Legendre modes carrying appreciable norm above cutoff. During the intermediate-$\tau$ transient several modes are active ($r_{\mathrm{mode}} > 1$); as $|\psi(\tau)\rangle$ approaches $|E_0\rangle$ where $\hat H_s|E_0\rangle = 0$, the exact trajectory becomes constant across each panel, sending $|c_0\rangle \to |E_0\rangle$ and $|c_{\mu \ge 1}\rangle \to 0$. In the orthogonal Legendre modal basis, $r_{\mathrm{mode}}(\tau) \to 1$ and $\chi_{\mathrm{stage}}(\tau)$ **collapses automatically back to the single-state ground-state bond dimension** $\chi_{\mathrm{state}}$. This collapse does not depend on the stage basis: any invertible change of stage basis acts locally on site $0$ and preserves every exact Schmidt rank, so nodal copies $\sum_i |i\rangle \otimes |E_0\rangle = (\sum_i |i\rangle) \otimes |E_0\rangle$ are equally rank $1$ on the stage bond. The basis only rescales stage-bond singular values, each by a factor in $[\sigma_{\min}(V), \sigma_{\max}(V)]$ ($0.652$ to $2.509$ at $p = 6$), so the ratios $\sigma_k/\sigma_1$ change by at most $\operatorname{cond}_2(V)$ ($3.845$) and the squared weights that `cutoff` compares by at most $\operatorname{cond}_2(V)^2$; this shifts where `cutoff` truncates (`ref/stage_basis_toy.py`, part 3). The modal basis is required for Galerkin consistency of the truncated sweep (§5.3), not for rank collapse.

### 4.3 Abelian $U(1)$ Block Sparsity and Distributed MPO Shifting

For Hamiltonians conserving an additive Abelian charge such as total magnetization $S^z_{\mathrm{tot}}$ or particle number $N_{\mathrm{tot}}$, imposing $U(1)$ quantum-number conservation decomposes every MPS and MPO tensor into block-sparse sectors governed by directed index arrows and zero net flux per tensor. Supporting the coupled implicit framework under $U(1)$ symmetry requires two structural invariants:

1. **Zero-charge neutral `Stage` index:** Because $\hat H_s$ conserves physical $U(1)$ charge, every Legendre coefficient state $|c_\mu\rangle$ belongs to the exact same symmetry sector as $|\psi_a\rangle$. Assigning zero quantum charge to all $p$ components of the `Stage` leg—and zero charge to the prepended identity channel in $M^{[1]}, \dots, M^{[L]}$—preserves exact block sparsity across all $L + 1$ sites.
2. **Distributed local shift inside the MPO:** In block-sparse $U(1)$ arithmetic, direct-sum MPS addition is restricted when summands carry incompatible virtual link structures, often requiring density-matrix sum compression ($\rho = \operatorname{Tr}_{\mathrm{env}}(|\psi_1\rangle\langle\psi_1|) + \operatorname{Tr}_{\mathrm{env}}(|\psi_2\rangle\langle\psi_2|)$). If an unshifted Hamiltonian $\hat H$ is used when forming $((1 + cs)\hat I - c\hat H)|\psi\rangle$, two summands of norm $\mathcal{O}(c|E_0|) \gg 1$ inflate the incoherent density-matrix trace as $\operatorname{Tr}(\rho) \approx 1 + 2(c|E_0|)^2$, burying the true $\mathcal{O}(c^2\sigma_H^2)$ imaginary-time cooling signal beneath the relative cutoff $\epsilon_{\mathrm{disc}}$. Absorbing $-E_0 / L$ directly into the single-site on-site terms of $W^{[n]}$,

$$
\hat H_s = \hat H - \sum_{n=1}^{L} \frac{E_0}{L}\,\hat I_n,
$$

leaves the MPO bond dimension $D_H$ unchanged while eliminating $\mathcal{O}(c|E_0|)$ trace inflation and dynamic-range cancellation everywhere.

---

## 5. Alternating Local Linear Solvers on MPS (`linsolve`)

### 5.1 Why Global Krylov Methods Break Down on $\mathcal{M}_\chi$

Both the single-stage trapezoid step $(a_0\hat I + a_1\hat H_s)|x\rangle = |b\rangle$ ($a_0 = 1, a_1 = \Delta\tau/2$ on $L$ sites) and the coupled $p$-stage collocation step $\hat{\mathcal{M}}|\Psi\rangle = |\Psi_0\rangle$ ($a_0 = 0, a_1 = 1$ on $L + 1$ sites) take the canonical linear-system form

$$
\hat{\mathcal{A}}\,|x\rangle = |b\rangle,
\qquad
\hat{\mathcal{A}} = a_0\hat I + a_1\hat{\mathcal{M}},
\qquad
|x\rangle, |b\rangle \in \mathcal{M}_\chi.
$$

Attempting to solve $\hat{\mathcal{A}}|x\rangle = |b\rangle$ via a global Krylov subspace method (global CG or GMRES in $\mathcal{M}_\chi$) fails due to an irreconcilable conflict between rank growth and Krylov orthogonality:

- **Without intermediate truncation:** $k$ Arnoldi / Lanczos matrix–vector products multiply the virtual bond dimension exponentially as $\chi \mapsto D_{\mathcal{M}}^k \chi$, exhausting memory in 3–4 iterations.
- **With intermediate SVD truncation:** Compressing every Krylov vector $\hat{\mathcal{A}}|v_k\rangle$ back to $\mathcal{M}_\chi$ injects nonlinear rounding perturbations of magnitude $\mathcal{O}(\|\hat{\mathcal{A}}\|\sqrt{\epsilon_{\mathrm{disc}}})$. On stiff logarithmic panels where $\operatorname{cond}(\hat{\mathcal{A}}) \sim 1 + c\Lambda \gg 1$, inexact Krylov orthogonality collapses and global residual norms stall orders of magnitude above the truncation floor.

### 5.2 Mixed-Canonical Galerkin Projection and Dual-Environment Contractions

The tensor-network resolution replaces global Krylov iteration with an **alternating local Galerkin / variational sweep** (analogous to two-site DMRG, sweeping forward across bonds $j = 0, \dots, L-1$ and backward from $L-1$ down to $0$). At active bond $(j, j+1)$, gauge-fixing $|x\rangle$ into **mixed-canonical form** around the two-site center tensor $\Theta_{\alpha\gamma}^{s_j s_{j+1}}$ gives

$$
|x\rangle = \sum_{\alpha, s_j, s_{j+1}, \gamma} \Theta_{\alpha\gamma}^{s_j s_{j+1}}\,|X_L^\alpha\rangle\,|s_j s_{j+1}\rangle\,|X_R^\gamma\rangle,
\qquad
\langle X_L^\alpha | X_L^{\alpha'}\rangle = \delta_{\alpha\alpha'},
\quad
\langle X_R^\gamma | X_R^{\gamma'}\rangle = \delta_{\gamma\gamma'},
$$

where $|X_L^\alpha\rangle$ is contracted from left-orthonormal site tensors $x^{[0]}, \dots, x^{[j-1]}$ and $|X_R^\gamma\rangle$ from right-orthonormal site tensors $x^{[j+2]}, \dots, x^{[L]}$. Let $\hat P_{j,j+1}$ be the orthogonal projector onto the local two-site variational subspace $\mathcal{V}_{j,j+1} = \operatorname{span}\{|X_L^\alpha\rangle|s_j s_{j+1}\rangle|X_R^\gamma\rangle\}$. Enforcing the **Galerkin orthogonality condition** $\hat P_{j,j+1}(\hat{\mathcal{A}}|x\rangle - |b\rangle) = 0$ yields an exact, uncompressed small linear problem for $\Theta$:

$$
\mathcal{A}_{\mathrm{eff}}^{[j,j+1]}(\Theta) \equiv a_0\,\Theta + a_1\,\mathcal{M}_{\mathrm{eff}}^{[j,j+1]}(\Theta) = b_{\mathrm{eff}}^{[j,j+1]}.
$$

Because $|X_L^\alpha\rangle$ and $|X_R^\gamma\rangle$ are orthonormal, the global identity $a_0\hat I$ projects **exactly** to the scalar multiple $a_0\Theta$ with no identity MPO required. Crucially, unlike ground-state DMRG ($\mathcal{H}_{\mathrm{eff}}\Theta = E\Theta$), a linear solver must maintain **two distinct families of recursive environment tensors**:

1. **Operator environments $(L^{[j]}, R^{[j+2]})$** sandwiching $\hat{\mathcal{M}}$ between the bra $\langle x|$ and ket $|x\rangle$ ($L^{[0]} \equiv 1$, $R^{[L+1]} \equiv 1$):

$$
\big(\mathcal{M}_{\mathrm{eff}}^{[j,j+1]}\Theta\big)_{\alpha\gamma}^{s_j s_{j+1}}
= \sum_{\alpha', \gamma', \bar s_j, \bar s_{j+1}} \sum_{w_{j-1}, w_j, w_{j+1}}
L_{\alpha w_{j-1} \alpha'}^{[j]}\,
M_{w_{j-1} w_j}^{[j] s_j \bar s_j}\,
\Theta_{\alpha'\gamma'}^{\bar s_j \bar s_{j+1}}\,
M_{w_j w_{j+1}}^{[j+1] s_{j+1} \bar s_{j+1}}\,
R_{\gamma' w_{j+1} \gamma}^{[j+2]},
$$

   updated after each bond step via

$$
L_{\alpha' w_j \beta'}^{[j+1]} = \sum_{\alpha, \beta, w_{j-1}, s_j, \bar s_j}
L_{\alpha w_{j-1} \beta}^{[j]}\,\big(x_{\alpha\alpha'}^{[j]s_j}\big)^*\,M_{w_{j-1} w_j}^{[j] s_j \bar s_j}\,x_{\beta\beta'}^{[j]\bar s_j},
$$

$$
R_{\beta' w_j \alpha'}^{[j+1]} = \sum_{\alpha, \beta, w_{j+1}, s_{j+1}, \bar s_{j+1}}
\big(x_{\alpha'\alpha}^{[j+1]s_{j+1}}\big)^*\,M_{w_j w_{j+1}}^{[j+1] s_{j+1} \bar s_{j+1}}\,x_{\beta'\beta}^{[j+1]\bar s_{j+1}}\,R_{\beta w_{j+1} \alpha}^{[j+2]}.
$$

2. **Moving-basis overlap environments $(L_b^{[j]}, R_b^{[j+2]})$** continuously re-projecting the *fixed* right-hand side $|b\rangle$ (whose own virtual bond dimensions $\bar\alpha, \bar\gamma$ differ from those of $|x\rangle$) onto $|x\rangle$'s evolving canonical basis:

$$
b_{\mathrm{eff},\,\alpha\gamma}^{[j,j+1]\,s_j s_{j+1}}
= \sum_{\bar\alpha, \tilde\beta, \bar\gamma}
L_{b,\,\alpha\bar\alpha}^{[j]}\,
b_{\bar\alpha\tilde\beta}^{[j]s_j}\,
b_{\tilde\beta\bar\gamma}^{[j+1]s_{j+1}}\,
R_{b,\,\gamma\bar\gamma}^{[j+2]},
$$

   updated recursively via

$$
L_{b,\,\alpha'\bar\alpha'}^{[j+1]} = \sum_{\alpha, \bar\alpha, s_j}
L_{b,\,\alpha\bar\alpha}^{[j]}\,\big(x_{\alpha\alpha'}^{[j]s_j}\big)^*\,b_{\bar\alpha\bar\alpha'}^{[j]s_j},
\qquad
R_{b,\,\gamma'\bar\gamma'}^{[j+1]} = \sum_{\gamma, \bar\gamma, s_{j+1}}
b_{\bar\gamma'\bar\gamma}^{[j+1]s_{j+1}}\,\big(x_{\gamma'\gamma}^{[j+1]s_{j+1}}\big)^*\,R_{b,\,\gamma\bar\gamma}^{[j+2]}.
$$

Once $\Theta$ is solved inside $\mathcal{V}_{j,j+1}$ by an exact matrix-free local Krylov solver, an SVD $\Theta_{(\alpha s_j), (s_{j+1}\gamma)} \approx U \Sigma V^\dagger$ (truncated to `cutoff` $\epsilon_{\mathrm{disc}}$ and `maxdim` $\chi_{\max}$) splits the updated tensor into $(x^{[j]}, x^{[j+1]}) = (U, \Sigma V^\dagger)$ on a forward sweep or $(U\Sigma, V^\dagger)$ on a backward sweep, advancing the orthogonality center by one bond and refreshing the adjacent environments.

### 5.3 Local Krylov Structure and Why Modal Basis Alignment Prevents Rank-1 Stagnation

Although both integrators use the same two-site sweep skeleton, their local effective operators $\mathcal{A}_{\mathrm{eff}}^{[j,j+1]}$ belong to different numerical linear algebra classes:

- **Single-stage Trapezoid (Hermitian Positive Definite):** Because $\hat H_s \succeq 0$ is Hermitian and $\hat P_{j,j+1}$ is an orthogonal projector, $\mathcal{A}_{\mathrm{eff}} = I_{\mathrm{loc}} + c\,\mathcal{H}_{s,\mathrm{eff}} \succeq I_{\mathrm{loc}}$ is **Hermitian Positive Definite (HPD)** (real symmetric positive definite for real Hamiltonians) with spectral condition number bounded by $\kappa(\mathcal{A}_{\mathrm{eff}}) \le 1 + c\Lambda_{\mathrm{loc}} \le 1 + c\Lambda$. While general-purpose MPS libraries often run local GMRES by default, an HPD local solve is variationally equivalent to minimizing the quadratic functional $F(\Theta) = \frac{1}{2}\langle\Theta, \mathcal{A}_{\mathrm{eff}}\Theta\rangle - \operatorname{Re}\langle b_{\mathrm{eff}}, \Theta\rangle$ and can equally dispatch three-term-recurrence Conjugate Gradients (CG) with guaranteed $\big(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\big)^m$ convergence and zero Arnoldi storage growth.
- **Coupled $p$-stage Gauss–Legendre (Real Non-Hermitian):** Because $\tilde S = V^{-1}S$ is non-symmetric for all $p \ge 2$, $\hat{\mathcal{M}} = I_p \otimes \hat I + \frac{h}{2}\tilde S \otimes \hat H_s$ is **non-Hermitian**, making restarted **GMRES** mandatory (CG is mathematically invalid). As noted in §3.3, $W$-metric coercivity proves that all eigenvalues of $I_p \otimes \hat I + \frac{h}{2}\tilde S \otimes \hat H_s$ stay strictly in the open right half-plane, **but** in the unweighted Euclidean inner product used by `KrylovKit` GMRES the symmetric part $\operatorname{Sym}(\mathcal{M}_{\mathrm{eff}})$ becomes indefinite at large $h\Lambda$ (its Euclidean field of values contains the origin). Strictly separating the unweighted Euclidean field of values from zero requires switching from unnormalized $P_\mu$ to the orthonormal Legendre basis $\tilde S_{\mathrm{ortho}} = W^{1/2}\tilde S W^{-1/2}$ ($\operatorname{Sym}(I_p + \frac{h}{2}\tilde S_{\mathrm{ortho}} \otimes \hat H_s) \succeq I$); empirically, however, rescaling higher modes by $1/\sqrt{2\mu+1}$ causes earlier unweighted MPS SVD truncation of those modes and degrades trajectory peak error by $2.6\text{–}3.5\times$ (`ref/radau_iia_bench.jl`), whereas unnormalized $\tilde S$ already exhibits modest $\kappa_2$ and converges reliably within $m_K \sim 15\text{–}25$ Krylov vectors on well-conditioned panels.

This Galerkin projection geometry also reveals **why the left-$V^{-1}$ modal basis transformation of §3.3 is essential** rather than cosmetic. Suppose one passed the raw mixed-basis operator $V \otimes \hat I + \frac{h}{2}S \otimes \hat H_s$ to the alternating sweep. On moderate or late panels, higher Legendre modes $|c_{\mu \ge 4}\rangle$ have squared norms below $\epsilon_{\mathrm{disc}}$, so the SVD at bond `(Stage, Site 1)` truncates the stage bond to rank $r < p$ with left singular vectors $U^{[0]} \in \mathbb{R}^{p \times r}$ spanning only low-degree Legendre modes. Because the standard sweep forms $L^{[1]}$ using $(U^{[0]})^\dagger$ on *both* the bra and ket legs, it computes $(U^{[0]})^\dagger V U^{[0]}$—applying a modal basis projector onto nodal Gauss rows! That inconsistent **Petrov–Galerkin basis mismatch** corrupts the reduced stage matrix and locks high-order panels ($p \ge 6$) at a spurious rank-$1$ fixed point. Pre-transforming into $\tilde S = V^{-1}S$ places both rows and columns in the orthogonal Legendre modal basis, so $(U^{[0]})^\dagger \tilde S U^{[0]}$ is simply the principal $r \times r$ leading submatrix of $\tilde S$—which is exact for degree-$(r-1)$ polynomials and preserves $W$-metric coercivity and right-half-plane nonsingularity for every truncated rank $r \in \{1, \dots, p\}$ (and strict Euclidean positive definiteness if rescaled to $\tilde S_{\mathrm{ortho}}$). Because the leading $r \times r$ block of $\tilde S_p$ coincides entry-wise with $\tilde S_r$, the rank-$r$ modal reduction is exactly $r$-stage Gauss–Legendre collocation, whereas the raw reduction matches no $r$-stage scheme: already at $p = 2$, $r = 1$ the raw pair is $((U^{[0]})^\dagger V U^{[0]}, (U^{[0]})^\dagger S U^{[0]}) = (1, 1 - 1/\sqrt{3}) \approx (1, 0.423)$, integrating the constant mode only up to the first Gauss node, versus the consistent midpoint pair $(1, 1)$. A dense $L = 4$ Heisenberg check (`ref/stage_basis_toy.py`, part 2; physical register exact, stage leg truncated) gives modal-vs-$r$-stage-GL endpoint differences $\le 3 \times 10^{-16}$ and raw-vs-$r$-stage-GL differences $1.4 \times 10^{-4}$–$2.9 \times 10^{-1}$ for $r < p \in \{2, 6\}$. The toy checks the reduced operator only; the rank-$1$ fixed point of the alternating sweep is not reproduced there.

### 5.4 Controlling Step–Truncation Stiffness Coupling and Sweep Cost

On a compressed manifold $\mathcal{M}_\chi$, stiff panels ($c\Lambda \gg 1$, $c = h/2$ or $\Delta\tau/2$) interact nonlinearly with finite-sweep solvers (`nsweeps` $\sim 1\text{–}4$). Four targeted controls prevent stiffness-induced accuracy loss and bond-dimension lock-in:

1. **Stiffness-guarded initial guesses:** In exact linear algebra, iterative solvers are insensitive to the initial iterate $|x^{(0)}\rangle$ given enough iterations; in a $1\text{–}4$-sweep MPS solver, a contaminated $|x^{(0)}\rangle$ leaves behind artificial high-energy entanglement that finite sweeps cannot strip away. On non-stiff panels ($c\Lambda_{\mathrm{eff}} \lesssim 1$), a first-order Euler / Legendre–Euler seed accelerates convergence; on stiff evolved panels ($c\Lambda_{\mathrm{eff}} \gg 1, \chi > 1$), evaluating $\hat H_s|\psi_a\rangle$ inside $|x^{(0)}\rangle$ amplifies prior SVD noise by $\mathcal{O}(c\Lambda)$, so seeding directly with the uncontaminated state $|\psi_a\rangle$ (or $\mathbf{e}_1 \otimes |\psi_a\rangle$; with a damped Euler step $c_{\mathrm{eff}} = c/(1 + c\Lambda_{\mathrm{eff}})$ when $\chi = 1$ to expand bond subspace without noise blow-up) prevents artificial $\chi_{\max}$ saturation.
2. **Stiffness-free order-$2p$ completion and late-panel L-damping (`:hw` vs. `:modal`):** Replacing $-h\hat H_s|c_0\rangle$ with the Hairer–Wanner mode combination $|\psi_b^{\mathrm{HW}}\rangle = (-1)^p|\psi_a\rangle + 2\sum_{\mu \equiv p-1\,(\mathrm{mod}\,2)}|c_\mu\rangle$ (§3.4) removes post-solve $\mathcal{O}(h\Lambda)$ amplification of truncation/GMRES noise in $|c_0\rangle$ while preserving full order-$2p$ accuracy across early-to-mid panels. On heavily stiff or $\chi_{\max}$-saturated high-$p$ panels ($p \ge 4$), where $|R_p(\infty)| = 1$ alone cannot suppress freshly re-injected ultraviolet truncation tails, switching (`:hw_auto` / `:auto`) to the direct modal sum $|\psi_b^{\mathrm{modal}}\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ injects $\mathcal{O}(1/z)$ L-damping without touching $\hat H_s$.
3. **Balancing inner Krylov tolerance against the outer truncation floor:** Driving every local two-site GMRES solve to $10^{-12}$ when SVD truncation immediately discards singular values at $\sqrt{\epsilon_{\mathrm{disc}}} \sim 10^{-5}$ wastes local matrix–vector products. Relaxing the inner Krylov tolerance (e.g., $10^{-6}$, with an even looser $10^{-4}$ tolerance on the exploratory first sweep) matches inner linear-algebra work to outer manifold accuracy.
4. **Two-site rank expansion paired with one-site polishing:** Two-site updates ($\Theta \in \mathbb{C}^{\chi_{j-1} d^2 \chi_{j+1}}$) allow bond dimensions both to **grow organically** during transient entanglement buildup and to **shrink automatically** during late-$\tau$ ground-state relaxation—without manual subspace-expansion heuristics—at the price of a $d^2$-larger local tensor and a dense SVD per bond. Running a small number of two-site sweeps to establish the optimal bond-rank profile, followed by single-site Galerkin polishing sweeps ($x^{[j]} \in \mathbb{C}^{\chi_{j-1} d \chi_j}$, QR gauge shift without two-site SVD), cuts final-sweep contraction and SVD overhead substantially.

---

## 6. Scaling Beyond Abelian MPS: Non-Abelian $SU(2)$ and `Telum.jl`

### 6.1 Full Complexity Budget and the Remaining $\chi^3$ Ceiling

With logarithmic grids compressing panel counts to $P = \mathcal{O}(\log(\Lambda\beta))$ (§2), Gauss–Legendre collocation reaching high accuracy in $p \sim 4\text{–}8$ stages per panel (§3), and hybrid local sweeps converging in $N_{\mathrm{sweep}} \sim 1\text{–}4$ passes of $m_K$ local Krylov steps (§5), temporal discretization overhead is near-minimal. The per-panel computational cost on $L$ sites is governed by the sweep contraction scaling:

$$
\mathcal{C}_{\mathrm{panel}} = \mathcal{O}\!\Big(N_{\mathrm{sweep}}\,m_K\,\big(D_{\mathcal{M}}\,L\,\chi^3 d^2 + D_{\mathcal{M}}^2\,L\,\chi^2 d^3\big) + N_{\mathrm{sweep}}\,L\,\chi^3 d^3\Big),
$$

plus a subleading $\mathcal{O}\!\big(N_{\mathrm{sweep}}\,m_K\,(D_{\mathcal{M}}\,p d \chi^2 + D_{\mathcal{M}}\,p d^2 \chi + p^2 d \chi)\big)$ boundary cost on the left `(Stage, Site 1)` bond (where the left virtual dimension is $\chi_{-1} = 1$ and the stage-to-site-1 MPO link has dimension $2$, avoiding any $\chi^3 p^2$ bulk scaling), with $D_{\mathcal{M}} = D_H$ for single-stage trapezoid and $D_H + 1$ for coupled spectral panels. Across large chains, intermediate-$\tau$ entanglement peaks—and any future extension that enlarges the local Hilbert space (such as $d \mapsto d^2$ for vectorized operators)—push runtime squarely against the **cubic bond-dimension wall $\chi^3$**.

### 6.2 From Abelian $U(1)$ to Non-Abelian $SU(2)$: Wigner–Eckart Compression and Sector Selection Rules

Abelian tensor-network frameworks (`ITensors.jl`) enforce block sparsity only with respect to commuting charges such as $S^z_{\mathrm{tot}}$ ($U(1)$) or parity ($\mathbb{Z}_2$). Even when a Hamiltonian possesses full non-Abelian $SU(2)$ spin-rotation symmetry—or $SU(2)_{\mathrm{spin}} \times U(1)_{\mathrm{charge}}$ in fermionic models—an Abelian engine must store all $2j + 1$ magnetic sublevels $m \in \{-j, \dots, +j\}$ of every spin-$j$ virtual multiplet as independent bond states:

$$
\chi_{U(1)} = \sum_{q} (2 j_q + 1)\,m_q
\qquad \stackrel{\text{Wigner–Eckart}}{\longrightarrow} \qquad
\chi_{SU(2)} = \sum_{q} m_q.
$$

By the **Wigner–Eckart theorem**, any $SU(2)$-invariant tensor decomposes into a direct sum over total-spin fusion channels $q$, factoring each block into a **reduced matrix-element tensor** $T^{\mathrm{red}}_q$ (of dimension set purely by multiplet multiplicities $m_q$) tensored with a universal **Clebsch–Gordan fusion tree** $C_q$ determined entirely by angular-momentum algebra:

$$
T = \bigoplus_{q} T^{\mathrm{red}}_q \otimes C_q.
$$

`Telum.jl` implements this factorized representation natively (`TLArray`), executing dense linear algebra (`MKL` / `HPTT`) only on the reduced multiplet blocks $T^{\mathrm{red}}_q$ while tracking Clebsch–Gordan recoupling coefficients ($6j$/$9j$ symbols) in lightweight structural metadata. If the effective multiplet-to-state ratio averages $\bar d_{\mathrm{mult}} = \chi_{U(1)} / \chi_{SU(2)} \sim 2.5\text{–}4$, the $\chi^3$ contraction cost drops by $\bar d_{\mathrm{mult}}^3 \sim 15\text{–}60\times$ (offset in practice by fusion-tree bookkeeping overhead at small $\chi$, making empirical crossover benchmarking essential).

Adopting exact $SU(2)$ symmetry, however, imposes stricter physical selection rules than $U(1)$:

1. **Hamiltonian rotational invariance:** Full $SU(2)$ compression requires isotropic spin interactions ($\mathbf{S}_i \cdot \mathbf{S}_j$, Hubbard hopping, etc.); symmetry-breaking magnetic fields or XXZ anisotropy reduce the symmetry group back to $U(1)$ or $\mathbb{Z}_2$.
2. **Singlet boundary conditions and initial-state admissibility:** An $SU(2)$-symmetric MPS with trivial ($j = 0$) vacuum boundary legs represents an exact eigenstate of total spin $S_{\mathrm{tot}} = 0$. Product states defined in the $S^z$ basis—most notably the antiferromagnetic Néel state $|\uparrow\downarrow\uparrow\downarrow\dots\rangle$—conserve $S^z_{\mathrm{tot}} = 0$ under $U(1)$ **but break $SU(2)$**, spanning multiplets $S_{\mathrm{tot}} = 0, 1, \dots, L/2$, and therefore *cannot* be represented as a single $S_{\mathrm{tot}} = 0$ `Telum.jl` MPS. Valid $SU(2)$ imaginary-time runs must start from genuine singlet states (such as a product of nearest-neighbor singlet dimers $\bigotimes_{k=1}^{L/2}\frac{|\uparrow\downarrow\rangle - |\downarrow\uparrow\rangle}{\sqrt{2}}$, which has $\chi_{SU(2)} = 1$ on inter-dimer bonds and $\chi_{SU(2)} = 1$ of spin $j = 1/2$, i.e. $\chi_{U(1)} = 2$, on intra-dimer bonds).
3. **Sector-restricted spectral bounds and oracle parity:** Restricting evolution to $S_{\mathrm{tot}} = 0$ leaves the singlet ground state $|E_0\rangle$ exact (for even-length antiferromagnets) while excluding higher-spin extrema (such as the $S_{\mathrm{tot}} = L/2$ ferromagnetic state), narrowing the active spectral width to $\Lambda_{S=0} < \Lambda_{\mathrm{full}}$. Consequently, step-by-step numerical verification against an Abelian reference implementation requires initializing the Abelian oracle in the **exact same singlet initial state**.

### 6.3 Target Architecture Specification on `Telum.jl` Primitives

> **Scope note:** Unlike the empirically validated Abelian `ITensorMPS.jl` workflow in §§1–5, this section documents the **target design specification** for the planned non-Abelian `Telum.jl` port rather than an already-benchmarked production backend.

Unlike `ITensorMPS.jl`, `Telum.jl` is a low-level symmetric tensor engine: it provides Clebsch–Gordan-protected contractions, `oplus` direct sums, and multiplet SVDs, **without** high-level `OpSum` MPO builders, element-wise `setindex!` mutation (which would violate Wigner–Eckart block closure), or a built-in `linsolve`. Far from being throwaway scaffolding, every structural formulation derived in §§2–5 maps one-to-one onto the `Telum.jl` solver design:

1. **Purely algebraic MPO and Stage-MPO assembly (`oplus` without `setindex!`):**
   - On physical sites, local spin operators ($\mathbf{S}_n \cdot \mathbf{S}_{n+1}$ contracted via scalar $j=0$ spin-1 multiplet coupling, plus the distributed shift $-\frac{E_0}{L}\hat I_n$) assemble into $W^{[n]}$ using `Telum.jl` direct sums (`oplus`) along virtual MPO bonds.
   - For the $(L+1)$-site Gauss–Legendre system, the `Stage` leg carries a **single trivial $SU(2)$ sector $j = 0$ of reduced multiplicity $p$** ($d_{\mathrm{irrep}} = 1$). Because every matrix in the block-MPO decomposition (§4.2) is built out of scalar matrices $\hat A, \hat B$ on $j = 0$ and block-diagonal direct sums $\hat I_n \oplus W^{[n]}$ on physical sites, $M^{[0]}, \dots, M^{[L]}$ are constructed end-to-end by `oplus` and outer products while preserving exact $SU(2)$ fusion closure.
2. **Dual-environment alternating sweep with isolated tag/lock namespaces:**
   - Whereas `ITensors.jl` distinguishes virtual indices via unique runtime integer IDs, `Telum.jl` matches contracted legs by string tags and arrow directions (`TLIndex`). In the alternating solver (§5.2), $|x\rangle$ and $|b\rangle$ carry *unequal* multiplet bond spaces at intermediate sweeps; sharing identical bond tags would cause silent non-contraction or space collisions inside $(L_b^{[j]}, R_b^{[j+2]})$. Assigning distinct bond-tag namespaces (or prime levels) to $|x\rangle$ and $|b\rangle$ with explicit leg-verification contracts implements the dual-environment recurrences cleanly.
   - Inside each bond update, wrapping `TLArray` addition, real scalar multiplication, Frobenius inner products, and norms in a lightweight vector-space interface allows standard Krylov routines (CG/MINRES for HPD trapezoid, GMRES for coupled spectral panels) to act directly on reduced multiplet blocks without dense array conversion.
3. **Multiplet-degeneracy-weighted truncation and stiffness guards:**
   - Because each reduced singular value $\sigma_{q,\alpha}$ in `Telum.jl` represents a $(2j_q + 1)$-fold degenerate Hilbert-space multiplet, matching the physical Frobenius discarded-weight cutoff $\epsilon_{\mathrm{disc}}$ of the Abelian oracle requires weighting the SVD truncation sum by multiplet dimension:

$$
\frac{\sum_{(q,\alpha) \in \mathrm{trunc}} (2j_q + 1)\,\sigma_{q,\alpha}^2}{\sum_{(q,\alpha) \in \mathrm{all}} (2j_q + 1)\,\sigma_{q,\alpha}^2} \le \epsilon_{\mathrm{disc}}.
$$

   - Simultaneously, the basis-consistent tridiagonal matrix $\tilde S$, stiffness-guarded initial guesses, hybrid two-site / one-site sweep schedule, and stiffness-free Hairer–Wanner / modal endpoint completion (§5.4) carry over unchanged above the symmetric tensor layer.

### 6.4 Forward Horizon

Once this non-Abelian dual-environment sweep and implicit logarithmic-grid engine is established on `Telum.jl`, the same symmetric tensor runtime provides a unified foundation for subsequent extensions—including benchmarking finite-step tangent-space (TDVP) integrators on shared effective-Hamiltonian environments, evolving purified finite-temperature density operators (`tanTRG`) where $d \mapsto d^2$ makes $SU(2)$ multiplet compression doubly critical, and performing Born-rule sampling on evolved states.

---

## Further Reading in This Repository

- **Concise Review Overview:** [`../docs/algorithm_overview.md`](../docs/algorithm_overview.md) — streamlined synthesis of the design progression.
- **Implicit Trapezoid Method:** [`../docs/trapezoid.md`](../docs/trapezoid.md) — full step-by-step error expansions, $U(1)$ density-matrix RHS analysis, and implementation ledger.
- **Explicit Heun Baseline:** [`../docs/heun.md`](../docs/heun.md) — predictor–corrector derivation and exact logarithmic-grid conditional stability thresholds.
- **Gauss–Legendre Spectral Collocation:** [`../docs/spectral.md`](../docs/spectral.md) — complete Golub–Welsch / Legendre proofs, modal transfer-function derivations, and ablation records.
- **Non-Abelian `Telum.jl` Migration Guide:** [`../docs/telum_migration.md`](../docs/telum_migration.md) — API capability matrix, `TLArray` symmetry rules, and component porting plan.
- **Benchmarks:** [`../docs/benchmarks_paper_L100.md`](../docs/benchmarks_paper_L100.md) ($L=100$ reproduction record).
