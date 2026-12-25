# The spectral (Gauss–Legendre collocation) step

`spectral_step` advances an MPS over one panel of width $h$ by a $p$-stage
Gauss–Legendre collocation scheme for imaginary-time evolution, the
higher-order variant outlined in the Method section of J. P. Zima,
E. M. Stoudenmire, S. R. White, O. Parcollet, and J. Kaye, *Fast Tensor Network
Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*,
arXiv:2606.02930.  This note is the formula-level reference for
[`src/spectral.jl`](../src/spectral.jl): problem and conventions (§1),
collocation on a panel (§2), linear systems and the Gauss–Legendre Runge–Kutta
identification (§3), stability, accuracy, and limitations (§4), MPS algorithm
and Option 1 vs Option 2 (§5), implementation map (§6), verification status and
caveats (§7), and the incremental symbol ledger (Appendix A).

**Source tags** (same as [`trapezoid.md`](trapezoid.md)):
`[PAPER]` stated in arXiv:2606.02930 · `[RECON]` our algebraic derivation or
design choice · `[IMPL]` current repository behaviour (`file:line`) ·
`[UNVERIFIED]` asserted without a stored output · `[F#]` finding in
[`reports/audit-2026-11-02.md`](../reports/audit-2026-11-02.md).

---

## 1. The problem, the paper's statement, and conventions

### 1.1 Why a higher-order panel step

The base trapezoid rule ([`trapezoid.md`](trapezoid.md)) is second-order and subdivides each logarithmic panel $[\tau_a,\tau_b]$ of width $h=\tau_b-\tau_a$ into $n$ uniform substeps $\Delta\tau=h/n$, costing $n$ linear solves per panel for an $O(n^{-2})$ error `[PAPER]`.  Replacing those $n$ substeps by $p$ coupled Gauss–Legendre stages on the undivided panel trades the same scale of linear-solve work ($p$ stages vs $n$ substeps) for classical order $2p$ and spectral accuracy in $p$ `[PAPER]`, `[RECON]`.

### 1.2 What is in the paper versus what is reconstructed

The paper describes the spectral variant in a single paragraph and defers tensor-network details to a forthcoming work `[PAPER, Method section]`:

> "we also explore a scheme which replaces the trapezoid approximation with an
> implicit, A-stable, and spectrally accurate Gauss–Legendre collocation
> approach.  The solution is approximated in time by a Legendre polynomial
> expansion … and the coefficients of the expansion are obtained by enforcing
> the integral equation (3) … at the Gauss–Legendre nodes.  This leads to a
> single linear system for the Legendre coefficients on each panel."

Every explicit matrix and tensor construction in [`src/spectral.jl`](../src/spectral.jl) is therefore our reconstruction:

| item | source |
|---|---|
| Gauss–Legendre collocation on a panel, A-stable, spectrally accurate | `[PAPER, Method]` |
| Legendre expansion on each panel; enforce the integral equation at the $p$ Gauss nodes | `[PAPER, Method]` |
| a single linear system for the Legendre coefficients per panel | `[PAPER, Method]` |
| explicit matrices $V,S$, shifted blocks $A,B$, nodal matrix $Q=SV^{-1}$ | `[RECON]` (§2–§3) |
| identification $Q=2A_{\mathrm{RK}}$ with $p$-stage Gauss–Legendre IRK, order $2p$, $(p,p)$ Padé | `[RECON]` (§3.4, §4.1) |
| endpoint update from $\lvert c_0\rangle$ alone and its equivalence to Gauss quadrature | `[RECON]` (§3.5) |
| $L+1$-site stage MPS + `combined_mpo` solved via `ITensorMPS.linsolve` (Option 1 vs Option 2) | `[RECON]`, `[IMPL]` (§5) |
| stage order $p$, panel count $P$ for Fig. 1, compression details, per-panel shift/normalisation | not stated in the paper (§7) |

### 1.3 Notation

Conventions follow [`trapezoid.md`](trapezoid.md) §1.4; symbols specific to this note are:

| symbol                                        | meaning                                                                                                       | code                             |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| $[\tau_a,\tau_b]$, $h=\tau_b-\tau_a$          | panel endpoints and **panel width** (not substep $\Delta\tau$)                                                | `h`                              |
| $p$                                           | number of Gauss–Legendre stages / Legendre modes per panel                                                    | `p`                              |
| $\mu\in\{0,\dots,p-1\}$                       | Legendre degree ($0$-based in formulas; $1$-based `m = 1:p` in code)                                          | `m`                              |
| $i,j\in\{1,\dots,p\}$                         | Gauss–Legendre node indices                                                                                   | `i`, `j`                         |
| $x_i,w_i$                                     | Gauss–Legendre nodes and weights on $[-1,1]$                                                                  | `rule.x`, `rule.w`               |
| $s_i=\tau_a+\tfrac h2(x_i+1)$                 | physical collocation nodes on $[\tau_a,\tau_b]$                                                               | —                                |
| $P_\mu(x)$, $\ell_j(x)$                       | degree-$\mu$ Legendre polynomial; $j$-th Lagrange basis polynomial                                            | `_legendre_all`                  |
| $\lvert c_\mu\rangle$, $\lvert \psi_i\rangle$ | Legendre coefficient MPSs and nodal MPSs $\lvert \psi(s_i)\rangle$                                            | `c0` for $\mu=0$                 |
| $V,S,\tilde S,Q$                              | $p\times p$ Legendre Vandermonde, integral, mode-basis ($\tilde S = V^{-1}S$), and nodal ($SV^{-1}$) matrices | `rule.V`, `rule.S`, `rule.S_leg` |
| $A,B$                                         | preconditioned shifted stage matrices $I_p-\tfrac h2 s\tilde S$ and $\tfrac h2 \tilde S$                      | `A`, `B`                         |

---

## 2. Collocation on a panel

On a single panel $[\tau_a,\tau_b]$ of width $h=\tau_b-\tau_a$, the shifted imaginary-time Schrödinger equation is `[PAPER, Eq. (2)]`, `[RECON]`

$$
\frac{d}{d\tau}|\psi(\tau)\rangle = -\hat H_s|\psi(\tau)\rangle,
\qquad
\hat H_s = \hat H - s\hat I .
\tag{1}
$$

> **Warning ($h$ vs $\Delta\tau$).**  Throughout this note $h$ is the full **panel width**, whereas [`trapezoid.md`](trapezoid.md) uses $\Delta\tau=h/n$ for a substep.  When `spectral_step(H, ψ, h; ...)` is called on a panel, its third argument is the entire panel width $h$ `[IMPL]`.

Map $[\tau_a,\tau_b]$ affinely to $[-1,1]$ via $x = 2(\tau-\tau_a)/h - 1 \in [-1,1]$, with inverse $\tau(x) = \tau_a + \tfrac h2(x+1)$ and $d\tau = \tfrac h2\,dx$, and expand the state on the panel in the first $p$ Legendre polynomials `[PAPER, Method]`, `[RECON]`:

$$
|\psi(\tau(x))\rangle \simeq \sum_{\mu=0}^{p-1} P_\mu(x)\,|c_\mu\rangle .
\tag{2}
$$

Integrating (1) from $\tau_a$ to $\tau$ gives the Volterra integral equation `[PAPER, Eq. (3)]`

$$
|\psi(\tau)\rangle
= |\psi_a\rangle - \int_{\tau_a}^{\tau} \hat H_s|\psi(\tau')\rangle\,d\tau',
\qquad |\psi_a\rangle = |\psi(\tau_a)\rangle .
\tag{3}
$$

Let $\{x_i,w_i\}_{i=1}^p$ be the $p$-point Gauss–Legendre quadrature nodes and weights on $[-1,1]$ (the roots of $P_p(x)$).  In [`src/spectral.jl:112-120`](../src/spectral.jl#L112-L120) they are computed by the Golub–Welsch algorithm: the eigenvalues and doubled squared first-row eigenvector components of the symmetric tridiagonal Jacobi matrix with zero diagonal and off-diagonal $\beta_k = k/\sqrt{4k^2-1}$ ($k=1,\dots,p-1$) `[IMPL]`.  Enforcing (3) at the $p$ mapped nodes $s_i = \tau_a + \tfrac h2(x_i+1)$ gives $p$ state equations for the $p$ unknown coefficient states $|c_0\rangle,\dots,|c_{p-1}\rangle$, closing a square $p\times p$ block system `[PAPER, Method]`, `[RECON]`.

---

## 3. Linear systems and the Gauss–Legendre RK identification

### 3.1 The Legendre matrices $V$ and $S$

Evaluating (2) and its integral at the nodes $x_i$ introduces two dimensionless $p\times p$ matrices ($i\in\{1,\dots,p\}$, $\mu\in\{0,\dots,p-1\}$) `[RECON]`, `[IMPL]` [`src/spectral.jl:150-164`](../src/spectral.jl#L150-L164):

$$
V_{i\mu} = P_\mu(x_i),
\qquad
S_{i\mu} = \int_{-1}^{x_i} P_\mu(x)\,dx
= \begin{cases}
x_i + 1, & \mu = 0, \\[4pt]
\dfrac{P_{\mu+1}(x_i) - P_{\mu-1}(x_i)}{2\mu+1}, & \mu \ge 1 .
\end{cases}
\tag{4}
$$

The closed form for $S_{i\mu}$ ($\mu\ge 1$) follows from $(2\mu+1)P_\mu(x) = \frac{d}{dx}[P_{\mu+1}(x)-P_{\mu-1}(x)]$ together with $P_{\mu+1}(-1) = (-1)^{\mu+1} = P_{\mu-1}(-1)$, which cancels the lower endpoint $x=-1$ identically.  Thus `spectral_rule(p)` evaluates $P_0,\dots,P_p$ at the nodes by three-term recurrence (one degree above $p-1$) and assembles $V$ and $S$ purely algebraically without numerical quadrature `[IMPL]`.

### 3.2 Coefficient and shifted-coefficient forms

With $|\psi(s_i)\rangle = \sum_{\mu=0}^{p-1} V_{i\mu}|c_\mu\rangle$ and $\int_{\tau_a}^{s_i}\hat H_s|\psi(\tau')\rangle\,d\tau' = \tfrac h2\sum_{\mu=0}^{p-1} S_{i\mu}\hat H_s|c_\mu\rangle$, enforcing (3) at $s_1,\dots,s_p$ yields the **coefficient form** `[RECON]`:

$$
\boxed{
\left(V\otimes\hat I + \frac{h}{2}\,S\otimes\hat H_s\right)\mathbf c
= \mathbf 1\otimes|\psi_a\rangle
}
\tag{5}
$$

where $\mathbf c = (|c_0\rangle,\dots,|c_{p-1}\rangle)^T$ and $\mathbf 1 = (1,\dots,1)^T \in \mathbb R^p$.  Left-multiplying (5) by $V^{-1}\otimes\hat I$ places both the ket and bra stage indices in the Legendre polynomial mode basis (`S_leg = V \ S`, $V^{-1}\mathbf 1 = \mathbf e_1 = (1,0,\dots,0)^T$), yielding the **Legendre-basis preconditioned coefficient form** assembled by the code `[RECON]`, `[IMPL]` [`src/spectral.jl:561-568`](../src/spectral.jl#L561-L568):

$$
\left(A\otimes\hat I + B\otimes\hat H\right)\mathbf c
= \mathbf e_1\otimes|\psi_a\rangle,
\qquad
A = I_p - \frac{h}{2}s\,\tilde S,
\qquad
B = \frac{h}{2}\,\tilde S,
\qquad
\tilde S = V^{-1} S .
\tag{6}
$$

### 3.3 Nodal form

Because the Gauss nodes $x_i$ are distinct, the Vandermonde matrix $V$ is invertible.  Writing $\boldsymbol\psi = (V\otimes\hat I)\mathbf c$ for the nodal states $|\psi_i\rangle = |\psi(s_i)\rangle$, $\mathbf c = (V^{-1}\otimes\hat I)\boldsymbol\psi$ transforms (5) into the **nodal form** `[RECON]`:

$$
\left(I_p\otimes\hat I + \frac{h}{2}\,Q\otimes\hat H_s\right)\boldsymbol\psi
= \mathbf 1\otimes|\psi_a\rangle,
\qquad
Q = S V^{-1} .
\tag{7}
$$

The production code **never forms $Q$ or solves (7)**; it solves the coefficient system (6) directly `[IMPL]`.  The nodal matrix $Q$ is introduced here because it identifies the scheme with a classical Runge–Kutta method (§3.4) and explains why the decoupled nodal alternative fails (§5.3).

### 3.4 Identification with $p$-stage Gauss–Legendre Runge–Kutta `[RECON]`

Let $\{\ell_j(x)\}_{j=1}^p$ be the degree-$(p-1)$ Lagrange interpolating polynomials at the Gauss nodes, $\ell_j(x_i) = \delta_{ij}$.  Since $\sum_{\mu=0}^{p-1} P_\mu(x_i)(V^{-1})_{\mu j} = (VV^{-1})_{ij} = \delta_{ij}$ and the sum has degree at most $p-1$, interpolation uniqueness on $p$ points gives $\ell_j(x) = \sum_{\mu=0}^{p-1} P_\mu(x)\,(V^{-1})_{\mu j}$.  Integrating from $-1$ to $x_i$ and comparing with $S_{i\mu}$ in (4) yields every entry of $Q = SV^{-1}$ in closed form `[RECON]`:

$$
Q_{ij}
= \sum_{\mu=0}^{p-1} S_{i\mu}(V^{-1})_{\mu j}
= \int_{-1}^{x_i} \ell_j(x)\,dx
= 2\,a_{ij}^{\mathrm{RK}},
\qquad
Q = 2\,A_{\mathrm{Gauss\ RK}} ,
\tag{8}
$$

where $a_{ij}^{\mathrm{RK}} = \tfrac12\int_{-1}^{x_i}\ell_j(x)\,dx$ is the Butcher matrix of the classical $p$-stage Gauss–Legendre implicit Runge–Kutta (collocation) method on $[0,1]$ (the factor of $2$ reflects the length of $[-1,1]$).  Substituting $\frac h2 Q = h A_{\mathrm{Gauss\ RK}}$ into (7) shows that **the nodal system (7) is identical to the stage equation of the $p$-stage Gauss–Legendre IRK method**, and the coefficient system (5) is the same method written in the orthogonal Legendre basis $\{P_\mu\}$ instead of the Lagrange basis $\{\ell_j\}$ `[RECON]`.  (Checked numerically in double precision for $p=1,2,3,4,6$: $\max_{i,j}|Q_{ij}-2a_{ij}^{\mathrm{RK}}|\le 2.3\times 10^{-15}$.)

### 3.5 Panel endpoint: why slicing $\mu=0$ equals the Gauss quadrature update `[RECON]`

Integrating $\ell_j(x) = \sum_{\mu=0}^{p-1} P_\mu(x)(V^{-1})_{\mu j}$ over $[-1,1]$ and using Legendre orthogonality $\int_{-1}^1 P_\mu(x)\,dx = 2\delta_{\mu 0}$ together with the exactness of $p$-point Gauss quadrature on degree $p-1 \le 2p-1$ gives the row-$0$ identity `[RECON]`:

$$
2(V^{-1})_{0j}
= \int_{-1}^{1} \ell_j(x)\,dx
= w_j
\quad\Longrightarrow\quad
(V^{-1})_{0j} = \frac{w_j}{2}
\ (= b_j^{\mathrm{RK}}),
\qquad
|c_0\rangle = \sum_{j=1}^p (V^{-1})_{0j}|\psi_j\rangle
= \frac{1}{2}\sum_{j=1}^p w_j\,|\psi(s_j)\rangle .
\tag{9}
$$

At the right endpoint $\tau = \tau_b$ ($x=+1$), $\int_{\tau_a}^{\tau_b}\hat H_s|\psi(\tau')\rangle\,d\tau' = \tfrac h2\sum_{\mu=0}^{p-1}(\int_{-1}^1 P_\mu)\,\hat H_s|c_\mu\rangle = h\hat H_s|c_0\rangle$, because all higher Legendre modes $\mu\ge 1$ integrate to zero on $[-1,1]$.  Equation (3) at $\tau=\tau_b$ therefore collapses to a single-mode update `[RECON]`, `[IMPL]` [`src/spectral.jl:330-340`](../src/spectral.jl#L330-L340):

$$
\boxed{
|\psi_b\rangle
= |\psi_a\rangle - h\,\hat H_s|c_0\rangle
= |\psi_a\rangle + h s\,|c_0\rangle - h\,\hat H|c_0\rangle .
}
\tag{10}
$$

Equations (9) and (10) express two equivalent views of the endpoint update:
- **Quadrature view (nodal):** substituting (9) into (10) gives $|\psi_b\rangle = |\psi_a\rangle - h\sum_{j=1}^p b_j^{\mathrm{RK}}\hat H_s|\psi(s_j)\rangle$ with $b_j^{\mathrm{RK}} = w_j/2$, the standard Gauss–Legendre RK completion.
- **Coefficient view (code):** because the linear solve already returns $\mathbf c$, **no weighted sum over nodes is performed**; the code slices the $\mu=0$ component (`m = 1` in 1-based indexing) from the solved stage MPS and applies (10) `[IMPL]`.

#### Hairer–Wanner stiffness-free order-$2p$ completion (`endpoint = :hw`) `[RECON]`, `[IMPL]`

Writing $(I_p\otimes\hat I + \tfrac{h}{2}\tilde S\otimes\hat H_s)\mathbf c = \mathbf e_1\otimes|\psi_a\rangle$ in terms of $\tilde S^{-1}$ yields

$$
h\hat H_s|c_0\rangle = 2(\tilde S^{-1})_{0,0}|\psi_a\rangle - 2\sum_{\mu=0}^{p-1}(\tilde S^{-1})_{0,\mu}|c_\mu\rangle .
$$

Because $P_\mu$ satisfy Legendre orthogonality and Gauss–Legendre collocation has symmetric nodes, the first row of $2\tilde S^{-1}$ obeys $2(\tilde S^{-1})_{0,\mu} = 2$ for $\mu \equiv p-1 \pmod 2$ and $0$ otherwise (specifically $2(\tilde S^{-1})_{0,0} = 1 - (-1)^p$). Substituting this into (10) produces the Hairer–Wanner stiffness-free completion (*Solving ODEs II*, Eq. IV.8.2b, expressed in the Legendre mode basis) [`src/spectral.jl:406-433`](../src/spectral.jl#L406-L433):

$$
\boxed{
|\psi_b^{\mathrm{HW}}\rangle
= (-1)^p|\psi_a\rangle + 2\sum_{\substack{0\le\mu\le p-1 \\ \mu\equiv p-1\pmod 2}} |c_\mu\rangle
= (-1)^p|\psi_a\rangle + |\psi(+1)\rangle - (-1)^p|\psi(-1)\rangle .
}
\tag{10b}
$$

Key numerical properties established in exact arithmetic and on the Heisenberg chain:
- **Algebraic equivalence:** (10b) equals the $(p,p)$ diagonal Padé quadrature endpoint (10) identically to machine precision ($\le 7\times 10^{-16}$ across $p=1\dots 8$ in exact arithmetic; $\le 2\times 10^{-12}$ at `cutoff = 0.0` in Test B3), preserving classical order $2p$.
- **Eliminates post-solve $h\hat H_s$ amplification:** unlike (10), which multiplies MPS truncation and GMRES residuals $|\delta c_0\rangle$ by $h\hat H_s$ *after* `linsolve` (causing linear error growth $\mathrm{err} \approx 1.4\times 10^{-4}\,h$ and $\chi_{\text{state}} = 400$ saturation on $L=100$ even with $H_s$ and `maxdim = 400`), (10b) never applies $\hat H_s$ and carries $\mathcal{O}(1)$ coefficients. On a 16-panel $L=12$ test (`τ_max = 1024, cutoff = 1e-10`), `:hw` reduces terminal `p=4` error by **`380×`** (`1.60e-2 -> 4.19e-5`, $\chi_{\text{state}}: 64 \to 22$) and avoids `:modal` order reduction at $\tau=4$ (`2.97e-5` vs `1.15e-3`, `39×`).
- **Late-panel asymptotic switching (`endpoint = :hw_auto`):** because (10b) retains $|R_p(\infty)| = 1$ (A-stable, not L-stable), `endpoint = :hw_auto` stays on exact order-$2p$ `:hw` across early-to-mid panels and switches to L-damped `:modal` when $p \ge 2$ and (`chi_stage >= maxdim` or $\tfrac{h}{2}\Lambda > 100$), reaching `1.28e-5` at $\tau=1024$ on $L=12$ (`p=6`).

### 3.6 Sanity check: $p=1$ reduces to the implicit trapezoid step

For $p=1$, $x_1=0$, $w_1=2$, $P_0(x)=1 \Rightarrow V=[1]$, $S=[x_1+1]=[1]$, and $Q=SV^{-1}=[1]$ `[RECON]`.  Equation (5) reduces to

$$
\left(\hat I + \frac{h}{2}\hat H_s\right)|c_0\rangle = |\psi_a\rangle ,
\tag{11}
$$

and substituting $\tfrac h2\hat H_s|c_0\rangle = |\psi_a\rangle - |c_0\rangle$ into (10) gives $|\psi_b\rangle = 2|c_0\rangle - |\psi_a\rangle$.  Applying $(\hat I + \tfrac h2\hat H_s)$ to both sides and using (11) reproduces the implicit midpoint / trapezoid rule of [`trapezoid.md`](trapezoid.md) Eq. (3) with step $\Delta\tau = h$:

$$
\left(\hat I + \frac{h}{2}\hat H_s\right)|\psi_b\rangle
= \left(2 - \Big(\hat I + \frac{h}{2}\hat H_s\Big)\right)|\psi_a\rangle
= \left(\hat I - \frac{h}{2}\hat H_s\right)|\psi_a\rangle .
\tag{12}
$$

Test A in [`test/mps_bench/spectral_heisenberg.jl:114-129`](../test/mps_bench/spectral_heisenberg.jl#L114-L129) verifies this identity numerically against `trapezoid_step` at $1.0\times 10^{-12}$ with `cutoff = 0.0` `[IMPL]`, `[F11]`.

---

## 4. Stability, accuracy budget, and limitations

### 4.1 Padé stability function and A-stability

By the RK identification (8)–(10), the scalar amplification factor for an eigenmode of $\hat H_s$ with eigenvalue $\lambda = E - E_0 \ge 0$ over a panel of dimensionless width $z = h\lambda \ge 0$ (matching [`trapezoid.md`](trapezoid.md) §4.1, where $y'=-\lambda y$ mirrors the textbook $y'=\lambda y$ sign by $z \leftrightarrow -z$) is the classical $(p,p)$ diagonal Padé approximant to $e^{-z}$ `[RECON]`:

$$
R_p(z) = 1 - z\,\mathbf b^T\left(I_p + \tfrac{z}{2}Q\right)^{-1}\mathbf 1
= \frac{N_p(-z)}{N_p(z)},
\qquad
N_p(z) = \sum_{k=0}^p \frac{p!\,(2p-k)!}{(2p)!\,k!\,(p-k)!}\,z^k .
$$

Because $N_p(z)$ has strictly positive coefficients, it has no zeros in $\operatorname{Re} z \ge 0$, and $|N_p(-iy)| = |N_p(iy)|$ implies $|R_p(z)| \le 1$ for all $\operatorname{Re} z \ge 0$: the scheme is **A-stable** for every $p\ge 1$ `[PAPER]`, `[RECON]`.  As in [`trapezoid.md`](trapezoid.md) §1.3, the shift $s \approx E_0$ keeps $z = h(E-s) \ge 0$ away from the poles of $R_p(z)$ in $\operatorname{Re} z < 0$.  Since $\lim_{z\to+\infty} R_p(z) = (-1)^p$, Gauss–Legendre collocation with the quadrature endpoint (10) is A-stable but **not L-stable**: asymptotic modes ($\lambda h \gg 1$) flip sign with unit modulus on a single panel, though on a logarithmic grid the narrower early panels ($\lambda h_k \sim O(1)$) already damp them exponentially `[RECON]`.

#### Modal endpoint (`endpoint = :modal`) transfer function, order reduction, and L-damping `[RECON]`, `[IMPL]`

When `endpoint = :modal` is selected ([`_modal_endpoint`](../src/spectral.jl#L303-L318)), the code bypasses (10) and evaluates the degree-$(p-1)$ internal Legendre polynomial directly at the right endpoint $x = +1$, $|\psi_b\rangle = \sum_{\mu=0}^{p-1} P_\mu(+1)|c_\mu\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$.  Its scalar transfer function is

$$
R_p^{\mathrm{modal}}(z) = \mathbf 1^T\!\left(I_p + \frac{z}{2}\tilde S\right)^{-1}\mathbf e_1 ,
$$

which differs qualitatively from the $(p,p)$ Padé quadrature endpoint $R_p(z)$ in three respects:

1. **Classical order reduction ($2p \to p-1$ globally):** Extrapolating the degree-$(p-1)$ collocation polynomial to $x=+1$ loses Gauss–Legendre superconvergence: local error degrades from $O(h^{2p+1})$ to $O(h^p)$ (global classical order $p-1$).
2. **Implicit L-damping:** Because $\tilde S$ is invertible, $R_p^{\mathrm{modal}}(z) = \frac{2}{z}(\mathbf 1^T\tilde S^{-1}\mathbf e_1) + O(z^{-2}) = O(1/z) \to 0$ as $z \to +\infty$, introducing strong L-damping of stiff high-energy modes in addition to avoiding the $\mathcal{O}(h\Lambda)$ `apply(H, c0)` error magnification of (10).
3. **Low-$p$ validity boundaries:**
   - **$p = 1$ (inconsistent — do not use `:modal`):** $\tilde S = [1] \implies R_1^{\mathrm{modal}}(z) = (1 + z/2)^{-1} = 1 - \tfrac{1}{2}z + O(z^2)$, which advances by only half the panel width $h/2$.
   - **$p = 2$ (not A-stable):** $R_2^{\mathrm{modal}}(z) = \frac{1 - z/2}{1 + z/2 + z^2/12}$ satisfies $|R_2^{\mathrm{modal}}(iy)| > 1$ for $0 < y^2 < 24$ on the imaginary axis; it is stable only along the positive real half-axis ($\lambda \ge 0$, Hermitian imaginary time).
   - For $p \ge 4$ on stiff/truncated panels (especially $p = 6$), degree-$(p-1)$ modal evaluation is accurate enough to beat the `cutoff = 1e-10` MPS compression floor while eliminating `chi_stage = maxdim` saturation (see §7).

### 4.2 Accuracy budget: order $2p$ (vs. $p-1$ for `:modal`), spectral convergence, and the truncation floor

Two error scales govern one panel `[PAPER]`, `[RECON]`:

1. **Time-discretisation error.**  With `endpoint = :quadrature` (10), the Butcher–Kuntzmann theorem for $p$-stage Gauss–Legendre collocation gives $R_p(z) - e^{-z} = O(z^{2p+1})$, i.e. local error $O(h^{2p+1})$ and global **order $2p$** at fixed $p$.  With `endpoint = :modal`, classical accuracy drops to local $O(h^p)$ / global **order $p-1$** (see §4.1).  At fixed $h$, because $e^{-\tau\hat H_s}$ is entire in $\tau$, increasing $p$ yields geometric ("spectral") convergence `[PAPER, Method]`, `[RECON]`.
2. **MPS compression floor.**  Every `linsolve` sweep and the endpoint operations in (10) truncate singular values at relative discarded weight `cutoff` ($\epsilon_{\mathrm{disc}}$).  At the paper's setting `cutoff = 1e-10`, the state error per panel is floored near $\sqrt{\epsilon_{\mathrm{disc}}} \sim 10^{-5}$ `[IMPL]`.

At `cutoff = 1e-10` this floor masks the difference between $p=4$ and $p=6$ (both saturate near overlap error $\sim 5\times 10^{-4}$ at $\tau=10$, $N=10$).  Tightening to `cutoff = 1e-14` (`maxdim = 400`) exposes the high-order convergence ($1.04\times 10^{-5}$ at $p=4$ vs $2.67\times 10^{-6}$ at $p=6$) `[IMPL]` (see [`test/mps_bench/README.md`](../test/mps_bench/README.md#spectral-gausslegendre-step-spectral_heisenbergjl)).

### 4.3 Conditioning and Legendre-basis preconditioning as $p$ grows

The Legendre Vandermonde matrix $V$ is well conditioned ($\operatorname{cond}_2(V) \le 5.3$ for $p\le 10$), and the dense coefficient operator has a modest condition number ($\approx 55$ at $p=8$, $h=5$) `[RECON]`.  In the unpreconditioned mixed-basis form $(V - \tfrac{h}{2}s S)\otimes\hat I + \tfrac{h}{2} S\otimes\hat H$, however, the ket stage index lives in the Legendre mode basis $\mu\in\{0,\dots,p-1\}$ while the bra stage index lives in the Gauss nodal basis $i\in\{1,\dots,p\}$.  When two-site DMRG inside `ITensorMPS.linsolve` truncates the `(stage, site 1)` bond to rank $r < p$ (which occurs whenever higher Legendre modes $\mu \ge 4$ have squared norm below `cutoff = 1e-10`), `linsolve` projects both the ket and bra of $\hat{\mathcal M}$ using the ket's left singular vectors $U^{[1]}$, thereby mixing nodal rows with modal columns and causing $p=6, 8$ to stall at a rank-1 fixed point.

Left-multiplying by $V^{-1}\otimes\hat I$ to form (6) in the consistent Legendre basis ($\tilde S = V^{-1} S$, $\mathrm{rhs} = \mathbf e_1\otimes|\psi_a\rangle$) and seeding `init` with the stiffness-guarded first-order Legendre–Euler approximation $|c_0\rangle \approx (1 + \tfrac{h}{2}s)|\psi_a\rangle - \tfrac{h}{2}\hat H|\psi_a\rangle$, $|c_1\rangle \approx \tfrac{h}{2}s|\psi_a\rangle - \tfrac{h}{2}\hat H|\psi_a\rangle$ completely eliminates the rank-1 stagnation: $p = 2, 4, 6, 8$ all converge smoothly with `nsweeps = 4, krylovdim = 20` `[IMPL]` [`src/spectral.jl:344-403`](../src/spectral.jl#L344-L403), [`src/spectral.jl:561-572`](../src/spectral.jl#L561-L572).

### 4.4 $U(1)$ Quantum-Number Support and Stage Flux

Both dense and QN-conserving (`hasqns(H) == true`) site indices are supported `[IMPL]` [`src/spectral.jl:188-209`](../src/spectral.jl#L188-L209), [`src/spectral.jl:563`](../src/spectral.jl#L563), [`src/spectral.jl:598`](../src/spectral.jl#L598). When `hasqns(H)` is true:

- The auxiliary stage site carries zero quantum charge, `t = Index([QN() => p], "Stage"; dir = ITensors.Out)` (so every Legendre coefficient state $|c_\mu\rangle$ stays in the same global QN sector as $|\psi\rangle$), and `combined_mpo` prepends a `QN() => 1` identity channel on every MPO link `b[j]`.
- `ITensorMPS.linsolve` and `apply(..., alg="densitymatrix")` preserve block-sparse QN symmetry end to end (validated in `test/mps_bench/spectral_heisenberg.jl` Test B2 and the $L=100$ campaign). See [`ref/itensor_symmetry.md`](../ref/itensor_symmetry.md) §8.1–§8.3 for the stage flux rules and why sequential BLAS/block-sparse outperforms `threaded_blocksparse` on 1D chains at $\chi \le 200$.

---

## 5. Algorithm and engineering choices

### 5.1 Operations in one call of `spectral_step` (Option 1)

The $p$ coefficient MPSs are packed into one MPS $|\Psi\rangle = \sum_{\mu=0}^{p-1} |\mu\rangle\otimes|c_\mu\rangle$ on $L+1$ sites `[stage, site 1, …, site L]` (or solved block-by-block in $1\times 1$ / $2\times 2$ Schur blocks when `solver = :schur`), where $\mu\in\{0,\dots,p-1\}$ maps to `m = 1:p` on the stage index $t$.  One call of `spectral_step` runs six steps `[RECON]`, `[IMPL]` [`src/spectral.jl:652-818`](../src/spectral.jl#L652-L818):

1. **A1 — quadrature and Legendre rule.**  `spectral_rule(p)` builds `(; x, w, V, S, S_leg)` via Golub–Welsch and (4) with $\tilde S = \mathtt{S\_leg} = V^{-1}S$, then forms $A = I_p - \tfrac h2 s\,\tilde S$ and $B = \tfrac h2\tilde S$ of (6).
2. **A2 — stage MPO.**  `combined_mpo(H, t, A, B)` builds $\hat{\mathcal M} = A\otimes\hat I + B\otimes\hat H$ on the $L+1$ sites (preserving QNs via zero-charge channels when `hasqns(H)`):
   - **stage site $M_0(t',t,b_0)$:** link $b_0$ has dimension **2**; channel $b_0=1$ carries $A$ (identity string) and channel $b_0=2$ carries $B$ ($\hat H$ string);
   - **first physical site $M_1(b_0,b_1,s_1',s_1)$:** link $b_1$ has dimension $D_1+1$ ($D_1=\operatorname{dim}(\operatorname{linkind}(\hat H,1))$); channel $1\to 1$ carries $\hat I$, while channel $2\to 2,\dots,D_1+1$ starts $H^{[1]}$;
   - **bulk sites $M_n(b_{n-1},b_n,s_n',s_n)$ ($2\le n\le L-1$):** link $b_n$ has dimension $D_n+1$; channel $1\to 1$ carries $\hat I$ and channels $2,\dots,D_n+1$ carry $H^{[n]}$;
   - **last site $M_L(b_{L-1},s_L',s_L)$:** closes both the $\hat I$ and $H^{[L]}$ channels.
3. **A3 — right-hand side and stiffness-guarded initial guess (`init_guess`).**  `_stage_mps(t, ψ, e1)` forms $|\Psi_0\rangle = |0\rangle\otimes|\psi_a\rangle$ ($\mathbf e_1 = (1,0,\dots,0)^T$). `_resolve_init_mode` selects the effective guess `[IMPL]` [`src/spectral.jl:459-475`](../src/spectral.jl#L459-L475) using `stiff_scale = isnothing(spectral_width) ? abs(shift) : Float64(spectral_width)`:
   - `:euler` (`c * stiff_scale <= 1` under `:auto`): rank-2 first-order Legendre–Euler state via `apply(H, ψ)` with step $c_{\text{eff}} = c = h/2$;
   - `:rhs` (stiff evolved states `c * stiff_scale > 1, χ > 1` under `:auto`): uncontaminated `copy(rhs)` (`e_1 ⊗ |ψ_a⟩`), skipping `apply(H, ψ)` and avoiding $\mathcal{O}(c\Lambda)$ amplification of residual high-energy modes;
   - `:damped` (stiff rank-1 states $\chi = 1$, avoiding rank-1 stagnation): damped Legendre–Euler guess with $c_{\text{eff}} = c / (1 + c \cdot \text{stiff\_scale})$ (`c_eff * stiff_scale < 1`).
4. **A4 — linear solve (`solver = :coupled | :schur`, `_solve_stage_system`).**  `_solve_stage_system` [`src/spectral.jl:537-578`](../src/spectral.jl#L537-L578) drives two-site DMRG-GMRES (`ITensorMPS.linsolve(M, rhs, init, 0.0, 1.0; ...)`) with configurable `gmres_tol` (default `1e-12`; `1e-6` removes local KrylovKit over-solving without loss of global accuracy), optional relaxed first-sweep tolerance `tol_sweep1` (e.g. `1e-4`), optional `nsweeps_1site` 1-site DMRG polishing sweeps (`linsolve(..., nsite = 1)` at the fixed bond structure, still forwarding `maxdim, cutoff`), and forwarded `outputlevel`:
   - `:coupled` (default): solves the full $p\times p$ system $\hat{\mathcal M}|\Psi\rangle = |\Psi_0\rangle$ (`a0 = 0.0, a1 = 1.0`, default `nsweeps = 4, nsweeps_1site = 0, krylovdim = 20`).
   - `:schur`: computes the Real Schur decomposition $\tilde S = Z T Z^T$ (`schur(rule.S_leg)`), transforms $\mathbf e_1 \to Z^T\mathbf e_1$, and back-substitutes `1×1` / `2×2` real diagonal blocks from $p$ down to $1$ `[IMPL]` [`src/spectral.jl:739-806`](../src/spectral.jl#L739-L806).
5. **A5 — endpoint update (`endpoint = :quadrature | :modal | :hw | :auto | :hw_auto`).**  `_coefficient(Ψ, t, 1)` (or weighted sum across `Z[1, :]` in `:schur` mode) extracts $|c_0\rangle$, and `_resolve_endpoint_kind` [`src/spectral.jl:498-506`](../src/spectral.jl#L498-L506) selects the completion:
   - `:quadrature` (`_quadrature_endpoint`): evaluates $|\psi_b\rangle = |\psi_a\rangle + h s|c_0\rangle - h\hat H|c_0\rangle$ (`apply` + `+`); preserves classical order $2p$ and $(p,p)$ Padé stability, but amplifies post-solve truncation noise by $\mathcal{O}(h\Lambda)$;
   - `:modal` (`_modal_endpoint`, or `sum_k w_out[k] y_k` for `:schur`): evaluates $|\psi(\tau(1))\rangle = \sum_{\mu=0}^{p-1} P_\mu(+1)|c_\mu\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ directly without applying $\hat H$, adding $\mathcal{O}(1/z)$ L-damping at the trade-off of classical order reduction ($2p \to p-1$; guarded against $p < 2$ at [`src/spectral.jl:676-678`](../src/spectral.jl#L676-L678));
   - `:hw` (`_hw_endpoint` / `_hw_combine` with zero-norm guard `norm(delta_ψ) <= 1e-15 * norm(ψ)` when already converged to the eigenstate; `w_hw = Z' * _hw_weights(p)` for `:schur`): evaluates (10b), preserving exact order-$2p$ Padé $[p/p]$ accuracy without applying $\hat H$ or scaling by $h$;
   - `:auto`: keeps `_use_modal_endpoint` behaviour unchanged — returns `:modal` (when $p \ge 2$) if `(p >= 6 && c * stiff_scale > 1.0)`, `chi_stage >= maxdim`, or `c * stiff_scale > 100.0`, and `:quadrature` otherwise;
   - `:hw_auto`: uses exact order-$2p$ `:hw` across early-to-mid panels and switches to L-damped `:modal` only when $p \ge 2$ and (`chi_stage >= maxdim` or `c * stiff_scale > 100.0`).
6. **A6 — normalisation, `info`, and optional stage diagnostics (`return_stage`).**  If `normalize_state = true`, call `normalize!(ψb)`. Both stage bond dimension (`info.maxlinkdim = chi_stage`), physical endpoint bond dimension (`info.state_maxlinkdim = maxlinkdim(ψb)`), and resolved `endpoint = eff_endpoint` are returned alongside `nsweeps` and `nsweeps_1site`. When `return_stage = true`, an extra `stage` field (`(; Ψ, t, M, rhs, raw_norm_ratio)` in `:coupled` mode, `(; raw_norm_ratio)` in `:schur` mode) is returned for zero-overhead post-solve diagnostics via `eval_stage_mps`, `stage_mode_norms`, and `stage_rel_residual`.

### 5.2 Cost scaling

With $L+1$ sites, MPO bond dimension $D+1$, and stage-MPS bond dimension $\chi_s = \chi_{\mathrm{stage}} \sim r_{\mathrm{mode}}\chi_{\mathrm{state}}$ (up to $p\times$ larger than a single physical state when $r_{\mathrm{mode}}$ Legendre modes are active, so coupled spectral **does** inflate the solved bond dimension, unlike trapezoid), ITensorMPS applies the projected operator by contracting the two-site tensor sequentially with the left environment, the two MPO tensors and the right environment.  One two-site sweep of `linsolve` then costs on the $L-1$ bulk physical bonds

$$
(L-1)\Big[m_K\big(2(D+1)\,d^2\chi_s^3 + 2(D+1)^2 d^3\chi_s^2\big) + c_{\mathrm{svd}}\,d^3\chi_s^3\Big]
$$

multiply–adds, with $c_{\mathrm{svd}} \approx 13$ for a dense SVD of the $(d\chi_s)\times(d\chi_s)$ two-site matrix `[RECON]`.  No $d^4$ appears in this order; $D\,d^4\chi^3$ (the "$O(\chi^3 d^4)$" figure) is the cost of a different order that pre-merges $W_jW_{j+1}$ and contracts it with an environment first, and $d^4$ enters the $\chi^2$ term only for a pre-merged two-site MPO.  For $d \ge 4$ the SVD term exceeds one matvec.  A one-site sweep (`nsweeps_1site`) costs $(L+1)\,m_K\big(2(D+1)d\chi_s^3 + (D+1)^2d^2\chi_s^2\big)$ plus a QR per site.  At the left boundary bond `(stage, site 1)` the left virtual bond is trivial, so the local matvec costs $(D+1)\,p\,d\,\chi_s^2 + 2(D+1)\,p\,d^2\chi_s + 2p^2d\chi_s$ (right environment, site-1 MPO tensor, stage MPO tensor with link dimension 2) — no $\chi_s^3$ term.  Relative to a trapezoid sweep at the physical $\chi$, a bulk spectral matvec is $\approx \tfrac{D+1}{D}(\chi_s/\chi)^3$ more expensive (e.g. $7.4\times$ at $\chi_s = 200$, $\chi = 108$, $d = 2$, $D = 5$); measured per-solve $m_K$, ceiling fractions and walltime splits come from `spectral_step(...; diagnostics = true)` (`SolverDiagnostics`, see [`reports/m7-cost-audit-2026-12-17.md`](../reports/m7-cost-audit-2026-12-17.md)).

### 5.3 Why not decouple the stages by diagonalising $Q$ (Option 2)? `[RECON]`

In the nodal form (7), diagonalising $Q = U\Lambda U^{-1}$ and setting $\boldsymbol\phi = (U^{-1}\otimes\hat I)\boldsymbol\psi$ decouples the panel into $p$ independent $L$-site solves:

$$
\left(\hat I + \frac{h}{2}\lambda_k\hat H_s\right)|\phi_k\rangle
= (U^{-1}\mathbf 1)_k\,|\psi_a\rangle
\quad (k=1,\dots,p),
\qquad
|\psi_i\rangle = \sum_{k=1}^p U_{ik}|\phi_k\rangle .
$$

Option 2 avoids the stage site, but was rejected for two reasons `[RECON]`, `[IMPL]` [`src/spectral.jl:77-80`](../src/spectral.jl#L77-L80):

1. **Complex eigenvalues require complex MPS linsolve.**  Because $Q=2A_{\mathrm{RK}}$ is real but non-symmetric, its eigenvalues $\lambda_k$ occur in complex conjugate pairs for all $p\ge 2$ (e.g. $\lambda = 1 \pm i/\sqrt{3}$ at $p=2$), forcing complex MPS tensors and complex GMRES even for a real Hamiltonian $\hat H$.  Option 1 keeps $V,S,\tilde S,A,B$ and $|\Psi\rangle$ purely real.
2. **Ill-conditioned eigenvector matrix $U$.**  As $p$ grows, $\operatorname{cond}_2(U)$ and $\max_k|(U^{-1}\mathbf 1)_k|$ blow up, so reconstructing $|\psi_i\rangle$ by compressed MPS sums amplifies truncation and roundoff errors by $\operatorname{cond}(U)$ `[RECON]`:

| $p$ | $\operatorname{cond}_2(V)$ | $\operatorname{cond}_2(U)$ | $\max_k|(U^{-1}\mathbf 1)_k|$ |
|---|---|---|---|
| 2 | 1.7 | 3.7 | 2.0 |
| 4 | 2.9 | 46 | 21 |
| 6 | 3.9 | 603 | 249 |
| 8 | 4.6 | 8140 | 3040 |
| 10 | 5.3 | $1.11\times 10^5$ | $3.8\times 10^4$ |

An orthogonal alternative evaluated as `solver = :schur` avoids both defects of Option 2 in exact arithmetic: factorizing $\tilde S = Z T Z^T$ via real Schur decomposition yields an orthogonal change of basis ($\operatorname{cond}_2(Z) = 1$) and real quasi-upper-triangular $T$ with $1\times 1$ / $2\times 2$ diagonal blocks. However, the $L = 100$ cluster ablation ([`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §1) **falsified `:schur` in compressed MPS**: subtracting upper-triangular block couplings $-c T_{12}(\hat H - s\hat I)|y_2\rangle$ via `apply(H, y_k)` re-introduces $\mathcal{O}(c\Lambda)$ cancellation noise into block RHS vectors (`err = 6.80e-2` at $\tau = 1$, `χ_state = 200`, `558.52 s`), making `solver = :coupled` with `endpoint = :hw_auto` / `:modal` strictly superior ([`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §2.1).

---

## 6. Implementation map

### 6.1 Functions and locations in [`src/spectral.jl`](../src/spectral.jl)

| item | location | role |
|---|---|---|
| module header & library check | [`src/spectral.jl:1-86`](../src/spectral.jl#L1-L86) | paper quote, `AGENTS.md` library check, Legendre-basis preconditioning & Option 1 vs Option 2 |
| `gauss_legendre(p)` | [`src/spectral.jl:113-121`](../src/spectral.jl#L113-L121) | Golub–Welsch nodes/weights via `eigen(SymTridiagonal(zeros(p), β))` |
| `_legendre_all(x, pmax)` | [`src/spectral.jl:124-134`](../src/spectral.jl#L124-L134) | three-term recurrence for $P_0(x),\dots,P_{p_{\max}}(x)$ |
| `spectral_rule(p)` | [`src/spectral.jl:151-165`](../src/spectral.jl#L151-L165) | builds `(; x, w, V, S, S_leg)` on $[-1,1]$ using (4) and `S_leg = V \ S` (A1) |
| `combined_mpo(H, t, A, B)` | [`src/spectral.jl:183-263`](../src/spectral.jl#L183-L263) | builds $A\otimes\hat I + B\otimes\hat H$ with bond dim $2$ then $D_j+1$, dense & QN-safe (A2) |
| `_stage_mps(t, ψ, v)` | [`src/spectral.jl:270-285`](../src/spectral.jl#L270-L285) | builds $(\sum_m v_m|m\rangle)\otimes|\psi\rangle$ on $L+1$ sites (A3) |
| `_coefficient(Ψ, t, m)` | [`src/spectral.jl:289-298`](../src/spectral.jl#L289-L298) | `orthogonalize!(Ψ, 1)`, `onehot(dag(t) => m)` slice, and link contraction (A5) |
| `eval_stage_mps(Ψ, t, xs / x)` | [`src/spectral.jl:310-347`](../src/spectral.jl#L310-L347) | evaluates $\sum_\mu P_\mu(x)\|c_\mu\rangle$ across intra-panel $x \in [-1,1]$ (vector/scalar overloads) |
| `stage_mode_norms(Ψ, t)` | [`src/spectral.jl:357-361`](../src/spectral.jl#L357-L361) | computes exact Legendre mode norms `[\|\|c_0\|\|, ...]` in $\mathcal{O}(p\chi)$ flops |
| `stage_rel_residual(M, Ψ, rhs)` | [`src/spectral.jl:371-376`](../src/spectral.jl#L371-L376) | relative linear residual $\lVert\hat{\mathcal M}\Psi - \Psi_0\rVert / \lVert\Psi_0\rVert$ via `ITensorMPS.inner` |
| `_modal_endpoint(Ψ, t)` | [`src/spectral.jl:383-398`](../src/spectral.jl#L383-L398) | sums Legendre modes at $x=+1$ ($\sum_\mu |c_\mu\rangle$) without `apply(H, c0)` (A5) |
| `_hw_weights`, `_hw_combine`, `_hw_endpoint` | [`src/spectral.jl:406-433`](../src/spectral.jl#L406-L433) | Hairer–Wanner exact order-$2p$ endpoint (10b) with zero-norm eigenstate guard (A5) |
| `_sum_weighted_mps` & `_quadrature_endpoint` | [`src/spectral.jl:435-455`](../src/spectral.jl#L435-L455) | weighted MPS sum for Schur reconstruction & quadrature endpoint helper |
| `_resolve_init_mode` | [`src/spectral.jl:459-475`](../src/spectral.jl#L459-L475) | `:auto` / `:euler` / `:rhs` / `:damped` initial-guess policy using `stiff_scale` (A3) |
| `_use_modal_endpoint`, `_resolve_endpoint_kind`, `_build_block_init` | [`src/spectral.jl:484-533`](../src/spectral.jl#L484-L533) | endpoint dispatch (`:quadrature`, `:modal`, `:hw`, `:auto`, `:hw_auto`) and stage block init assembly |
| `_solve_stage_system` | [`src/spectral.jl:537-578`](../src/spectral.jl#L537-L578) | 2-site `linsolve` + optional `tol_sweep1`, `nsweeps_1site`, and forwarded `outputlevel` (A4) |
| `spectral_step` signature & guards | [`src/spectral.jl:652-698`](../src/spectral.jl#L652-L698) | validates `h > 0`, `p >= 1`, `endpoint=:modal => p >= 2`; supports `:hw`, `:hw_auto`, `spectral_width`, `return_stage` |
| `:coupled` path | [`src/spectral.jl:705-737`](../src/spectral.jl#L705-L737) | $p\times p$ stage MPO + `_solve_stage_system` + endpoint dispatch + optional `stage` bundle |
| `:schur` path (experimental) | [`src/spectral.jl:739-806`](../src/spectral.jl#L739-L806) | Real Schur $\tilde S = Z T Z^T$ with `1×1`/`2×2` block back-substitution |
| `normalize!` & return | [`src/spectral.jl:808-818`](../src/spectral.jl#L808-L818) | A6; returns `(; state, c0, info)` (plus `stage` when `return_stage = true`) |

### 6.2 Which library call does what

| operation | call | note |
|---|---|---|
| Jacobi eigenproblem for Gauss nodes | `LinearAlgebra.eigen(SymTridiagonal(zeros(p), β))` | no Gauss–Legendre routine in stdlib / ITensors (`AGENTS.md` check) |
| Real Schur block decoupling (`solver=:schur`) | `LinearAlgebra.schur(rule.S_leg)` | orthogonal real $Z$ ($\operatorname{cond}_2(Z)=1$) and quasi-upper-triangular $T$ |
| stage linear system $\hat{\mathcal M}\lvert\Psi\rangle=\lvert\Psi_0\rangle$ | `ITensorMPS.linsolve(M, rhs, init, 0.0, 1.0; ...)` | two-site DMRG sweeps + KrylovKit GMRES ([`trapezoid.md`](trapezoid.md) App. A) |
| extract $\mu=0$, intra-panel state, or mode norms | `orthogonalize!(Ψ, 1)` + `(Ψ[1] * vec) * Ψ[2]` | exact site-1 tensor contraction (`_modal_endpoint` re-truncates; `stage_mode_norms` runs in $\mathcal{O}(p\chi)$) |
| linear solve relative residual | `ITensorMPS.inner(M, Ψ, M, Ψ)` & `inner(rhs', M, Ψ)` | exact norm expansion without MPO–MPS `apply` truncation ($\sim\sqrt{\varepsilon_{\mathrm{mach}}} \approx 10^{-8}$ cancellation floor) |
| Hairer–Wanner endpoint sum (10b) | `+(sgn * ψ, delta_ψ; alg="densitymatrix", maxdim, cutoff)` | combines $(-1)^p\|\psi_a\rangle$ with parity-selected stage modes (zero-norm guard when converged) |
| $\hat H\lvert\psi_a\rangle$ (when Euler/damped) and $\hat H\lvert c_0\rangle$ | `apply(H, ...; alg="densitymatrix", maxdim, cutoff)` | compressed MPO–MPS product |
| quadrature endpoint sum (10) | `+(ψ, (h*shift)*c0, (-h)*Hc0; alg="densitymatrix", maxdim, cutoff)` | uses `alg="densitymatrix"` directly (two-term sum when `shift == 0`) |

### 6.3 Minimal call

```julia
using ITensors, ITensorMPS
include("src/solver_diagnostics.jl"); include("src/spectral.jl"); using .Spectral

sites = siteinds("S=1/2", 10; conserve_qns = true)  # or dense siteinds("S=1/2", 10)
os = OpSum()
for j in 1:9
    os += 0.5, "S+", j, "S-", j+1
    os += 0.5, "S-", j, "S+", j+1
    os += 1.0, "Sz", j, "Sz", j+1
end
H = MPO(os, sites)
ψ = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:10])

# Advance across one panel of width h = 1.25 (caller supplies the panel grid)
res = spectral_step(H, ψ, 1.25;
                    p = 4, shift = -4.258035207283,
                    maxdim = 200, cutoff = 1e-10,
                    nsweeps = 4, krylovdim = 20)
ψ = res.state
```

---

## 7. Verification status and caveats

Statuses follow [`reports/audit-2026-11-02.md`](../reports/audit-2026-11-02.md) §3; canonical small-system tables live in [`test/mps_bench/README.md`](../test/mps_bench/README.md#spectral-gausslegendre-step-spectral_heisenbergjl) and $L=100$ curves in [`benchmarks_paper_L100.md`](benchmarks_paper_L100.md).  The $L=100$ errors at $\tau \le 16$ of the Fig. 1 and Radau rows are measured against the `v4` reference ([`benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §1.1); the rows of the earlier ablations and of `diag-r1` / `diag-r2` keep their values against `v3` (or `v1`, `v2`), which is itself off by up to `1.5e-4` there.

| claim | how it was checked | status |
|---|---|---|
| $p=1$ reduces algebraically to `trapezoid_step` | §3.6 Eq. (11)–(12); exact-arithmetic check in audit | MATCH (formula level) |
| $p=1$ agrees numerically with `trapezoid_step` to $1.0\times 10^{-12}$ | Test A in `spectral_heisenberg.jl` (`cutoff = 0.0`) | recorded; print-only `[F5]`, `[F11]` |
| one $p=4$ panel agrees with dense Kronecker solve of (5) to $1.4\times 10^{-10}$ | Test B in `spectral_heisenberg.jl` (`cutoff = 0.0`) | recorded; print-only `[F5]` |
| scheme has classical order $2p$ and $Q = 2A_{\mathrm{Gauss\ RK}}$ | §3.4 Eq. (8); audit recomputed order $4.86/4.93$ at $p=2$; numpy check $p\le 6$ | MATCH (formula level) |
| MPS runs at `cutoff = 1e-10` display order $2p$ across $p=2,4,6,8$ | Test C/D in `spectral_heisenberg.jl` | **DRIFT** — masked by $\sim 10^{-5}$ truncation floor at `1e-10`; order appears at `1e-14` (print-only `[F5]`) |
| $p=6, 8$ converge without rank-1 stagnation in Legendre mode basis $\tilde S = V^{-1}S$ | Test C/D in `spectral_heisenberg.jl` ($N=10$) and `compare_spectral_p{4,6}.csv` ($N=16$) | **RESOLVED** (2026-11-11; replaces `[F7]` rank-1 stall of unpreconditioned form) |
| QN-conserving (`conserve_qns = true`) support via zero-charge `Stage` index | Test B2 in `spectral_heisenberg.jl` (`\|ΔE\| = 3.95e-14`) & $L=100$ campaign | **RESOLVED** (2026-11-16; replaces dense-only limitation in §4.4) |
| Stiff-step `init_guess` (`:auto`), modal `endpoint` (`:modal`/`auto`), Real Schur `:schur`, GMRES tol / `2s+1s` sweeps, and `v2`/`v3` ref parity | Two-round ablation (`18043159–18043162`, `18087299–18087302`), `v2` runs (`18090798`, `18090802`), and Broadwell `v3` run (`18131482–18131483`; [`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §1–§3) | **RESOLVED** (`2026-11-23`) — against independent `v3` `refs_cache_v3_n16.jls`: `modal-tol6-v2` reaches `2.00e-4` at $\tau=16$ (`521.8s` on `th-cl-hua27`, matching `Trapezoid n=16` `1.99e-4` in `2.77×` less time) and `1.10e-4` at $\tau=1024$; `modal-hyb-v2` degrades to `1.45e-3` at $\tau=16$; `:schur` falsified |
| Hairer–Wanner `:hw` endpoint & diagnostic helpers (`eval_stage_mps`, `stage_mode_norms`, `stage_rel_residual`) | Test B3 in [`test/mps_bench/spectral_heisenberg.jl`](../test/mps_bench/spectral_heisenberg.jl) ($N=8$, `cutoff=0.0`) + $L=12$ 16-panel check + `compare_heisenberg.jl` $N=8$ smoke run | **VERIFIED** (`2026-12-04`) — `p=1` $\Delta = 8.06\times 10^{-13}$, `p=4` $\Delta = 2.00\times 10^{-12}$, QN $\Delta = 1.85\times 10^{-12}$, `eval_stage_mps(1.0)` vs `:modal` `0.00e+00`, `stage_mode_norms` diff `3.84e-16`, `stage_rel_residual` `0.00e+00`, ground-state guard `2.11e-8`; $L=12$ `:hw` cuts `p=4` error `380×` (`1.60e-2 -> 4.19e-5`), `:hw_auto` reaches `1.28e-5` |
| `diag-r1` $L=100$ spectral diagnostic (`p = 3..6`, `:quadrature`, `nsweeps = 1`) | 7 SLURM jobs (`18428895–18428901`) in [`cluster_results/paper-itensor-L100-P16-spectral-diag/`](../cluster_results/paper-itensor-L100-P16-spectral-diag/) ([`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §4) | **COMPLETED** (`2026-12-04`) — proved post-solve `_quadrature_endpoint` amplifies truncation noise linearly ($\mathrm{err} \approx 1.4\times 10^{-4}\,h$) even with `H_s` and `maxdim = 400`, falsified `p = 3` (`2.04e-2` at $\tau=1$) and site-1 `nsweeps = 1` (`0.83–0.996`), and motivated `diag-r2` `:hw`/`hw_auto` + `ITE_SPECTRAL_INTERIOR=16` + `ITE_SPECTRAL_DIAG=1` runs |
| `diag-r2` $L=100$ Hairer–Wanner endpoint, interior & residual diagnostic (`p = 4, 6`, `:hw`, `:hw_auto`, `:modal`) | 6 SLURM jobs (`18437737–18437742`) in [`cluster_results/paper-itensor-L100-P16-spectral-diag-p2/`](../cluster_results/paper-itensor-L100-P16-spectral-diag-p2/) ([`reports/paper-L100-ablations-2026-12-04.md`](../reports/paper-L100-ablations-2026-12-04.md) §5) | **COMPLETED** (`2026-12-04`) — `:hw_auto` (`p = 6`, `sw = 3`, `kr = 15`, `tol = 1e-6`) is strictly Pareto-optimal (`284.20s`, `2.63×` DMRG, peak `6.93e-4`, final `1.10e-4`), beating `:modal` by `10.8×` at $\tau=1.0$ and cutting `:quadrature` final error `97×`; pure `:hw` plateaus at `1.07e-3` (`p=6`) / `3.98e-3` (`p=4, sw=3`) / `1.21e-2` (`p=4, sw=2`) due to $|R_p(\infty)|=1$ and `sw=2` under-convergence of odd Legendre modes (`rel_residual` $7.7\times$ higher at panel 7) |
| Final same-node Fig. 1 benchmark ($L=100$, `p4/p6 hw_auto`, `p6 modal`, `Trap n=4,8,16`) | Single-node SLURM `18438277` (`th-cl-rome05n1`) in [`cluster_results/paper-itensor-L100-P16-fig1-final/`](../cluster_results/paper-itensor-L100-P16-fig1-final/), errors in [`…-refv4/`](../cluster_results/paper-itensor-L100-P16-fig1-final-refv4/) ([`benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §2.1–§2.2) | **FINALIZED** (`2026-12-04`) — `p6-hw-auto` (`299.58s`) is faster than `Trap n=4 sw=2` (`306.48s`), `3.14×` faster than `Trap n=16` (`941.68s`), and `1.18×` faster than `p6-modal` (`353.23s`), with lowest peak error `7.10e-4` and terminal `1.10e-4` |
| Opt-in Radau IIA vs. Gauss–Legendre same-node benchmark ($L=100$, `gl-p6-hw-auto`, `radau p4/p5/p6`) | Single-node SLURM `18623170` (`th-cl-rome06n3`) in [`cluster_results/paper-itensor-L100-P16-radau/`](../cluster_results/paper-itensor-L100-P16-radau/), errors in [`…-refv4/`](../cluster_results/paper-itensor-L100-P16-radau-refv4/) ([`benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §2.4) | **COMPLETED** (`2026-12-11`) — `gl-p6-hw-auto` (`353.94s`, peak `7.10e-4`) stays overall default over `radau-p6-sw3` (`335.58s`, peak `1.36e-3`, `3.4×` below `gl-p6-modal`), because `:hw`'s uncorrupted $|\psi_a\rangle$ anchor skips $|c_0\rangle$'s $\sqrt{L\cdot\mathrm{cutoff}}$ truncation defect on early high-decay panels (`rnr = 0.16–0.56`), while `hw_auto` switches at Panel 9 to match `max χ_state = 113`; Radau wins in pure `:modal` mode, on Panel 8 (`χ_state` `-21%`, `5.18e-4` at `p=5`), and at `p=4` (`182.88s`, peak `4.16e-3` vs `gl-p4-hw-auto` `5.80e-3`) |

### Caveats from the implementation

1. **`combined_mpo` uses per-site physical dimensions and per-bond MPO link dimensions `[IMPL]`.**  In [`src/spectral.jl:183-263`](../src/spectral.jl#L183-L263), physical site loops use `1:dim(s[n])` and MPO bond loops use `1:dim(aH[n])` on each link, supporting arbitrary local Hilbert space dimension $d_n$ and spatially varying MPO bond dimensions $D_n$.
2. **Truncation and zero-norm guard at the endpoint (A5) `[IMPL]`.**  With `endpoint = :quadrature`, slicing $|c_0\rangle$ from $|\Psi\rangle$ is exact, whereas computing $\hat H|c_0\rangle$ (`apply`) and forming $|\psi_b\rangle$ (`+` with `alg="densitymatrix"`) each truncate with `(maxdim, cutoff)` and multiply $|\delta c_0\rangle$ residuals by $\mathcal{O}(h\Lambda)$. With `endpoint = :modal`, `_modal_endpoint` contracts the zero-charge stage site directly and performs a single `truncate!(ψb; maxdim, cutoff)`. With `endpoint = :hw`, `_hw_endpoint` applies `_hw_combine`, which guards against zero-norm cancellation when already converged to the shifted eigenstate (`norm(delta_ψ) <= 1e-15 * norm(ψ)`) before calling `+(sgn * ψ, delta_ψ; alg="densitymatrix", maxdim, cutoff)`.
3. **Stiffness detection and `spectral_width` for pre-shifted `H_s` `[IMPL]`.**  By default, `_resolve_init_mode` ([`src/spectral.jl:459-475`](../src/spectral.jl#L459-L475)) and `_use_modal_endpoint` / `_resolve_endpoint_kind` ([`src/spectral.jl:484-506`](../src/spectral.jl#L484-L506)) measure stiffness via `stiff_scale = isnothing(spectral_width) ? abs(shift) : Float64(spectral_width)`.  When passing a pre-shifted MPO $\hat H_s = \hat H - E_0\hat I$ with `shift = 0.0`, pass `spectral_width = Λ` so `:auto` / `:hw_auto` endpoint and initial-guess protection stay active (`spectral_step` also validates `h > 0`, `p >= 1`, and rejects `p == 1` with `endpoint = :modal`).
4. **Logging, `info`, and diagnostic `stage` bundle `[IMPL]`.**  `outputlevel` is forwarded both to `spectral_step`'s summary `@printf` and into `ITensorMPS.linsolve` inside `_solve_stage_system`; `info` returns `(; p, nsweeps, nsweeps_1site, maxlinkdim, state_maxlinkdim, endpoint)`. Setting `return_stage = true` returns `(; Ψ, t, M, rhs, raw_norm_ratio)` in `:coupled` mode for post-solve `eval_stage_mps`, `stage_mode_norms`, and `stage_rel_residual` diagnostics (noting that `stage_rel_residual` is floored near $\sqrt{\varepsilon_{\mathrm{mach}}} \approx 10^{-8}$ by the norm expansion `a - 2b + c`).
5. **What the paper leaves unspecified `[PAPER]`.**  The single paragraph in arXiv:2606.02930 does not state: (i) the stage order $p$ or panel count $P$ used for the spectral curve of Fig. 1, (ii) compression details for the stage solve and endpoint sum, or (iii) whether the dynamic energy shift $s = \langle\hat H\rangle$ and state normalisation are updated per panel (`spectral_step` accepts `shift` and `normalize_state` per panel, and the benchmarks pass the fixed ground-state shift `shift = E0` or pre-shifted `H_s`).
6. **Opt-in algorithmic extension beyond Zima et al.: Radau IIA collocation (`collocation = :radau_iia`) `[IMPL]`.**  While `endpoint = :modal` rescues Gauss–Legendre collocation under `maxdim`/`cutoff` truncation by adding $O(1/z)$ L-damping at the cost of order reduction ($2p \to p - 1$), replacing the Gauss–Legendre nodes with **$p$-stage Radau IIA collocation** (`gauss_radau_iia(p)`, modified Golub–Welsch with $J_{p,p} = \frac{p}{2p-1}$, pinning $x_p = +1$) modifies the Legendre modal integration matrix by a single corner entry $\tilde S_{\mathrm{Radau}} = \tilde S_{\mathrm{GL}} + \frac{1}{2p-1}\mathbf e_p \mathbf e_p^T$ (Hairer & Wanner, *Solving ODEs II*, Ch. IV.5). Because $x_p = +1$ is a collocation node, the cheap modal contraction $|\psi_b\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ is identically stiffly accurate ($|\psi_b\rangle \equiv |\psi_a\rangle - h\hat H_s|c_0\rangle$), combining order $2p - 1$ with $(p+1)\times$ stronger L-stability ($R_p^{\mathrm{Radau}}(z) \sim (-1)^{p-1} p/z$) without `H|c_0⟩` amplification or `:hw_auto` switching heuristics. Locally verified in `test/runtests.jl` and [`ref/radau_iia_bench.jl`](../ref/radau_iia_bench.jl) ($L=8, 12, 16$, falsifying orthonormal Legendre rescaling $\tilde S_{\mathrm{ortho}}$ which degraded peak error $2.6\text{–}3.5\times$ under unweighted SVD truncation); same-node $L=100$ benchmark (`18623170`, [`benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §2.4) confirms `collocation = :gauss_legendre, endpoint = :hw_auto` stays the preferred $L=100$ default (`7.10e-4` vs `1.36e-3` peak error) because `:hw`'s $|\psi_a\rangle$-anchored sum bypasses the dominant $|c_0\rangle$ truncation floor on early high-decay panels, while `:radau_iia` remains the best heuristic-free pure-`:modal` and `p = 4` option (`3.4×` below `gl-p6-modal` at $\tau=1$; `182.88s` at `p=4, sw=2`).

---

## Appendix A. Incremental symbol ledger

Base symbols ($\hat H, \hat H_s, s, \Lambda, P, L, m_K, \epsilon_{\mathrm{disc}}$) follow [`trapezoid.md`](trapezoid.md) Appendix B.  Only additions and divergences for `src/spectral.jl` are listed below:

| quantity | paper | this note | code (`src/spectral.jl`) | note / divergence |
|---|---|---|---|---|
| panel width | $h$ | $h=\tau_b-\tau_a$ | `h` | in `spectral_step`, $h$ is the whole panel width, not substep $\Delta\tau$ |
| Legendre mode index | $m$ | $\mu\in\{0,\dots,p-1\}$ | `m` (`1:p`) | renamed $\mu$ in prose to avoid clashing with Krylov $m_K$; code is 1-based (`c0` is `m = 1`) |
| Legendre matrices | — | $V_{i\mu}, S_{i\mu}, \tilde S = V^{-1}S$ | `rule.V`, `rule.S`, `rule.S_leg` | dimensionless on $[-1,1]$; $\tilde S$ is the integration matrix in the Legendre mode basis |
| shifted stage blocks | — | $A = I_p-\tfrac h2 s\tilde S$, $B = \tfrac h2 \tilde S$ | `A`, `B` | clashes with Butcher matrix $A_{\mathrm{RK}}$; Butcher matrix is always subscripted |
| nodal / RK matrices | — | $Q = SV^{-1} = 2A_{\mathrm{Gauss\ RK}}$ | not constructed | analysis only (§3.3–§3.4, §5.3) |
| stage site index | — | $t$ (dim $p$) | `Index(p, "Stage")` or `Index([QN() => p], "Stage")` | placed at site 1 of the $L+1$-site extended chain (zero-charge QN block when `hasqns(H)`) |
| stage MPS & MPO | — | $\lvert\Psi\rangle$, $\hat{\mathcal M}$ | `Ψ`, `M` | $L+1$ sites; $\operatorname{linkdim}(\hat{\mathcal M})\le D+1$ |
