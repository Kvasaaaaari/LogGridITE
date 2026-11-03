# The implicit trapezoid step in `src/trapezoid.jl`

This document explains the Julia implementation of the implicit trapezoid
imaginary-time step on a matrix product state (MPS), following

> J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye,
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
> Logarithmic Grids*, arXiv:2606.02930, Eq. (4) and Appendix B.

The code is in [`src/trapezoid.jl`](../src/trapezoid.jl), the verification
script is [`test/mps_bench/trapezoid_heisenberg.jl`](../test/mps_bench/trapezoid_heisenberg.jl),
and the paper's settings are `cutoff = 10^{-10}`, one DMRG-style sweep per
step and a Krylov subspace of size 10.

The two-site DMRG-style sweep and the GMRES local solves are **not**
reimplemented here: `trapezoid_step` builds the right-hand side and then calls
ITensorMPS's exported `linsolve`, which already implements exactly the solver
described in the paper's Appendix B.  The trapezoid-specific logic is the
spectral shift, the right-hand-side construction, the initial guess and the
optional post-processing (A1 and A3).

---

## 1. The equation being solved

Imaginary-time evolution is the solution of

$$
\frac{d}{d\tau}|\psi(\tau)\rangle = -\hat H|\psi(\tau)\rangle .
\tag{1}
$$

Integrating between two grid points and applying the trapezoid rule gives the
implicit trapezoid (Crank–Nicolson) step

$$
\left(\hat I+\frac{\Delta\tau_k}{2}\hat H\right)|\psi^{(k)}\rangle
=
\left(\hat I-\frac{\Delta\tau_k}{2}\hat H\right)|\psi^{(k-1)}\rangle ,
\qquad \Delta\tau_k=\tau_k-\tau_{k-1}.
\tag{2}
$$

This is Eq. (4) of the paper.

### 1.1 The spectral shift

The paper assumes that the ground-state energy is zero, i.e. that
$\hat H$ is positive semidefinite. The code implements this with an explicit
shift $s$:

$$
\hat H_s = \hat H-s\hat I,\qquad s=E_0 .
\tag{3}
$$

With $c=\Delta\tau/2$, Eq. (2) becomes

$$
\underbrace{\left[(1-cs)\hat I+c\hat H\right]}_{a_0\hat I+a_1\hat H}|x\rangle
=
\underbrace{(1+cs)|\psi\rangle-c\hat H|\psi\rangle}_{|b\rangle},
\qquad
\begin{aligned}
a_0&=1-cs,\\
a_1&=c,
\end{aligned}
\tag{4}
$$

so that `trapezoid_step` solves the linear system

$$
(a_0\hat I+a_1\hat H)|x\rangle=|b\rangle .
\tag{5}
$$

The numerical-linear-algebra background for this system — QR, Householder
reflectors, backward stability, and the conditioning of
$a_0\hat I+a_1\hat H$ — is in the separate review
[numerical_linalg_review](../../numerical_linalg_review/docs/01-qr-householder.md).

The shift is **not** cosmetic for the Heisenberg model: with $J>0$ the
antiferromagnetic Hamiltonian is negative definite. The trapezoid
amplification factor of a mode with eigenvalue $\lambda$ is

$$
g(\lambda)=\frac{1-c\lambda}{1+c\lambda}.
\tag{6}
$$

Without a shift, $\lambda$ can be negative, $1+c\lambda$ can approach zero for
large $\Delta\tau$, and the linear system becomes nearly singular (the
benchmark is expected to blow up in that case; no unshifted control run is
stored in this snapshot). After the shift,
$\lambda-E_0\in[0,E_{\max}-E_0]$, so

$$
a_0\hat I+a_1\hat H=\hat I+c(\hat H-E_0\hat I)
\;\Longrightarrow\;
\text{eigenvalues}=1+c(\lambda-E_0)\ge 1,
$$

and $|g|\le 1$: the step is A-stable and well conditioned.

The exact solution is unchanged by the shift because
$e^{-\tau(\hat H-E_0)}=e^{E_0\tau}e^{-\tau\hat H}$ is the same state up to a
scalar. The discrete trapezoid approximation is not exactly invariant under
the shift, which is why the paper specifies the shifted form.

---

## 2. Data structures and notation

An MPS and an MPO are written as

$$
|\psi\rangle
=
\sum_{\mathbf s}
A^{[1]s_1}_{\alpha_0\alpha_1}
A^{[2]s_2}_{\alpha_1\alpha_2}\cdots
A^{[L]s_L}_{\alpha_{L-1}\alpha_L}
|\mathbf s\rangle,
\qquad
\alpha_0=\alpha_L=1,
\tag{7}
$$

$$
\hat H
=
\sum_{\mathbf s,\mathbf s'}
W^{[1]s_1s_1'}_{a_0a_1}\cdots
W^{[L]s_Ls_L'}_{a_{L-1}a_L}
|\mathbf s\rangle\langle\mathbf s'| .
\tag{8}
$$

Here

| symbol | meaning |
|---|---|
| $s_j\in\{1,\dots,d\}$ | physical site index (spin-1/2: $d=2$) |
| $\alpha_j$ | MPS bond (link) index at bond $j$ |
| $a_j$ | MPO bond index at bond $j$ |
| $\chi$ | MPS bond dimension |
| $D$ | MPO bond dimension |
| $c=\Delta\tau/2$ | step coefficient |
| $s$ | spectral shift $E_0$ |

The MPO tensor $W^{[j]s_js_j'}_{a_{j-1}a_j}$ carries the ket index $s_j$
(prime level 0) and the bra index $s_j'$ (prime level 1). This is exactly the
index structure produced by ITensor's `OpSum`/`MPO`.

---

## 3. Algorithm overview

The call graph is

```
trapezoid_step(H, ψ, Δτ)
├── trapezoid_rhs(H, ψ, Δτ)          b = (1+cs)ψ − cHψ
│   ├── apply(H, ψ; alg="densitymatrix")
│   ├── +(...; alg="directsum")      direct sum of bond spaces
│   └── truncate(...)                compression to (maxdim, cutoff)
└── ITensorMPS.linsolve(...)         (a0 I + a1 H) x = b
    ├── ProjMPO / ReducedLinearProblem
    │                                  b projected into the basis of x
    ├── KrylovKit GMRES               local two-site solves
    └── replacebond!                  SVD split + truncation
```

One call of `trapezoid_step` therefore performs

1. **A1** — build the right-hand side $|b\rangle$;
2. **A2** — solve $(a_0\hat I+a_1\hat H)|x\rangle=|b\rangle$ by two-site
   DMRG-style sweeps with GMRES local solves;
3. **A3** — optionally normalize and/or change the shift for the next step.

Mapping to the paper:

| paper | code |
|---|---|
| Eq. (4) | `trapezoid_step` |
| A1, Eq. (4) RHS and App. B MPO–MPS product | `trapezoid_rhs` |
| A2, two-site DMRG-style linear solve | `ITensorMPS.linsolve` (`trapezoid_step`) |
| A2, projected right-hand side | `ReducedLinearProblem` / `ReducedConstantTerm` inside `linsolve` |
| A2, GMRES local solve | `KrylovKit.linsolve` (GMRES) called by `linsolve` |
| A2, truncation (discarded weight / bond cap) | `replacebond!` inside `linsolve` |
| A3, normalization and shift | `normalize_state`, `shift` |

---

## 4. A1: the right-hand side

### 4.1 MPO–MPS product

Contracting the MPO with the MPS site by site gives

$$
B^{[j]s_j}_{(a_{j-1}\alpha_{j-1})(a_j\alpha_j)}
=
\sum_{s_j'}W^{[j]s_js_j'}_{a_{j-1}a_j}A^{[j]s_j'}_{\alpha_{j-1}\alpha_j}.
\tag{9}
$$

The exact product has bond dimension $D\chi$. ITensorMPS performs the
contraction and the compression in one sweep with the density-matrix
algorithm (`apply(...; alg="densitymatrix", maxdim=χ, cutoff=ε)`), which is
the algorithm used in Appendix B of the paper.  The alternative
`alg="naive"` contracts exactly and truncates afterwards; it is available as
a keyword but is not the default.

### 4.2 Adding the two terms

The right-hand side is

$$
|b\rangle=(1+cs)|\psi\rangle-c|\phi\rangle ,
\qquad |\phi\rangle=\hat H|\psi\rangle .
\tag{10}
$$

The two MPSs have bond dimensions $\chi_\psi$ and $\chi_\phi$.  The code
forms the direct sum of the bond spaces,
$\chi_b\le\chi_\psi+\chi_\phi$, and then compresses:

$$
|b\rangle\approx\mathcal C_{\chi,\epsilon}\!\left((1+cs)|\psi\rangle-c|\phi\rangle\right),
\tag{11}
$$

where $\mathcal C_{\chi,\epsilon}$ is the truncation sweep with bond cap
$\chi$ and discarded-weight cutoff $\epsilon$.  In ITensor this is

```julia
b = +(ψscaled, (-c) * Hψ; alg = "directsum")
b = truncate(b; maxdim, cutoff)
```

For QN-conserving MPSs, ITensorMPS's `directsum` is not available (the link
indices of the two MPSs need not have matching directions), so the code falls
back to the density-matrix addition `alg="densitymatrix"`, which performs the
same local direct sum followed by a density-matrix compression.

---

## 5. A2: the two-site linear solve

This section describes what `ITensorMPS.linsolve` does internally.  The
implementation does not reproduce these steps: `trapezoid_step` calls
`linsolve`, which is built from `ProjMPO`, `ReducedLinearProblem`,
`ReducedConstantTerm`, `replacebond!` and KrylovKit's GMRES.  The formulas
below are useful for understanding and checking the solver; the source is
`src/solvers/linsolve.jl`, `src/solvers/sweep_update.jl` and
`src/solvers/reducedconstantterm.jl` in ITensorMPS.

### 5.1 Mixed-canonical form

At bond $(j,j+1)$ the current iterate is put in the mixed-canonical form

$$
|x\rangle
=
\sum_{\alpha s_js_{j+1}\gamma}
\Theta^{s_js_{j+1}}_{\alpha\gamma}\,
|X_L^\alpha\rangle\,|s_js_{j+1}\rangle\,|X_R^\gamma\rangle ,
\tag{12}
$$

where

$$
|X_L^\alpha\rangle
=
\sum_{\mathbf s_{<j}}
A^{[1]s_1}\cdots A^{[j-1]s_{j-1}}\,|\mathbf s_{<j}\rangle
\tag{13}
$$

is the left basis (sites $1,\dots,j-1$, left-orthonormal) and $|X_R^\gamma\rangle$
is the right basis (sites $j+2,\dots,L$, right-orthonormal).  The two-site
tensor is

$$
\Theta=x^{[j]}x^{[j+1]}.
\tag{14}
$$

The tensor network of the local problem is

```
        ...── x* ── x* ── ...
                │    │
   L[j] ── H[j] ── Θ ── H[j+1] ── R[j+2]
                │    │
        ...── b  ── b  ── ...
```

### 5.2 Environments

The MPO environments are the contractions of the left and right parts of the
network $\langle x|\hat H|x\rangle$:

$$
L^{[j+1]}=L^{[j]}\,x^{[j]}\,W^{[j]}\,\big(x^{[j]}\big)^\dagger ,
\qquad
R^{[j]}=R^{[j+1]}\,x^{[j+1]}\,W^{[j+1]}\,\big(x^{[j+1]}\big)^\dagger ,
\tag{15}
$$

with $L^{[1]}=R^{[L+1]}=1$ and $\dagger$ denoting the conjugate tensor with
all indices primed.  In components, for example,

$$
L^{[j+1]}_{(a_j\alpha_j)(a'_j\alpha'_j)}
=
\sum_{a_{j-1}\alpha_{j-1}a'_{j-1}\alpha'_{j-1}s_js_j'}
L^{[j]}_{(a_{j-1}\alpha_{j-1})(a'_{j-1}\alpha'_{j-1})}
\,
x^{[j]s_j}_{\alpha_{j-1}\alpha_j}
\,
W^{[j]s_js_j'}_{a_{j-1}a_j}
\,
\overline{x^{[j]s_j'}_{\alpha'_{j-1}\alpha'_j}} .
\tag{16}
$$

`linsolve` keeps only the environment for the current bond:

* in the **forward** sweep $L$ is updated after every bond with the new
  left-orthogonal $x^{[j]}$, while all $R^{[k]}$ are precomputed once from the
  initial right-orthogonal part;
* in the **backward** sweep $R$ is updated after every bond with the new
  right-orthogonal $x^{[j+1]}$, while all $L^{[k]}$ are precomputed once.

Each environment update is a single site contraction, so a sweep costs
$O(L)$ environment contractions rather than $O(L^2)$.

### 5.3 The projected operator

The projection of $\hat H$ onto the basis
$|X_L^\alpha\rangle|s_js_{j+1}\rangle|X_R^\gamma\rangle$ is

$$
\mathcal M^{[j]}_{\mathrm{eff}}(\Theta)
=
L^{[j]}\,W^{[j]}\,\Theta\,W^{[j+1]}\,R^{[j+2]},
\tag{17}
$$

with the output site indices primed; the projected operator returns them at
the same prime level as $\Theta$.  The local operator of Eq. (5) is
therefore

$$
A_{\mathrm{loc}}(\Theta)=a_0\Theta+a_1\mathcal M^{[j]}_{\mathrm{eff}}(\Theta).
\tag{18}
$$

The identity term is *exactly* $a_0\Theta$ because $X_L$ and $X_R$ are
orthonormal bases; no identity MPO is needed.

### 5.4 The projected right-hand side

The right-hand side is projected into the same basis:

$$
b_{\mathrm{eff}}^{\alpha s_js_{j+1}\gamma}
=
\sum_{\bar\alpha\bar\gamma}
\overline{X_L^\alpha(\bar\alpha)}\,
b^{\bar\alpha s_js_{j+1}\bar\gamma}\,
\overline{X_R^\gamma(\bar\gamma)},
\tag{19}
$$

or compactly

$$
b_{\mathrm{eff}}=\big(X_L\otimes I_{s_j}\otimes I_{s_{j+1}}\otimes X_R\big)^\dagger|b\rangle .
\tag{20}
$$

The overlap environments

$$
L_b^{[j+1]}=L_b^{[j]}\,x^{[j]}\,\big(b^{[j]}\big)^\dagger ,
\qquad
R_b^{[j]}=R_b^{[j+1]}\,x^{[j+1]}\,\big(b^{[j+1]}\big)^\dagger
\tag{21}
$$

are built from the **current basis** $x$ but the **fixed** right-hand side
$b$, so $b$ is re-projected whenever the basis changes during the sweep.

#### Index and QN bookkeeping

Inside `ReducedConstantTerm` the bra in Eq. (21) is formed as

```julia
dag(prime(b[k], "Link"))
```

i.e. only the *link* indices of $b$ are primed, the site index stays
unprimed (so it contracts with $x^{[k]}$), and `dag` flips the index arrows.
The local right-hand side is then assembled schematically as

```julia
b_eff = dag(Lb * dag(prime(b[j], "Link")) * dag(prime(b[j+1], "Link")) * Rb)
```

The inner contraction computes the conjugate of Eq. (19); the outer `dag`
returns $b_{\mathrm{eff}}$ and gives it the same index arrows as $\Theta$.  Using
`conj` instead of `dag` would be correct for dense indices but fails for
QN-conserving tensors, where contracted indices must have opposite arrows.

### 5.5 The local solve: restarted GMRES

At bond $(j,j+1)$ `linsolve` solves

$$
A_{\mathrm{loc}}\Theta=b_{\mathrm{eff}}
\tag{22}
$$

with restarted GMRES, starting from the current local tensor $\Theta$.  On
the first sweep, $\Theta$ is the local part of $x=b$, i.e. the forward-Euler
half-step used as the initial guess in the paper.

GMRES with Krylov dimension $m$ builds

$$
v_1=\frac{r_0}{\beta},\qquad
w=Av_j,\qquad
h_{ij}=v_i^\dagger w,\qquad
w\leftarrow w-\sum_{i=1}^{j}h_{ij}v_i,
\qquad
h_{j+1,j}=\|w\|,\qquad
v_{j+1}=\frac{w}{h_{j+1,j}},
\tag{23}
$$

with $r_0=b-Ax_0$, $\beta=\|r_0\|$, and modified Gram–Schmidt plus one
reorthogonalization pass.  It then solves the small least-squares problem

$$
\min_{y\in\mathbb C^j}\left\|\beta e_1-\bar H_j y\right\|_2 ,
\qquad
x=x_0+V_jy,
\tag{24}
$$

with $\bar H_j$ the $(j+1)\times j$ Hessenberg matrix.  `trapezoid_step`
forwards $m=10$ and one Krylov cycle (`maxiter=1` by default, the same
convention as KrylovKit's `maxiter`; `maxiter=2` corresponds to one literal
restart) through `updater_kwargs`.  KrylovKit returns a `ConvergenceInfo`
containing the true residual $\|b-Ax\|$.

Because the local problem is small, the Krylov space often becomes invariant
(a "happy breakdown"), in which case GMRES terminates early with a residual
at machine precision.

### 5.6 SVD split and truncation

After the local solve, `replacebond!` in `linsolve` computes the SVD

$$
\Theta=U\,S\,V ,
\qquad
U^\dagger U=I,\qquad VV^\dagger=I,
\tag{25}
$$

where $S=\mathrm{diag}(s_1,s_2,\dots)$ with $s_1\ge s_2\ge\cdots$.  (ITensor
returns the adjoint of the usual right singular-vector matrix, hence
$\Theta=USV$ rather than $USV^\dagger$.)  `replacebond!` keeps the smallest rank
$r$ such that

$$
\sum_{\beta>r}s_\beta^2
\;\le\;
\epsilon_{\mathrm{disc}}\sum_{\beta}s_\beta^2 ,
\qquad
r\le\chi_{\max},
\tag{26}
$$

which is exactly ITensor's relative `cutoff` (the "discarded weight" of the
paper) together with `maxdim`.  The split depends on the sweep direction:

| direction | $x^{[j]}$ | $x^{[j+1]}$ | orthogonality |
|---|---|---|---|
| forward | $U$ | $S V$ | $U$ left-orthonormal, center at $j+1$ |
| backward | $U S$ | $V$ | $V$ right-orthonormal, center at $j$ |

Both choices satisfy $x^{[j]}x^{[j+1]}=\Theta$ before truncation, so the
state and its gauge are updated consistently.

### 5.7 One sweep

A sweep in the sense of ITensorMPS's `dmrg`/`linsolve` is one full pass:

```
forward:   j = 1, 2, …, L−1     center moves right
backward:  j = L−1, …, 1        center moves left
```

`linsolve` starts the forward pass with `orthogonalize!(x, 1)` (so
$x^{[2..L]}$ are right-orthogonal) and the backward pass with
`orthogonalize!(x, L)` (so $x^{[1..L-1]}$ are left-orthogonal).  Each local SVD moves the center by one
site, exactly as in two-site DMRG, so the orthogonality needed by the
environments is maintained without extra orthogonalization steps inside the
sweep.

The default is `nsweeps = 1`, the paper's "one DMRG-style sweep per step".
The benchmark shows that a second sweep changes the result only at the
truncation floor.

---

## 6. A3: normalization and shift update

For the Anderson/METTS calculation the paper normalizes the state after every
step and shifts the Hamiltonian by the energy of the new state:

$$
|\psi\rangle\leftarrow\frac{|\psi\rangle}{\||\psi\rangle\|},
\qquad
s\leftarrow
E[\psi]=\frac{\langle\psi|\hat H|\psi\rangle}{\langle\psi|\psi\rangle}.
\tag{27}
$$

In the code this is `normalize_state = true`, with the new shift passed as
the `shift` keyword of the *next* step.  The Heisenberg benchmark uses a
fixed shift $s=E_0$, which is the ideal choice when the ground-state energy
is known; with a fixed shift the ground-state component has zero decay rate
and excited components decay as $e^{-\tau(\lambda-E_0)}$, so the norm tends
to the ground-state overlap instead of growing.

---

## 7. Function reference

### `trapezoid_step`

```julia
trapezoid_step(H, ψ, Δτ; shift=0.0, maxdim=200, cutoff=1e-10,
               nsweeps=1, krylovdim=10, gmres_maxiter=1, gmres_tol=1e-12,
               alg="densitymatrix", add_alg=nothing,
               normalize_state=false, outputlevel=0)
```

Performs one step of Eq. (2) and returns

```julia
(; state, rhs, info)
```

| field | meaning |
|---|---|
| `state` | the new MPS $\lvert x\rangle$ |
| `rhs` | the right-hand side $\lvert b\rangle$ |
| `info` | `(; nsweeps, maxlinkdim)` |

Keyword arguments:

| keyword | default | meaning |
|---|---|---|
| `shift` | `0.0` | $s$ in $\hat H-s\hat I$; use $E_0$ for the Heisenberg model |
| `maxdim` | `200` | bond-dimension cap $\chi_{\max}$ |
| `cutoff` | `1e-10` | relative discarded weight $\epsilon_{\mathrm{disc}}$ |
| `nsweeps` | `1` | number of full DMRG sweeps per step |
| `krylovdim` | `10` | GMRES Krylov dimension $m$ |
| `gmres_maxiter` | `1` | KrylovKit GMRES `maxiter` (number of cycles) |
| `gmres_tol` | `1e-12` | KrylovKit GMRES relative tolerance |
| `alg` | `"densitymatrix"` | MPO–MPS product algorithm |
| `add_alg` | `nothing` | RHS addition: `"directsum"`, `"densitymatrix"`, or `nothing` (auto) |
| `normalize_state` | `false` | normalize after the step |
| `outputlevel` | `0` | `1` per sweep, `2` per bond |

### `trapezoid_rhs`

```julia
trapezoid_rhs(H, ψ, Δτ; shift=0.0, maxdim=200, cutoff=1e-10,
              alg="densitymatrix", add_alg=nothing)
```

Builds $|b\rangle=(1+cs)|\psi\rangle-c\hat H|\psi\rangle$ with the
density-matrix MPO–MPS product and compresses the direct sum, Eq. (11).
Returns an MPS.

### `ITensorMPS.linsolve` (delegated)

`trapezoid_step` calls the exported ITensorMPS solver

```julia
ITensorMPS.linsolve(H, b, copy(b), a0, a1;
                    nsweeps, maxdim, cutoff,
                    updater_kwargs = (; krylovdim, maxiter, tol, verbosity = 0),
                    outputlevel)
```

with $a_0=1-\Delta\tau\,\text{shift}/2$ and $a_1=\Delta\tau/2$.  This is
the library's solver for $(a_0\hat I+a_1\hat H)|x\rangle=|b\rangle$: it
performs two-site DMRG sweeps, projects the right-hand side into the same
basis as `x` (`ReducedLinearProblem` / `ReducedConstantTerm`), solves each
local problem with KrylovKit's GMRES, and SVD-splits/truncates the local
solution in `replacebond!`.

| keyword | forwarded to |
|---|---|
| `nsweeps`, `maxdim`, `cutoff`, `outputlevel` | `linsolve` |
| `krylovdim`, `gmres_maxiter`, `gmres_tol` | KrylovKit GMRES via `updater_kwargs` |

`linsolve` is documented in its ITensorMPS docstring and implemented in
ITensorMPS's `src/solvers/linsolve.jl`, `src/solvers/sweep_update.jl` and
`src/solvers/reducedconstantterm.jl`.  **No part of it is reimplemented in
`src/trapezoid.jl`.**

---

## 8. ITensor calls and their role

| call | role in the algorithm |
|---|---|
| `OpSum`, `MPO(os, sites)` | build $\hat H$ (App. B: "OpSum was used to programatically generate all MPOs") |
| `apply(H, ψ; alg="densitymatrix")` | density-matrix MPO–MPS product, Eq. (9) |
| `+` with `alg="directsum"` | direct sum of bond spaces, Eq. (11) |
| `truncate` | compression of the sum |
| `ITensorMPS.linsolve` | two-site sweep + projected RHS + GMRES (delegated) |
| `normalize!` | A3 normalization |
| `maxlinkdim` | diagnostics |

Inside `linsolve`, ITensorMPS uses `ProjMPO`, `ReducedLinearProblem`,
`ReducedConstantTerm`, `replacebond!`, `orthogonalize!`, `svd` and KrylovKit's
GMRES.  These are library functions, not reimplemented in `trapezoid.jl`;
Sec. 5 describes them only to explain the algorithm.

---

## 9. Computational cost

Let $\chi$ be the MPS bond dimension, $D$ the MPO bond dimension, $d$ the
local Hilbert-space dimension, and $m$ the GMRES Krylov dimension.

* Environment update: a single contraction of the MPO and MPS tensors (the
  usual MPO environment cost, polynomial in $D$, $\chi$ and $d$).
* One local operator application: the usual two-site DMRG cost,
  $O(D\chi^3d^2)$ up to constant factors.
* One local solve: at most $m$ operator applications plus the small dense
  least-squares problem, so $O(mD\chi^3d^2)$.
* One sweep: $O(L)$ environment updates and $L-1$ local solves.

Thus one trapezoid step costs $O(L\,m\,D\chi^3d^2)$ for fixed $\chi$, the
same scaling as a two-site DMRG sweep. The paper's logarithmic time grid then
gives the $O(\log\tau_{\max})$ total cost at fixed $\chi$ quoted in the
introduction.

---

## 10. Usage

```julia
using ITensors, ITensorMPS, LinearAlgebra
include("src/trapezoid.jl")
using .Trapezoid

function heisenberg_mpo(sites)
    N = length(sites)
    os = OpSum()
    for j in 1:(N - 1)
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += 1.0, "Sz", j, "Sz", j + 1
    end
    return MPO(os, sites)
end

sites = siteinds("S=1/2", 10)
H = heisenberg_mpo(sites)
ψ = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:10])

# ground-state energy (DMRG, dense ED, or the previous step's energy)
E0 = -4.258035207283

res = trapezoid_step(H, ψ, 0.1;
                     shift = E0,          # H -> H - E0
                     maxdim = 200,
                     cutoff = 1e-10,      # relative discarded weight
                     nsweeps = 1,         # one DMRG-style sweep
                     krylovdim = 10)      # GMRES(10)
ψ = res.state
```

For a sequence of steps, update the shift (A3) as

```julia
let ψ = ψ, E = E0
    for Δτ in grid
        res = trapezoid_step(H, ψ, Δτ; shift = E, maxdim = 200, cutoff = 1e-10)
        ψ = res.state
        normalize!(ψ)                 # optional, as in the METTS runs
        E = real(inner(ψ', H, ψ))     # shift for the next step
    end
end
```

The verification/benchmark script is

```bash
julia --project=. test/mps_bench/trapezoid_heisenberg.jl [N] [n] [tau_max] [P]
```

with defaults `N=10`, `n=4`, `tau_max=10`, `P=4`.

---

## 11. Verification results

Summary; the canonical small-system tables and commands are in
[`test/mps_bench/README.md`](../test/mps_bench/README.md#implicit-trapezoid-step-trapezoid_heisenbergjl).

The benchmark checks the implementation against dense diagonalization for a
Heisenberg chain (open boundary, $J=1$).  The helper functions in
`test/mps_bench/trapezoid_heisenberg.jl` are

| function | role |
|---|---|
| `heisenberg_mpo(sites)` | build $\hat H$ with `OpSum` and `MPO` |
| `dense_heisenberg(N)` | dense $2^N\times2^N$ matrix (site 1 most significant) |
| `mps_to_vector(ψ)` | contract the MPS into a dense vector in the same basis |
| `mps_energy(ψ, H)` | $\langle\psi\vert\hat H\vert\psi\rangle/\langle\psi\vert\psi\rangle$ |
| `panel_grid(τmax, P, n)` | the paper's panel grid $\{0,\tau_{\max}/2^{P-1},\dots,\tau_{\max}\}$ with $n$ uniform steps per panel |
| `overlap_error(a, b)` | $\sqrt{1-\lvert\langle a\vert b\rangle\rvert^2}$ for normalized vectors |

`main()` runs four checks: **Test A** (one step versus the dense solution of
the same linear system), **Test A2** (the same step with QN-conserving site
indices), **Test B** (full evolution versus $e^{-\tau\hat H}|\psi_0\rangle$),
and **Test C** (convergence with the number of steps per panel).

### One step, `N = 10`, `Δτ = 0.1`, `cutoff = 1e-10`

| quantity | value |
|---|---|
| $\lVert(a_0I+a_1H)x-b\rVert/\lVert b\rVert$ | $5.1\times10^{-7}$ |
| overlap error vs. the dense solution of the same system | $4.8\times10^{-7}$ |
| max bond dimension | 7 |
| second sweep | $4.9\times10^{-7}$ / $4.6\times10^{-7}$ (no improvement) |

The one-step error is set by the discarded weight of the MPS compression,
not by the linear solve: one sweep already reaches the truncation floor.

### QN consistency

The same step with `conserve_qns=true` gives an energy that differs from the
dense run by $8.9\times10^{-11}$ for `N=10` (and $5.2\times10^{-15}$ for
`N=4`).  A full evolution to $\tau=10$ on `N=8` agrees with the dense run to
$2\times10^{-10}$ in energy.

### Evolution to `τ = 10` (P = 4 panels, n = 4 steps per panel)

| quantity | value |
|---|---|
| final overlap error vs. $e^{-\tau\hat H}\lvert\psi_0\rangle$ | $1.31\times10^{-3}$ |
| final energy | $-4.257288586165$ |
| exact $E_0$ | $-4.258035207283$ |
| max bond dimension | 20 |
| max per-step linear residual $\lVert(a_0I+a_1H)x-b\rVert/\lVert b\rVert$ | $3.9\times10^{-5}$ |

The per-step linear residual is at the level of the discarded weight
($\epsilon_{\mathrm{disc}}=10^{-10}$ corresponds to a state error of order
$10^{-5}$), not at the GMRES tolerance.  The remaining evolution error is the
trapezoid time-discretization error, which converges as $n^{-2}$,

| $n$ (steps/panel) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| overlap error | $1.98\times10^{-1}$ | $5.48\times10^{-3}$ | $1.31\times10^{-3}$ | $3.23\times10^{-4}$ |

consistent with the second-order trapezoid rule.

---

## 12. Conventions and caveats

1. **No duplicate solver.**  The two-site DMRG-style sweep, the projected
   right-hand side and the GMRES local solves are ITensorMPS's `linsolve`.
   `src/trapezoid.jl` only constructs the trapezoid right-hand side, sets the
   coefficients `(a0, a1)`, passes the solver options and applies the
   optional A3 post-processing; it defines no linear solver of its own.

2. **`nsweeps` counts full sweeps.**  `nsweeps=1` is one forward plus one
   backward pass, as in `ITensorMPS.dmrg`/`linsolve`.  The paper's "one
   DMRG-style sweep per step" corresponds to this default.

3. **`gmres_maxiter` is the number of Krylov cycles**, following KrylovKit's
   `maxiter` convention used by ITensorMPS's `linsolve`.  `maxiter=1` is one
   Krylov subspace of size `krylovdim`; `maxiter=2` adds a literal restart.
   In the benchmark, increasing it does not change the evolved state at the
   $10^{-10}$ truncation level.

4. **`cutoff` is a relative discarded weight.**  ITensor's default
   `use_relative_cutoff=true` discards singular values until
   $\sum_{\mathrm{discarded}}s_i^2\le\epsilon_{\mathrm{disc}}\sum_i s_i^2$, which is
   exactly the paper's "discarded weight of $10^{-10}$".

5. **The shift is required for the Heisenberg model.**  The paper assumes a
   positive semidefinite $\hat H$.  Without `shift=E0`, the linear system is
   nearly singular for the larger logarithmic-grid steps; the implementation
   supports any shift through the keyword.

6. **QN support.**  Dense and QN-conserving site indices both work.  For QN,
   `trapezoid_rhs` uses the density-matrix addition (ITensorMPS's `directsum`
   does not support QN).  The linear solve is QN-compatible because it is the
   library's `linsolve`, whose `ReducedConstantTerm` uses the
   `dag(prime(..., "Link"))` construction described in Sec. 5.4.

7. **The overlap-error metric saturates.**  For two nearly identical
   normalized states, $\sqrt{1-|\langle a|b\rangle|^2}$ bottoms out at about
   $1.5\times10^{-8}$ in double precision; an error at that level means
   "machine precision", not a physical discrepancy.

---

## Appendix: relationship to the ITensor/ITensorMPS solvers

The linear algebra of the step is deliberately **not** reimplemented.  The
review of the libraries gives:

| library function | what it does | used here? |
|---|---|---|
| `ITensorMPS.linsolve` (exported; extends `KrylovKit.linsolve`) | solves `(a0 + a1 A)x = b` with two-site DMRG sweeps, the RHS projected into the basis of `x`, and KrylovKit GMRES local solves | **yes, directly** |
| `ITensorMPS.dmrg`, `dmrg_x` | ground-state / eigenproblem solvers | no (different problem) |
| `ITensorMPS.tdvp` | time-dependent variational principle | no (different algorithm) |
| `ITensorMPS.applyexp` | exponential of an MPO applied to an MPS | no (different algorithm) |
| `ITensorMPS.expand` | Krylov expansion for TDVP | no |
| `ITensorMPS.apply`, `+`, `truncate` | MPO–MPS product, MPS sums, truncation | yes, as library calls |
| `ITensors.svd`, `orthogonalize!`, `ProjMPO`, `ReducedConstantTerm`, `replacebond!` | tensor/SVD/sweep primitives | only inside `linsolve` |

A search of the installed `ITensors` and `ITensorMPS` sources finds no
`trapezoid`, `crank_nicolson`, `gmres` or `linsolve_mps` function, so there
was no existing trapezoid-step routine to reuse; the only overlap found was
the linear solver, which is now delegated to `linsolve`.

The original hand-written solver (custom `gmres_solve`, `linsolve_mps!` and
the explicit forward/backward sweeps) is preserved as reference code in
[`../ref/`](../ref/README.md),
with its own formulas
([`custom_linsolver.md`](../ref/docs/custom_linsolver.md))
and a side-by-side comparison with the library solver
([`custom_linsolver_to_delegated.md`](../ref/docs/custom_linsolver_to_delegated.md)).

The QN/symmetry machinery behind the QN-conserving runs is documented
separately in [`ref/itensor_symmetry.md`](../ref/itensor_symmetry.md): index
arrows, block flux, `dag` vs `conj`, `directsum` limitations, MPS link QN
sectors and block-sparse truncation.

The exported names of this module are `trapezoid_rhs` and `trapezoid_step`;
neither shadows an `ITensors`/`ITensorMPS` export.

The test helpers are not library replacements: `mps_to_vector` (there is no
exported MPS-to-dense-vector conversion), `dense_heisenberg`, `panel_grid`,
`overlap_error`, and the one-line `mps_energy = inner(ψ', H, ψ) /
inner(ψ, ψ)` (the MPO expectation value is already a library `inner` call).


---

## Higher-order variant

The spectral (Gauss–Legendre collocation) step, which replaces the trapezoid
rule by a $2p$-order implicit collocation on each panel while reusing the same
`linsolve` machinery, is documented in
[`spectral.md`](spectral.md) and implemented in `src/spectral.jl`.

The explicit comparison arm — Heun's predictor–corrector, two MPO applications
and no linear solve, but only conditionally stable — is documented in
[`heun.md`](heun.md) and implemented in `src/heun.jl`.
