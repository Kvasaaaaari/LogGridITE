# The custom (reference) two-site DMRG-GMRES linear solver

This document explains `ref/custom_linsolver.jl`, a
from-scratch implementation of the two-site DMRG-style linear solver with
GMRES local solves that is used for the implicit trapezoid step of

> J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye,
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
> Logarithmic Grids*, arXiv:2606.02930, Appendix B.

The production code delegates this solver to `ITensorMPS.linsolve`; the
version here is kept as a reference implementation that exposes the
internals (environments, projected right-hand side, local GMRES residual,
discarded weight, matvec count).

**Status.** This is reference code.  The module lives in its own folder, is
not loaded by the production test suite, and its functions are only reachable
as `CustomLinsolver.linsolve_mps!` etc.  Use it for experiments and to
understand the internals, not as the production path.

---

## 1. Problem

At each time step we need

$$
(a_0\hat I+a_1\hat H)\,|x\rangle=|b\rangle ,
\qquad a_0=1-\frac{\Delta\tau}{2}s,\quad a_1=\frac{\Delta\tau}{2},
\tag{1}
$$

where $s$ is the spectral shift (the trapezoid step with
$\hat H\to\hat H-s\hat I$).  The exact MPS/MPS solution of a linear system is
not generally representable with a small bond dimension, so we solve it
variationally: minimize $\|(a_0\hat I+a_1\hat H)|x\rangle-|b\rangle\|$ over
MPS $|x\rangle$ with a fixed bond dimension, using alternating two-site
optimization.

---

## 2. The algorithm

One call of `linsolve_mps!(x, H, b, a0, a1)` performs `nsweeps` full sweeps.
Each sweep is a forward pass (bonds $j=1,\dots,L-1$) followed by a backward
pass ($j=L-1,\dots,1$).

```
linsolve_mps!(x, H, b, a0, a1)
├── _sweep_forward!   j = 1 … L−1 : orthogonalize!(x,1), environments R, Rb
└── _sweep_backward!  j = L−1 … 1 : orthogonalize!(x,L), environments L, Lb

per bond (j, j+1):
   Θ      = x[j] * x[j+1]                       two-site tensor
   b_eff  = projection of b onto the basis of Θ projected RHS, Eq. (8)
   A      = Θ -> a0*Θ + a1*L*H[j]*Θ*H[j+1]*R    local operator, Eq. (6)
   Θ      = gmres_solve(A, b_eff; x0 = Θ)       local solve, Eq. (9)
   U,S,V  = svd(Θ, linds...; maxdim, cutoff)    split + truncate, Eq. (10)
   x[j], x[j+1] = (U, S*V)  forward,  (U*S, V) backward
   L / R  <- updated with the newly orthogonal tensor
```

---

## 3. Mixed-canonical form and environments

At bond $(j,j+1)$,

$$
|x\rangle=\sum_{\alpha s_js_{j+1}\gamma}\Theta^{s_js_{j+1}}_{\alpha\gamma}
|X_L^\alpha\rangle|s_js_{j+1}\rangle|X_R^\gamma\rangle ,
\tag{2}
$$

with $|X_L^\alpha\rangle$ built from the left-orthonormal tensors
$x^{[1..j-1]}$ and $|X_R^\gamma\rangle$ from the right-orthonormal tensors
$x^{[j+2..L]}$.

The MPO environments are

$$
L^{[j+1]}=L^{[j]}\,x^{[j]}\,W^{[j]}\,\big(x^{[j]}\big)^\dagger ,
\qquad
R^{[j]}=R^{[j+1]}\,x^{[j+1]}\,W^{[j+1]}\,\big(x^{[j+1]}\big)^\dagger ,
\tag{3}
$$

in code

```julia
L = L * x[j] * H[j] * dag(prime(x[j]))          # _left_mpo_env
R = R * x[j+1] * H[j+1] * dag(prime(x[j+1]))
```

`dag(prime(...))` primes every index of the bra tensor, so the site index
contracts with $W$ and the link index contracts with the ket $x^{[j]}$.

---

## 4. The projected operator

$$
\mathcal H_{\mathrm{eff}}(\Theta)=L^{[j]}\,W^{[j]}\,\Theta\,W^{[j+1]}\,R^{[j+2]},
\tag{4}
$$

with the output site indices primed (level 1).  The code maps them back:

```julia
A = Θ -> a0 * Θ + a1 * mapprime(L * H[j] * Θ * H[j+1] * R[j+2], 1 => 0)
```

The identity term is exactly $a_0\Theta$ because $X_L$, $X_R$ are
orthonormal.  In components, Eq. (4) is the standard two-site DMRG local
operator,

$$
(\mathcal H_{\mathrm{eff}}\Theta)^{s s'}_{\alpha\beta\gamma\delta}
=
\sum_{\bar s\bar s'}
L^{[j]}_{\alpha a\,\alpha' a'}\,
W^{[j]\,s\bar s}_{a a'}\,
\Theta^{\bar s\bar s'}_{\alpha'\beta'}\,
W^{[j+1]\,s'\bar s'}_{b'b}\,
R^{[j+2]}_{\beta' b'\,\gamma b},
\tag{5}
$$

so the local operator of Eq. (1) is

$$
A_{\mathrm{loc}}(\Theta)=a_0\Theta+a_1\mathcal H_{\mathrm{eff}}(\Theta).
\tag{6}
$$

---

## 5. The projected right-hand side

We need the restriction of $|b\rangle$ to the same two-site basis,

$$
b_{\mathrm{eff}}^{\,\alpha s_js_{j+1}\gamma}
=
\sum_{\bar\alpha\bar\gamma}
\overline{X_L^\alpha(\bar\alpha)}\,
b^{\bar\alpha s_js_{j+1}\bar\gamma}\,
\overline{X_R^\gamma(\bar\gamma)} .
\tag{7}
$$

This is computed with overlap environments built from the *current basis* $x$
and the *fixed* right-hand side $b$:

$$
L_b^{[j+1]}=L_b^{[j]}\,x^{[j]}\,\big(b^{[j]}\big)^\dagger,
\qquad
R_b^{[j]}=R_b^{[j+1]}\,x^{[j+1]}\,\big(b^{[j+1]}\big)^\dagger ,
\tag{8}
$$

where $\dagger$ on a single site means: prime the link index (keep the site
index unprimed so it contracts with $x$), then `dag`:

```julia
Lb = Lb * x[j] * dag(prime(b[j], "Link"))        # _left_overlap_env
Rb = Rb * x[j+1] * dag(prime(b[j+1], "Link"))
```

Assembling the bond,

```julia
b_eff = dag(Lb * dag(prime(b[j], "Link")) * dag(prime(b[j+1], "Link")) * Rb)
```

The inner product is the conjugate of Eq. (7); the outer `dag` returns
$b_{\mathrm{eff}}$ with the same arrows as $\Theta$.  Because `b` is held fixed
while `x` (and hence the basis) changes, `b_eff` must be recomputed at every
bond; this is what "b projected into the same basis as x" means in the paper.

### 5.1 QN-conserving tensors

For QN tensors, contracted indices must have opposite arrows.  Keeping the
site index unprimed and daggering only the link index gives $b_{\mathrm{eff}}$
the same index arrows as $\Theta$, so $A_{\mathrm{loc}}(\Theta)-b_{\mathrm{eff}}$ is
well defined and GMRES works on the block-sparse tensors.  A plain
`conj(b[k])` works for dense tensors but fails the arrow check for QN.

---

## 6. The local solve: restarted GMRES

At each bond `gmres_solve` solves

$$
A_{\mathrm{loc}}(\Theta)=b_{\mathrm{eff}}
\tag{9}
$$

with restarted GMRES.  The initial guess is the current local tensor: on the
first sweep of a step the state is `x = b` (the forward-Euler half-step of the
paper), so the first local solve starts from the forward-Euler local tensor.

Arnoldi (modified Gram–Schmidt plus one reorthogonalization pass):

$$
v_1=\frac{r_0}{\beta},\;
h_{ij}=v_i^\dagger w,\;
w\leftarrow w-\sum_{i=1}^{j}h_{ij}v_i,\;
h_{j+1,j}=\|w\|,\;
v_{j+1}=\frac{w}{h_{j+1,j}} .
\tag{10}
$$

Then the least-squares problem

$$
\min_{y\in\mathbb C^k}\big\|\beta e_1-\bar H_k y\big\|_2,\qquad
x=x_0+V_k y ,
\tag{11}
$$

with $\bar H_k$ the $(k+1)\times k$ Hessenberg block.  The code uses
$m=$ `krylovdim` $=10$ and `maxiter` cycles (default 1, KrylovKit
convention).  When $\|w\|$ drops to machine precision (an invariant Krylov
subspace, "happy breakdown") the loop stops early with an exact local
solution.

The returned `info` contains the true relative residual
$\|b_{\mathrm{eff}}-A_{\mathrm{loc}}\Theta\|/\|b_{\mathrm{eff}}\|$.

---

## 7. Split and truncation

After the local solve,

$$
\Theta=U\,S\,V ,\qquad U^\dagger U=I,\quad VV^\dagger=I ,
\tag{12}
$$

where ITensor returns $(U,S,V)$ with $\Theta=USV$.  Keep the smallest $r$ with

$$
\sum_{\beta>r}s_\beta^2\le\epsilon_{\mathrm{disc}}\sum_\beta s_\beta^2,
\qquad r\le\chi_{\max},
\tag{13}
$$

i.e. the relative discarded weight $\epsilon_{\mathrm{disc}}$ = `cutoff` (the
paper's discarded weight, $10^{-10}$ for the Heisenberg chain) and the bond
cap `maxdim` (e.g. 200 for the Anderson model).

| direction | $x^{[j]}$ | $x^{[j+1]}$ | gauge |
|---|---|---|---|
| forward | $U$ | $S V$ | $U$ left-orthonormal, center moves right |
| backward | $U S$ | $V$ | $V$ right-orthonormal, center moves left |

---

## 8. Diagnostics returned

`linsolve_mps!` returns

| field | meaning |
|---|---|
| `maxlocalres` | largest local GMRES residual $\|b_{\mathrm{eff}}-A_{\mathrm{loc}}\Theta\|/\|b_{\mathrm{eff}}\|$ |
| `maxdiscarded` | largest discarded weight over all bonds |
| `nmatvec` | number of local operator applications (GMRES matvecs) |
| `nsweeps` | number of full sweeps |
| `maxlinkdim` | final bond dimension |

`ITensorMPS.linsolve` returns only the state, which is one reason to keep
this reference version.

---

## 9. Numerical checks

`test_custom_linsolver.jl` (run from this folder) compares with the library solver
and with dense solutions for $N\le10$.  With the paper's settings
(`maxdim = 64`, `cutoff = 1e-10`, one sweep, Krylov dimension 10):

| check | result |
|---|---|
| one step, $N=10$, custom vs `linsolve` | state difference $3.5\times10^{-13}$ |
| one step, $N=10$, both vs dense solution | state distance $4.8\times10^{-7}$ |
| one step, $N=8$, QN-conserving | state difference $1.6\times10^{-13}$ |
| large step $\Delta\tau=1.25$ on an evolved state | state difference $1.4\times10^{-13}$ |
| generic $Ax=b$ (no shift) | state difference $3.6\times10^{-13}$ |
| `gmres_solve` on a two-site system | residual $6\times10^{-17}$, error vs dense $5\times10^{-16}$ |

The two solvers implement the same algorithm and agree at round-off; the
difference to the dense solution is the MPS truncation of Eq. (13), not the
solver.

---

## 10. How this differs from the production path

Production (`src/trapezoid.jl`): `trapezoid_rhs` (A1) then

```julia
ITensorMPS.linsolve(H, b, copy(b), a0, a1; nsweeps, maxdim, cutoff,
                    updater_kwargs = (; krylovdim, maxiter, tol, verbosity = 0))
```

The library function does the same three things with its own machinery
(`ProjMPO`, `ReducedLinearProblem`, `ReducedConstantTerm`, KrylovKit GMRES,
`replacebond!`).

## 11. Delegation history and formula-level comparison

Before the 2026-10-20 review, `src/trapezoid.jl` contained `gmres_solve`,
`linsolve_mps!`, `_sweep_forward!`, `_sweep_backward!` and two environment
helpers — a copy of the library solver.  After the review it contains only
`trapezoid_rhs` (A1), the `ITensorMPS.linsolve` call (A2) and optional
normalization (A3).  The removed code is preserved in
[`custom_linsolver.jl`](custom_linsolver.jl).

The two implementations solve the same problem,
$(a_0\hat I+a_1\hat H)|x\rangle=|b\rangle$, and differ only in where each
step lives:

| step | custom | library |
|---|---|---|
| ambient state | `x[j] * x[j+1]`, mixed canonical | `state[b] * state[b+1]` from `position!(ProjMPO, …)` |
| projected operator | explicit `L`, `R` environments; `a0*Θ + a1*mapprime(…)` | `ProjMPO` + `contract(ProjMPO, Θ)`, then the updater |
| projected RHS | `Lb`, `Rb` with `dag(prime(b[j], "Link"))` | `ReducedConstantTerm.makeL!/makeR!` |
| local solve | own `gmres_solve` (MGS + reorthogonalization) | `KrylovKit.linsolve` with `GMRES()` |
| Krylov size / tolerance | `krylovdim=10`, `maxiter=1`, `tol=1e-12` | same values forwarded |
| split / truncation | `svd(Θ, …; maxdim, cutoff)` | `replacebond!(…; maxdim, cutoff)` |
| sweep | explicit forward/backward passes | `sub_sweep_update` with orderings |
| return value | state + diagnostics (`maxlocalres`, `nmatvec`, …) | state only |

Both use the same relative discarded-weight criterion and the same `nsweeps`
semantics.  The numerical equivalence is in §9: the solvers agree at
round-off, and the difference to the dense solution is the MPS truncation,
not the solver.

Use the production path (`src/trapezoid.jl` → `ITensorMPS.linsolve`) for
benchmarks.  Use this reference version when debugging the solver itself,
because it exposes the local GMRES residual, the discarded weight per sweep
and the matvec count, which `linsolve` does not return.
