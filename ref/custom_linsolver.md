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

One call of `linsolve_mps!(x, H, b, a0, a1; ...)` performs `nsweeps` full sweeps
(`nsite = 2` two-site SVD updates or `nsite = 1` one-site `factorize` updates;
`linsolve_mps` accepts either an explicit `x0` or defaults to `x0 = copy(b)`).
Each sweep is a forward pass followed by a backward pass, reusing incremental
`L`/`R` and `Lb`/`Rb` environments across half-sweeps and sweeps (only one
initial `orthogonalize!(x, 1)` before sweep 1, with `setleftlim!`/`setrightlim!`
restored at exit):

```
linsolve_mps!(x, H, b, a0, a1; nsite=2, ...)
├── pre-sweep: orthogonalize!(x, 1); build R[(1+nsite)..N], Rb[(1+nsite)..N]
├── _sweep_forward_2site!   j = 1 … L−1  (updates L[j+1], Lb[j+1])
└── _sweep_backward_2site!  j = L−1 … 1  (updates R[j+1], Rb[j+1])
    (or _sweep_forward_1site! / _sweep_backward_1site! when nsite = 1)

per bond (j, j+1):
   Θ      = x[j] * x[j+1]                          two-site tensor
   b_eff  = projection of b onto the basis of Θ    projected RHS, Eq. (8)
   A      = Θ -> a0*Θ + a1*noprime(L*Θ*H[j]*H[j+1]*R)  local operator, Eq. (6)
   Θ      = gmres_solve(A, b_eff; x0 = Θ, ...)     Givens-QR local solve, Eq. (9)
   U,S,V  = svd(Θ, linds...; maxdim, mindim, cutoff, lefttags, righttags)  Eq. (10)
   x[j], x[j+1] = (U, S*V)  forward,  (U*S, V) backward
   L / R  <- updated incrementally with the newly orthonormal tensor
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

## 6. The local solve: restarted Givens-QR GMRES

At each bond `gmres_solve` solves

$$
A_{\mathrm{loc}}(\Theta)=b_{\mathrm{eff}}
\tag{9}
$$

with restarted GMRES using incremental Givens rotations and modified
Gram–Schmidt with one reorthogonalization pass (dynamically promoting the scalar
working type to complex if `A` produces complex tensors from a real RHS):

$$
v_1=\frac{r_0}{\beta},\;
h_{ij}=v_i^\dagger w,\;
w\leftarrow w-\sum_{i=1}^{j}h_{ij}v_i,\;
h_{j+1,j}=\|w\|,\;
v_{j+1}=\frac{w}{h_{j+1,j}} .
\tag{10}
$$

The Hessenberg column is rotated incrementally by Givens rotations
$G_1,\dots,G_j$ so the residual norm $|g_{j+1}|$ is known at every Arnoldi
step, matching `KrylovKit.linsolve`'s tolerance (`eff_tol = tol` when `tol !==
nothing`, or `max(atol, rtol * norm(b))`), early convergence exit, and Krylov
singularity / happy-breakdown guards:

$$
\min_{y\in\mathbb C^k}\big\|g_{1:k+1}-R_{1:k+1,1:k} y\big\|_2,\qquad
x=x_0+V_k y .
\tag{11}
$$

The code uses $m=$ `krylovdim` $=10$ and `maxiter` cycles (default 1, KrylovKit
convention), handling `b = 0` with nonzero `x0` without premature zero-RHS
short-circuiting.  The returned `info` contains `residual` (relative to
`norm(b)`), `abs_residual`, `nmatvec`, `niter`, and `converged`.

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
| `nsite` | active sites per update (`1` or `2`) |
| `maxlinkdim` | final bond dimension |

`ITensorMPS.linsolve` returns only the state, which is one reason to keep
this reference version.

---

## 9. Numerical checks

`test_custom_linsolver.jl` (run from the repo root via
`julia --project=. ref/test_custom_linsolver.jl`) verifies 8 Heisenberg parity
and unit-test groups against `ITensorMPS.linsolve`, `src/trapezoid.jl`, and
dense ED (measured on 2026-12-05, `ITensors 0.9.32` / `ITensorMPS 0.4.2` /
`Julia 1.13.2`):

| check | result |
|---|---|
| Test 1: one step, $L=10, \Delta\tau=0.1$, dense vs `Trapezoid` / dense ED | `rel_diff = 2.73e-16`; both `4.794e-07` vs dense ED |
| Test 2: one step, $L=8, \Delta\tau=0.1$, QN-conserving | `rel_diff = 7.72e-16` (`χ = 7/7`) |
| Test 3: stiff steps, $L=12, \Delta\tau\in\{0.1,2,16,128\}$ (dense & QN; $H$ & $H_s$) | `rel_diff = 9.01e-16` to `1.22e-11` (`norm_dist <= 3.25e-12`) |
| Test 4: panel grid ($L=10, \tau_{\max}=10, P=4, n=4$), Néel (dense & QN) & Dimer (QN) | `rel_diff = 2.18e-14` to `7.84e-14`, `|ΔE| <= 4.44e-15` |
| Test 4 (dense Dimer): `cutoff=1e-10` vs `cutoff=1e-14` | `9.97e-06` (`1e-10`, multiplet slicing at $\sqrt{\text{cutoff}}\sim 10^{-5}$, `|ΔE|=0`); `1.34e-12` (`1e-14`, `χ=32`) |
| Test 5: schedules (`[16,32]`), `maxdim=16`, `nsite=1`, small/large `‖b‖`, `tol=1e-3`, `maxiter=2` | `rel_diff = 1.50e-14` to `1.05e-10` |
| Test 6: complex `(a0, a1)` on real & complex `b` (dense & QN) | `rel_diff = 3.03e-15` to `1.18e-14` |
| Test 7: spectral stage MPO ($L=10, p=4, h=16$, 2-site + 1-site polish, dense & QN) | `rel_diff = 1.38e-11` (dense), `4.89e-15` (QN) |
| Test 8: `gmres_solve` unit checks (real/complex 2-site, `b=0` with `x0≠0`, early-exit `2*I`) | error `0.00` to `5.09e-16`; `1` matvec on `2*I` |

The two solvers implement the same algorithm and agree to round-off / solver
tolerance across all tested Heisenberg regimes; on `dense` $SU(2)$-singlet
states (Test 4 Dimer at `cutoff=1e-10`), cutting inside degenerate spin
multiplets amplifies $O(10^{-16})$ roundoff to $O(\sqrt{\text{cutoff}})$,
which disappears once `cutoff=1e-14` or symmetry blocks (`QN` / Telum $SU(2)$)
prevent multiplet slicing.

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
| local solve | own Givens-QR `gmres_solve` (MGS + reorth, dynamic complex promotion, KrylovKit `tol`) | `KrylovKit.linsolve` with `GMRES()` |
| Krylov size / tolerance | `krylovdim=10`, `maxiter=1`, `tol=1e-12` (`atol`/`rtol` supported when `tol=nothing`) | same values forwarded |
| split / truncation | `svd(Θ, …; maxdim, mindim, cutoff, lefttags, righttags)` (`nsite=2`) or `factorize` (`nsite=1`) | `replacebond!(…; maxdim, cutoff)` / `orthogonalize!` |
| sweep | explicit 2-site/1-site forward/backward passes with cached `L`/`R` & `Lb`/`Rb` | `sub_sweep_update` with orderings |
| return value | state + diagnostics (`maxlocalres`, `nmatvec`, …) | state only |

Both use the same relative discarded-weight criterion and the same `nsweeps`
semantics.  The numerical equivalence is in §9: the solvers agree at
round-off, and the difference to the dense solution is the MPS truncation,
not the solver.

Use the production path (`src/trapezoid.jl` → `ITensorMPS.linsolve`) for
benchmarks.  Use this reference version when debugging the solver itself,
because it exposes the local GMRES residual, the discarded weight per sweep
and the matvec count, which `linsolve` does not return.
