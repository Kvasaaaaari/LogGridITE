# Custom DMRG-GMRES solver versus delegated `ITensorMPS.linsolve`

This note compares, formula by formula, the two implementations:

* **custom** — `custom_linsolver.jl` in this folder, written from scratch
  (`linsolve_mps!`, `gmres_solve`);
* **library** — `ITensorMPS.linsolve`, used by the production code
  [`src/trapezoid.jl`](../../src/trapezoid.jl).

Both solve the same problem and are mathematically identical; they differ
only in where each step lives.

---

## 1. The problem

$$
(a_0\hat I+a_1\hat H)\,|x\rangle=|b\rangle ,
\tag{1}
$$

with $a_0=1-\tfrac{\Delta\tau}{2}s$, $a_1=\tfrac{\Delta\tau}{2}$ for the
trapezoid step.  Both solvers minimize
$\big\|(a_0\hat I+a_1\hat H)|x\rangle-|b\rangle\big\|$ over MPS with a bond
cap, by alternating two-site optimization.

---

## 2. Step-by-step comparison

### 2.1 Ambient state

| | custom | library |
|---|---|---|
| state at bond $(j,j+1)$ | `x[j] * x[j+1]` with $x$ mixed-canonical | `state[b] * state[b+1]` from `position!(ProjMPO, state, b)` |
| moving the center | explicit `orthogonalize!(x, 1)` / `(x, L)` at sweep start, then the SVD sets the new center | `orthogonalize!` inside `sub_sweep_update`, then `replacebond!` |

Both use the mixed-canonical form

$$
|x\rangle=\sum_{\alpha s_js_{j+1}\gamma}\Theta^{s_js_{j+1}}_{\alpha\gamma}
|X_L^\alpha\rangle|s_js_{j+1}\rangle|X_R^\gamma\rangle .
\tag{2}
$$

### 2.2 Projected operator

| | custom | library |
|---|---|---|
| environments | `L = L*x[j]*H[j]*dag(prime(x[j]))`, `R = R*x[j+1]*H[j+1]*dag(prime(x[j+1]))` | `makeL!(ProjMPO, state, j)`, `makeR!` — identical contractions |
| local action | `a0*Θ + a1*mapprime(L*H[j]*Θ*H[j+1]*R[j+2], 1 => 0)` | `contract(ProjMPO, Θ)` then the updater applies `a0*Θ + a1*H_eff*Θ` |

Mathematically both compute

$$
\mathcal H_{\mathrm{eff}}(\Theta)=L^{[j]}\,W^{[j]}\,\Theta\,W^{[j+1]}\,R^{[j+2]},
\qquad
A_{\mathrm{loc}}(\Theta)=a_0\Theta+a_1\mathcal H_{\mathrm{eff}}(\Theta).
\tag{3}
$$

The identity part is the same in both because $X_L$, $X_R$ are orthonormal.

### 2.3 Projected right-hand side

| | custom | library |
|---|---|---|
| overlap environments | `Lb = Lb*x[j]*dag(prime(b[j],"Link"))`, `Rb = Rb*x[j+1]*dag(prime(b[j+1],"Link"))` | `ReducedConstantTerm.makeL! / makeR!` with exactly these contractions |
| bond value | `dag(Lb * dag(prime(b[j],"Link")) * dag(prime(b[j+1],"Link")) * Rb)` | `contract(ReducedConstantTerm)` → `dag(only(...))` |
| when recomputed | every bond (basis changes during the sweep) | every bond |

Both compute

$$
b_{\mathrm{eff}}^{\,\alpha s_js_{j+1}\gamma}
=
\sum_{\bar\alpha\bar\gamma}
\overline{X_L^\alpha(\bar\alpha)}\,
b^{\bar\alpha s_js_{j+1}\bar\gamma}\,
\overline{X_R^\gamma(\bar\gamma)} ,
\tag{4}
$$

i.e. $b_{\mathrm{eff}}=(X_L\otimes I\otimes I\otimes X_R)^\dagger|b\rangle$.

### 2.4 Local solve

| | custom | library |
|---|---|---|
| solver | `gmres_solve` (own implementation) | `KrylovKit.linsolve` with `alg = GMRES()` |
| Arnoldi | modified Gram–Schmidt + one reorthogonalization | KrylovKit's (also MGS with reorthogonalization) |
| Krylov size / cycles | `krylovdim = 10`, `maxiter = 1` | same values passed via `updater_kwargs` |
| tolerance | `tol = 1e-12` relative | `tol = 1e-12` passed through |
| initial guess | current local tensor (first sweep: from `x = b`) | `init` = `copy(b)` at the first bond, then the previous local tensor |
| stopping | true residual after each cycle | KrylovKit `ConvergenceInfo` |

Both solve

$$
A_{\mathrm{loc}}(\Theta)=b_{\mathrm{eff}} .
\tag{5}
$$

KrylovKit issues a warning when one cycle does not reach `tol`.  The
production code forwards `verbosity = 0` to silence it; the custom solver
simply returns the residual.

### 2.5 Split and truncation

| | custom | library |
|---|---|---|
| split | `svd(Θ, linds...; maxdim, cutoff)` | `replacebond!(state, b, Θ; maxdim, cutoff)` |
| forward | `x[j] = U`, `x[j+1] = S*V` | `ortho = "left"` |
| backward | `x[j] = U*S`, `x[j+1] = V` | `ortho = "right"` |
| criterion | relative discarded weight `cutoff`, cap `maxdim` | same (`use_relative_cutoff = true` by default) |

$$
\Theta=U\,S\,V,\qquad
\sum_{\beta>r}s_\beta^2\le\epsilon_{\mathrm{disc}}\sum_\beta s_\beta^2 ,
\qquad r\le\chi_{\max}.
\tag{6}
$$

### 2.6 Sweep control

| | custom | library |
|---|---|---|
| forward pass | `_sweep_forward!`: `j = 1 … L−1` | `sub_sweep_update(ForwardOrdering, …)` |
| backward pass | `_sweep_backward!`: `j = L−1 … 1` | `sub_sweep_update(ReverseOrdering, …)` |
| one sweep | both passes | both passes (`n = forward + backward`) |
| number of sweeps | `nsweeps` | `nsweeps` |
| `reverse_step` | not implemented (`false` semantics) | `reverse_step = false` (default) is the equivalent setting |

### 2.7 Return values

| | custom | library |
|---|---|---|
| output | the modified MPS `x` | the new MPS (out-of-place) |
| diagnostics | `maxlocalres`, `maxdiscarded`, `nmatvec`, `nsweeps`, `maxlinkdim` | none |

---

## 3. What "delegating" changed in the production code

Before the review, `src/trapezoid.jl` contained `gmres_solve`,
`linsolve_mps!`, `_sweep_forward!`, `_sweep_backward!` and two environment
helpers — a copy of the library solver.  After the review it contains only

1. `trapezoid_rhs` (A1: the trapezoid right-hand side, which is *not* in
   the library),
2. a call to `ITensorMPS.linsolve` with $a_0$, $a_1$ and the solver options
   (A2, the library),
3. optional normalization (A3).

The removed code is preserved here:

* `custom_linsolver.jl` — the removed functions, unchanged in behaviour,
  plus a `trapezoid_step` built on them for side-by-side comparisons;
* `docs/custom_linsolver.md` — their formulas and algorithm.

---

## 4. Equivalence evidence

Both implementations were run on the same trapezoid systems
(`test_linsolver.jl`, paper settings `maxdim = 64`, `cutoff = 1e-10`,
one sweep, `krylovdim = 10`):

| system | custom vs library |
|---|---|
| one step, $N=10$ | state difference $3.5\times10^{-13}$ |
| one step, $N=8$, QN-conserving | $1.6\times10^{-13}$ |
| large step $\Delta\tau=1.25$, evolved state | $1.4\times10^{-13}$ |
| generic $Ax=b$ (no shift) | $3.6\times10^{-13}$ |
| one step, both vs dense solution ($N=10$) | distance $4.8\times10^{-7}$ |

The residual difference to the dense solution is the MPS truncation of
Eq. (6), identical in both solvers.

---

## 5. When to use which

* **Production / benchmarks:** use `src/trapezoid.jl` and therefore
  `ITensorMPS.linsolve` — maintained, QN-aware, and the same solver as in the
  paper.
* **Debugging or research on the solver itself:** use this folder — it exposes
  the local GMRES residual, the discarded weight per sweep and the matvec
  count, which `linsolve` does not return.
