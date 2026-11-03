# The spectral (Gauss–Legendre collocation) step

This document explains `src/spectral.jl`, the higher-order spectral variant
of the implicit trapezoid step of

> J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye,
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
> Logarithmic Grids*, arXiv:2606.02930.

The paper describes the method in one paragraph: replace the trapezoid rule
by an **implicit, A-stable, spectrally accurate Gauss–Legendre collocation**
scheme, expand the solution in Legendre polynomials on each panel, enforce the
integral equation at the Gauss nodes, and solve **a single linear system for
the Legendre coefficients per panel**.  The paper defers the details to a
forthcoming publication; the reconstruction below is our derivation, verified
against dense solutions and exact imaginary-time evolution.

---

## 1. What is from the paper and what is reconstructed

| item | source |
|---|---|
| Gauss–Legendre collocation, A-stable, spectral accuracy | paper |
| Legendre expansion per panel, enforce Eq. (3) at the nodes | paper |
| single linear system for the Legendre coefficients per panel | paper |
| the coefficient matrix `V`, `S`, the stage MPO, the extraction | reconstruction (this document) |
| order `p`, panel count for Fig. 1, compression details, shift/normalization | not stated in the paper |

---

## 2. Derivation

Imaginary-time evolution is

$$
\frac{d}{d\tau}|\psi(\tau)\rangle=-\hat H_s|\psi(\tau)\rangle,
\qquad \hat H_s=\hat H-s\hat I .
\tag{1}
$$

On a panel $[a,b]$, $h=b-a$, use the variable $x=2(\tau-a)/h-1\in[-1,1]$
and the Legendre expansion

$$
|\psi(\tau)\rangle\simeq\sum_{m=0}^{p-1}P_m(x)\,|c_m\rangle .
\tag{2}
$$

The integral form of Eq. (1) is

$$
|\psi(\tau)\rangle=|\psi(a)\rangle-\int_a^\tau \hat H_s|\psi(\tau')\rangle\,d\tau' .
\tag{3}
$$

At the Gauss–Legendre nodes $x_i$ (with $s_i=a+\tfrac h2(x_i+1)$), Eq. (2)
gives $\psi(s_i)=\sum_m V_{im}c_m$ with

$$
V_{im}=P_m(x_i),
\tag{4}
$$

and the integral becomes

$$
\int_a^{s_i}\hat H_s|\psi\rangle\,d\tau'
=\frac h2\sum_{m=0}^{p-1}S_{im}\,\hat H_s|c_m\rangle,
\qquad
S_{im}=\int_{-1}^{x_i}P_m(x)\,dx .
\tag{5}
$$

Enforcing Eq. (3) at every node gives the single $p\times p$ block system

$$
\boxed{
\left(V\otimes\hat I+\frac h2\,S\otimes\hat H_s\right)\mathbf c
=\mathbf 1\otimes|\psi_a\rangle
}
\tag{6}
$$

or, with $\hat H_s=\hat H-s\hat I$,

$$
\left[\left(V-\frac h2sS\right)\otimes\hat I+\frac h2S\otimes\hat H\right]\mathbf c
=\mathbf 1\otimes|\psi_a\rangle,
\qquad
\mathbf c=(|c_0\rangle,\dots,|c_{p-1}\rangle).
\tag{7}
$$

This is the coefficient form.  The nodal form with
$Q=SV^{-1}$,

$$
\left(\hat I+\frac h2Q\hat H_s\right)\boldsymbol\psi
=\mathbf 1\,|\psi_a\rangle,
\qquad
\psi_i=\sum_m V_{im}c_m,
\tag{8}
$$

is equivalent and is the starting point of the diagonalized variant in
Sec. 4.

### 2.1 Panel endpoint

Since $\int_{-1}^{1}P_m(x)\,dx=2\delta_{m0}$, the $m=0$ coefficient is

$$
|c_0\rangle=\frac12\sum_i w_i\,|\psi(s_i)\rangle ,
\tag{9}
$$

and Eq. (3) at $\tau=b$ gives

$$
\boxed{
|\psi_b\rangle=|\psi_a\rangle-h\,\hat H_s|c_0\rangle
=|\psi_a\rangle+h s|c_0\rangle-h\hat H|c_0\rangle .
}
\tag{10}
$$

This is the standard Gauss update of order $2p$.

### 2.2 Sanity check: $p=1$

For $p=1$, $x_1=0$, $w_1=2$, $V=S=1$.  Eq. (7) is

$$
\left(\hat I+\frac h2\hat H_s\right)|c_0\rangle=|\psi_a\rangle,
\tag{11}
$$

and Eq. (10) gives $|\psi_b\rangle=2|c_0\rangle-|\psi_a\rangle$.  Substituting
Eq. (11) reproduces the trapezoid/implicit-midpoint update

$$
\left(\hat I+\frac h2\hat H_s\right)|\psi_b\rangle
=\left(\hat I-\frac h2\hat H_s\right)|\psi_a\rangle .
\tag{12}
$$

The implementation checks this numerically against `trapezoid_step`
(Test A of the benchmark, at a $10^{-12}$ tolerance with `cutoff=0`);
the base method is derived in [`trapezoid.md`](trapezoid.md) §1.

---

## 3. Implementation: stage site and combined MPO (Option 1)

The coefficient vector $\mathbf c$ is represented as an MPS on $L+1$ sites:

$$
|\Psi\rangle=\sum_{m=0}^{p-1}|m\rangle\otimes|c_m\rangle ,
\tag{13}
$$

where the first (stage) site has dimension $p$ and the remaining $L$ sites
are the physical chain.  The operator of Eq. (7) is the MPO

$$
\hat{\mathcal M}
=\underbrace{\left(V-\frac h2sS\right)}_{A}\otimes\hat I
+\underbrace{\frac h2S}_{B}\otimes\hat H .
\tag{14}
$$

Its MPO tensors are built explicitly in `combined_mpo`:

- stage site: indices $(t',t,b_0)$; the bond $b_0$ has **two channels**,
  channel 1 carrying $A$ (identity string) and channel 2 carrying $B$
  (start of the $\hat H$ string);
- first physical site: indices $(b_0,b_1,s_1',s_1)$; channel 1 continues as
  the identity, channel 2 starts $\hat H$ and emits $H^{[1]}$;
- bulk sites: $(b_{j-1},b_j,s_j',s_j)$; identity channel maps to itself,
  $\hat H$ channel uses $H^{[j]}$;
- last physical site: both channels close.

The bond after the stage is 2; after the first physical site it is
$D+1$, where $D=\max\operatorname{linkdim}(\hat H)$.  Thus the combined MPO
has bond dimension at most $D+1$, as expected for a sum of an identity and an
$\hat H$ term.

The right-hand side is the product state

$$
|\Psi_0\rangle=\Big(\sum_{m=0}^{p-1}|m\rangle\Big)\otimes|\psi_a\rangle ,
\tag{15}
$$

and the system

$$
\hat{\mathcal M}|\Psi\rangle=|\Psi_0\rangle
\tag{16}
$$

is solved with **`ITensorMPS.linsolve`** (the same solver as the trapezoid
step) using `a0 = 0`, `a1 = 1`:

```julia
Ψ = ITensorMPS.linsolve(M, rhs, copy(rhs), 0.0, 1.0;
                        nsweeps, maxdim, cutoff,
                        updater_kwargs = (; krylovdim, maxiter, tol, verbosity = 0))
```

After the solve, the stage tensor is the orthogonality center.  For a fixed
$m$, the physical coefficient MPS is obtained by slicing the stage index and
contracting the stage–physical link:

```julia
orthogonalize!(Ψ, 1)
T = Ψ[1] * onehot(t => m)   # leaves the stage–physical link
first = T * Ψ[2]            # contract the link -> first physical tensor
c_m = MPS([first, Ψ[3:end]...])
```

Finally, `c_0` is inserted into Eq. (10), with `apply` for $\hat H|c_0\rangle$
and `+`/`truncate` for the compressed sum.

---

## 4. Why not the diagonalized variant (Option 2)?

Equation (8) can be decoupled by diagonalizing $Q=SV^{-1}$:

$$
Q=U\Lambda U^{-1},\qquad
\left(\hat I+\frac h2\lambda_k\hat H_s\right)|\phi_k\rangle
=(U^{-1}\mathbf 1)_k|\psi_a\rangle,\qquad
\psi_i=\sum_k U_{ik}|\phi_k\rangle .
\tag{17}
$$

This uses p independent standard solves and real/complex MPS sums, but it is
numerically unstable at high order: $Q$ is non-normal, its eigenvector matrix
$U$ is ill-conditioned, and $U^{-1}\mathbf 1$ has large entries whose
cancellation must be resolved in double precision.

| p | cond(V) | cond(U) | max abs(U⁻¹1) |
|---|---|---|---|
| 2 | 1.7 | 3.7 | 2.0 |
| 4 | 2.9 | 46 | 21 |
| 6 | 3.9 | 603 | 249 |
| 8 | 4.6 | 8140 | 3040 |
| 10 | 5.3 | 111000 | 38000 |

The coefficient matrix $V$ is well conditioned (cond ≤ 5), and the full
coefficient system has a modest condition number (cond ≈ 55 at $p=8$,
$h=5$).  The stage formulation (Option 1) is therefore the robust choice and
is the one implemented.

---

## 5. Function reference

### `spectral_step`

```julia
spectral_step(H, ψ, h; p=4, shift=0.0, maxdim=200, cutoff=1e-10,
              nsweeps=10, krylovdim=30, gmres_maxiter=1,
              normalize_state=false, outputlevel=0)
```

Advances the state over one panel of width `h` and returns

```julia
(; state, c0, info)
```

with `info = (; p, nsweeps, maxlinkdim)`.  The solver settings are forwarded
to `ITensorMPS.linsolve`; the defaults are larger than for `trapezoid_step`
because the stage system is harder.

### `spectral_rule`

```julia
spectral_rule(p)   # (; x, w, V, S)
```

Returns the dimensionless Gauss nodes/weights and the Legendre matrices
$V_{im}=P_{m-1}(x_i)$, $S_{im}=\int_{-1}^{x_i}P_{m-1}$.

### `gauss_legendre`

```julia
gauss_legendre(p)  # (x, w)
```

Golub–Welsch rule: eigenvalues and first eigenvector components of the
symmetric tridiagonal Jacobi matrix
$\beta_k=k/\sqrt{4k^2-1}$.  This is the only new numerical helper; no
Gauss–Legendre or Legendre-polynomial function exists in ITensors,
ITensorMPS or the Julia stdlib (checked; see the header of
`src/spectral.jl`).

### `combined_mpo`

```julia
combined_mpo(H, t, A, B)   # MPO for A ⊗ I + B ⊗ H
```

Builds the stage + physical MPO of Eq. (14) by direct element assignment.

---

## 6. Solver behavior and settings

The stage system is a *global* linear system with a star-like coupling (the
stage site couples to every physical site through $\hat H$).  The two-site
DMRG sweeps of `linsolve` converge more slowly than for the trapezoid system,
and the required settings grow with $p$:

| p | settings that reached the truncation floor |
|---|---|
| 2 | `nsweeps=2`, `krylovdim=10` |
| 4 | `nsweeps=5`, `krylovdim=30` (or 10 sweeps, Krylov 30) |
| 6 | `nsweeps=5`, `krylovdim=30` |
| 8 | `nsweeps=20`, `krylovdim=60`, `gmres_maxiter=3` |

The default in `spectral_step` is `nsweeps=10`, `krylovdim=30`.  For
$p\le 5$ this is robust also at $N=16$.  $p=6$ works at $N\le 12$, but at
$N=16$ the stage DMRG sweep can stall at a rank-1 fixed point (residual
$\sim0.15$, visible as an overlap error of $\sim0.1$ on a tiny panel) even
with much larger Krylov spaces; this is a solver-convergence limitation of
the stage formulation, not of the collocation formula.  $p=8$ needs
substantially more work and is not recommended.  Use $p=4$ or $p=5$ for
larger chains.

The truncation floor matters: at `cutoff=1e-10` the state error is limited to
about $10^{-5}$ per panel, so the high-order convergence is masked.  Tighter
`cutoff` (1e-14) and larger `maxdim` expose the spectral accuracy.

---

## 7. Dense-only limitation

The stage index is a dense `Index(p)`.  Mixing it with QN-conserving physical
indices is not supported by this implementation (the block-sparse storage of
the physical tensors cannot combine with a dense index in the combined MPO).
`spectral_step` therefore errors for `hasqns(H)`; the trapezoid step remains
the QN-compatible path.  Supporting QN would require a zero-charge QN stage
index and QN-aware construction of the combined MPO bond indices.  The
arrow/flux rules behind this are documented in
[`../ref/itensor_symmetry.md`](../ref/itensor_symmetry.md).

---

## 8. Benchmark

`test/mps_bench/spectral_heisenberg.jl` checks:

- **A** — `p=1` reproduces `trapezoid_step` (implicit midpoint) to
  $1.0\times10^{-12}$ (with `cutoff=0` so the check is not truncation-limited);
- **B** — one panel $p=4$ against the dense coefficient solve,
  $1.4\times10^{-10}$ (same exact-setting check);
- **C** — full evolution to $\tau_{\max}$ versus $e^{-\tau\hat H}|\psi_0\rangle$,
  comparing trapezoid $n=4$ and spectral $p=2,4,6$;
- **D** — the same with `cutoff=1e-14` to expose the high-order convergence;
- **E** — a panel-by-panel table for $p=4$.

The results are in the final section of
[`test/mps_bench/README.md`](../test/mps_bench/README.md#spectral-gausslegendre-step-spectral_heisenbergjl);
that README owns the canonical small-system tables, and the summary below is a
cross-check.

For $N=10$, $\tau_{\max}=10$, $P=4$ panels:

| method | cutoff | overlap error | $\chi$ |
|---|---|---|---|
| trapezoid $n=4$ | $10^{-10}$ | $1.31\times10^{-3}$ | 20 |
| spectral $p=4$ | $10^{-10}$ | $5.26\times10^{-4}$ | 22 |
| spectral $p=6$ | $10^{-10}$ | $5.39\times10^{-4}$ | 22 |
| spectral $p=4$ | $10^{-14}$ | $1.04\times10^{-5}$ | 36 |
| spectral $p=6$ | $10^{-14}$ | $2.67\times10^{-6}$ | 36 |

At the paper's `cutoff=1e-10` the truncation floor ($\sim10^{-5}$ per panel)
masks the high-order convergence, and the spectral step is only about 2.5×
more accurate than the trapezoid rule on the same panel grid.  With a tighter
truncation the order-$2p$ accuracy appears: $p=6$ reaches
$2.7\times10^{-6}$ at $\tau=10$, about 500× better than trapezoid $n=4$.
The spectral method therefore pays off when the MPS truncation is set tight
enough to expose its temporal accuracy; at loose truncation the panel solve
and the compression dominate.

$p=2$ is not competitive on these very wide panels ($h$ up to 5): its
$8.2\times10^{-3}$ error is worse than trapezoid $n=4$.  $p=4$ and $p=6$ are
the useful settings; at the tight truncation $p=6$ gives 4× smaller error
than $p=4$ for about 35% more time, so it is the better accuracy/cost point
there, while at the paper cutoff the two are comparable.

---

## 9. Open questions from the paper

- The order `p` and the number of panels used for the spectral curve of
  Fig. 1 are not stated.
- The compression details for the stage solve and the endpoint sum are not
  given.
- Whether the A3 normalization/shift update is applied per panel in the
  spectral runs is not stated; `spectral_step` supports `shift` and
  `normalize_state`, and the benchmark uses a fixed ground-state shift.
