# MPS benchmarks (Julia / ITensorMPS)

DMRG, implicit-trapezoid, explicit-Heun and spectral-step benchmarks for
spin-1/2 Heisenberg chains.  Every result is checked against a dense/exact
reference, never only timed.

## Files

| File | What |
|---|---|
| `heisenberg_common.jl` | shared model + reference helpers (`heisenberg_mpo`, `neel_mps`, `heisenberg_emax`, `dmrg_ground_state`, `dense_heisenberg`, `mps_to_vector`, `mps_energy`, `panel_grid`, `overlap_error`, `write_compare_csv`) |
| `dmrg_heisenberg.jl` | DMRG benchmark (ground state) + exact diagonalization reference |
| `trapezoid_heisenberg.jl` | implicit trapezoid step: single-step check vs dense, QN consistency, full evolution, n-convergence |
| `heun_heisenberg.jl` | explicit Heun (predictor-corrector) step: one step vs dense polynomial, second-order convergence, instability on the log grid |
| `spectral_heisenberg.jl` | spectral (Gauss–Legendre) step: p=1 vs trapezoid, dense coefficient solve, p=2,4,6,8 convergence |
| `metts_heisenberg.jl` | METTS ED validation on spin-1/2 Heisenberg ($L=6$): hybrid QN-Z/dense-X, Trapezoid vs Radau IIA, split-$\hat{R}$, checkpoint/resume |
| `anderson_common.jl` | single-impurity Anderson model helpers (`:two_branch_fermion` with `NfUp`/`NfDn` QNs + `:electron` Wolf star, exact ED thermal trace, DMRG with variance check) |
| `generate_adapol_bath.py` | offline `adapol` generator (`uv run --with adapol`) for the 29-site semi-circular bath (`bath_semicircular_b1024_tol1e-6.csv`, Zima et al. Appendix D) |
| `metts_ed_anderson.jl` | Anderson METTS falsification & ED suite ($N_B = 3, 4$): grand-canonical vs parity-locked bias, excited Z-sector zero-leakage at $\beta = 1024$, 29-site bath/MPO check |

---

## DMRG ground state (N = 8)

Spin-1/2 Heisenberg antiferromagnet on an open chain of **N = 8** sites:

```
H = sum_{j=1}^{N-1} [ 0.5 S+_j S-_{j+1} + 0.5 S-_j S+_{j+1} + Sz_j Sz_{j+1} ]
```

N = 8 is small enough that the *exact* ground-state energy can be obtained by
dense diagonalization (2^8 = 256 dimensional Hilbert space), so every DMRG run
below is checked for **accuracy**, not merely timed. That is the main point of
this benchmark: it verifies the toolchain produces physically correct results.

### How to run

```bash
julia --project=. test/mps_bench/dmrg_heisenberg.jl 8
```

N is optional (default 8).  The Julia version is only exact-diagonalizable for
small N — beyond ~14 sites the dense matrix becomes prohibitive and the
reference should be dropped.

### Exact reference

```
E_exact = -3.374932598688      (dense diag, 256 x 256, 0.01 s)
```

### Results (Julia / ITensorMPS 0.4.2, dense indices, 1 thread)

| case | E_DMRG | \|E − E_exact\| | time [s] | maxdim |
|---|---|---|---|---|
| maxdim=10 | -3.374931231715 | 1.367e-06 | 0.018 | 10 |
| maxdim=20 | -3.374932598688 | 8.882e-16 | 0.026 | 16 |
| maxdim=50 | -3.374932598688 | 8.882e-16 | 0.015 | 16 |
| maxdim=100 | -3.374932598688 | 8.882e-16 | 0.014 | 16 |
| converged | -3.374932598688 | 1.776e-15 | 0.012 | 16 |

---

## Implicit trapezoid step (`trapezoid_heisenberg.jl`)

Implements and verifies Eq. (4) of Zima et al. (implicit trapezoid step for
imaginary-time evolution on an MPS), with the paper's shift
`H -> H - E0`, the panel grid
`{0, tau_max/2^(P-1), ..., tau_max/2, tau_max}`, one DMRG-style sweep per
step, GMRES with Krylov dimension 10, and discarded weight `1e-10`.  The linear
solve delegates to `ITensorMPS.linsolve`.  See
[docs/trapezoid.md](../../docs/trapezoid.md) for the formulas.

### What is checked

- **A** — a single step `Δτ = 0.1` against the dense solution of
  `(I + Δτ/2 H_s)|x> = (I - Δτ/2 H_s)|ψ>` (linear residual, overlap error).
- **A2** — the same step with QN-conserving site indices must match the dense
  run.
- **B** — full evolution on the panel grid versus exact diagonalization.
- **C** — convergence of the final state with the number of steps per panel
  `n`.

### Run

```bash
julia --project=. test/mps_bench/trapezoid_heisenberg.jl [N] [n] [tau_max] [P]
# defaults: N = 10, n = 4, tau_max = 10, P = 4
```

### Results (N = 10, Στ = 10, 1 thread)

Single step (`Δτ = 0.1`):

| quantity | value |
|---|---|
| `‖Mx − b‖/‖b‖` | 5.09e-07 |
| overlap error vs dense | 4.80e-07 |
| `χ` | 7 |
| QN vs dense `|ΔE|` | 8.9e-11 |

Full evolution with `n = 4` steps per panel:

| quantity | value |
|---|---|
| final overlap error | 1.306e-03 |
| final energy / exact `E0` | -4.257288586165 / -4.258035207283 |
| max per-step linear residual | 3.9e-05 |

Convergence in the number of steps per panel:

| n | overlap error |
|---|---|
| 1 | 1.98e-01 |
| 2 | 5.48e-03 |
| 4 | 1.31e-03 |
| 8 | 3.23e-04 |

`N = 8` evolves to a final overlap error of 1.156e-03 with the same
convergence pattern (1.16e-01, 4.78e-03, 1.16e-03, 2.87e-04 for
`n = 1, 2, 4, 8`).

---

## Explicit Heun step (`heun_heisenberg.jl`)

The paper's Fig. 2 compares the implicit trapezoid rule with Heun's method; the
main text only names Heun, and Appendix A does not write its stability
polynomial.  The scheme implemented in `src/heun.jl` is the standard explicit
predictor-corrector form for `d|ψ>/dτ = -(H - E0)|ψ>`:

```
|p> = (I - h A)|ψ>                         (forward-Euler predictor)
|x> = |ψ> - (h/2) A (|ψ> + |p>)             (corrector)
    = (I - h A + h²/2 A²)|ψ>,   A = H - E0 I.
```

It needs two MPO–MPS applications and no linear solve.  The amplification
factor is `R(z) = 1 - z + z²/2` with `z = λ h`, so on the positive real axis
Heun is stable only for `h λ_max <= 2`; it is **not A-stable**.  The canonical
note, including the stability derivation and caveats, is
[docs/heun.md](../../docs/heun.md).

### What is checked

- **A** — one step `h = 0.1` against the dense polynomial
  `R(h)|ψ0>`.
- **B** — convergence to `e^{-H τ}|ψ0>` on a uniform grid.
- **C** — the paper's logarithmic grid: Heun fails when the step is above
  `2/λ_max`, while the implicit trapezoid step remains bounded.  The
  recorded grid has no step below the threshold, so the crossing itself is
  not located.

### Run

```bash
julia --project=. test/mps_bench/heun_heisenberg.jl [N] [tau_max] [P] [n]
# defaults: N = 10, tau_max = 10, P = 4, n = 4
```

### Results (N = 10, 1 thread)

`E0 = -4.258035207283`, `λ_max = 6.508035207283`, so
`h_crit = 2/λ_max = 0.307312`.

| check | value |
|---|---|
| one step, overlap error vs dense | 4.215e-08 |
| one step, MPS norm vs dense | 8.383933439888e-01 both |
| QN vs dense `|ΔE|` after one step | 3.1e-15 |
| convergence order (last two ratios, `n = 8→16`, `16→32`) | 2.29, 2.07 (asymptotic second order) |

On the log grid (`τ_max = 10`, `P = 4`, `n = 4`) all steps are already
slightly above `h_crit` (smallest `h = 0.3125`).  Heun decays at first, then
the unstable high-energy modes dominate: the norm reaches `1.22e+06` at step
15.  The trapezoid step on the same grid stays bounded (norm `2.99e-01` after
step 16).  Because no step below `h_crit` is included, this is a failure
demonstration, not a measurement of the threshold.

---

## Spectral (Gauss–Legendre) step (`spectral_heisenberg.jl`)

Implements the higher-order spectral variant: per panel, expand the state in
Legendre polynomials, enforce the integral equation at the Gauss–Legendre
nodes, and solve a single linear system for the Legendre coefficients.  See
[docs/spectral.md](../../docs/spectral.md) for the derivation.

### Algorithm

1. **Nodes and matrices** — Golub–Welsch Gauss–Legendre nodes/weights;
   `V[i,m] = P_{m-1}(x_i)`, `S[i,m] = ∫_{-1}^{x_i} P_{m-1}`, and the
   Legendre-basis integration matrix `S_leg = V \ S`.
2. **Preconditioned stage system** — the coefficient vector is an MPS on `L+1`
   sites, `|Ψ> = Σ_m |m> ⊗ |c_m>`, and the Legendre-basis system

   ```
   ((I_p - (h/2) shift S_leg) ⊗ I + (h/2) S_leg ⊗ H) |Ψ> = e_1 ⊗ |ψ_a>
   ```

   is solved with `ITensorMPS.linsolve` seeded with the rank-2 first-order
   Legendre–Euler guess (`nsweeps = 4`, `krylovdim = 20`).  The stage MPO has
   bond dimension `D_j + 1` (identity channel plus the `H` channel).
3. **Endpoint** — `endpoint = :quadrature` evaluates `|ψ_b> = |ψ_a> + h shift |c_0> - h H |c_0>` from the `m=0` slice; `:hw` evaluates the algebraically equivalent order-`2p` Hairer–Wanner linear combination without applying `H`; `:modal` sums all Legendre modes at `x = +1` for L-damping at the cost of order reduction (with `:auto` / `:hw_auto` switching automatically under stiffness or `maxdim` saturation).

`p = 1` reduces exactly to the implicit midpoint / trapezoid step.

### What is checked

- **A** — `p = 1` versus `trapezoid_step` on one panel (exact settings):
  `1e-12`.
- **B** — one panel `p = 4` versus the dense coefficient-system solve:
  `1e-10`.
- **B2** — QN-conserving (`conserve_qns = true`) `p = 4` parity versus dense run.
- **B3** — Hairer–Wanner `:hw` parity versus `:quadrature` (`p = 1, 4` dense and QN), `eval_stage_mps(x=1)` vs `:modal`, `stage_mode_norms`, `stage_rel_residual`, and shifted ground-state zero-norm guard.
- **C** — full evolution versus `e^{-τH}|ψ0>` for trapezoid `n = 4` and
  spectral `p = 2, 4, 6, 8`.
- **D** — the same with `cutoff = 1e-14`, `maxdim = 400`, to expose the
  high-order accuracy across `p = 2, 4, 6, 8`.
- **E** — a panel-by-panel table for `p = 4`.

### Run

```bash
julia --project=. test/mps_bench/spectral_heisenberg.jl [N] [tau_max] [P]
# defaults: N = 10, tau_max = 10, P = 4
```

### Results (N = 10, tau_max = 10, P = 4)

Paper cutoff `1e-10`:

| method | overlap err | E | χ | time [s] |
|---|---|---|---|---|
| trapezoid n=4 | 1.31e-03 | -4.2572885862 | 20 | 0.18 |
| spectral p=2 | 8.16e-03 | -4.2568403481 | 24 | 2.0 |
| spectral p=4 | 5.26e-04 | -4.2572464941 | 22 | 3.2 |
| spectral p=6 | 5.39e-04 | -4.2572464575 | 22 | 3.7 |

Tighter truncation `cutoff = 1e-14`, `maxdim = 400`:

| method | overlap err | χ | time [s] |
|---|---|---|---|
| spectral p=2 | 8.16e-03 | 42 | 0.9 |
| spectral p=4 | 1.04e-05 | 36 | 3.5 |
| spectral p=6 | 2.67e-06 | 36 | 4.7 |

Panel-by-panel, spectral `p = 4`, `cutoff = 1e-10`:

| panel | τ | h | E | overlap err | χ | time [s] |
|---|---|---|---|---|---|---|
| 1 | 1.25 | 1.25 | -4.0342732368 | 3.35e-03 | 18 | 0.66 |
| 2 | 2.50 | 1.25 | -4.1711547646 | 1.26e-04 | 24 | 0.85 |
| 3 | 5.00 | 2.50 | -4.2383799488 | 2.70e-04 | 25 | 0.95 |
| 4 | 10.0 | 5.00 | -4.2572464941 | 5.26e-04 | 22 | 0.95 |

### Observations

1. **At the paper's `cutoff = 1e-10` the truncation floor masks the spectral
   order.**  The per-panel MPS error is ~`1e-5`, so `p = 4` and `p = 6` give
   nearly the same final error (~`5e-4`), only ~2.5× better than trapezoid
   `n = 4`.
2. **With `cutoff = 1e-14` the high-order convergence appears.**  `p = 6`
   reaches `2.7e-6` at τ=10, ~500× better than trapezoid `n=4`, at roughly
   25× the time.
3. **`p = 2` is not competitive on these wide panels** (h up to 5): its
   4th-order error is worse than trapezoid `n = 4`.  `p = 4` and `p = 6` are
   the useful settings; at the tight truncation `p = 6` gives 4× smaller
   error than `p = 4` for about 35% more time, while at the paper cutoff the
   two are comparable.
4. **Legendre-basis preconditioning eliminates the high-`p` stage stall.**
   Formulating the stage system in the Legendre mode basis (`S_leg = V \ S`)
   and seeding `linsolve` with the first-order Legendre–Euler state allows
   `spectral_step` to converge in `nsweeps = 4`, `krylovdim = 20` across
   `p = 2, 4, 6, 8` (including at `N = 16` in `test/fig/compare_heisenberg.jl`;
   see `src/spectral.jl`).
5. **Timings** include the MPS sums and the stage solve; the spectral step is
   more expensive per panel than a trapezoid step.
