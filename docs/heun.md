# Explicit Heun step (`src/heun.jl`)

Status: production code for the explicit comparison arm; **not** the
recommended stepper for late-time imaginary evolution.  This note is the
canonical description of the method and its one recorded experiment; the
trapezoid and spectral methods are in [`trapezoid.md`](trapezoid.md) and
[`spectral.md`](spectral.md).

---

## 1. Method

Imaginary-time evolution is the linear ODE

$$
\frac{d|\psi\rangle}{d\tau}
=-(\hat H-s\hat I)|\psi\rangle
\equiv-\hat A|\psi\rangle ,
\qquad \hat A=\hat H-s\hat I ,
\tag{1}
$$

with the same shift convention as the trapezoid step (`s = E0` in the
Heisenberg benchmark; the paper's Anderson/METTS runs update it per step,
Appendix D).  The Heun step is the two-stage explicit Runge–Kutta method

$$
|\psi_*\rangle=(I-h\hat A)|\psi_k\rangle ,
\tag{2}
$$

$$
|\psi_{k+1}\rangle
=|\psi_k\rangle-\frac h2\hat A\bigl(|\psi_k\rangle+|\psi_*\rangle\bigr)
=\Bigl(I-h\hat A+\frac{h^2}{2}\hat A^2\Bigr)|\psi_k\rangle .
\tag{3}
$$

Equation (3) is the stability polynomial $R(z)=1-z+z^2/2$ with
$z=h\lambda$.  It is the explicit second-order counterpart of the trapezoid
rule, which has $R(z)=(1-z/2)/(1+z/2)$.  The paper calls Heun the
"second-order explicit predictor–corrector version of the trapezoid rule"
and uses it in Fig. 2 as the explicit method that fails once the step is too
large; Appendix A derives the forward-Euler threshold and the trapezoid
A-stability but does not print the Heun polynomial.

## 2. Stability

On the positive real axis, $|R(z)|\le 1$ only for $0\le z\le 2$.  Hence the
step is conditionally stable,

$$
h\le \frac{2}{\lambda_{\max}-\text{(shift)}} ,
\qquad
h_{\rm crit}=\frac{2}{E_{\max}-E_0}
\ \text{for the ground-state shift,}
\tag{4}
$$

the same real-axis threshold as forward Euler.  Heun is **not A-stable**:
for $z\to-\infty$, $R(z)\to+\infty$.  This matters for an unshifted
Hamiltonian with negative eigenvalues, where a large step amplifies the
high-lying modes instead of damping them.

## 3. Implementation

`src/heun.jl` exports one function:

```julia
heun_step(H, ψ, h;
          shift = 0.0,          # H_s = H - shift*I
          maxdim = 200, cutoff = 1e-10,
          alg = "densitymatrix", # MPO-MPS product
          add_alg = nothing,     # auto: directsum (dense) / densitymatrix (QN)
          normalize_state = false,
          outputlevel = 0)
```

The body applies the MPO twice per step: once to $|\psi_k\rangle$ for the
predictor (2), once to $|\psi_*\rangle$ for the corrector (3).  There is no
linear solve.  The additions go through `_add`, which uses `directsum` plus
`truncate` for dense indices and the density-matrix add for QN-conserving
indices, so the QN path is supported by the same code.  The function returns

```julia
(; state, predictor, info = (; dtau, shift, maxlinkdim))
```

and rejects `h <= 0`.  It does **not** normalize by default; the caller must
pass `normalize_state = true` if the state is to be renormalized after the
step.

## 4. Recorded experiment (N = 10)

`test/mps_bench/heun_heisenberg.jl` runs three checks on the Heisenberg chain
with `N = 10`, `τ_max = 10`, `P = 4`, `n = 4` per panel:

- **A — one step vs the dense polynomial.**  With `h = 0.1`, the MPS step is
  compared with $R(hA)\psi_0$ normalized.  Recorded overlap `4.215e-08`,
  norm `8.383933439888e-01` for both, QN energy difference `3.1e-15`.
- **B — second-order convergence.**  At `τ = 1`, `n = 4, 8, 16, 32`; the
  printed order estimates are `2.29` and `2.07` for the last two ratios
  (`n = 8→16` and `16→32`).  The script prints three ratios; the README
  quotes two.
- **C — log-grid failure.**  `E0 = -4.258035207283`,
  `λ_max = 6.508035207283`, `h_crit = 2/λ_max = 0.307312`.  The smallest
  step on the grid is `0.3125`, so **every** Heun step is already above the
  threshold; the norm reaches `1.22e+06` at step 15.  The trapezoid step on
  the same grid stays bounded (norm `2.99e-01` after step 16).

The experiment therefore demonstrates failure when all steps are above
`h_crit`; it does **not** locate the crossing, because no step below
`h_crit` is included.  The numbers are printed, not stored in a CSV, and the
script has no assertions — a green exit code is not evidence.

> **Status of the numbers.** The values above are transcribed from
> [`test/mps_bench/README.md`](../test/mps_bench/README.md) and the script
> header; they were produced before the 2026-11-02 audit and were not re-run.
> Treat them as `REQUIRES RERUN` if they are used in a publication.

## 5. Where it fits

| | Trapezoid | Heun | Spectral |
|---|---|---|---|
| linear solve | yes (`ITensorMPS.linsolve`) | no | yes |
| MPO applications / step | 1 | 2 | 1 combined MPO |
| order | 2 | 2 | `2p` |
| A-stable | yes | no | yes (collocation) |
| cost at fixed accuracy | low | low per step, unstable at large `h` | high per panel |

Heun is useful as the explicit control in the Fig. 2-style experiment: it is
cheap, second order, and fails in the documented way.  It is not a
replacement for the trapezoid step when the spectrum is stiff or the shift
is not tuned.

## 6. Related documents

- Code: [`src/heun.jl`](../src/heun.jl).
- Benchmark: [`test/mps_bench/heun_heisenberg.jl`](../test/mps_bench/heun_heisenberg.jl)
  and its results in [`test/mps_bench/README.md`](../test/mps_bench/README.md#explicit-heun-step-heun_heisenbergjl).
- Paper: Zima et al., arXiv:2606.02930, Eq. (4), Appendix A, Fig. 2.
- Shift and A-stability of the implicit step: [`trapezoid.md`](trapezoid.md) §1.
