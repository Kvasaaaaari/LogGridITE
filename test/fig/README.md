# Fig. 1 comparison (`compare_heisenberg.jl`)

Reproduces the structure of Fig. 1 of the paper on a small chain (default
`N = 16`): CPU time versus τ, bond dimension inset, and overlap error versus
the exact imaginary-time-evolved state, comparing

- **TDVP** (`ITensorTDVP`, uniform `Δτ = 0.1`),
- **trapezoid** (`n = 4` steps per panel),
- **spectral** Gauss–Legendre (`p = 4` and `p = 5`, one system per panel),
  plus the same `p = 4` with `cutoff = 1e-14`, `maxdim = 400` to expose the
  truncation floor.

`p = 6` is omitted for `N = 16`: the stage DMRG solve stalls at a residual of
~0.15 (a rank-1 MPS fixed point) for this larger chain, while `p = 4` and
`p = 5` converge to ~1e-5.  At `N <= 12`, `p = 6` works; see the spectral
benchmark above.  This is a solver-convergence limitation of the stage
formulation, not a failure of the collocation formula.

Algorithm docs: [`docs/trapezoid.md`](../../docs/trapezoid.md),
[`docs/spectral.md`](../../docs/spectral.md),
[`docs/heun.md`](../../docs/heun.md).  The canonical record of the pilot's
parameters, results and caveats is
[`docs/benchmarks.md`](../../docs/benchmarks.md); this README owns the runner
and the artifact list.

## Files

| File | What |
|---|---|
| `compare_heisenberg.jl` | project-environment driver: exact reference, trapezoid, spectral, TDVP subprocess, plot |
| `compare_tdvp.jl` | TDVP baseline, run in the separate ITensorTDVP environment |
| `compare_exact.jl` | shared exact reference: sparse Hamiltonian + KrylovKit `exponentiate` (stdlib + KrylovKit only, so it loads in both environments) |
| `plot_compare.py` | reads the CSVs and writes `compare_N<N>.png` / `.pdf` |
| `data/` | generated CSVs and the plot |

## Why a subprocess for TDVP

`ITensorTDVP 0.4.10` pins `ITensors 0.6.23`, while this project uses
`ITensors 0.9.32`; the two cannot coexist in one environment.  The driver
therefore calls

```bash
julia --project=<ITensorTDVP project> test/fig/compare_tdvp.jl ...
```

The ITensorTDVP project defaults to
`~/Documents/code_projects/ITensor_libs/ITensorTDVP.jl`; override it with
`ITENSORTDVP_PROJECT`.

## Exact reference

`KrylovKit.exponentiate` is applied to the sparse Heisenberg Hamiltonian
(`2^N` state vector) — no custom Lanczos.  `KrylovKit` was added as a direct
dependency of the project for this reference.  For `N = 16`, `2^N = 65536`
and the sparse matrix has ~5.6e5 nonzeros; each τ reference takes
0.1–0.7 s.

## Run

```bash
julia --project=. test/fig/compare_heisenberg.jl 16 20 8
# [N] [tau_max] [P]; the recorded runs use P=8 because the first panel must be
# small enough for the trapezoid n=4 to be accurate at early τ.  The driver
# default is P=4; no P=4 control run is stored.
```

`τ_max = 20` and `P = 8` keep the whole comparison well under 30 min on this
machine.  The driver writes

```
test/fig/data/compare_tdvp.csv
test/fig/data/compare_trapezoid.csv
test/fig/data/compare_spectral_p4.csv
test/fig/data/compare_spectral_p5.csv
test/fig/data/compare_spectral_p4_tight.csv
test/fig/data/compare_N16.png
test/fig/data/compare_N16.pdf
```

## Results

The final numbers, the exact reference and the caveats are in
[`docs/benchmarks.md`](../../docs/benchmarks.md); this README does not
duplicate them.  What the pilot shows qualitatively:

1. **At the paper's cutoff the truncation floor masks the spectral order.**
   The spectral curve is the most accurate at early τ, but at late τ it
   flattens and ends up between TDVP and trapezoid; `p=4` and `p=5` are
   indistinguishable at this cutoff.
2. **With a tight truncation the spectral curve wins at late τ** — the
   expected high-order behavior, at roughly twice the CPU time.
3. **Trapezoid `n=4` is by far the cheapest per unit τ**, but its
   time-discretization error plateaus.
4. **TDVP with `Δτ=0.1`** is the best of the fixed-cutoff methods at late τ,
   but its error is flat from τ≈4 onward (time-discretization floor).
5. **`p=6` is not usable at N=16** with the current stage solve: it stalls at
   the rank-1 initial-guess fixed point, while `p=4` and `p=5` converge.
   At `N <= 12`, `p=6` works.

The full driver (including the one-time TDVP subprocess, the exact reference
at every τ and the `mps_to_vector` measurement) runs in ~15–20 min on this
machine, under the 30 min budget.  The `time` column in the CSVs is
stepper-only and excludes those costs, so the column sum is not the driver
wall time.

![Fig. 1 comparison for N=16](data/compare_N16.png)

The plot script can be rerun separately:

```bash
.venv/bin/python test/fig/plot_compare.py test/fig/data 16 20
```
