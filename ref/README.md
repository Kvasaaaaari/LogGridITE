# Reference material

This folder collects **reference code and investigation notes** that are not
part of the production path.  Production code lives in
[`src/trapezoid.jl`](../src/trapezoid.jl) and calls the exported
`ITensorMPS.linsolve`.

| File | Contents |
|---|---|
| [`algorithm_tutorial.md`](algorithm_tutorial.md) | self-contained pedagogical tutorial expanding [`../docs/algorithm_overview.md`](../docs/algorithm_overview.md) with explicit Butcher tableaux, closed-form tridiagonal $\tilde S$, Stage-MPO channel matrices, and multi-index $(L, R) / (L_b, R_b)$ recurrences |
| [`itensor_symmetry.md`](itensor_symmetry.md) | investigation of QN / symmetry protection in ITensors and ITensorMPS (Index arrows, flux, block-sparse tensors, MPS, MPO, factorizations, fermions) |
| [`telum_symmetry_comparison.md`](telum_symmetry_comparison.md) | verification audit of `itensor_symmetry.md` and source-level comparison of ITensors Abelian QN protection vs. Telum.jl non-Abelian CGR/RMT protection |
| [`opsum_mpo_design.md`](opsum_mpo_design.md) | feasibility audit of porting ITensor's `OpSum` to Telum.jl, `svdMPO`/`qn_svdMPO` algorithm breakdown, non-Abelian IROP obstructions, and Tier A/B Telum MPO factory designs |
| [`mps_solvers_and_stiffness.md`](mps_solvers_and_stiffness.md) | pedagogical & complexity analysis of MPS linear solvers (`linsolve`, Option 1 vs. multi-MPS decoupling), `nsweeps`/`krylovdim` sizing, stiffness traps, and bond-dimension ($\chi$) dynamics |
| `stage_basis_toy.py` | dense numpy check of Stage-basis choice: $p=2$ stage matrices, rank-$r$ Galerkin reduction of the stage leg (raw mixed basis vs. modal), nodal vs. modal stage-bond singular values (`uv run python ref/stage_basis_toy.py`) |
| `custom_linsolver.jl` | `CustomLinsolver` module: hand-written `gmres_solve`, `linsolve_mps!`, `linsolve_mps`, plus a `trapezoid_step` built on this solver |
| `test_custom_linsolver.jl` | comparison of the custom solver with `ITensorMPS.linsolve` and with dense references |
| [`custom_linsolver.md`](custom_linsolver.md) | formulas, algorithm and delegation history of the custom solver |
| `bench_local.jl` | steady-state timing of dgemm, SVD, DMRG and trapezoid steps at $L = 16$ (dense and QN, 1 and $n$ BLAS threads) for choosing a local machine |
| `radau_iia_bench.jl` | prototype and benchmark of $p$-stage Radau IIA collocation (Legendre modal basis) vs. Gauss–Legendre collocation; `julia --project=. ref/radau_iia_bench.jl [stage1\|stage2\|all]` |
| `bug_mps.jl` | rank-adaptive BUG (caterpillar TTN) and parallel BUG steps on MPS, with `SolverDiagnostics.LocalSolveLog` records; reference for the pre-M7 cost audit ([`../reports/m7-cost-audit-2026-12-17.md`](../reports/m7-cost-audit-2026-12-17.md) §2.3, §6.2–6.4) |
| `bug_fig1.jl` | BUG-FIG1: rank-adaptive BUG with global Krylov expansion up to bond 512 (`bugF`) or `maxlinkdim(ψ) + 1` (`bug`) per vector on the $L = 100$ Fig. 1 task, one arm per process, errors against `refs_cache_v4_n16.jls`, one CSV row per step, continues from its checkpoint (stage `bugfig1` of `hpc/paper_samenode.sbatch`, submitted by `hpc/bugfig1_submit.sh`) |
| `bug_fig1_plot.py` | figure and summary table of [`../reports/bug-fig1-2026-12-26.md`](../reports/bug-fig1-2026-12-26.md) from the archived CSVs (`uv run python ref/bug_fig1_plot.py`) |
| `m7_crossover.jl` | pre-M7 equal-accuracy harness: trapezoid, spectral, TDVP, BUG/PBUG on the log grid against exact $L = 16$ / $L = 8$ references; modes `pilot`, `scan`, `time`, `batch` (header) |
| `m7_crossover_summary.py` | tables of the cost-audit report from `m7_crossover.jl` outputs, CSV export to `test/fig/data/m7_crossover_*.csv`, timed-job list (`--time-jobs`) |
| `m7_crossover_time.sh` | sequential timed reps of a job list (plain julia inside SLURM, `scripts/jrun` otherwise); run by the `m7time` stage of `hpc/paper_samenode.sbatch` |
| `m7_crossover_time_jobs.txt` | the timed points of the cost-audit report §5.2 (`--time-jobs` output with a header) |
| `dm_layout_probe.jl` | pre-M8 probe on the purified half-filled Hubbard chain: rank-adaptive BUG against two-site `linsolve` for the interleaved ($2L$ sites, $d = 4$) and the fused ($L$ sites, $d = 16$) layout of the same state; modes `check` (ED), `ref`, `refdiff` (two references against each other), `run`; `DM_MACS=1` counts operations |
| `dm_layout_time.sh` | sequential timed reps of a `dm_layout_probe.jl` job list; run by the `dmlayout` stage of `hpc/paper_samenode.sbatch` |
| `dm_lowt_pilot.sh` | counts-only pilot at lower temperature on Colab: $L = 6$ to $\beta = 8$ against ED, $L = 12$ to $\beta = 4$ against a reference whose error is measured by three others |
| `dm_layout_time_jobs.txt` | the timed points of the layout probe |
| `dm_lowt_time_jobs.txt` | the timed points at lower temperature, with the submit command |
| `dm_lowt_counts_colab.csv` | errors and operation counts of the low-temperature pilot on Colab (timing columns empty) |
| `dm_lowt_gapcheck_mac.csv` | errors and operation counts of four $L = 6$ points to $\beta = 8$, three of them missing from the timed list ([`../reports/m8-dm-layout-lowt-2026-12-23.md`](../reports/m8-dm-layout-lowt-2026-12-23.md) §4) |
| `dm_layout_counts_mac.csv` | errors and operation counts of the layout probe on the Mac, $L = 6$ and $12$ (timing columns empty) |
| `dm_layout_recount_mac.csv` | second Mac run of the BUG points, with the svd/qr of the expansion counted separately; also shows the run-to-run scatter of BUG |
| `dm_layout_checks_mac.csv` | distances between the $L = 12$ references, first-panel residuals and the DMRG seed test quoted in the report |
| `dm_layout_summary.py` | tables of [`../reports/m8-dm-layout-2026-12-22.md`](../reports/m8-dm-layout-2026-12-22.md) and [`../reports/m8-dm-layout-lowt-2026-12-23.md`](../reports/m8-dm-layout-lowt-2026-12-23.md) from the counts, and min / median walltimes and times at equal error from the `dmlayout` stage; `--panels` picks the temperature |
| `probe_solver_diag.jl` | replay of a METTS Dense-X trapezoid trajectory with solver diagnostics over `krylovdim` × `gmres_maxiter` × `nsweeps` arms (stage `probe_solver_diag` of `hpc/anderson_metts.sbatch`; report §7 a) |
| `refv4_merge.jl` | REF-V4: acceptance check of the $L = 100$ reference rebuilt at `cutoff_ref = 1e-14` for $\tau \le 16$ and its merge with `refs_cache_v3_n16.jls` into `refs_cache_v4_n16.jls` (stage `refmerge` of `hpc/paper_samenode.sbatch`) |
| `refv4_curves.py` | REF-V4: archived Fig. 1/2 and Radau curves with `err` up to the $\tau_{\max}$ of the rerun (4 or 16) taken from a rerun against the new reference; checks that $E$ and $\chi$ of rerun and archive agree (`uv run python ref/refv4_curves.py <archive> <rerun> <out>`) |
| `born_handoff_ed.py` | exact sampling efficiency $N_{\mathrm{eff}}/N_s$ of Born samples drawn at $\beta_0 = 1$ and cooled to $\beta \le 16$, Hubbard chains and 2-leg ladders up to 8 sites, ancillas projected on whole multiplets or on product states ([`../COLLAB.md`](../COLLAB.md) §6.2 R-29; `uv run python ref/born_handoff_ed.py`) |
| `born_handoff_ed.csv` | its output for all 11 clusters and fillings, $U = 8$ |
| `anderson_sector_dqmc.py` | determinant quantum Monte Carlo (no MPS) of the Anderson double occupancy, grand canonical against fixed $(N_\uparrow, N_\downarrow)$; `--check` compares with exact diagonalisation at $N_B = 3$ ([`../docs/metts.md`](../docs/metts.md) §7.4) |
| `probe_zx_arms.jl` | METTS-B single-step Z/X arm probe for the $\beta = 128$ paired Z↔X offset: from a production checkpoint, the same Z state under `maxdim_qn`, `n` and QN-shift-rule arms and the same X state under an `n` arm; D, E_rel, χ, discarded weight, paired deltas, infidelities (stage `probe_zx_arms` of `hpc/anderson_metts.sbatch`) |
| `tdvp_backstep_probe.jl` | one 2TDVP step of growing $\Delta\tau$ on $L = 8$ Heisenberg: the backward one-site substep amplifies the upper spectrum in imaginary time (report §6.1) |
| `telum_t4_payoff.jl` | TELUM-1 T4, Telum SU(2) and U(1) arms (`julia --project=env/telum`): Heisenberg $L = 32$ and Hubbard $L = 8$ DMRG at equal discarded weight, per sweep D, χ, discarded weight, matvecs and Telum cost counters; `T4_TIMING=1` / `T4_BLAS=openblas` for the `telumt4` stage of `hpc/paper_samenode.sbatch` ([`../docs/telum_migration.md`](../docs/telum_migration.md) §9.2) |
| `telum_t4_itensor.jl` | TELUM-1 T4, ITensor U(1) arm (root env), same systems, starts, truncation and CSV columns |
| `telum_t4_mac.csv` | T4 per-sweep rows of the three arms on the Mac at cutoff $10^{-6}, 10^{-8}, 10^{-10}$ (operation counts; timing columns empty) |

## Local machine benchmark

Run from the repository root on each candidate machine and compare the
printed `E =` values (equivalence) and timings:

```bash
julia --project=. ref/bench_local.jl 4 5
```

Two machines, 2026-12-15, OpenBLAS 0.3.30 (bundled), ITensors 0.9.32,
ITensorMPS 0.4.2, `threads = 1`, 5 timed runs after one warmup run:

- **Xeon**: `th-ws-7010m27` (Xeon W-2245, cascadelake, 5 physical cores in
  the session's affinity mask), module `julia/1.13.1`, commit `a607bd4`,
  default BLAS threads 5.
- **M4**: MacBook Air, Apple M4, Julia 1.13.2, commit `7c8a589` (differs from
  `a607bd4` only in `ref/` and `STATUS.md`), default BLAS threads 4.

Medians in seconds; ratio = Xeon / M4 (> 1: M4 faster).  The Xeon medians are
the 3-decimal values printed by the script, so the `dgemm` $n_\mathrm{BLAS} = 4$
ratio carries about 1% rounding.

| kernel | BLAS threads | Xeon | M4 | Xeon / M4 |
|---|---|---|---|---|
| `using ImaginaryTimeEvo, ITensors, ITensorMPS` (cold process) | – | 5.1–5.3 | not measured | – |
| dgemm $n = 2000$ | 1 | 0.150 | 0.288 | 0.52 |
| dgemm $n = 2000$ | 4 | 0.043 | 0.088 | 0.49 |
| `svdvals` $n = 1000$ | 1 | 0.258 | 0.164 | 1.57 |
| DMRG $L = 16$ dense | 1 | 0.293 | 0.126 | 2.33 |
| DMRG $L = 16$ QN | 1 | 0.481 | 0.206 | 2.33 |
| DMRG $L = 16$ dense | 4 | 0.365 | 0.108 | 3.38 |
| DMRG $L = 16$ QN | 4 | 0.496 | 0.208 | 2.38 |
| trapezoid $10 \times \Delta\tau = 0.1$ dense | 1 | 0.408 | 0.160 | 2.55 |
| trapezoid $10 \times \Delta\tau = 0.1$ QN | 1 | 1.474 | 0.621 | 2.37 |
| trapezoid $10 \times \Delta\tau = 0.1$ dense | 4 | 0.410 | 0.157 | 2.61 |
| trapezoid $10 \times \Delta\tau = 0.1$ QN | 4 | 1.496 | 0.628 | 2.38 |
| `test/runtests.jl` wall time, incl. compilation (210 tests, single run) | default | 177.9 | 83.4 | 2.13 |

Printed outputs are identical on both machines: DMRG $E = -6.9117371456$,
$\chi = 43$ (dense and QN); trapezoid $E = -6.5058776916$ (dense),
$-6.5058763578$ (QN), $\chi = 12$; `svdvals` $\sigma_\max = 63.097482$.
Analysis and caveats:
[`../reports/local-bench-m4-xeon-2026-12-15.md`](../reports/local-bench-m4-xeon-2026-12-15.md).

## Symmetry notes

[`itensor_symmetry.md`](itensor_symmetry.md) documents how ITensor enforces
Abelian quantum-number conservation (and optional fermionic signs), including
the rules that matter for this project:

- shared QN indices must have opposite arrows to contract;
- `Index` equality ignores `dir`, so `i == dag(i)`;
- `directsum` requires equal directions (the reason QN MPS addition uses the
  density-matrix algorithm);
- `setindex!` refuses wrong-flux blocks;
- block-sparse SVD/QR truncate per QN sector;
- `MPS(sites, states)` fixes the total-charge sector and the link QN blocks;
- `random_mps` on QN sites requires an initial state.

## Custom linear solver

The hand-written solver was removed from the production path to avoid
duplicating the library (see
[`custom_linsolver.md`](custom_linsolver.md) §11); it is kept here
because it exposes the local GMRES residual, the discarded weight and the
matvec count, which `linsolve` does not return.

Run the verification from the repository root:

```bash
julia --project=. ref/test_custom_linsolver.jl
```

Using the module from the project root:

```julia
using ITensors, ITensorMPS
include("ref/custom_linsolver.jl")
using .CustomLinsolver

res = CustomLinsolver.trapezoid_step(H, ψ, Δτ; shift = E0, maxdim = 200, cutoff = 1e-10)
x, info = CustomLinsolver.linsolve_mps(H, b, x0, a0, a1; maxdim = 200, cutoff = 1e-10, nsite = 2)
x, ginfo = CustomLinsolver.gmres_solve(A, b; krylovdim = 10, maxiter = 1)
```

## Verification summary

`test_custom_linsolver.jl` verifies 8 Heisenberg parity and unit-test groups
(2026-12-05, `ITensors 0.9.32` / `ITensorMPS 0.4.2` / `Julia 1.13.2`):

| check | result |
|---|---|
| single step, L = 10, Δτ = 0.1, dense | `rel_diff = 2.73e-16` (`4.794e-07` vs dense ED) |
| single step, L = 8, Δτ = 0.1, QN-conserving | `rel_diff = 7.72e-16` (`χ = 7/7`) |
| stiff steps, L = 12, Δτ ∈ {0.1..128} (dense & QN; H & H_s) | `rel_diff = 9.01e-16` to `1.22e-11` |
| panel grid (L = 10, τmax = 10, P = 4, n = 4), Néel & QN Dimer | `rel_diff = 2.18e-14` to `7.84e-14` (dense Dimer `cutoff=1e-14`: `1.34e-12`) |
| schedules, `nsite=1`, small/large `‖b‖`, `tol=1e-3`, `maxiter=2` | `rel_diff = 1.50e-14` to `1.05e-10` |
| complex `(a0, a1)` on real/complex `b` (dense & QN) | `rel_diff = 3.03e-15` to `1.18e-14` |
| spectral stage MPO (L = 10, p = 4, h = 16, dense & QN) | `rel_diff = 1.38e-11` (dense), `4.89e-15` (QN) |
| `gmres_solve` unit checks (real, complex, `b=0/x0≠0`, `2*I`) | error `0.00` to `5.09e-16`; `1` matvec on `2*I` |

The two solvers implement the same algorithm and agree to round-off / solver
tolerance across all tested Heisenberg regimes.

## Relation to the library

| step | custom (this folder) | ITensorMPS `linsolve` (production) |
|---|---|---|
| projected operator | incremental `L`, `R` environments; `noprime(L*Θ*H*R)` | `ProjMPO` |
| projected RHS | incremental `Lb`, `Rb` with `dag(prime(b, "Link"))` | `ReducedLinearProblem` / `ReducedConstantTerm` |
| local solve | Givens-QR `gmres_solve` (complex-promoting, KrylovKit `tol`) | `KrylovKit.linsolve` (GMRES) |
| truncation / split | `svd(...; maxdim, mindim, cutoff, lefttags, righttags)` / `factorize` | `replacebond!` / `orthogonalize!` |
| sweep control | 2-site/1-site `_sweep_forward_*!` / `_sweep_backward_*!` | `alternating_update` / `sweep_update` |

The custom version returns diagnostics that `linsolve` does not expose
(`maxlocalres`, `maxdiscarded`, `nmatvec`), which is the main reason to keep
it for experiments.
