# Pre-M7 cost audit: log-grid implicit steppers vs. TDVP and BUG

Date: 2026-12-17.  Agent: claude.  Scope: the pre-M7 verification ticket
"Computational Cost Audit — Log-Grid Implicit (Trapezoid / Spectral) vs. TDVP
& BUG".  Code at the working tree on top of `b1665d1` (uncommitted when written).

**Run status and platforms (2026-12-17).**  The local runs were stopped on
the user's instruction after the Mac ran out of memory.  Interrupted runs are
not method failures: a row of a `*_runs.csv` is written only when its run
ends, so every row is a finished trajectory, and the run in progress when a
process stopped left no row.  **No Mac walltime is used in this report.**  The
scans ran with up to 13 julia processes at once on 10 cores and 16 GiB
for their whole duration, not only during
the memory exhaustion at 18:00–18:50, and the pilots ran in the same queue;
every scan and pilot walltime, and every walltime share derived from them,
is distorted by that contention.  Scans that stopped before their
$n_{\max}$ are read from `outputs/_interrupted/m7_crossover/` (inventory:
`INVENTORY.md` there) and carry status *stopped* in the summary tables (§9).
hub8 short, `tdvp1t`, every `*_sw4` arm but heis16 long spec6, the cutoff
floor checks, the `bugF`/`pbugF` arms (the uncapped-expansion numbers of §6
come from the heis16 long `*_oldexpand` scans), 9 of the 12 heis16
`nsweeps = 1` pilot runs and the hub8 one never ran or did not finish; they are to run on the Mac through `scripts/jrun`, batched in one
process per job list, and the placeholders that depend on them stay open.

Platform tags: **[Mac]** Apple M4 runs of this audit (operation counts,
residuals, errors and ranks only; peak RSS was not recorded); **[Colab]**
Colab High-RAM CPU (non-timing probes; none yet); **[kng]** LMU `kng`
cluster (every timing of §5 and of the COLLAB table, from one
`hpc/paper_samenode.sbatch` job, not yet run; earlier results quoted from
the repository name their job or node); **[theory]** analytic counts and
sizes (§2).  A tag on a section, table or list item covers every number in it.

Contents: §1 summary · §2 theoretical FLOP and memory audit · §3 inner-solver
instrumentation · §4 Krylov budget (does $m_K$ grow or saturate) · §5
equal-accuracy crossover · §6 side findings · §7 cluster probes prepared ·
§8 caveats and open items · §9 data and reproduction.

---

## 1. Summary

<!-- SUMMARY -->

---

## 2. Theoretical FLOP and memory audit

[theory] except the $\chi_{\mathrm{stage}}$ values of §2.5, which are [kng]
measurements quoted from `ref/mps_solvers_and_stiffness.md`.

### 2.1 Conventions

- Counts are leading-order multiply–adds (MAC; 1 MAC = 2 flop) for **dense**
  tensors.  With `conserve_qns = true` every term shrinks by a block-sparsity
  factor that depends on the sector distribution; the *ratios* between methods
  below are unchanged to leading order only when the sector structure is the
  same, which it is not for the stage-MPS (zero-flux `Stage` index) or the
  BUG augmented bases (two QR-generated index halves).
- $L$ sites, local dimension $d$, MPO bond dimension $D$ ($D_W$ in the
  ticket), state bond dimension $\chi$; for coupled spectral the solved MPS has
  $L+1$ sites, MPO bond $D+1$ and bond $\chi_s = \chi_{\mathrm{stage}}$.
- **Contraction order is the one ITensorMPS uses.**  `ProjMPO` /
  `ProjMPO_MPS` apply $H_{\mathrm{eff}}$ by contracting the local tensor
  sequentially with the left environment, each MPO tensor, then the right
  environment (`product` → `contract(P, v)`; ITensorMPS 0.4.x).  Every count
  below assumes that order.
- SVD of an $m\times n$ matrix ($m \ge n$) with both factors:
  $\approx 2mn^2 + 11 n^3$ MAC (Golub–Van Loan R-SVD; LAPACK `gesdd` is in
  this range); Householder QR: $mn^2 - n^3/3$ MAC.  These constants matter for
  the BUG-vs-TDVP SVD comparison only; the $\chi$- and $d$-powers do not
  depend on them.
- $m_K$: GMRES operator applications per local linear solve (trapezoid,
  spectral; KrylovKit `linsolve`).  $m_L$: Lanczos operator applications per
  local exponential (TDVP, BUG; KrylovKit `exponentiate`).  Both are measured
  (§3–§5); neither is a constant.

### 2.2 Local kernels

| Kernel | Leading MAC | $d=2, D=5, \chi=108$ (Heisenberg $L=100$) | $d=4, D=6, \chi=108$ |
|---|---|---|---|
| two-site matvec (trapezoid, 2TDVP) | $2Dd^2\chi^3 + 2D^2d^3\chi^2$ | $5.51\times10^7$ (unit) | $2.96\times10^8$ (unit) |
| one-site matvec (1TDVP, PBUG, 2TDVP backward step) | $2Dd\chi^3 + D^2d^2\chi^2$ | 0.48× | 0.23× |
| bond matvec (1TDVP backward step) | $2D\chi^3$ | 0.23× | 0.05× |
| BUG K-step core $(2\chi, d, \chi)$ | $6Dd\chi^3 + 2D^2d^2\chi^2$ | 1.42× | 0.66× |
| two-sided augmented core $(2\chi, d, 2\chi)$ | $16Dd\chi^3 + 4D^2d^2\chi^2$ | 3.75× | 1.73× |
| one-sided core $(a\chi, d, \chi)$, $a = 3, 4$ | $(a^2+a)Dd\chi^3 + aD^2d^2\chi^2$ | 2.81×, 4.66× | 1.30×, 2.14× |
| two-sided core $(a\chi, d, a\chi)$, $a = 3, 4$ | $2a^3Dd\chi^3 + a^2D^2d^2\chi^2$ | 12.6×, 29.6× | 5.7×, 13.5× |
| spectral bulk two-site, $D+1$, $\chi_s = 145 / 161 / 200$ | $2(D{+}1)d^2\chi_s^3 + 2(D{+}1)^2d^3\chi_s^2$ | 2.88× / 3.91× / 7.39× | 2.76× / 3.71× / 6.91× |
| two-site SVD $(d\chi)\times(d\chi)$ | $\approx 13\,d^3\chi^3$ | 2.38× | 3.55× |
| BUG basis QR $[U \mid K]$, $(2\chi d)\times 2\chi$ | $\approx 8d\chi^3 - \tfrac{8}{3}\chi^3$ | 0.31× | 0.12× |
| BUG truncation SVD $(2\chi d)\times 2\chi$ | $\approx 16d\chi^3 + 88\chi^3$ | 2.75× | 0.65× |
| `apply(H, ψ; alg = "densitymatrix")`, per site | $\approx 4D^2d\chi^3 + 4D^3d^2\chi^2 + 13d^3\chi^3$ | 7.38× | 6.55× |
| environment-first order with pre-merged $W_jW_{j+1}$ | $Dd^4\chi^3$ | 1.83× | 6.55× |

(Ratios are to the two-site matvec in the same column; computed with the
formulas in this table.)

### 2.3 Cost per time step or panel

Per step means one full time step of size $\Delta\tau$ on the whole chain.

- **2TDVP** (ITensorMPS `tdvp`, `nsite = 2`, order 2 = forward + backward
  half-sweep with $\Delta\tau/2$ each):
  $2(L-1)\,[m_L\,\mathrm{mv}_2 + \mathrm{SVD}_2 + \mathrm{env}] + 2(L-2)\,m_L'\,\mathrm{mv}_1$.
  The $2(L-2)$ backward one-site steps evolve with $e^{+\Delta\tau H_{\mathrm{eff}}/2}$
  (§6.1).
- **1TDVP + global Krylov expansion** (`expand(...; alg = "global_krylov",
  krylovdim = 2)` then `tdvp(...; nsite = 1)`):
  $2\,L\,\mathrm{dm}(\chi) + L\,\mathrm{eig}(d\chi_e)$ for the expansion, then
  $2L\,m_L\,\mathrm{mv}_1(\chi_e) + 2(L-1)\,m_L\,\mathrm{mv}_0(\chi_e) + 2L\,\mathrm{QR}$,
  where $\chi_e \le 3\chi$ is the expanded bond (library default cap
  `maxdim = maxlinkdim(ψ) + 1` per Krylov vector).  1TDVP does not truncate;
  without an explicit `truncate!` the bond keeps the expanded size (§6.2).
- **Rank-adaptive BUG** (`ref/bug_mps.jl`, caterpillar TTN rooted at site $L$,
  first order): expansion as above, then $(L-1)$ K-steps on cores
  $(2\chi_e, d, \chi_e)$ — $m_L\,\mathrm{mv}_K + \mathrm{QR} + \mathrm{env}_{\mathrm{aug}}$
  with $\mathrm{env}_{\mathrm{aug}} \approx 16Dd\chi_e^3 + 4D^2d^2\chi_e^2$
  (environments on $\le 2\chi_e$ bases) — one Galerkin step at the root, one
  truncation sweep of $L$ SVDs $(2\chi_e d)\times 2\chi_e$.  No backward step.
  On a caterpillar the K-step core has **one** augmented bond, so its matvec
  is $3\times$ the one-site matvec, not $8\times$; $8\times$ is the
  two-sided core $(2\chi, d, 2\chi)$ of a node with two augmented virtual
  bonds (matrix BUG S-step, or a TTN root placed in the chain interior).
- **Parallel BUG** (`ref/bug_mps.jl`, first order): expansion, then $L$
  independent one-site evolutions $m_L\,\mathrm{mv}_1(\chi_e)$ with the old
  ($\psi^0$) environments — rank $\chi_e$, no augmented S-step, no backward
  step, embarrassingly parallel — then assembly $O(d^2\chi_e^3)$ per site and
  the same truncation sweep as BUG.  Step rejection and the second-order
  pre-augmented variant are not implemented; for the latter the one-sided /
  two-sided $a\chi$ rows of §2.2 give the matvec factor ($a=2$: 3× or 8×;
  $a=3$: 6× or 27×; $a=4$: 10× or 64× of the one-site matvec).
- **Implicit trapezoid** (`src/trapezoid.jl`, order 2): A1 right-hand side
  $L\,\mathrm{dm}(\chi)$ + one MPS addition; A2
  $N_{\mathrm{sw}}(L-1)\,[m_K\,\mathrm{mv}_2 + \mathrm{SVD}_2 + \mathrm{env}]$
  (`ITensorMPS.linsolve`, `nsite = 2`; projecting $b$ adds
  $O(d^2\chi^3)$ per bond).  At $L = 100$, $d = 2$, $D = 5$ the A1
  `densitymatrix` apply alone is $\approx 7.4$ two-site matvecs per site,
  i.e. comparable to one sweep at $m_K \approx 7$.
- **Coupled spectral, Option 1** (`src/spectral.jl`, order $2p$, $L+1$ sites):
  $N_{\mathrm{sw},2}\,(L)\,[m_K\,\mathrm{mv}_2(D{+}1, \chi_s) + \mathrm{SVD}_2(\chi_s) + \mathrm{env}]
  + N_{\mathrm{sw},1}\,(L{+}1)\,[m_K\,\mathrm{mv}_1(D{+}1, \chi_s) + \mathrm{QR} + \mathrm{env}]$
  plus the endpoint (`:hw` / `:modal`: a weighted sum of the $p$ coefficient
  MPS, $O(p\,L\,d\,\chi_s^3)$ with truncation) and the stage-MPO build.  The
  hybrid `2×2s + 1×1s` schedule replaces one two-site sweep by a one-site
  sweep ($\approx 0.5\times$ the matvec at $d = 2$, no SVD).  The local
  problem is non-Hermitian ($A, B$ built from $\tilde S$), so GMRES is
  required; Hermitian Lanczos/CG is not applicable.  The trapezoid operator
  $a_0 I + a_1 H_s$ is Hermitian, and positive definite whenever
  $1 + c(E_{\min} - s) > 0$, so CG would apply there; the code uses GMRES
  (KrylovKit default) with a full $(m_K{+}1)$-vector basis.

**`(Stage, Site 1)` boundary.**  With the trivial left bond, the sequential
order gives
$(D{+}1)\,p\,d\,\chi_s^2 + 2(D{+}1)\,p\,d^2\chi_s + 2p^2d\chi_s$
MAC per matvec ($\Theta\cdot R$, then $W_1$, then the stage MPO tensor with
link dimension 2).  `docs/spectral.md` §5.2 wrote
$O(m_K(p d\chi^2 + p^2 d^2\chi))$: the leading term misses the factor
$D{+}1$ and the second term should be $(D{+}1)pd^2\chi + p^2 d\chi$.  The
boundary is $O(\chi_s^2)$ and negligible against the $L-1$ bulk bonds in
either form.

### 2.4 Reconciling $O(\chi^3 d^4)$ with `docs/spectral.md` §5.2

- In the sequential order the two-site matvec is
  $2Dd^2\chi^3 + 2D^2d^3\chi^2$.  No $d^4$ appears.
- $Dd^4\chi^3$ is the cost of a different order: pre-merge $W_jW_{j+1}$
  (physical dimension $d^2$), contract it with an environment first, then
  apply the result to $\Theta$.  That order is $d^2/2$ times the sequential
  $\chi^3$ term: 1.8× at $d = 2$ and 6.6× at $d = 4$ (§2.2 last row).  The
  "spectral summary note" figure $O(\chi^3 d^4)$ is therefore an upper bound
  for a contraction order ITensorMPS does not use, not the cost of
  `spectral_step`.
- `docs/spectral.md` §5.2 said the $d^4$ factor "appears only in the
  subleading $O(\chi^2)$ term".  In the sequential order that term is
  $2(D{+}1)^2d^3\chi_s^2$; $d^4$ would appear there only with a pre-merged
  two-site MPO ($(D{+}1)^2d^4\chi_s^2$).  §5.2 also omitted the two-site SVD,
  $\approx 13\,d^3\chi_s^3$ per bond, which for $d \ge 4$ is larger than one
  matvec (§2.2).  The correct per-sweep cost is
  $(L-1)\,[\,m_K(2(D{+}1)d^2\chi_s^3 + 2(D{+}1)^2d^3\chi_s^2) + c_{\mathrm{svd}}d^3\chi_s^3\,]$
  plus the boundary term above.  §5.2 is corrected in this change; the full
  formula in `docs/algorithm_overview.md` §6.1 was already right, and only gains
  the statement that $\chi$ there is $\chi_s$ for spectral.

### 2.5 Bond-dimension inflation of coupled spectral

No document in the repository states that `spectral_step(:coupled)` has
zero bond inflation: `docs/spectral.md` §5.2, `docs/algorithm_overview.md`
§4.2 and `ref/mps_solvers_and_stiffness.md` §2.2/§4.2 all state
$\chi_{\mathrm{stage}} \sim r_{\mathrm{mode}}\chi_{\mathrm{state}}$.  The
grouping of coupled spectral with trapezoid as "zero inflation" in the prior
comparison note is wrong; trapezoid has no auxiliary bond, spectral does.

With the [kng] L = 100 numbers of `ref/mps_solvers_and_stiffness.md` §2.2/§4.2
(cluster jobs listed there; $\chi_{\mathrm{state}} \approx 108$):

| arm | $\chi_{\mathrm{stage}}$ | $(\chi_s/\chi)^3$ | bulk matvec vs. trapezoid matvec at $\chi$ ($d=2, D=5$) |
|---|---|---|---|
| baseline | 200 | 6.35 | 7.39× |
| `:modal` | 161 | 3.31 | 3.91× |
| `modal-hyb` | 145 | 2.42 | 2.88× |

The extra factor beyond $(\chi_s/\chi)^3$ is $(D{+}1)/D = 1.2$ on the
$\chi^3$ term.  Per panel, spectral pays this factor times its sweep count
and $m_K$; it recovers it only through fewer panels or substeps at equal
accuracy (order $2p$ and A-/L-stability).  That trade is what §5 measures.

### 2.6 Memory

Peak resident memory per method (dense Float64, 8 B per entry; QN reduces
each term by its sector factor):

| Term | Size | $L = 100$, $d = 2$, $D = 5$, $\chi = 108$ |
|---|---|---|
| MPS | $L\,d\,\chi^2$ | 19 MB |
| `ProjMPO` environment cache (both sides) | $\approx L\,D\,\chi^2$ | 47 MB |
| same, spectral at $\chi_s = 200$, $D+1$ | $(L{+}1)(D{+}1)\chi_s^2$ | 194 MB |
| GMRES basis (`krylovdim` $k$) | $(k{+}1)\,d^2\chi^2$ | 4.1 MB ($k = 10$); spectral $k = 15$, $\chi_s = 200$: 20 MB |
| Lanczos basis in `exponentiate` (`krylovdim` $k$) | $(k{+}1)\,d^2\chi^2$ (2TDVP) | 11.5 MB ($k = 30$) |
| intermediate $L\cdot\Theta$ in a two-site matvec | $D\,d^2\chi^2$ | 1.9 MB |
| `densitymatrix` apply environments (trapezoid A1, global Krylov expansion) | $L\,D^2\chi^2$ | 233 MB |
| BUG environments on augmented bases | $\approx 4\,L\,D\,\chi_e^2$ | 4× the `ProjMPO` cache at $\chi_e$ |
| PBUG, threaded | one Krylov basis and local intermediate per thread | |

So peak memory is set by environment caches and, for every method that
calls `apply(...; alg = "densitymatrix")` (trapezoid A1, the expansion for
1TDVP and BUG), by the $L D^2 \chi^2$ density-matrix environments, not by the
Krylov bases.

### 2.7 Ticket statements checked

| Statement in the ticket | Verdict |
|---|---|
| BUG "8×" core contraction | 8× holds for a two-sided augmented core $(2\chi,d,2\chi)$.  On an MPS caterpillar rooted at an end, each K-step core has one augmented bond: 3× the one-site matvec, 1.42× (d=2) / 0.66× (d=4) the two-site matvec. |
| BUG "8χ³" SVD | The augmented-basis QR/SVD acts on a $(2\chi d)\times 2\chi$ matrix: $O(d\,(2\chi)^3) = 8d\chi^3$ — the factor $d$ is missing.  Against the two-site SVD $O(d^3\chi^3)$ the ratio is $8/d^2$: BUG's factorization is 2× costlier at $d = 2$ and 2× cheaper at $d = 4$ in leading order (with the R-SVD constants of §2.2: 1.15× and 0.18×). |
| PBUG rank-χ S-step | Yes: all local problems use the old rank-$\chi$ (here $\chi_e$) bases; the augmented $2\chi$ object is assembled, not evolved.  Not implemented: step rejection; second-order pre-augmentation. |
| Second-order PBUG 2χ → 3χ/4χ | Cost factor depends on whether the augmentation is one- or two-sided (§2.2 rows): 6×/10× or 27×/64× of the one-site matvec. |
| Trapezoid "A1 `apply + add`" | A1 is not negligible: at $L = 100$, $d = 2$ the `densitymatrix` apply is $\approx 7.4$ two-site matvecs per site (§2.3). |
| Spectral $\chi_{\mathrm{stage}} = r_{\mathrm{mode}}\chi$ | Consistent with the repository documents and §2.5. |
| Spectral GMRES vs. Hermitian Lanczos | The stage operator is non-Hermitian, so GMRES is required.  Trapezoid's operator is Hermitian (CG-eligible); not exploited. |
| $O(\chi^3 d^4)$ vs. §5.2 | §2.4: $d^4$ arises only for a pre-merged two-site MPO with environment-first order; ITensorMPS's order gives $d^2\chi^3$ and $d^3\chi^2$; §5.2 corrected. |

---

## 3. Inner-solver instrumentation

New module `src/solver_diagnostics.jl` (`ImaginaryTimeEvo.SolverDiagnostics`),
ITensor/KrylovKit only, opt-in through `diagnostics = true` on
`trapezoid_step` and `spectral_step` (and the `instrumented_*` helpers for
TDVP/BUG harnesses):

- **Per local solve** (`LocalSolveLog`): KrylovKit `numiter`, `numops`,
  $m_K = \texttt{numops} - 2$ for GMRES (one operator application for the
  initial residual and one for the final residual are not Krylov vectors;
  $m_K = 0$ when `numiter = 0`), the absolute and relative local residual
  `normres / ‖b_loc‖`, `converged`, the local dimension, sweep and bond, and
  the walltime split: environment/projection time before the solve
  (`t_env`), time inside the operator (`t_matvec`), the remainder of the
  Krylov solve (`t_gmres_other`: orthogonalisation, Hessenberg, basis
  storage) and the factorisation after it (`t_factor`: SVD/QR and
  environment update, closed by an `ITensorMPS` observer).
- **Ceiling flag:** a solve is "at the ceiling" when it is unconverged and
  $m_K \ge$ `krylovdim · maxiter`, i.e. KrylovKit stopped because the budget
  ran out, silently under `verbosity = 0`.
- **Per step:** `global_rel_residual` $= \|(a_0 I + a_1 H)x - b\|/\|b\|$ for
  trapezoid (exact inner-product expansion, `linear_rel_residual`; floor
  $\approx 10^{-8}$ from cancellation) and $\|\mathcal M\Psi - \Psi_0\|/\|\Psi_0\|$
  for spectral (`stage_rel_residual`, max over blocks for `:schur`), plus
  walltimes `t_rhs` (A1, trapezoid) / `t_setup` (spectral), `t_linsolve`,
  `t_endpoint` and `t_residual` (excluded from every reported walltime).
- **No change to the numerics:** the updater calls the same
  `KrylovKit.linsolve` with the same arguments.  The new testset
  "Solver diagnostics (R-26)" in `test/runtests.jl` checks bitwise-identical
  states with diagnostics on and off (trapezoid, spectral coupled and Schur,
  2TDVP, 1TDVP), the local-solve counts ($2\cdot N_{\mathrm{sw}}(L-1)$ for a
  two-site linsolve; $2(L-1) + 2(L-2)$ and $2L + 2(L-1)$ for 2TDVP and 1TDVP),
  $m_K \le$ `krylovdim`, $m_K = \texttt{numops} - 2$, the global residual
  against a dense residual, and that `krylovdim = 2` is flagged as ceiling.
- **Drivers:** `scripts/compare_heisenberg.jl` gains `ITE_SOLVER_DIAG=1`
  (writes `*_solverdiag.csv` next to each trapezoid/spectral CSV; the
  global-residual time is subtracted from the reported `t`);
  `ref/probe_solver_diag.jl` replays a METTS Dense-X trapezoid trajectory
  with diagnostics (§7).  Both are off by default.


---

## 4. Krylov budget: does $m_K$ grow with $\Delta\tau$ or saturate at `krylovdim = 10`?

All measurements in §4 are [Mac] operation counts, residuals and errors.

**Setup** (`ref/m7_crossover.jl pilot`, CSV in §9).  heis16 ($L = 16$
Heisenberg, $d = 2$, $\Lambda = 10.66$) and hub8 ($L = 8$ Fermi–Hubbard,
$t = 1$, $U = 4$, $d = 4$, $\Lambda = 24.47$), long horizon ($\tau_{\max} = 64$,
$P = 10$ log panels: with $n = 1$ substep per panel $\Delta\tau\Lambda$ runs
from 1.33 to 341 for heis16 and from 3.06 to 783 for hub8) and the heis16
short horizon ($\tau_{\max} = 1$, $P = 5$, $\Delta\tau\Lambda \le 5.3$);
$n \in \{1, 4\}$; `krylovdim` $\in \{10, 20, 40\}$, `gmres_maxiter = 1`;
cutoff $10^{-10}$.  Trapezoid: `nsweeps = 2`, `gmres_tol = 1e-12`.  Spectral
$p = 6$: 2 two-site + 1 one-site sweeps, `tol_sweep1 = 1e-4`,
`gmres_tol = 1e-9`, `endpoint = :hw_auto`.  Mean $m_K$ is per local solve;
"ceiling" is the fraction of local solves that stopped unconverged at
`krylovdim` (§3).

**Table 4.1** [Mac] — per panel, $n = 1$ (the two first panels have the same
width; one is shown).

| heis16, $\Delta\tau\Lambda$ | 1.33 | 2.67 | 5.33 | 10.7 | 21.3 | 42.6 | 85.3 | 171 | 341 |
|---|---|---|---|---|---|---|---|---|---|
| trap, kd 40: mean $m_K$ | 6.0 | 8.0 | 9.2 | 12.3 | 13.5 | 16.8 | 18.8 | 21.0 | 22.1 |
| trap, kd 40: ceiling | 0 | 0 | 0 | 0 | 0 | 0.03 | 0.12 | 0.12 | 0.30 |
| trap, kd 10: ceiling | 0 | 0.18 | 0.65 | 0.70 | 0.62 | 0.62 | 0.67 | 0.73 | 0.75 |
| spec6, kd 40: mean $m_K$ | 2.3 | 3.0 | 4.3 | 6.5 | 8.8 | 11.0 | 11.1 | 9.5 | 10.1 |
| spec6, kd 10: ceiling | 0 | 0 | 0 | 0.26 | 0.43 | 0.47 | 0.47 | 0.38 | 0.38 |

| hub8, $\Delta\tau\Lambda$ | 3.06 | 6.12 | 12.2 | 24.5 | 48.9 | 97.9 | 196 | 392 | 783 |
|---|---|---|---|---|---|---|---|---|---|
| trap, kd 40: mean $m_K$ | 8.0 | 9.7 | 12.6 | 16.4 | 19.7 | 14.9 | 24.6 | 18.4 | 25.3 |
| trap, kd 40: ceiling | 0 | 0 | 0 | 0 | 0.11 | 0.14 | 0.46 | 0.36 | 0.46 |
| trap, kd 10: ceiling | 0.29 | 0.64 | 0.64 | 0.75 | 0.79 | 0.82 | 1.00 | 0.96 | 0.96 |
| spec6, kd 40: mean $m_K$ | 3.7 | 4.3 | 6.1 | 9.2 | 12.2 | 14.7 | 13.9 | 12.4 | 7.3 |
| spec6, kd 10: ceiling | 0 | 0.02 | 0.26 | 0.40 | 0.46 | 0.54 | 0.54 | 0.44 | 0.34 |

**Table 4.2** [Mac] — whole trajectory (max over panel edges; global
residual = max over steps; $\sigma_H^2$ at $\tau_{\max}$).  Entries are
kd = 10 / 20 / 40; "(all)" = the same value for the three.

| run | operator applications (ratio kd 40 : kd 10) | ceiling | final-sweep max local res. | max global res. | max_err | $\sigma_H^2$ |
|---|---|---|---|---|---|---|
| heis16 long, trap, $n=1$ | 5388 / 7243 / 9048 (1.68×) | 0.49 / 0.28 / 0.06 | 5.7e-8 / 3.4e-9 / 1.7e-12 | 1.583e-3 (all) | 4.7776e-2 (all) | 6.652e-4 (all) |
| heis16 long, trap, $n=4$ | 17855 / 21811 / 22933 (1.28×) | 0.28 / 0.11 / 0 | 2.7e-9 / 4.5e-11 / 1.0e-12 | 4.33e-4 (all) | 2.4308e-3 (all) | 3.633e-8 (all) |
| heis16 long, spec6, $n=1$ | 6120 / 7718 / 8412 (1.37×) | 0.24 / 0.11 / 0.001 | 4.2e-7 / 2.1e-8 / 1.0e-9 | 2.30e-3 / 2.19e-3 / 2.19e-3 | 8.9748e-5 (all) | 1.835e-8 / 1.840e-8 / 1.840e-8 |
| heis16 long, spec6, $n=4$ | 17158 / 18749 / 18839 (1.10×) | 0.09 / 0.007 / 0 | 1.2e-7 / 3.7e-9 / 1.0e-9 | 5.54e-4 (all) | 2.0506e-4 (all) | 1.833e-7 (all) |
| heis16 short, trap, $n=1$ | 2327 / 2482 / 2482 (1.07×) | 0.17 / 0 / 0 | 2.2e-11 / 1.2e-12 / 1.2e-12 | 4.35e-5 (all) | 4.7668e-2 (all) | 0.240 (all) |
| heis16 short, trap, $n=4$ | 7093 (all) (1.00×) | 0 (all) | 1.1e-12 (all) | 3.63e-5 (all) | 2.4280e-3 (all) | 0.287 (all) |
| heis16 short, spec6, $n=1$ / $n=4$ | 2085 / 5721 (all) (1.00×) | 0 (all) | 9.8e-10 / 1.0e-9 (all) | 3.23e-5 / 4.68e-5 (all) | 7.2424e-5 / 2.1123e-4 (all) | 0.290 (all) |
| hub8 long, trap, $n=1$ | 2916 / 3986 / 4858 (1.67×) | 0.71 / 0.38 / 0.15 | 1.9e-7 / 6.8e-9 / 4.2e-10 | 1.76e-3 (all) | 4.5094e-2 (all) | 6.470e-4 (all) |
| hub8 long, trap, $n=4$ | 9913 / 12536 / 14533 (1.47×) | 0.44 / 0.21 / 0.02 | 3.0e-8 / 8.3e-10 / 2.1e-12 | 5.93e-4 (all) | 2.1544e-3 (all) | 1.546e-7 / 1.546e-7 / 1.550e-7 |
| hub8 long, spec6, $n=1$ | 3512 / 4393 / 5203 (1.48×) | 0.30 / 0.16 / 0.03 | 1.6e-6 / 1.1e-7 / 2.2e-9 | 4.53e-3 (all) | 6.756e-5 / 6.543e-5 / 6.543e-5 | 1.570e-7 (all) |
| hub8 long, spec6, $n=4$ | 9936 / 11689 / 12249 (1.23×) | 0.15 / 0.04 / 0 | 3.5e-7 / 2.3e-8 / 1.0e-9 | 1.10e-3 (all) | 1.4452e-4 (all) | 7.311e-7 / 7.339e-7 / 7.339e-7 |

On the short horizon the exact state at $\tau = 1$ is not an eigenstate, so
$\sigma_H^2$ there is not a convergence measure (§8, item 5).

**Scope of the answer below.**

- (a) **Systems.**  heis16 long and short horizon and hub8 long horizon,
  trapezoid and spectral $p = 6$, $n \in \{1, 4\}$ substeps per panel,
  `krylovdim` 10 / 20 / 40, two sweeps ([Mac]; the `nsweeps = 1` runs are
  item 5).  **Not covered:** the $N_B = 29$, $\beta = 128$ METTS Dense-X
  late panels and $L = 100$ Spec $p = 6$ `hw_auto` / `fast-v2` from the
  ticket.  Both are only prepared (§7); at $L = 100$, $\Delta\tau\Lambda$
  reaches $\approx 8.8\times10^{3}$, beyond the 341 (heis16) and 783 (hub8)
  covered here.
- (b) **Metric.**  "Same result" means equal max_err — max over the $P$
  panel edges of $\sqrt{1 - |\langle\psi|\psi_{\mathrm{ex}}\rangle|^2}$
  against the exact (ED) state vector — and equal max global relative
  residual (§3), each to the digits of Table 4.2; $\sigma_H^2$ at
  $\tau_{\max}$ agrees within 0.4 % (largest spread: hub8 spec6 $n = 4$,
  7.311e-7 vs. 7.339e-7).  Energy alone is not used.
- (c) **Cost at equal error.**  Total operator applications at kd = 40
  over kd = 10 (Table 4.2): heis16 long 1.68× / 1.28× (trap $n = 1$ / 4)
  and 1.37× / 1.10× (spec6); hub8 long 1.67× / 1.47× and 1.48× / 1.23×;
  heis16 short 1.00–1.07×.  The one case with a different max_err is hub8
  spec6 $n = 1$ (6.756e-5 at kd = 10, 6.543e-5 at kd = 40; same global
  residual and $\sigma_H^2$).

**Answer to the ticket question.**

1. **$m_K$ grows with $\Delta\tau$.**  With `krylovdim = 40` the trapezoid's
   mean $m_K$ rises from 6.0 to 22.1 (heis16) and from 8.0 to 25.3 (hub8)
   over 2.4 decades of $\Delta\tau\Lambda$, roughly $(\Delta\tau\Lambda)^{0.2}$.
   These are lower bounds at the largest $\Delta\tau\Lambda$, where 30–46 %
   of the kd = 40 solves still stop at the cap.  Spectral rises to 11 (heis16)
   and 15 (hub8) at $\Delta\tau\Lambda \approx 40$–100 and falls again in
   the last panels (10.1 and 7.3), where the state is close to the ground
   state.
2. **At `krylovdim = 10` it saturates silently.**  For
   $\Delta\tau\Lambda \gtrsim 5$, 62–75 % (heis16) and 64–100 % (hub8) of the
   trapezoid local solves stop unconverged at 10 Krylov vectors; spectral
   26–54 % for $\Delta\tau\Lambda \gtrsim 10$.  With `verbosity = 0` none of
   this is reported.
3. **With two or more sweeps the saturation does not change the result.**
   max_err agrees to 4–5 digits across kd = 10/20/40 (Table 4.2; one
   exception, hub8 spec6 $n = 1$: 3 % larger at kd = 10).  The last sweep
   starts from the previous sweep's solution, so its local residuals are small
   even at kd = 10 (5.7e-8 vs. 1.7e-12 at kd = 40, heis16 trap $n = 1$).  The
   global residual is the same for every kd.  It is set by truncation, not by
   the Krylov budget: the same trapezoid run at cutoff $10^{-13}$ (e5 tier)
   has max global residual 5.5e-5 instead of 1.58e-3, a factor 29 for a
   1000× smaller cutoff (≈ $\sqrt{1000}$).
4. **Raising kd costs more for the same error:** 1.10–1.68× the operator
   applications on the long horizon (item (c)).  At `nsweeps = 2`,
   `krylovdim = 10` is the cheapest of the three settings in operator
   applications for the same max_err; whether that holds in walltime (the
   GMRES orthogonalisation grows as $m_K^2$) is measured on kng (§5).
5. **`nsweeps = 1` (the METTS Dense-X production setting).**  Only 3 of
   the 12 planned heis16 runs finished before the stop (status *stopped*): heis16
   long, trapezoid, $n = 1$, kd = 10 / 20 / 40.  They give the same max_err
   (4.7776e-2), global residual (1.583e-3) and $\sigma_H^2$ (6.652e-4) as
   two sweeps, with 2882 / 3950 / 5062 operator applications (0.53–0.56×
   of two sweeps), final-sweep local residual 3.3e-3 / 4.3e-4 / 1.4e-8 and
   ceiling fraction 0.55 / 0.32 / 0.09.  At $n = 1$ the time-step error
   (4.8e-2) hides the solver error, so these runs do not settle the
   production question; the $n = 4$, spectral and hub8 arms are pending,
   and the $N_B = 29$ probe (§7 a) tests the production setting itself.

**Where the time goes.**  Every pilot row records the walltime split of §3
(`t_env`, `t_matvec`, `t_gmres_other`, `t_factor`), but the Mac walltimes
are distorted by contention (run-status note) and are not used; the split
comes from the kng job (§5).  [theory] With Gram–Schmidt, the GMRES
remainder of a local solve costs $\approx m_K^2 d^2\chi^2$ MAC against
$2 m_K D d^2\chi^3$ for its operator applications, a ratio of
$m_K/(2D\chi)$: 1–8 % for $\chi = 50$–75, $D = 5$, $m_K = 10$–40, and more
at the small $\chi$ of the early panels.  A GMRES-remainder share well
above that on kng would be per-call overhead of block-sparse ITensor
`dot`/`axpy` (allocation, block bookkeeping), not flops, and would shrink
relative to the $\chi^3$ terms at $L = 100$.

---

## 5. Equal-accuracy crossover

<!-- CROSSOVER -->

---

## 6. Side findings

Numbers in §6 are [Mac] unless tagged otherwise.

### 6.1 TDVP backward substep limits $\Delta\tau$ on the log grid

The mechanism is already documented in `docs/benchmarks_paper_L100.md` §3.2
($L = 100$ log-grid 2TDVP breaks at $\Delta\tau = 8$): the symmetric
ITensorMPS sweep integrates the one-site tensors backward with
$e^{+\Delta\tau H_{\mathrm{eff}}/2}$, which in imaginary time amplifies the
upper end of the local spectrum.  New numbers from this audit [Mac]:

- `ref/tdvp_backstep_probe.jl` ($L = 8$ Heisenberg, one 2TDVP step from a
  state warmed to $\tau = 4$): $E - E_0$ after the step is 1.04e-3
  ($\Delta\tau = 8$), 9.07e-5 (16), 5.11 (32); the exact value decreases
  monotonically in $\Delta\tau$.
- heis16 long horizon: tdvp2 max_err = 1.0 at $n = 1$ and $n = 2$
  ($\Delta\tau_{\max} = 32$, 16), 2.8e-4 at $n = 4$ ($\Delta\tau_{\max} = 8$).
  Untruncated tdvp1 with uncapped expansion: 1.0 for $n \le 4$, 1.3e-5 at
  $n = 8$.

On the log grid the TDVP substep count is set by this stability limit
($\Delta\tau_{\max} \lesssim 8$–16 at $L = 8$–16, $\lesssim 4$ at $L = 100$),
not by the accuracy target: tdvp2 needs $n = 4$ on heis16 long for both
$\varepsilon = 10^{-3}$ and $10^{-5}$.  BUG and PBUG have no backward
substep and finite errors at $n = 1$ (§6.2–6.3).

### 6.2 BUG accuracy depends on the expansion cap

`ITensorMPS.expand(...; alg = "global_krylov")` caps each Krylov reference
vector at `maxdim = maxlinkdim(ψ) + 1` by default.  The first scan used no cap
(`maxdim = 512`, archived as `*_oldexpand`, labelled `bugF`/`pbugF`/`tdvp1F`
in §5); the rerun used the library default.  [Mac] heis16 long, $\varepsilon$ tier
$10^{-3}$ (cutoff $10^{-10}$), max_err:

| $n$ | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| BUG, default cap ($\chi_{\mathrm{aug}} \approx 190$) | 1.48e-2 | 4.00e-3 | 3.12e-3 | 4.30e-3 | 4.02e-3 |
| BUG, no cap ($\chi_{\mathrm{aug}} \approx 230$) | 1.48e-2 | 4.24e-3 | 1.20e-3 | 2.78e-4 | – |

With the default cap BUG stops converging after $n = 4$ at
max_err $\approx 3$–4e-3; without it the error falls by 3.5–5.0× per doubling
of $n$ (BUG is first order; the observed ratio is near 4, not 2; e5 tier:
1.6e-5 at $n = 32$).  In both cases the augmented bond is
close to the $L = 16$ full rank ($2^8 = 256$) while the state bond is
$\chi = 36$, so BUG at $L = 16$ works with near-full-rank bases, and its cost
here does not extrapolate to $L = 100$ (§2.3 gives the $\chi_e$ scaling).
The expansion's share of the BUG walltime (`t_expand` / `wall_s`) is
measured on kng (§5); the Mac shares are not used (run-status note).

### 6.3 PBUG (reference implementation)

- [Mac] No cap, heis16 long: max_err 0.92 ($n = 1$), 6.9e-2, 3.7e-2, 2.2e-2,
  1.2e-2, 6.0e-3, 3.3e-3 ($n = 64$).  The error halves per doubling of
  $n$ (first order) from a large constant, max_err $\approx 0.2/n$, so
  $\varepsilon = 10^{-3}$ would need $n \approx 200$ on this grid.
- [Mac] Default cap, heis16 short: max_err 1.11e-3 ($n = 32$) and 1.17e-3
  ($n = 64$), with the largest state bond falling from 43 ($n = 1$) to 6
  ($n = 64$): the rank does not grow when $\Delta\tau$ is small.  Not
  explained (§8).

`ref/bug_mps.jl` PBUG is first order, serial unless `threaded = true`, with
no step rejection; these numbers describe this implementation, not PBUG in
general.

### 6.4 Rank growth from a product state

[Mac] Both models start from a Néel product state ($\chi = 1$).

- **hub8, library-default cap:** BUG and PBUG never leave the product state.
  Every step records $\chi = \chi_{\mathrm{aug}} = 1$, the final state has
  $\sigma_H^2 = 14.0$ and $\Delta E/|E_0| = 1.0$, and max_err = 0.972 for
  every $n$ tried: 1–32 for BUG, 1–16 for PBUG (`hub8_long_e3_{bug,pbug}`;
  PBUG long-horizon scans ran with $n_{\max} = 16$).  With
  `maxdim = maxlinkdim(ψ) + 1 = 2` the expansion adds nothing to the hub8
  Néel state, while on heis16 the same call grows the bond.  Why is not
  established (§8); `bugF` (no cap) is the arm used for hub8 in §5.
- **Expansion only while $\chi = 1$** (`bug1x`, `pbug1x`, heis16 short,
  $\varepsilon$ tier $10^{-3}$; in-step augmentation $[U \mid K]$ only after the
  first step): max_err stalls at 4.2e-2 (bug1x: 4.24e-2, 4.22e-2, 4.23e-2,
  4.24e-2 for $n = 1, 2, 4, 8$) and 4.3e-2 (pbug1x at $n = 4, 8$), and the
  largest bond shrinks as $n$ grows (bug1x: 10, 10, 8, 6; pbug1x: 41, 36,
  26, 17).  The in-step augmentation does not supply the rank this problem
  needs; the global Krylov expansion is needed every step.  The shrinking
  bond at smaller $\Delta\tau$ is the same pattern as capped PBUG in §6.3
  (open, §8).

### 6.5 Untruncated 1TDVP keeps the expanded bond

1TDVP does not truncate, so after a global Krylov expansion the bond stays at
$\chi_e$: [Mac] tdvp1 with the uncapped expansion ran at $\chi = 246$ (heis16, full
rank 256).  The `tdvp1t` arm adds `truncate!(ψ; maxdim, cutoff)` after every
step.

### 6.6 Error floor at $\varepsilon = 10^{-5}$ for the implicit steppers

[Mac] max_err (max over panel edges, vs. the exact state), $\varepsilon$ tier
$10^{-5}$ (cutoff $10^{-13}$), long horizon.  "scan" is the status column of
`ref/m7_crossover_summary.py`: *finished* = reached $\varepsilon$ or its
$n_{\max}$; *stopped* = scan stopped on 2026-12-17 before its $n_{\max}$
(rows read from `outputs/_interrupted/`; each row is a finished trajectory).

| $n$ | 1 | 2 | 4 | 8 | 16 | 32 | 64 | scan |
|---|---|---|---|---|---|---|---|---|
| heis16 trap | 4.78e-2 | 1.00e-2 | 2.45e-3 | 6.07e-4 | 1.51e-4 | 4.26e-5 | 4.39e-5 | finished |
| heis16 spec4 | 1.06e-4 | 1.05e-5 | 1.09e-5 | 1.46e-5 | 2.21e-5 | 2.75e-5 | – | stopped |
| heis16 spec6 | 1.09e-5 | 1.05e-5 | 1.09e-5 | 1.46e-5 | 2.21e-5 | 2.75e-5 | – | stopped |
| heis16 spec6, 4 two-site sweeps | 1.09e-5 | 3.53e-6 | – | – | – | – | – | finished |
| heis16 tdvp2 | 1.0 | 1.0 | 3.90e-6 | – | – | – | – | finished |
| hub8 trap | 4.51e-2 | 8.96e-3 | 2.15e-3 | – | – | – | – | stopped |

- The trapezoid error falls 4.0–4.8× per doubling of $n$ up to $n = 16$
  (second order), 3.5× from 16 to 32, and then stays at 4.3–4.4e-5
  ($n = 32$, 64): a floor 4.3× above $\varepsilon$.
- Spectral $p = 4$ and $p = 6$ agree to three digits for $n \ge 2$, have
  their minimum 1.05e-5 at $n = 2$, and the error grows with $n$ (2.75e-5
  at $n = 32$).  With four two-site sweeps instead of two, spec6 reaches
  3.53e-6 at $n = 2$, so at $n = 2$ the default sweep count, not the cutoff,
  sets the 1.05e-5.
- Not established: whether the trapezoid floor and the growth with $n$ come
  from the cutoff ($10^{-13}$ per truncation, accumulated over $n$ steps) or
  from the local solves.  The cutoff check ($10^{-15}$: trapezoid
  $n = 16$–64, spec6 $n = 2$–8) and trapezoid with four sweeps did not run
  (§8, item 9).

---

## 7. Cluster probes prepared

Neither probe was run (N_B = 29 and L = 100 are cluster-only by the
project rules).  Both are opt-in and change no default.  Sync first: commit,
push, then `git pull --ff-only` in `$WORK/imaginary_time_evo` on `kng`.

**(a) N_B = 29, β = 128 Dense-X late panels** — does the [kng] 2.69× β = 32 → 128
Dense-X step slowdown on `rome01n2` (`docs/metts.md` §7.2) come from local
GMRES solves saturating `krylovdim = 10` with `nsweeps = 1`?
`ref/probe_solver_diag.jl` takes the post-collapse X state of
`probe_x_maxdim` for the task (checkpoint + QN-Z parent step) and replays the
production Dense-X trapezoid evolution with `diagnostics = true`, mirroring
`_trapezoid_substep` on the dense path.  On a [Mac] N_B = 3, β = 8 smoke run
the replay reproduces `evolve_metts` exactly (infidelity 0, $|\Delta E| = 0$).
Arms: production (`krylovdim = 10`, `gmres_maxiter = 1`, `nsweeps = 1`),
then `ITE_PROBE_KDS × ITE_PROBE_MAXITERS × ITE_PROBE_NSWEEPS` (R-26 asks for
both `krylovdim` and `gmres_maxiter`); every arm writes per-substep $c\Lambda$,
$m_K$, ceiling fraction (all sweeps and final sweep), local and global
residual, $\chi$ and walltime split, and per arm the energy, double occupancy
and infidelity against the largest-budget arm.

```bash
OUT="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-solver-diag" \
  ITE_STAGE=probe_solver_diag ITE_U=8 ITE_BETA=128 ITE_MAXDIM=200 ITE_REUSE_DMRG_CACHE=1 \
  ITE_DMRG_CACHE_PATH="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/dmrg_cache_two_branch_fermion_NB29_U8.jls" \
  ITE_PROBE_CKPT_DIR="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/checkpoints" \
  ITE_PROBE_KDS=10,20,40 ITE_PROBE_MAXITERS=1 ITE_PROBE_NSWEEPS=1,2 \
  sbatch --partition=cluster --array=1-2 --cpus-per-task=1 --mem=8G --time=06:00:00 \
  --job-name=aim-sdiag-U8-b128 hpc/anderson_metts.sbatch
```

A `gmres_maxiter` arm is one more variable:
`ITE_PROBE_KDS=10 ITE_PROBE_MAXITERS=1,2,4 ITE_PROBE_NSWEEPS=1` (3 arms) as a
second submission with its own `OUT`, or the β = 256 analogue with
`ITE_BETA=256` and the β = 256 run directories.  A [Mac] smoke test (N_B = 3,
β = 4, arms `kd10_mi1_ns1` / `kd10_mi2_ns1`) ran end to end; at β = 4 no solve
reaches the ceiling, so the two arms are identical.

Budget: 6 arms per task; [kng] a production Dense-X evolution at β = 128 took
≈ 434 s on `rome01n2` (90.4% of the 480.50 s step), the `nsweeps = 2` arms
about twice that, so ≈ 1.2 h per task before the up-to-2.2× node spread;
`--mem=8G` is 2× the 4G that sufficed for `maxdim = 200` production.  Send
back `solver_diag_*_{substeps,runs}.csv`, the manifest and `sacct -j <id>
--format=JobID,Elapsed,TotalCPU,MaxRSS,NodeList`.

**(b) L = 100 Heisenberg, GL p = 6 `hw_auto`, Spectral `fast-v2`, Trapezoid
n = 4** with `ITE_SOLVER_DIAG=1`, new stage `sdiag` in
`hpc/paper_samenode.sbatch` (same settings as the `radau` anchor and the
`fast-v2` arm, plus trapezoid `sw=2, kr=10, tol=1e-6`), reusing
`refs_cache_v3_n16.jls`:

```bash
OUT="$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-sdiag"; mkdir -p "$OUT"
ln -s "$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig12-samenode/refs_cache_v3_n16.jls" "$OUT/"
ITE_STAGE=sdiag OUT="$OUT" sbatch --time=04:00:00 --job-name=zima-sdiag hpc/paper_samenode.sbatch
```

(Adjust the symlink source if the v3 cache lives elsewhere: `ls
$SCRATCH/imaginary_time_evo/runs/*/refs_cache_v3_n16.jls`.)  Send back
`compare_*_sdiag*_solverdiag.csv`, the CSVs, manifest and `sacct`.  Questions
it answers: $m_K$ and ceiling fraction per panel at $\Delta\tau\Lambda$ up to
$\approx 8.8\times 10^{3}$ (trapezoid n = 4, last panel $\Delta\tau = 128$,
$\Lambda = 68.88$); whether `fast-v2` (`kr=10`, no `tol_sweep1`) sits at the
ceiling on the 5 `chi_stage = 200` panels; the global stage residual per
panel.


---

## 8. Caveats and open items

1. **System size.**  $L = 16$ ($d = 2$) and $L = 8$ ($d = 4$) are small: the
   state bond stays $\le 75$ and the expanded or augmented bonds of 1TDVP,
   BUG and PBUG reach the full rank (256 at $L = 16$).  Walltime ratios at
   these sizes do not transfer to $L = 100$, $\chi \approx 108$; there the
   $\chi^3$ terms of §2 dominate and any per-call GMRES overhead (§4) shrinks.
   §5 measures the substep counts each method needs for a given error; the
   cost per substep at $L = 100$ follows §2.
2. **Hardware.**  [Mac] Apple M4 (4 performance + 6 efficiency cores,
   16 GiB), Julia 1.13.2, OpenBLAS 1 thread, `JULIA_NUM_THREADS = 1`, QN
   block sparsity on, threaded block sparse off.  The scans and pilots ran
   with up to 13 julia processes at a time; no Mac walltime is used.  Every
   timing of §5 and of the COLLAB table comes from one
   `hpc/paper_samenode.sbatch` job on kng (min / median / max over
   $\ge 3$ reps, warm-up excluded, Parallel BUG multi-core column in the
   same job).
3. **Solver settings are fixed, not tuned per method.**  Trapezoid
   `nsweeps = 2`, `krylovdim = 10`, `gmres_tol = 1e-12`; spectral
   `2×2s + 1×1s`, `krylovdim = 20`, `gmres_tol = 1e-9`, `tol_sweep1 = 1e-4`,
   `hw_auto`; TDVP/BUG/PBUG Lanczos `krylovdim = 30`, `tol = 1e-12`; cutoff
   $10^{-10}$ ($\varepsilon = 10^{-3}$ tier) or $10^{-13}$ ($10^{-5}$ tier).
   A method that misses $\varepsilon$ may reach it with other settings
   (§6.6 tests sweeps and cutoff for the implicit steppers).
4. **BUG and PBUG are `ref/` implementations** (caterpillar TTN, first order,
   no step rejection, serial unless threaded) and depend on the global
   Krylov expansion every step; their accuracy depends on the expansion cap
   (§6.2), and with the library default cap they do not leave a product
   state on hub8 (§6.4).  They are references for operation counts, not
   tuned production codes.
5. **Error metric.**  max over the $P$ panel edges of
   $\sqrt{1 - |\langle\psi|\psi_{\mathrm{ex}}\rangle|^2}$ against the exact
   state vector ($2^{16}$ entries); the early panels dominate it for most
   methods.  $\sigma_H^2$ and $\Delta E/|E_0|$ at $\tau_{\max}$ are logged
   for every run; on the short horizon ($\tau = 1$) the exact state is not
   an eigenstate ($\sigma_H^2 = 0.29$ for heis16), so there $\sigma_H^2$
   is not a convergence measure.
6. **Global residuals are not comparable across methods.**  Trapezoid:
   $\|(I + cH)x - b\|/\|b\|$; spectral: the stage-system residual; TDVP /
   BUG / PBUG: none.
7. **Stopped runs:** see the run-status note at the top; interrupted runs
   are not method failures.  Every Mac walltime is invalid, because up to
   13 julia processes ran concurrently for the whole scan campaign, not
   only during 18:00–18:50 on 2026-12-17.
8. **Not measured:** $N_B = 29$ METTS panels and $L = 100$ (§7): counts,
   residuals and RSS from [Colab] non-timing probes or [kng]; timings from
   [kng] only.
9. **Open items:** the bond shrinking with smaller $\Delta\tau$ in capped
   PBUG and in BUG/PBUG with in-step augmentation only (§6.3–6.4); why the
   library-default expansion does not grow the bond of the hub8 Néel state
   (§6.4).  Both concern `ref/bug_mps.jl` together with
   `ITensorMPS.expand` and are not resolved here.  The cause of the
   $\varepsilon = 10^{-5}$ floor of trapezoid and spectral (§6.6): the
   cutoff $10^{-15}$ check and the trapezoid four-sweep check did not run.

---

## 9. Data and reproduction

**Code.**  `src/solver_diagnostics.jl` (instrumentation, §3);
`ref/m7_crossover.jl` (pilot / scan / time harness, exact references);
`ref/bug_mps.jl` (rank-adaptive and parallel BUG);
`ref/m7_crossover_summary.py` (tables of §4–§5, CSV export, timed-job list);
`ref/m7_crossover_time.sh` (sequential timed reps; superseded for the
report by the kng job of §5); `scripts/jrun` (semaphore-gated julia for
every background or batch run on the Mac);
`ref/tdvp_backstep_probe.jl` (§6.1); `ref/probe_solver_diag.jl` and the
`sdiag` / `probe_solver_diag` stages (§7).

**Data.**  Raw outputs (gitignored): `outputs/m7_crossover/{pilot,scan,time}/<config>/`
(`*_runs.csv`, `pilot_perstep.csv`, `log.txt`); `*_oldexpand` = first scan
with the uncapped expansion.  Consolidated copies (tracked):
`test/fig/data/m7_crossover_scan.csv`, `m7_crossover_time.csv`,
`m7_crossover_pilot_runs.csv`, `m7_crossover_pilot_perstep.csv`.  Exact
reference vectors are cached in `outputs/m7_crossover/cache/` (`*.jls`,
gitignored) and rebuilt on demand.  Columns `source` (`outputs` /
`interrupted`) and `status` (`finished` / `stopped` / `unknown`) of the
merged CSVs say where a row was read and whether its scan reached
$\varepsilon$ or its $n_{\max}$ (header of `ref/m7_crossover_summary.py`).

**Reproduce** [Mac] (repository root, through `scripts/jrun`;
`JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 M7_CACHE=outputs/m7_crossover/cache`):

```bash
scripts/jrun --project=. ref/m7_crossover.jl pilot heis16 long outputs/m7_crossover/pilot/heis16_long
```

```bash
scripts/jrun --project=. ref/m7_crossover.jl scan heis16 long e3 outputs/m7_crossover/scan/heis16_long_e3_trap trap
```

```bash
uv run python ref/m7_crossover_summary.py --time-jobs > outputs/m7_crossover/jobs/time_jobs.txt
```

```bash
ref/m7_crossover_time.sh outputs/m7_crossover/jobs/time_jobs.txt 3
```

```bash
uv run python ref/m7_crossover_summary.py --export test/fig/data
```

`M7_NMIN`, `M7_NMAX`, `M7_CUTOFF` and `M7_PILOT_METHODS` restrict or modify
a run (header of `ref/m7_crossover.jl`).  The job lists and wrappers used
here are in `outputs/m7_crossover/jobs/` (local, not tracked).
