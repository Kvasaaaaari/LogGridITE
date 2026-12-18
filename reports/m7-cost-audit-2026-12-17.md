# Pre-M7 cost audit: log-grid implicit steppers vs. TDVP and BUG

Date: 2026-12-17.  Agent: claude.  Scope: the pre-M7 verification ticket
"Computational Cost Audit — Log-Grid Implicit (Trapezoid / Spectral) vs. TDVP
& BUG".  Code: branch `claude/m7-cost-audit` (`b1665d1` + the audit commits; the Mac
runs used `e289a3d`; the R-34–R-42 fixes of Antigravity's review of
`b1665d1..f19dba9` follow `f19dba9`, and the R-43–R-47 fixes of its review
of `f19dba9..2fbe165` follow `2fbe165`).  The kng jobs of §5.2 and §7 ran from
one worktree of the branch tip, `c5dc1f3` (§7).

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
floor checks, the `bugF`/`pbugF` arms of heis16 short and hub8 (the heis16
long uncapped-expansion numbers come from the `*_oldexpand` scans) and 9 of
the 12 `nsweeps = 1` pilot runs (heis16 $n = 4$ and all six hub8 runs) did
not run or finish before the stop.  They ran afterwards on the Mac (E4, 20:23–20:53, and three
cutoff-$10^{-15}$ single points, E4b): 45 jobs, none failed, from a clean
detached worktree of `e289a3d` through `scripts/jrun`, three
`ref/m7_crossover.jl batch` processes on one shared job list.  Peak RSS per
batch process (`/usr/bin/time -l`; in batch mode it includes the earlier
jobs of the process): 1.99, 2.15 and 2.18 GiB, 1.78 GiB for E4b, so three
slots stay below 6.6 GiB (41 % of 16 GiB).  Their rows carry
`commit = e289a3db7af5` (dirty = 0) and peak RSS; earlier rows have neither
(uncommitted tree, RSS not recorded).  The repeat test of §6.7 and the
time-mode smoke test of §5.2 ran the same way.

**Google Drive overwrote run files [Mac].**  `~/Documents`, which holds the
repository, is mirrored by Google Drive for Desktop.  Its log
(`~/Library/Application Support/Google/DriveFS/Logs/drive_fs.txt`, entries
`.tmp.drivedownload/... does not have a checksum`, item ids mapped to paths
through the mirror database) shows 59 files replaced today by empty cloud
copies while julia was still writing them: 55 `log.txt` files of the scans and
pilots (15:42–17:42 UTC), and at 19:04–19:06 UTC one `log.txt` and both
`log.txt` and `scan_runs.csv` of two runs of the peak-RSS measurement (their
two $n = 1$ rows were lost; those runs are not used here).  No CSV cited in
this report was replaced.  An empty `log.txt` is therefore no sign of an
interrupted run.  From E4 on, runs write under `~/ite-runs/m7_crossover/`,
outside the mirror, and finished files are copied into
`outputs/m7_crossover/` (E4 copies compared with `cmp` 90 s after the copy:
0 mismatches).

Platform tags: **[Mac]** Apple M4 runs of this audit (operation counts,
residuals, errors, ranks and, for E4 rows, peak RSS); **[Colab]** Colab
High-RAM CPU (non-timing probes; so far the dry run `cluster_results/m7-colab-dry/`:
heis16 short trapezoid $n = 1$ at `krylovdim` 10/20/40, whose `nmatvec`,
$\max\epsilon$ and global residual equal the Mac rows to all printed digits;
run at `1813bec`, whose `hpc/colab_remote.sh` writes `jrun_slots` from the
environment outside the command, 3, while the command set `JRUN_SLOTS=1`, as
`manifest-m7.txt` records);
**[kng]** LMU `kng`
cluster (every timing of §5 and of the COLLAB table, from the
`hpc/paper_samenode.sbatch` jobs `18760388` and `18765709`, each
(system, horizon, $\varepsilon$) configuration from one job, §5.2; the
probe results of §4 items 6–7 and earlier results quoted from the
repository name their job or node); **[theory]** analytic counts and
sizes (§2).  A tag on a section, table or list item covers every number in it.

Contents: §1 summary · §2 theoretical FLOP and memory audit · §3 inner-solver
instrumentation · §4 Krylov budget (does $m_K$ grow or saturate) · §5
equal-accuracy crossover (§5.3: where TDVP and BUG may win, [theory]) · §6 side findings · §7 cluster probes ·
§8 caveats and open items · §9 data and reproduction.

---

## 1. Summary

All numbers carry a platform tag (header).  Every timing comes from kng
(§5.2), each configuration from one job; the Mac numbers are counts,
residuals, errors and RSS.

1. **Theory [theory] (§2).**  With the sequential contraction order of
   ITensorMPS the two-site matvec costs $2Dd^2\chi^3 + 2D^2d^3\chi^2$; the
   $O(\chi^3 d^4)$ figure belongs to a pre-merged two-site MPO contracted
   environment-first, an order the code does not use: its $Dd^4\chi^3$ term
   is $d^2/2$ times the sequential $\chi^3$ term (2.0× at $d = 2$, 8.0× at
   $d = 4$), and with all its terms it costs 2.4× / 7.3× the sequential
   matvec at $\chi = 108$ (§2.2).
   `docs/spectral.md` §5.2 is corrected (it also omitted the two-site SVD,
   $\approx 13\,d^3\chi^3$).  No repository document calls coupled spectral
   "zero inflation"; the prior comparison note did, wrongly: its stage bond
   is $r_{\mathrm{mode}}\chi$ ([kng] $L = 100$: 145–200 against
   $\chi \approx 108$, 2.9–7.4× the trapezoid bulk matvec).  Peak memory is
   set by the environment caches and the `densitymatrix` apply environments
   ($L D^2\chi^2$), not by the Krylov bases.
2. **Instrumentation (§3).**  `src/solver_diagnostics.jl`: per local solve
   `numiter`, `numops`, $m_K$, local residual, ceiling flag and walltime
   split; global residual per step; opt-in, with bitwise-identical states
   with it on and off (test suite).
3. **Krylov budget [Mac] (§4).**  $m_K$ grows with $\Delta\tau$ (trapezoid,
   `krylovdim = 40`: mean 6 → 22 over 2.4 decades of $\Delta\tau\Lambda$),
   and at `krylovdim = 10` it saturates silently: for
   $\Delta\tau\Lambda \gtrsim 5$, 62–100 % of the trapezoid local solves stop
   unconverged at 10 vectors.  With two sweeps, and with one, this changes
   neither max_err nor the global residual on heis16 and hub8 up to
   $\Delta\tau\Lambda = 783$, except spectral $n = 1$ on the long horizon
   (hub8 max_err 6.756e-5 at kd = 10 vs. 6.543e-5, heis16 global residual
   2.30e-3 vs. 2.19e-3), and $\sigma_H^2$ stays within 0.4 %;
   `krylovdim = 40` costs 1.0–1.6× the operator applications for the same
   error.  [kng] (§4 items 6–7): in the $N_B = 29$, $\beta = 128$ METTS
   Dense-X late panels ($c\Lambda \ge 21$, $\chi = 200$) the production
   setting (`krylovdim = 10`, one sweep) leaves 36–42 % of the solves at
   the cap; lifting it costs 1.15–1.20× the walltime and moves
   $E_{\mathrm{rel}}$ by $\le 5\times10^{-8}$ and $D$ by $\le 3.5\times10^{-9}$,
   far below the METTS error bars, so the cap does not explain the
   $\beta = 32 \to 128$ slowdown.  At $L = 100$ spectral `fast-v2`
   (`krylovdim = 10`) saturates in its final sweep (68–94 % of the solves,
   residuals up to 9.9e-3) on the panels where its error peaks; GL
   $p = 6$ `hw_auto` (`krylovdim = 15`) stays below 7.7e-5 and the
   trapezoid's second sweep converges.
4. **Equal accuracy [Mac counts] (§5.1).**  At $\varepsilon = 10^{-3}$
   spectral needs one substep per panel on all four systems, the trapezoid
   eight, 2TDVP one to sixteen (on the long horizon set by the
   backward-substep instability, §6.1), uncapped BUG four to eight;
   spectral $p = 6$ uses 4.1–5.8× fewer operator applications than the
   trapezoid.  At $\varepsilon = 10^{-5}$ spectral needs one or two
   substeps (heis16 long: two with four sweeps or cutoff $10^{-15}$,
   otherwise a floor at 1.05e-5), 2TDVP one to eight, while the trapezoid
   (minima 2.7e-5 to 4.3e-5) and uncapped BUG (1.3e-5 to 1.7e-5) stop at a
   cutoff-set floor.  Operator applications are not costs (local problem
   sizes differ, §2); the walltimes are in §5.2.
5. **Walltimes [kng] (§5.2): is BUG worth it for long time steps?**
   Uncapped BUG is worth it only at loose accuracy on the $d = 4$ system.
   - **hub8 long, $\varepsilon = 10^{-3}$:** BUG is the fastest method,
     41.5 s at $n = 4$ against 63.7 s for spectral at $n = 1$ (1.53×) and
     782.7 s for 2TDVP (18.8×).
   - **heis16 long:** BUG is 2.03× slower than spectral (44.0 vs. 21.7 s)
     and 1.98× faster than 2TDVP.
   - **$\varepsilon = 10^{-5}$:** BUG reaches it nowhere (§6.6).
   - **Spectral** is the fastest method, or within 1.53× of the fastest,
     in every configuration.
   - **Global Krylov expansion:** 41–50 % of BUG's walltime.
   - **Uncapped PBUG at $n = 64$:** not at $\varepsilon$; 4 threads gain
     1.04–1.08×.

   Ratios hold within one configuration; heis16 and hub8 ran on different
   nodes and are not compared.

   Outside the measured range [theory] (§5.3), the TDVP family has
   possible advantages that are untested here: real-time evolution,
   large imaginary-time steps (BUG rather than TDVP: no backward substep),
   large local dimension (the $\chi^3$ term of the BUG K-step matvec is
   $3\gamma^3/d$ of the two-site one, $\gamma = \chi_e/\chi$ the expansion
   factor), and PBUG parallelism at large $L$.
6. **BUG and PBUG [Mac] (§6.2–6.4, §6.7).**  With the library-default
   expansion cap BUG stalls at 3–5e-3 on heis16, and neither BUG nor PBUG
   leaves the Néel product state on hub8; without the cap BUG falls
   3.5–5× per doubling of $n$ to 2.8e-4 (heis16 long, $n = 8$).  PBUG
   reaches $\varepsilon = 10^{-3}$ nowhere at $n \le 64$ (closest 1.04e-3,
   hub8 short).  Repeated PBUG runs differ by up to ±7 % (BUG about 1 %);
   four threads give results comparable to that spread (3 runs).
7. **Error floor at $\varepsilon = 10^{-5}$ [Mac] (§6.6).**  Set mainly by
   the cutoff $10^{-13}$, not by the Krylov budget or the sweep count: at
   cutoff $10^{-15}$ the trapezoid keeps second order down to 1.02e-5
   ($n = 64$) and spectral reaches 3.16e-7 ($n = 2$); four sweeps change
   max_err by less than 0.07 % except heis16 long spectral.  Spectral at
   cutoff $10^{-15}$ still loses accuracy with $n$ (5.0e-6 at $n = 32$);
   that part is not attributed.
8. **Status.**  kng: all 40 timed points are done.  `18760388` timed out
   after 28, and `18765709` reran the hub8 points from hub8 long
   $\varepsilon = 10^{-5}$ on (§5.2).  The $N_B = 29$ and $L = 100$
   solver-diagnostic probes also ran (§4 items 6–7, §7).  No runs are
   queued.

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
| two-sided core $(a\chi, d, a\chi)$, $a = 3, 4$ | $2a^3Dd\chi^3 + a^2D^2d^2\chi^2$ | 12.5×, 29.6× | 5.7×, 13.5× |
| spectral bulk two-site, $D+1$, $\chi_s = 145 / 161 / 200$ | $2(D{+}1)d^2\chi_s^3 + 2(D{+}1)^2d^3\chi_s^2$ | 2.88× / 3.91× / 7.39× | 2.76× / 3.71× / 6.91× |
| two-site SVD $(d\chi)\times(d\chi)$ | $\approx 13\,d^3\chi^3$ | 2.38× | 3.55× |
| BUG basis QR $[U \mid K]$, $(2\chi d)\times 2\chi$ | $\approx 8d\chi^3 - \tfrac{8}{3}\chi^3$ | 0.31× | 0.12× |
| BUG truncation SVD $(d\chi)\times 2\chi$ | $\approx 8d\chi^3 + 88\chi^3$ | 2.38× | 0.51× |
| `apply(H, ψ; alg = "densitymatrix")`, per site | $3D^2d\chi^3 + (Dd^2 + 4Dd + c_{\mathrm{eig}}d^3)\chi^3 + (2D^3d^2 + 2D^2d^2)\chi^2$ | 5.6× (5.4×) | 3.8× (3.5×) |
| environment-first order with pre-merged $W_jW_{j+1}$ | $Dd^4\chi^3 + Dd^2\chi^3 + D^2d^4\chi^2$ | 2.37× | 7.32× |

(Ratios are to the two-site matvec in the same column; computed with the
formulas in this table.  `densitymatrix` row, from the contraction sequence
of `ITensorMPS/src/mpo.jl` (`ITensors.contract(::Algorithm"densitymatrix", ::MPO, ::MPS)`,
ITensorMPS 0.4):
left environment $E_j$ ($2D^2d\chi^3 + 2D^3d^2\chi^2$), density matrix
$\rho = E_{j-1}RR_c$ ($D^2d\chi^3 + Dd^2\chi^3$), Hermitian `eigen` of the
$(d\chi)\times(d\chi)$ $\rho$ ($c_{\mathrm{eig}}d^3\chi^3$, $c_{\mathrm{eig}}
\approx 2$–3; ratios for $c_{\mathrm{eig}} = 3$, in parentheses for 2) and
the two right-environment updates ($4Dd\chi^3 + 2D^2d^2\chi^2$).)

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
  truncation sweep of $L$ SVDs $(d\chi)\times 2\chi_e$ (`truncate!` sweeps right
  to left, so the right bond of each site is already truncated).  No backward step.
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
  `densitymatrix` apply alone is $\approx 5.4$–5.6 two-site matvecs per site,
  i.e. comparable to one sweep at $m_K \approx 5$–6.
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
  apply the result to $\Theta$.  Its leading term is $d^2/2$ times the
  sequential $\chi^3$ term, 2.0× at $d = 2$ and 8.0× at $d = 4$; with its own
  subleading terms $Dd^2\chi^3 + D^2d^4\chi^2$ the whole order costs 2.37× /
  7.32× the sequential two-site matvec at $\chi = 108$ (§2.2 last row).  The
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
| Lanczos basis in `exponentiate` (`krylovdim` $k$) | $(k{+}1)\,d^2\chi^2$ (2TDVP) | 11.6 MB ($k = 30$) |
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
| BUG "8χ³" SVD | The augmented-basis QR acts on a $(2\chi d)\times 2\chi$ matrix and the truncation SVD on a $(d\chi)\times 2\chi$ one; both are $O(d\,(2\chi)^3) = 8d\chi^3$ — the factor $d$ is missing.  Against the two-site SVD $O(d^3\chi^3)$ the ratio is $8/d^2$: BUG's factorization is 2× costlier at $d = 2$ and 2× cheaper at $d = 4$ in leading order (truncation SVD with the R-SVD constants of §2.2: 1.00× and 0.14×). |
| PBUG rank-χ S-step | Yes: all local problems use the old rank-$\chi$ (here $\chi_e$) bases; the augmented $2\chi$ object is assembled, not evolved.  Not implemented: step rejection; second-order pre-augmentation. |
| Second-order PBUG 2χ → 3χ/4χ | Cost factor depends on whether the augmentation is one- or two-sided (§2.2 rows): 6×/10× or 27×/64× of the one-site matvec. |
| Trapezoid "A1 `apply + add`" | A1 is not negligible: at $L = 100$, $d = 2$ the `densitymatrix` apply is $\approx 5.4$–5.6 two-site matvecs per site (§2.3). |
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
  the operator calls actually made (`ncalls`, counted by the timing wrapper)
  and $m_K = \texttt{numops} + \texttt{numiter} - 3$ for GMRES ($m_K = 0$
  when `numiter = 0`).  KrylovKit 0.10's `numops` misses two kinds of call:
  the scalar-type probe `apply_scalartype` makes once per `linsolve` for
  ITensor arguments (`promote_op(inner, ITensor, ITensor) == Any`; the
  default `ITensorMPS.linsolve_updater` pays it too), and the operator
  application of `initialize!` at each restart.  So
  `ncalls = numops + max(numiter, 1)`, and of the `numops` calls one is the
  initial residual and one the final explicit residual (a restart after a
  failed explicit-residual check adds one more, so $m_K$ can exceed the vector
  count by one per such restart).  `nmatvec` in the summary is `sum(ncalls)`
  (R-34; before it was `sum(numops)`, see the note under Table 4.2).  Also
  recorded: the absolute and relative local residual
  `normres / ‖b_loc‖`, `converged`, the local dimension, sweep and bond, and
  the walltime split: environment/projection time before the solve
  (`t_env`), time inside the operator (`t_matvec`), the remainder of the
  Krylov solve (`t_gmres_other`: orthogonalisation, Hessenberg, basis
  storage) and the factorisation after it (`t_factor`: SVD/QR and
  environment update, closed by an `ITensorMPS` observer).
- **Ceiling flag:** a solve is "at the ceiling" when it is unconverged and
  $m_K \ge$ `krylovdim · maxiter`, i.e. KrylovKit stopped because the budget
  ran out, silently under `verbosity = 0`.  With $m_K = \texttt{numops} - 2$
  (the form before R-34) a solve with `maxiter` $\ge 2$ that ran all its
  cycles counted `krylovdim · maxiter − (maxiter − 1)` vectors and was never
  flagged; every Mac run of this report used `gmres_maxiter = 1`, where both
  forms agree.  The final-sweep fields cover the final sweep of every
  linear system in the log: one system per trapezoid step and per spectral
  stage system (every Schur block under `solver = :schur`), whose sweep 1
  at `tol_sweep1`, remaining two-site sweeps and one-site polish are
  separate `linsolve` calls of one system (`LocalSolveLog.system`, R-43).
  Before R-34 only the last call counted; R-34 to R-43 counted the last
  sweep of every call, which folded sweep 1 back in (§9).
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
  $m_K \le$ `krylovdim`, `ncalls = numops + max(numiter, 1)`,
  $m_K = \texttt{numops} + \texttt{numiter} - 3$, the global residual
  against a dense residual, that `krylovdim = 2` is flagged as ceiling with
  `gmres_maxiter` 1 and 2 ($m_K = 4$ at the ceiling for the latter), and the
  final-sweep residual over the last call of every linear system (sweep 1
  excluded).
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
| heis16 long, trap, $n=1$ | 5988 / 7843 / 9648 (1.61×) | 0.49 / 0.28 / 0.06 | 5.7e-8 / 3.4e-9 / 1.7e-12 | 1.583e-3 (all) | 4.7776e-2 (all) | 6.652e-4 (all) |
| heis16 long, trap, $n=4$ | 20255 / 24211 / 25333 (1.25×) | 0.28 / 0.11 / 0 | 2.7e-9 / 4.5e-11 / 1.0e-12 | 4.33e-4 (all) | 2.4308e-3 (all) | 3.633e-8 (all) |
| heis16 long, spec6, $n=1$ | 7100 / 8698 / 9392 (1.32×) | 0.24 / 0.11 / 0.001 | 4.2e-7 / 2.1e-8 / 1.0e-9 | 2.30e-3 / 2.19e-3 / 2.19e-3 | 8.9748e-5 (all) | 1.835e-8 / 1.840e-8 / 1.840e-8 |
| heis16 long, spec6, $n=4$ | 21078 / 22669 / 22759 (1.08×) | 0.09 / 0.007 / 0 | 1.2e-7 / 3.7e-9 / 1.0e-9 | 5.54e-4 (all) | 2.0506e-4 (all) | 1.833e-7 (all) |
| heis16 short, trap, $n=1$ | 2627 / 2782 / 2782 (1.06×) | 0.17 / 0 / 0 | 2.2e-11 / 1.2e-12 / 1.2e-12 | 4.35e-5 (all) | 4.7668e-2 (all) | 0.240 (all) |
| heis16 short, trap, $n=4$ | 8293 (all) (1.00×) | 0 (all) | 1.1e-12 (all) | 3.63e-5 (all) | 2.4280e-3 (all) | 0.287 (all) |
| heis16 short, spec6, $n=1$ / $n=4$ | 2575 / 7681 (all) (1.00×) | 0 (all) | 9.8e-10 / 1.0e-9 (all) | 3.23e-5 / 4.68e-5 (all) | 7.2424e-5 / 2.1123e-4 (all) | 0.290 (all) |
| hub8 long, trap, $n=1$ | 3196 / 4266 / 5138 (1.61×) | 0.71 / 0.38 / 0.15 | 1.9e-7 / 6.8e-9 / 4.2e-10 | 1.76e-3 (all) | 4.5094e-2 (all) | 6.470e-4 (all) |
| hub8 long, trap, $n=4$ | 11033 / 13656 / 15653 (1.42×) | 0.44 / 0.21 / 0.02 | 3.0e-8 / 8.3e-10 / 2.1e-12 | 5.93e-4 (all) | 2.1544e-3 (all) | 1.546e-7 / 1.546e-7 / 1.550e-7 |
| hub8 long, spec6, $n=1$ | 4012 / 4893 / 5703 (1.42×) | 0.30 / 0.16 / 0.03 | 1.6e-6 / 1.1e-7 / 2.2e-9 | 4.53e-3 (all) | 6.756e-5 / 6.543e-5 / 6.543e-5 | 1.570e-7 (all) |
| hub8 long, spec6, $n=4$ | 11936 / 13689 / 14249 (1.19×) | 0.15 / 0.04 / 0 | 3.5e-7 / 2.3e-8 / 1.0e-9 | 1.10e-3 (all) | 1.4452e-4 (all) | 7.311e-7 / 7.339e-7 / 7.339e-7 |

Operator applications here and in §5–§6 are the calls actually made
(column `ncalls` of the exported CSVs, R-34).  The Mac CSVs were written
before R-34, so their `nmatvec` is KrylovKit's `numops`, which for the
trapezoid and spectral arms omits one call per local solve;
`ref/m7_crossover_summary.py` adds the fixed number of local solves of the
trajectory ($2N_{\mathrm{sw}}(L-1)$ per trapezoid substep, $6L + 2$ per
spectral substep, checked against `n_local` of the per-step CSV and against a
post-R-34 run).  TDVP and BUG counts are unchanged (`exponentiate` counts
every call).

On the short horizon the exact state at $\tau = 1$ is not an eigenstate, so
$\sigma_H^2$ there is not a convergence measure (§8, item 5).

**Scope of the answer below.**

- (a) **Systems.**  heis16 long and short horizon and hub8 long horizon,
  trapezoid and spectral $p = 6$, $n \in \{1, 4\}$ substeps per panel,
  `krylovdim` 10 / 20 / 40, two sweeps ([Mac]; the `nsweeps = 1` runs are
  item 5).  The $N_B = 29$, $\beta = 128$ METTS Dense-X late panels and
  $L = 100$ Spec $p = 6$ `hw_auto` / `fast-v2` from the ticket are items
  6–7 ([kng], §7); at $L = 100$ ($\Lambda = 68.88$) the
  trapezoid at $n = 4$ reaches $\Delta\tau\Lambda \approx 8.8\times10^{3}$
  (last panel $\Delta\tau = 128$) and spectral $p = 6$ `hw_auto` / `fast-v2`
  $h\Lambda \approx 3.5\times10^{4}$ ($h = 512$), beyond the 341 (heis16)
  and 783 (hub8) covered here.
- (b) **Metric.**  "Same result" means equal max_err — max over the $P$
  panel edges of $\sqrt{1 - |\langle\psi|\psi_{\mathrm{ex}}\rangle|^2}$
  against the exact (ED) state vector — and equal max global relative
  residual (§3), each to the digits of Table 4.2; $\sigma_H^2$ at
  $\tau_{\max}$ agrees within 0.4 % (largest spread: hub8 spec6 $n = 4$,
  7.311e-7 vs. 7.339e-7).  Energy alone is not used.
- (c) **Cost at equal error.**  Total operator applications at kd = 40
  over kd = 10 (Table 4.2): heis16 long 1.61× / 1.25× (trap $n = 1$ / 4)
  and 1.32× / 1.08× (spec6); hub8 long 1.61× / 1.42× and 1.42× / 1.19×;
  heis16 short 1.00–1.06×.  The one case with a different max_err is hub8
  spec6 $n = 1$ (6.756e-5 at kd = 10, 6.543e-5 at kd = 40; same global
  residual and $\sigma_H^2$); the one with a different global residual is
  heis16 long spec6 $n = 1$ (2.30e-3 at kd = 10, 2.19e-3 at kd = 20 and 40;
  same max_err).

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
   global residual is the same for every kd except heis16 long spec6 $n = 1$
   (2.30e-3 at kd = 10 vs. 2.19e-3).  It is set by truncation, not by the
   Krylov budget: the same trapezoid run at cutoff $10^{-13}$ (e5 tier)
   has max global residual 5.5e-5 instead of 1.58e-3, a factor 29 for a
   1000× smaller cutoff (≈ $\sqrt{1000}$).
4. **Raising kd costs more for the same error:** 1.08–1.61× the operator
   applications on the long horizon (item (c)).  At `nsweeps = 2`,
   `krylovdim = 10` is the cheapest of the three settings in operator
   applications for the same max_err; whether that holds in walltime (the
   GMRES orthogonalisation grows as $m_K^2$) is measured on kng (§5).
5. **`nsweeps = 1` (the METTS Dense-X production setting).**  [Mac]
   Trapezoid, long horizon, $\varepsilon$ tier $10^{-3}$ (cutoff
   $10^{-10}$), heis16 and hub8, $n = 1$ and 4, kd = 10 / 20 / 40: 12 runs
   (heis16 $n = 1$ from the stopped pilot, the rest from E4, `commit =
   e289a3db7af5`).  One sweep gives the same max_err as two sweeps to five
   digits (heis16 $n = 4$: 2.430834e-3 vs. 2.430823e-3; hub8 $n = 1$:
   4.509352e-2 vs. 4.509393e-2), the same max global residual and
   $\sigma_H^2$ within 0.3 %, with 0.52–0.57× the operator applications of
   two sweeps at the same kd.  This holds at every kd, although one sweep
   at kd = 10 leaves final local residuals of 3.3e-3 / 3.2e-6 (heis16
   $n = 1$ / 4) and 1.2e-2 / 6.0e-5 (hub8), with 33–80 % of the solves at
   the ceiling; at kd = 40 they are 1.4e-8 / 1.0e-12 and 1.4e-5 / 1.4e-11.
   In these runs the time-step error (2.2e-3 to 4.8e-2) and the
   truncation-set global residual (4.3e-4 to 1.8e-3, item 3) are larger than
   the solver error, so they show no cost of one sweep at this tier; they do
   not show whether it stays hidden at $\varepsilon = 10^{-5}$ or in the
   stiff late panels of $N_B = 29$, $\beta = 128$ (§7 a; item 6).  The harness has
   no one-sweep spectral arm.
6. **$N_B = 29$, $\beta = 128$ METTS Dense-X late panels [kng] (§7 a).**
   Replay of the production trapezoid evolution from two post-collapse X
   states (task 1 / task 2 = `chain_0001` / `chain_0002`, step 50; 14
   panels, 56 substeps, 6608 local solves per sweep) at `commit = c5dc1f3`.
   Jobs `18760390` (krylovdim × nsweeps arms, both tasks on `met-cl-lx019`,
   Xeon E5-2650L) and `18760396` (`gmres_maxiter` arms; task 1
   `cip-cl-computec`, Xeon E5-2650 v3; task 2 `th-cl-edger731`).  Walltime
   ratios are within one task, so on one node.

   **Table 4.3** [kng] — production arm (`krylovdim = 10`,
   `gmres_maxiter = 1`, `nsweeps = 1`) against `krylovdim = 40`, one
   sweep, per panel (task 1 / task 2 where they differ; panels 1–8,
   $c\Lambda \le 1.3$, have $m_K \le 6$ and no ceiling).

   | panel | 9 | 10 | 11 | 12 | 13 | 14 |
   |---|---|---|---|---|---|---|
   | $c\Lambda$ | 2.61 | 5.22 | 10.4 | 20.9 | 41.8 | 47.0 |
   | $\chi$ | 67–68 | 116–117 | 166 / 182 | 200 | 200 | 200 |
   | ceiling, kd 10 | 0 | 0.002 | 0.061 / 0.068 | 0.360 / 0.379 | 0.390 | 0.415 / 0.377 |
   | mean $m_K$, kd 10 / kd 40 | 3.3 / 3.3 | 4.1–4.3 / 4.1–4.3 | 5.3 / 5.4–5.5 | 6.2 / 7.4–7.5 | 7.2 / 10.7 | 7.2–7.4 / 10.7–11.2 |
   | max $m_K$, kd 40 | 8–9 | 11 | 14 | 20 | 28 | 28–29 |
   | walltime kd 40 / kd 10 | 0.96–0.97 | 0.97–0.99 | 0.98–0.99 | 1.05–1.08 | 1.27–1.30 | 1.30–1.32 |

   **Table 4.4** [kng] — whole replay per arm (task 1 / task 2).  Shifts
   of $E_{\mathrm{rel}}$ and of the double occupancy $D$ and the
   infidelity are against the largest-budget arm of the same job
   (`kd40_mi1_ns2` in `18760390`, `kd10_mi4_ns1` in `18760396`); cost is
   relative to the production arm of the same job.

   | arm | ceiling | max $m_K$ | final-sweep max local res. | max global res. | $\Delta E_{\mathrm{rel}}$ | $\Delta D$ | infidelity | walltime | operator calls |
   |---|---|---|---|---|---|---|---|---|---|
   | `kd10_mi1_ns1` (production) | 0.088 / 0.087 | 10 | 3.3e-3 / 3.7e-3 | 1.51e-3 / 9.39e-4 | +3.5e-6 / +1.5e-6 | −5.4e-8 / +8.4e-11 | 2.3e-7 / 5.8e-7 | 1.00 | 1.00 |
   | `kd20_mi1_ns1` | 0.017 | 20 | 3.2e-5 / 3.6e-5 | 1.51e-3 / 9.39e-4 | +3.4e-6 / +1.5e-6 | −5.5e-8 / +9.7e-10 | 2.2e-7 / 5.8e-7 | 1.17 / 1.18 | 1.10 |
   | `kd40_mi1_ns1` | 0 | 29 / 28 | 1.0e-6 | 1.51e-3 / 9.40e-4 | +3.4e-6 / +1.5e-6 | −5.5e-8 / +9.0e-10 | 2.2e-7 / 5.8e-7 | 1.19 / 1.20 | 1.11 |
   | `kd10_mi1_ns2` | 0.045 / 0.043 | 10 | 1.2e-6 / 1.0e-6 | 1.41e-3 / 8.79e-4 | +6.2e-10 / −6.4e-8 | −3.6e-9 / +5.9e-9 | 2.5e-8 / 1.3e-8 | 1.57 | 1.70 / 1.69 |
   | `kd40_mi1_ns2` (reference) | 0 | 29 / 28 | 1.0e-6 | 1.40e-3 / 8.80e-4 | 0 | 0 | 0 | 1.76 / 1.74 | 1.80 |
   | `kd10_mi1_ns1` (production, `18760396`) | 0.088 / 0.087 | 10 | 3.4e-3 / 3.7e-3 | 1.51e-3 / 9.45e-4 | +6.8e-10 / +1.0e-8 | +3.4e-9 / −2.1e-9 | 2.0e-8 / 9.0e-9 | 1.00 | 1.00 |
   | `kd10_mi2_ns1` | 0.019 / 0.020 | 20 | 5.0e-5 / 5.9e-5 | 1.51e-3 / 9.44e-4 | −1.5e-8 / −2.8e-9 | +2.7e-9 / +1.1e-9 | 1.3e-8 / 4.0e-9 | 1.15 / 1.16 | 1.10 |
   | `kd10_mi4_ns1` (reference) | 0 | 31 / 32 | 1.0e-6 | 1.51e-3 / 9.40e-4 | 0 | 0 | 0 | 1.19 / 1.17 | 1.12 |

   - The production setting saturates in the late panels: 36–42 % of the
     local solves of panels 12–14 ($c\Lambda \ge 21$, $\chi = 200$) stop at
     10 Krylov vectors, and its last sweep leaves local residuals up to
     3.3–3.7e-3.  Without the cap the solves need up to 28–32 vectors
     (`krylovdim = 40` or `gmres_maxiter = 4`).
   - The cap does not change the physics at the METTS error bar.  Lifting
     it at one sweep moves $E_{\mathrm{rel}}$ by $\le 5\times10^{-8}$ and $D$ by
     $\le 1.5\times10^{-9}$ (kd 10 vs. kd 40, one sweep; kd 10 at
     `gmres_maxiter` 1 vs. 4: $\le 1.1\times10^{-8}$ and
     $\le 3.5\times10^{-9}$), of the order of the difference between the
     same production arm on two CPUs ($1.0\times10^{-7}$ in
     $E_{\mathrm{rel}}$, task 1, `18760390` vs. `18760396`).  A second
     sweep moves $E_{\mathrm{rel}}$ by $1.5$–$3.5\times10^{-6}$ and $D$ by
     $\le 5.5\times10^{-8}$.  The 95 % CIs of the $\beta = 128$ campaign are
     $\pm 3.9\times10^{-4}$ ($E_{\mathrm{rel}}$) and $\pm 9.1\times10^{-6}$
     ($D$) (`docs/metts.md` §7.3), 100–8000× larger.
   - The global residual (9.4e-4 to 1.5e-3) is the same for every
     `krylovdim` and `gmres_maxiter` and drops 6–7 % with a second sweep: it
     is set by truncation at $\chi = 200$, not by the Krylov budget (as
     item 3 on the small systems).
   - Cost: lifting the cap costs 1.15–1.20× the walltime of the replay
     (1.10–1.12× the operator calls), almost all of it in panels 12–14; a
     second sweep costs 1.57×.  The cap therefore makes the Dense-X step
     cheaper, not slower, and does not explain the [kng] 2.69×
     $\beta = 32 \to 128$ step slowdown (R-27: grid steps 48 → 56,
     $\chi = 200$ saturation 75 % → 100 %).  Panels 13–14 take 59–63 % of the
     replay; the walltime split of the production arm is 51 % operator
     applications, 30 % right-hand-side build (`t_rhs`), 9 % GMRES
     remainder, 6 % factorization, 4–5 % environments.
   - Production `krylovdim = 10, gmres_maxiter = 1, nsweeps = 1` can stay
     for METTS at $\beta = 128$; the diagnostics flag the saturation, which
     is now reported instead of silent.  Replay walltime of the production
     arm: 1082 / 1105 s (E5-2650L), 683 s (E5-2650 v3, task 1), 613 s
     (`edger731`, task 2), against 480.50 s for a whole production step on
     `rome01n2` (EPYC 7352): 2.25× and 1.42×, the latter as the 1.41×
     E5-2650 v3 / EPYC 7352 ratio of `docs/metts.md` §7.4.
7. **$L = 100$ Heisenberg, $P = 16$ [kng] (§7 b).**  Job `18760409`
   (`met-cl-lx024`, EPYC 7352, `commit = c5dc1f3`), the three arms with
   `ITE_SOLVER_DIAG=1`: spectral $p = 6$ `hw_auto` (`krylovdim = 15`),
   spectral `fast-v2` ($p = 4$, `krylovdim = 10`) and trapezoid $n = 4$
   (`nsweeps = 2`, `krylovdim = 10`, `gmres_tol = 1e-6`).  With diagnostics
   on, the error and $\chi$ of every panel edge equal those of the earlier
   runs without diagnostics (`18623170`, `18131483`) to all printed
   digits, so the instrumentation leaves the trajectories unchanged at
   $L = 100$ too.

   **Table 4.5** [kng] — per panel: ceiling fraction (all sweeps / final
   sweep), final-sweep max local residual and error at the panel edge
   (global residuals: last bullet but one).

   | panel ($h\Lambda$ or $\Delta\tau\Lambda$) | `fast-v2`: ceiling | final-sweep res. | err | GL $p = 6$: ceiling | final-sweep res. | err | trap $n = 4$: ceiling | final-sweep res. | err |
   |---|---|---|---|---|---|---|---|---|---|
   | 6 (34 / 8.6) | 0.27 / 0 | 1.2e-6 | 2.5e-3 | 0 / 0 | 1.2e-6 | 4.3e-4 | 0 / 0 | 1.4e-6 | 2.0e-2 |
   | 7 (69 / 17) | 0.77 / 0.68 | 9.9e-6 | 1.4e-3 | 0.09 / 0 | 1.1e-6 | 4.3e-4 | 0 / 0 | 1.3e-6 | 9.5e-3 |
   | 8 (138 / 34) | 0.94 / 0.93 | 7.2e-3 | 1.8e-3 | 0.19 / 0 | 1.1e-6 | 6.9e-4 | 0 / 0 | 1.1e-6 | 4.5e-3 |
   | 9 (276 / 69) | 0.94 / 0.93 | 9.9e-3 | 3.9e-3 | 0.29 / 0 | 1.0e-6 | 2.1e-4 | 0 / 0 | 1.0e-6 | 2.4e-3 |
   | 10 (551 / 138) | 0.93 / 0.94 | 4.5e-3 | 1.9e-3 | 0.56 / 0.44 | 8.0e-6 | 1.5e-4 | 0.05 / 0 | 1.0e-6 | 1.5e-3 |
   | 11 (1.1e3 / 276) | 0.92 / 0.91 | 3.5e-3 | 1.5e-3 | 0.71 / 0.67 | 7.7e-5 | 1.6e-4 | 0.17 / 0 | 1.0e-6 | 9.2e-4 |
   | 12 (2.2e3 / 551) | 0.82 / 0.84 | 5.7e-4 | 6.9e-4 | 0.68 / 0.60 | 3.9e-5 | 2.7e-4 | 0.17 / 0 | 1.0e-6 | 9.2e-4 |
   | 13 (4.4e3 / 1.1e3) | 0.74 / 0.74 | 3.5e-5 | 6.2e-4 | 0.61 / 0.57 | 2.0e-6 | 1.5e-4 | 0.16 / 0 | 1.0e-6 | 5.8e-4 |
   | 14 (8.8e3 / 2.2e3) | 0.38 / 0.34 | 5.3e-4 | 2.9e-4 | 0.32 / 0.41 | 6.8e-5 | 1.2e-4 | 0.16 / 0 | 1.0e-6 | 1.5e-4 |
   | 15 (1.8e4 / 4.4e3) | 0.58 / 0.43 | 1.8e-6 | 1.1e-4 | 0.10 / 0 | 1.0e-6 | 1.1e-4 | 0.21 / 0 | 1.0e-6 | 1.6e-4 |
   | 16 (3.5e4 / 8.8e3) | 0.80 / 0.76 | 3.7e-6 | 1.1e-4 | 0.15 / 0 | 1.0e-6 | 1.1e-4 | 0.35 / 0.03 | 1.4e-6 | 1.7e-4 |

   - **`fast-v2` (`krylovdim = 10`, no `tol_sweep1`) saturates in its final
     sweep** from $h\Lambda \approx 69$ on: 68–94 % of the final-sweep solves
     stop at the cap in panels 7–13, with final-sweep local residuals up to
     9.9e-3 against `gmres_tol = 1e-6`, on its largest-$\chi_{\mathrm{stage}}$
     panels (116–165, panels 9–11).  Its largest error (3.9e-3, panel 9)
     falls in that window, where GL $p = 6$ `hw_auto` has 2.1e-4; the two
     arms also differ in $p$ and endpoint, so the share of the cap in that
     gap is not separated (no `fast-v2` arm with a larger `krylovdim` ran).
   - **GL $p = 6$ `hw_auto` (`krylovdim = 15`)** reaches the cap in its final
     sweep only in panels 10–14 (41–67 %), with final-sweep residuals up to
     7.7e-5; mean $m_K$ peaks at 13.2 (panel 11).
   - **Trapezoid $n = 4$**: up to 35 % of the local solves (both sweeps)
     hit `krylovdim = 10` for $\Delta\tau\Lambda \ge 138$, but the second sweep
     converges (final-sweep ceiling $\le 0.03$, residual $\le 1.4\times10^{-6}$);
     mean $m_K$ rises from 0.7 to 8.6 up to $\Delta\tau\Lambda = 8.8\times10^{3}$.
     Its largest error (3.9e-2 at $\tau = 0.625$) is the early-panel step
     error, before any saturation.
   - **Global residuals grow linearly with the step** in the late panels of
     all three arms (spectral 1.3e-2 → 2.9e-2 → 6.1e-2 → 1.2e-1 for
     $h = 64 \to 512$, within 5 % for the two spectral arms; trapezoid
     5.7e-3 → 2.3e-2 for $\Delta\tau = 32 \to 128$), as a fixed truncation
     error amplified by $\|cH\|$ would, while the panel-edge errors fall to
     1.1e-4 (spectral) and 1.7e-4 (trapezoid).  At this size the global
     residual measures the truncation at cutoff $10^{-10}$, not the solver.
   - Walltime shares of the stepping (this job): operator applications
     66–67 % (spectral) / 48 % (trapezoid), GMRES remainder 20–25 % / 21 %.
     The global-residual evaluation (diagnostics only) is not part of the
     stepping walltime and adds 8–14 % / 7 % on top of it.  The GMRES
     remainder at $\chi \approx 100$–165 is well above the flop estimate
     below (1–8 % already at $\chi = 50$–75), which by that estimate points
     to per-call overhead.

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

### 5.1 Substeps and operator applications at $\max\epsilon \le \varepsilon$ [Mac]

Cell: $n^*$ (fewest substeps per panel with max_err $\le \varepsilon$) ·
operator applications of the whole trajectory at $n^*$ · largest state bond
$\chi_{\max}$ · largest $\Delta\tau\Lambda$.  "> $n$ ($e$)": not reached up to
that $n$, max_err $e$ there; † scan stopped before its $n_{\max}$; ‡ scan
status unknown (its log has no $n$ range and its last $n$ is below the
harness default 64; probably stopped); – not run.  Operator applications are
the calls made (`ncalls`, note under Table 4.2).  heis16: $d = 2$, $\Lambda = 10.66$; hub8: $d = 4$, $\Lambda = 24.47$.
Source: `ref/m7_crossover_summary.py` (table "minimal n per panel"), merged
rows in `test/fig/data/m7_crossover_scan.csv`.  Solver settings: §8 item 3.

| system | horizon | $\varepsilon$ | trap | spec4 | spec6 | tdvp2 | bugF | pbugF |
|---|---|---|---|---|---|---|---|---|
| heis16 | long | 1e-03 | 8 · 36.5k · χ 35 · 42.6 | 1 · 8.4k · χ 43 · 341 | 1 · 8.7k · χ 44 · 341 | 4 · 52.9k · χ 40 · 85.3 | 8 · 13.3k · χ 36 · 42.6 | > 64 (3.3e-03) |
| heis16 | long | 1e-05 | > 64 (4.4e-05) | > 32 (2.7e-05)† | > 32 (2.7e-05)† | 4 · 56.1k · χ 52 · 85.3 | > 32 (1.6e-05)‡ | > 16 (1.0e-02)‡ |
| heis16 | short | 1e-03 | 8 · 15.0k · χ 10 · 0.666 | 1 · 2.5k · χ 14 · 5.33 | 1 · 2.6k · χ 15 · 5.33 | 1 · 4.4k · χ 9 · 5.33 | 4 · 2.8k · χ 9 · 1.33 | > 64 (1.5e-03) |
| heis16 | short | 1e-05 | > 64 (5.9e-05) | 2 · 3.6k · χ 20 · 2.67 | 2 · 3.7k · χ 21 · 2.67 | 1 · 5.2k · χ 11 · 5.33 | > 64 (3.0e-05) | – |
| hub8 | long | 1e-03 | 8 · 20.2k · χ 109 · 97.9 | 1 · 4.9k · χ 112 · 783 | 1 · 4.9k · χ 111 · 783 | 16 · 122.7k · χ 101 · 48.9 | 4 · 4.9k · χ 103 · 196 | – |
| hub8 | long | 1e-05 | > 32 (3.5e-05) | 2 · 5.8k · χ 167 · 392 | 2 · 6.1k · χ 168 · 392 | 8 · 65.4k · χ 150 · 97.9 | – | – |
| hub8 | short | 1e-03 | 8 · 7.8k · χ 36 · 1.53 | 1 · 1.5k · χ 57 · 12.2 | 1 · 1.6k · χ 58 · 12.2 | 1 · 3.4k · χ 41 · 12.2 | 4 · 1.6k · χ 41 · 3.06 | > 64 (1.0e-03) |
| hub8 | short | 1e-05 | > 64 (5.0e-05) | 1 · 1.2k · χ 110 · 12.2 | 1 · 1.2k · χ 107 · 12.2 | 2 · 7.5k · χ 77 · 6.12 | > 64 (2.6e-05) | – |

Arms outside the table: spec6 with four two-site sweeps reaches
$\varepsilon = 10^{-5}$ on heis16 long at $n^* = 2$ (20.7k), and on hub8
long and short with the same $n^*$ as two sweeps (11.5k, 2.2k); spec6 at
cutoff $10^{-15}$ reaches it on heis16 long at $n^* = 2$ (9.5k, $\chi$ 90);
untruncated 1TDVP with the uncapped expansion (`tdvp1F`) at $n^* = 8$ in
both tiers (117k, $\chi = 246$ of the full 256; not timed).  Reaching
$\varepsilon$ nowhere: capped BUG, capped PBUG, `tdvp1t`, the trapezoid with
four sweeps (`trap_sw4`, the two-sweep max_err to three digits, §6.6) or at
cutoff $10^{-15}$ (1.02e-5 at $n = 64$), and BUG / PBUG with expansion only
while $\chi = 1$ (`bug1x`, `pbug1x`, heis16 short $\varepsilon$ tier
$10^{-3}$: 4.2e-2 and 4.3e-2, §6.4) (§6.2–6.6).  hub8 long
$\varepsilon = 10^{-5}$ scans ran to $n_{\max} = 32$.

Reading, counts only:

- $\varepsilon = 10^{-3}$: spectral needs one substep per panel in every
  configuration, for $\Delta\tau\Lambda$ up to 783; the trapezoid needs
  eight (largest $\Delta\tau\Lambda$ 0.67–98).  Spectral $p = 6$ uses
  4.1–5.8× fewer operator applications than the trapezoid and 1.7–25× fewer
  than 2TDVP; against uncapped BUG the counts are within 0.98–1.5×
  (spectral fewer on heis16 long, 8.7k vs. 13.3k; about equal on hub8;
  BUG fewer on hub8 short, 1567 vs. 1602).
- $\varepsilon = 10^{-5}$: spectral reaches it in every configuration but
  heis16 long with default settings; the trapezoid and BUG reach it nowhere
  at cutoff $10^{-13}$ (§6.6); 2TDVP needs 4–8 substeps on the long
  horizon.
- One operator application costs different amounts in each method (local
  problem: two-site $\chi^2 d^2$ for trapezoid and 2TDVP, the stage block
  with $\chi_{\mathrm{aux}}$ and $D + 1$ for spectral, one-site cores on
  augmented bases for BUG; §2.2–2.3).  The counts therefore do not order the
  methods by cost; §5.2 does.

### 5.2 Timings [kng]

**Jobs.**  Two `hpc/paper_samenode.sbatch` jobs, stage `m7time`, at
`commit = c5dc1f3`, `dirty = 0`, julia 1.13.1, 1 thread and BLAS 1 except
the `*_mt` lines, 4 cores and 8 GB allocated per job (nodes shared, not
exclusive):

- `18760388` on `met-cl-lx018` (Xeon E5-2650L, 1.8 GHz) ran the 40 lines of
  `ref/m7_crossover_time_jobs.txt` in order and reached the 6 h limit after
  28 points.  The 29th, hub8 long $\varepsilon = 10^{-5}$ tdvp2, was killed
  in its third rep and left no `time_runs.csv`.
- `18765709` on `cip-cl-computea` (Xeon E5-2650 v3, 2.3 GHz) ran the 15 hub8
  lines from hub8 long $\varepsilon = 10^{-5}$ on (`m7_jobs_hub8.txt`):
  COMPLETED in 1:52:19.

Each (system, horizon, $\varepsilon$) configuration is taken from one job.
heis16 and hub8 long $\varepsilon = 10^{-3}$ come from `18760388`, and hub8
long $\varepsilon = 10^{-5}$ and hub8 short from `18765709`.  The 18760388
rows of hub8 long $\varepsilon = 10^{-5}$ are dropped (`--time-root`,
§9).  This departs from the single job named in the header: the user
decided that the question of this section only needs ratios within one
configuration.  Ratios are therefore read along a row of Table 5.2, never
across rows or systems.

Three points ran in both jobs (hub8 long $\varepsilon = 10^{-5}$ spec4,
spec6 and spec6 with four sweeps).  Their counts are identical, and the
E5-2650L medians (82.33, 84.35, 191.08 s) are 1.31–1.34× the E5-2650 v3
ones.  The same pair of CPUs differs by 1.58× on the $\beta = 128$ replay of
§4 item 6, so the node factor depends on the workload.  Within one point
the three reps differ by at most 4.7 % (max / min), and max_err is the same
in every rep.  max_err can differ from the Mac scan at the same $n$:
heis16 long $\varepsilon = 10^{-3}$ tdvp2 $n = 4$ gives 3.97e-4 on kng and
2.77e-4 on the Mac, with the same operator applications and $\chi = 40$
(the spread of §6.7); no $n^*$ changes.

**Table 5.2.**  Median walltime of the timed region over 3 reps [s], with
$n^*$ in parentheses (substeps per panel, §5.1); "–": the method does not
reach $\varepsilon$ in §5.1.  The last two columns are the ratios of
uncapped BUG to the faster spectral arm and to 2TDVP (> 1: BUG slower).
Source: `test/fig/data/m7_crossover_time.csv` (min / median / max,
operator applications, max_err, $\sigma_H^2$, walltime split and peak RSS
per rep).

| system | horizon | $\varepsilon$ | job | trap | spec4 | spec6 | tdvp2 | bugF | bugF / spec | bugF / tdvp2 |
|---|---|---|---|---|---|---|---|---|---|---|
| heis16 | long | 1e-03 | 18760388 | 64.2 (8) | 21.7 (1) | 21.9 (1) | 87.0 (4) | 44.0 (8) | 2.03 | 0.51 |
| heis16 | long | 1e-05 | 18760388 | – | – | – | 101.4 (4) | – | | |
| heis16 | short | 1e-03 | 18760388 | 15.0 (8) | 3.90 (1) | 3.92 (1) | 5.20 (1) | 6.23 (4) | 1.60 | 1.20 |
| heis16 | short | 1e-05 | 18760388 | – | 6.84 (2) | 6.76 (2) | 6.98 (1) | – | | |
| hub8 | long | 1e-03 | 18760388 | 182.0 (8) | 63.7 (1) | 64.4 (1) | 782.7 (16) | 41.5 (4) | 0.65 | 0.053 |
| hub8 | long | 1e-05 | 18765709 | – | 62.9 (2) | 62.7 (2) | 341.0 (8) | – (not scanned) | | |
| hub8 | short | 1e-03 | 18765709 | 28.5 (8) | 9.50 (1) | 9.94 (1) | 11.39 (1) | 8.01 (4) | 0.84 | 0.70 |
| hub8 | short | 1e-05 | 18765709 | – | 8.97 (1) | 9.68 (1) | 31.55 (2) | – | | |

Arms outside the table, same jobs:

- heis16 long $\varepsilon = 10^{-5}$: spec6 with four two-site sweeps 63.8 s
  and spec6 at cutoff $10^{-15}$ (`spec6_c15`) 30.1 s, both at $n = 2$.
- spec6 with four sweeps: hub8 long $\varepsilon = 10^{-5}$ 143.4 s and
  hub8 short $\varepsilon = 10^{-5}$ 20.2 s, 2.1–2.3× the two-sweep arm at
  the same max_err.
- The PBUG multi-core column, uncapped PBUG at $n = 64$ and not at
  $\varepsilon$:

  | configuration | serial | 4 threads (`pbugF_mt`) |
  |---|---|---|
  | heis16 long | 241.2 s, max_err 3.34e-3 | 231.6 s, 3.33e-3 |
  | heis16 short | 75.0 s, 1.45e-3 | 70.1 s, 1.45e-3 |
  | hub8 short | 90.3 s, 1.04e-3 | 83.5 s, 1.07e-3 |

  Four threads gain 1.04–1.08×.

**Is BUG worth it for long time steps?**  Uncapped BUG (`bugF`, §6.2) on
the long horizon, where $\Delta\tau\Lambda$ reaches 43 (heis16) and 196
(hub8) at its $n^*$:

- **$\varepsilon = 10^{-3}$, hub8 long ($d = 4$, $\chi \approx 103$–112):**
  BUG is the fastest method.  It takes 41.5 s at $n = 4$, against 63.7 s
  for spectral at $n = 1$ (1.53×), 182.0 s for the trapezoid (4.4×) and
  782.7 s for 2TDVP (18.8×; $n = 16$, set by the backward substep, §6.1).
  Both BUG and spectral use about 4.9k operator applications.  BUG's are
  cheaper: 8.4 ms each against 13.0 ms on the spectral stage block
  ($\chi_{\mathrm{aux}} = 138$; walltime per operator application,
  `wall_s / ncalls`, BUG's expansion included).
- **$\varepsilon = 10^{-3}$, heis16 long ($d = 2$, $\chi \approx 36$–44):**
  BUG (44.0 s, $n = 8$) is 2.03× slower than spectral (21.7 s, $n = 1$).
  It needs 1.6× the operator applications (13.3k vs. 8.4k), and each costs
  more (3.3 vs. 2.5–2.6 ms).  It still beats the trapezoid by 1.46× and 2TDVP
  by 1.98×.
- **$\varepsilon = 10^{-5}$:** BUG reaches it in none of the three
  configurations scanned: its minima are 1.3–1.7e-5 at cutoff $10^{-13}$
  (§6.6), and hub8 long was not scanned.  Spectral is 5.4× faster than
  2TDVP on hub8 long.  On heis16 long only the four-sweep or
  cutoff-$10^{-15}$ spectral arms reach $\varepsilon$, at 63.8 s and
  30.1 s against 101.4 s for 2TDVP.
- **Short horizon:** on hub8 BUG is 1.19× faster than spectral; on heis16 it
  is 1.60× slower, and also 1.20× slower than 2TDVP.
- **BUG's walltime split:** the global Krylov expansion (`t_expand`) is
  41–50 % of BUG's walltime in all four $\varepsilon = 10^{-3}$
  configurations; serial PBUG spends 57–65 % there.

**Limits of the comparison.**

- **Doubling grid.**  $n$ runs over powers of two, and spectral is already
  at $n = 1$, so a finer grid could only lower BUG's times.  BUG's max_err
  falls about 4× per doubling (§6.2).  On that basis $n = 3$ would not
  reach $10^{-3}$ on hub8 long (2.6e-3 at $n = 2$), so its $n^* = 4$
  stands.  On heis16 long (1.20e-3 at $n = 4$), $n = 5$ probably would, at
  roughly 5/8 of the $n = 8$ walltime, which is still slower than spectral.
  These are estimates; no such run was made.
- **Accuracy actually reached.**  At its $n^*$ BUG reaches max_err
  2.8e-4–7.1e-4, while spectral at $n = 1$ is already at 4.8e-5–3.8e-4.
  For a target between $10^{-4}$ and $10^{-5}$ BUG would need $n$ well above
  8 (untested), while spectral stays at one or two substeps.
- **Setup.**  The ratios hold for $L = 8$ / 16, where BUG's augmented bond
  is near full rank (231–256, §6.2), and for the `ref/` implementation
  (§8 item 4).  The library-default expansion cap does not work here: it
  stalls at 3–5e-3 and does not leave the hub8 Néel state (§6.2, §6.4).
  PBUG does not reach $10^{-3}$ at $n \le 64$, and 4 threads gain at most
  1.08×.

Reading for the question "use BUG for long time steps?":

- Uncapped BUG earns its place only at loose accuracy ($\sim10^{-3}$) on
  the $d = 4$ system, where it is 1.5× faster than spectral and far faster
  than 2TDVP.
- On $d = 2$ it is 2× slower than spectral.
- At $10^{-5}$ it does not reach the target.
- Against 2TDVP on the log grid it wins in three of the four $10^{-3}$
  configurations (the exception is heis16 short).
- Spectral is the fastest method, or within 1.53× of the fastest, in every
  configuration measured.

Other ratios in the table, spectral (faster arm) against:

- the trapezoid: 2.86–3.84× faster at $\varepsilon = 10^{-3}$;
- 2TDVP at $\varepsilon = 10^{-3}$: 4.0× faster (heis16 long), 12.3× (hub8
  long), 1.33× (heis16 short) and 1.20× (hub8 short);
- 2TDVP at $\varepsilon = 10^{-5}$: 5.4× faster (hub8 long), 3.5× (hub8
  short) and 1.03× (heis16 short).

**Setup of the timed points.**  `ref/m7_crossover_time.sh` runs each line
in its own julia process.  The list holds:

- 34 points at their $n^*$: every cell of §5.1 that reaches $\varepsilon$,
  plus spec6 with four sweeps (heis16 long, hub8 long and short) and at
  cutoff $10^{-15}$ (heis16 long), all at $\varepsilon = 10^{-5}$;
- the six PBUG lines.

Each point runs a warm-up first (compilation and the $n = 1$ panels 1, 2
and $P$; 50–227 s for the 40 points), then 3 reps.  The timed region is the stepping only:
the comparison with the exact state, the energy and the variance are
outside it.

**Why `18760388` timed out.**  The 6 h allocation was sized from operation
counts × Mac seconds per call × 2.5, which leaves out the fixed cost of
each point: julia start and load, DMRG for $E_0$ (and $E_{\max}$ for hub8),
the references and the warm-up.  Of its 19759 s over 28 points, 40 % were
timed reps, 25 % warm-ups and 35 % the rest.  The slow node added to this:
hub8 long $\varepsilon = 10^{-3}$ tdvp2 alone took 2770 s.  The Mac seconds
appear in no table.

**Smoke test [Mac].**  Three lines run through the wrapper from `e289a3d`,
1 rep each, all exit 0:

- `pbugF_mt`, $n = 64$: max_err 1.041830e-3, equal to the serial scan;
- spec6 at cutoff $10^{-15}$: 3.094e-7 against 3.161e-7 in its scan, the
  spread of §6.7;
- `spec6_sw4`.

**Log warnings.**

- The heis16 logs held ITensors `warn_order` warnings with stack traces
  (136–6760 per point), all from the exact-state comparison (`full_vector`)
  outside the timed region.  They are removed from the archived logs (§9).
- Both hub8 long tdvp2 logs end with 9 and 12 KrylovKit `expintegrate`
  warnings (total error up to $10^{105}$).  They come from the warm-up at
  $n = 1$ (the unstable backward substep of §6.1): the Mac scan logs show
  the same warnings at $n = 1$ and 2 and none at $n = 8$ or 16, and the
  timed reps have the scan's max_err.  They appear after the rep lines
  because stderr is flushed when the process exits; the killed
  `18760388` point has none.

COLLAB.md §7 carries Table 5.2 and the reading.

### 5.3 Outside the measured range: where TDVP and BUG may win [theory]

§5.2 measures imaginary-time evolution on the log grid at $L \le 16$, the
regime the implicit steppers were built for.  This subsection lists where
the TDVP family can have an advantage that §5.2 does not measure.  Every
item is [theory] unless it names a section with data, and none is a
result of this audit.

1. **Real-time evolution.**  TDVP's local problems are
   $e^{-i\Delta t H_{\mathrm{eff}}}$ with Hermitian $H_{\mathrm{eff}}$.  The
   propagator is unitary ($\kappa_2 = 1$), the backward substep is unitary
   too (no blow-up as in §6.1), and only the Lanczos length grows,
   $m_L \sim O(\Delta t\,\Lambda_{\mathrm{eff}})$.  The one-site integrator
   keeps the norm and the energy of a time-independent $H$ up to the
   Krylov tolerance, and the symmetric sweep is time-reversible.

   The trapezoid would instead solve $M x = b$ with $M = I + i\,c\,H$.  This
   $M$ is normal with Hermitian part $I$: its field of values is the segment
   $1 + i\,c\,[E_{\min}, E_{\max}]$ on the line $\mathrm{Re}\,z = 1$, so it is
   accretive, not indefinite, and GMRES has convergence bounds for it.  The
   segment runs parallel to the imaginary axis instead of along the positive
   real axis, and that slows GMRES.  When the spectrum straddles the shift,
   the iteration count grows like $O(c\Lambda)$, against $O(\sqrt{c\Lambda})$
   for the imaginary-time system $I + cH$, which is positive definite with
   condition number $\le 1 + c\Lambda$.

   Genuine indefiniteness appears only in the multi-stage Gauss–Legendre
   stage system.  Its eigenvalues are
   $1 + i\,(h/2)\,\mu_j E$, with $\mu_j$ the eigenvalues of $S_{\mathrm{leg}}$.
   They cross into $\mathrm{Re}\,z < 0$ once
   $h|E| > 2/\max_j|\mathrm{Im}\,\mu_j|$, which is 6.93, 8.65 and 11.80 for
   $p = 2$, 4, 6 (computed from `spectral_rule(p).S_leg`).

   Norm preservation alone does not separate the methods: the trapezoid
   (Cayley transform) and Gauss–Legendre collocation also preserve the norm
   before truncation.  What does not carry over is the log grid, whose
   growing steps rely on the decay $e^{-\tau(E - E_0)}$ of the high-energy
   components; in real time nothing decays.  For dynamics (quenches,
   spectral functions, transport), TDVP and BUG are the default choice, and
   this audit gives no reason to change that.
2. **Large imaginary-time steps within the TDVP family** (mechanism
   [theory], numbers §5.2 / §6.1).  The backward substep of the projector
   splitting evolves with $e^{+\Delta\tau H_{\mathrm{eff}}/2}$ and amplifies
   the upper end of the local spectrum.  BUG has only forward steps.

   On hub8 long at $\varepsilon = 10^{-3}$ (cutoff $10^{-10}$), this limits
   2TDVP to $\Delta\tau\Lambda \le 49$ ($n^* = 16$).  BUG runs at
   $\Delta\tau\Lambda = 196$ and is 18.8× faster.  At $\varepsilon = 10^{-5}$
   (cutoff $10^{-13}$), 2TDVP runs stably at $n^* = 8$
   ($\Delta\tau\Lambda = 97.9$), so the limit depends on the cutoff as well as
   on $\Delta\tau$.  If a TDVP-type method is wanted for large imaginary-time
   steps, BUG is the one to use.
3. **Large local dimension.**
   - **Cost model.**  With the per-step global Krylov expansion (§2.3,
     §6.4), BUG's K-step works on cores $(2\chi_e, d, \chi_e)$, where
     $\chi_e = \gamma\chi$ is the expanded bond.  From §2.2 its matvec costs
     $6Dd\chi_e^3 + 2D^2d^2\chi_e^2$, against $2Dd^2\chi^3 + 2D^2d^3\chi^2$ for
     the two-site matvec of trapezoid and 2TDVP.  The ratio of the $\chi^3$
     terms is $3\gamma^3/d$.
   - **Numbers.**  At $\gamma = 1$, with all terms, $D = 6$ and $\chi = 108$,
     the ratio is 0.66× at $d = 4$ and 0.23× at $d = 10$
     (electron-phonon models with a boson cutoff, Bose–Hubbard, large
     spin).  Any expansion with $\gamma^3 > d/3$ cancels the advantage.
     $\gamma$ at large $L$ has not been measured.
   - **Spectral.**  The spectral bulk matvec carries $d^2$, like the
     two-site one, on the larger stage bond $\chi_s$.
   - **Terms that do not shrink.**  The $d^3$ terms remain on both sides:
     the two-site SVD ($\approx 13\,d^3\chi^3$), and the `densitymatrix`
     eigen-step ($c_{\mathrm{eig}}\,d^3$ times the cube of its bond) of the
     trapezoid's right-hand side and of the expansion, which runs on
     $\chi_e$.  The gain is therefore bounded by the matvec share.
   - **Not evidence.**  The hub8 timings of §5.2 (8.4 vs. 13.0 ms per
     operator application, `wall_s / ncalls`, BUG's expansion included) point
     the same way, but they are no evidence: at $L = 8$ the augmented bond is
     near the full rank $4^4 = 256$.  Testing this needs a $d \ge 8$ model at
     $L \gtrsim 32$.
4. **Parallelism.**  PBUG updates all $L$ cores independently with the old
   environments (§2.3), so its walltime can fall with the core count at
   large $L$.  As implemented, the expansion, the assembly and the truncation
   are serial: 77–81 % of the serial PBUG walltime in the three timed
   configurations [kng] (`1 − (t_env + t_matvec + t_gmres_other +
   t_factor) / wall_s`).  That limits the speedup to 1.23–1.31× at any
   thread count (Amdahl).  4 threads gain 1.04–1.08× at $L \le 16$ (§5.2).
   The `ref/` PBUG is also first order (max_err $\approx 0.2/n$, §6.3).  A
   second-order, step-rejecting PBUG with a parallel expansion at
   $L = 100$ is untested.

Not an advantage relative to the implicit steppers:

- **Long-range interactions and 2D cylinders, as far as applicability
  goes.**  TDVP applies any MPO without Trotter splitting, an advantage over
  TEBD only; trapezoid and spectral use the same MPO.  Cost is another
  matter at large MPO bond $D$:
  - Steps whose $\chi^3$ term is linear in $D$: the two-site matvec of
    2TDVP and of the spectral stage system (`:modal` / `:hw_auto`
    endpoints).
  - Steps that scale as $O(D^2d\chi^3 + D^3d^2\chi^2)$ in flops and
    $O(LD^2\chi^2)$ in memory (§2.2): the trapezoid's right-hand side (a
    `densitymatrix` apply) and the global Krylov expansion of BUG and 1TDVP.
  - At large $D$ this favours 2TDVP and spectral, unless the trapezoid
    switches to a fit or zip-up apply.
- **Robustness to small singular values.**  The projector-splitting TDVP
  and BUG integrators have error bounds that do not depend on them.  The
  implicit steppers solve on the full two-site or stage space in mixed
  canonical form and do not invert singular values either.

Requirement within the TDVP family, not an advantage over the implicit
steppers:

- **Rank growth from product states (METTS).**  Every METTS step restarts
  from a product state.  Trapezoid and spectral grow the bond from
  $\chi = 1$ by their two-site sweeps.  1TDVP and BUG without expansion stay
  in a diagonal product state such as Néel.  They need the global Krylov
  expansion every step, uncapped: with the library-default cap, BUG and PBUG
  stay in the hub8 Néel state (§6.4).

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
  state warmed to $\tau = 0.2$, 20 steps of 0.01): $E - E_0$ after the step is 1.04e-3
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
[kng] The expansion's share of the BUG walltime (`t_expand` / `wall_s`) is
41–50 % at $n^*$ in the four $\varepsilon = 10^{-3}$ configurations (§5.2);
the Mac shares are not used (run-status note).

### 6.3 PBUG (reference implementation)

- [Mac] No cap, heis16 long: max_err 0.92 ($n = 1$), 6.9e-2, 3.7e-2, 2.2e-2,
  1.2e-2, 6.0e-3, 3.3e-3 ($n = 64$).  The error halves per doubling of
  $n$ (first order) from a large constant, max_err $\approx 0.2/n$, so
  $\varepsilon = 10^{-3}$ would need $n \approx 200$ on this grid.
- [Mac] Default cap, heis16 short: max_err 1.11e-3 ($n = 32$) and 1.17e-3
  ($n = 64$), with the largest state bond falling from 43 ($n = 1$) to 6
  ($n = 64$): the rank does not grow when $\Delta\tau$ is small.  Not
  explained (§8).

- [Mac] No cap, short horizon (E4): heis16 1.59e-2, 1.26e-2, 6.13e-3,
  3.17e-3, 1.80e-3, 1.20e-3, 1.45e-3 ($n = 1, 2, \dots, 64$); hub8 6.02e-2,
  1.42e-2, 9.00e-3, 3.88e-3, 2.38e-3, 1.21e-3, 1.04e-3 ($\varepsilon$ tier
  $10^{-3}$).  No PBUG variant reaches $\varepsilon = 10^{-3}$ at
  $n \le 64$ in any configuration scanned, so the PBUG multi-core column of
  §5.2 is timed at $n = 64$, not at $\varepsilon$.
- [Mac] Four threads give results comparable to the run-to-run spread of
  serial PBUG (§6.7).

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

[Mac] `tdvp1t` uses the library-default expansion cap (§6.2) and reaches
$\varepsilon$ nowhere.  On heis16 it reproduces capped BUG for $n \ge 4$
(long horizon, $\varepsilon$ tier $10^{-3}$: 3.14e-3, 4.30e-3, 4.03e-3,
4.11e-3, 4.83e-3 for $n = 4, \dots, 64$; BUG 3.12e-3, 4.30e-3, 4.02e-3,
4.11e-3, 4.83e-3) at 8–12× its operator applications (934084 vs. 75619 at
$n = 64$); at $n = 1$, 2 it fails as tdvp2 does (max_err 1.0, §6.1).  On
hub8 it stays in the product state ($\chi = 1$; max_err 0.972 long, 0.826
short), as capped BUG does (§6.4).  At cutoff $10^{-13}$ its best points are
1.94e-5 (heis16 long, $n = 4$) and 2.22e-5 (short, $n = 2$); for larger $n$
the error rises to 1.6–1.8e-3.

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
| heis16 spec6, cutoff $10^{-15}$ | – | 3.16e-7 | 2.17e-6 | 4.54e-6 | – | 5.02e-6 | – | single points |
| hub8 trap | 4.51e-2 | 8.96e-3 | 2.15e-3 | 5.33e-4 | 1.33e-4 | 3.47e-5 | – | finished ($n_{\max} = 32$) |
| hub8 spec6 | 2.20e-5 | 2.46e-6 | – | – | – | – | – | finished |

Short horizon, same tier [Mac]:

| $n$ | 16 | 32 | 64 |
|---|---|---|---|
| heis16 trap | 1.50e-4 | 4.16e-5 | 5.86e-5 |
| heis16 bugF | 3.63e-5 | 1.65e-5 | 3.01e-5 |
| hub8 trap | 9.61e-5 | 2.70e-5 | 5.01e-5 |
| hub8 bugF | 3.70e-5 | 1.30e-5 | 2.62e-5 |

- The trapezoid error falls 4.0–4.8× per doubling of $n$ up to $n = 16$
  (second order), 3.5× from 16 to 32, and then stays at 4.3–4.4e-5
  ($n = 32$, 64): a floor 4.3× above $\varepsilon$.  hub8 falls 3.8–5.0×
  per doubling to 3.47e-5 at $n = 32$, its $n_{\max}$, with no floor
  visible yet.
- Spectral $p = 4$ and $p = 6$ agree to three digits for $n \ge 2$, have
  their minimum 1.05e-5 at $n = 2$, and the error grows with $n$ (2.75e-5
  at $n = 32$).  At $n = 2$ both the sweep count and the cutoff enter: four
  two-site sweeps instead of two give 3.53e-6 at cutoff $10^{-13}$, and two
  sweeps at cutoff $10^{-15}$ give 3.16e-7 (cutoff check below).
- The floor rows are not limited by the Krylov budget.  Trapezoid
  ($\texttt{krylovdim} = 10$): ceiling fraction 0.008 / 0.000 at
  $n = 32$ / 64 on the long horizon and 0.000 / 0.000 on the short horizon
  (same floor, 4.16e-5 / 5.86e-5), largest $m_K$ 10 and 5, final-sweep local
  residual $\le 1.0\times10^{-12}$ (`gmres_tol`).  Spectral ($\texttt{krylovdim} = 20$):
  ceiling 0 for $n \ge 8$, local residual $1.0\times10^{-9}$ (`gmres_tol`).  A
  `krylovdim = 40` arm is therefore not needed.  The max global residual of the
  trapezoid floor rows is 1.1e-6 (short) and 1.2–2.5e-6 (long), above the
  $\approx 10^{-8}$ measurement floor (§3).  It is set by the cutoff, not by
  the sweep count: four sweeps leave it unchanged (long, $n = 32$ / 64:
  2.50e-6 / 1.14e-6; short 1.09e-6 / 1.12e-6), while cutoff $10^{-15}$
  lowers it 7–9× (long: 2.67e-7 / 1.65e-7; $n = 16$: 4.8e-7 vs. 4.0e-6).
- Cutoff check (E4, `commit = e289a3db7af5`).  At cutoff $10^{-15}$ the
  trapezoid keeps converging at second order: max_err 1.52e-4 / 3.77e-5 /
  1.02e-5 at $n = 16$ / 32 / 64 (3.7× per doubling at the end), max global
  residual 4.8e-7 to 1.6e-7, $\chi_{\max}$ 75.  The trapezoid floor at
  4.3–4.4e-5 is therefore set by the cutoff $10^{-13}$, not by the sweep
  count: four sweeps at cutoff $10^{-13}$ give 1.51e-4 / 4.26e-5 / 4.39e-5,
  the two-sweep values to three digits, for 1.89–1.91× the operator
  applications (361807 vs. 189171 at $n = 64$).  Spectral $p = 6$
  at $n = 2$ reaches 3.16e-7 at cutoff $10^{-15}$, against 1.05e-5 at
  $10^{-13}$ (two sweeps) and 3.53e-6 with four sweeps at $10^{-13}$: the
  cutoff sets most of the spectral floor at $n = 2$.
- Spectral at cutoff $10^{-15}$ still loses accuracy as $n$ grows: 3.16e-7,
  2.17e-6, 4.54e-6, 5.02e-6 at $n = 2$, 4, 8, 32 (cutoff $10^{-13}$:
  1.05e-5, 1.09e-5, 1.46e-5, 2.75e-5).  Below the cutoff floor a second
  contribution remains that grows with the number of substeps.  The max
  global residual of these rows is 1.2e-6 to 5.1e-6 ($n = 4$–32), the order
  of max_err; whether the two-sweep stage residual is that contribution is
  not tested (four sweeps ran only at cutoff $10^{-13}$, $n \le 2$).
- Four sweeps change nothing on the other systems (E4): trapezoid heis16
  short, hub8 long and hub8 short at every $n$, and spectral $p = 6$ hub8
  long ($n = 1$, 2) and short ($n = 1$), give the two-sweep max_err within
  0.07 % (e.g. hub8 short trapezoid $n = 64$: 5.0158e-5 vs. 5.0141e-5) for
  1.76–1.96× the operator applications.  Only heis16 long spectral gains
  ($n = 2$: 1.05e-5 → 3.53e-6).
- On the short horizon the trapezoid and uncapped BUG have their minimum at
  $n = 32$ and lose accuracy from 32 to 64 substeps (trapezoid 1.4–1.9×,
  BUG 1.8–2.0×); the minima, 1.3e-5 to 4.2e-5, are above $\varepsilon$.
  An error that rises with the number of truncations is what accumulated
  truncation error at a fixed cutoff gives; the cutoff-$10^{-15}$ trapezoid
  check (long horizon) is consistent with that; the short horizon was not
  rerun at $10^{-15}$.

### 6.7 Run-to-run spread and threaded PBUG

[Mac] `outputs/m7_crossover/repro/` (job list `repro_queue.txt` there;
exported as `test/fig/data/m7_crossover_repro.csv`, one row per run with its
directory and manifest thread count): one batch process
(`commit = e289a3db7af5`, `JULIA_NUM_THREADS = 4`, BLAS 1 thread) ran single
points repeatedly; the serial methods do not use the extra threads.  The E4
`pbugF_mt` point ran in a one-thread batch process (`threads=1` in its
manifest and log; a batch line cannot change the thread count, R-35), so it
did not test threads; this run replaces it, and the summary script drops that
row from the scan export (max_err 1.525e-2, the threaded code path on one
thread).

| point | runs | max_err |
|---|---|---|
| heis16 short e3 pbugF $n = 1$, serial | 3 (+1 E4) | 1.761e-2, 1.625e-2, 1.683e-2 (E4: 1.587e-2) |
| same, `pbugF_mt` on 4 threads | 3 | 1.827e-2, 1.621e-2, 1.634e-2 |
| heis16 long e3 pbugF $n = 8$ | 2 | 2.158e-2, 2.140e-2 |
| heis16 short e3 bugF $n = 4$ | 2 (+1 E4) | 5.682e-4, 5.727e-4 (E4: 5.736e-4) |
| heis16 short e3 trap $n = 8$ | 2 | 6.297172e-4, 6.297171e-4 |
| heis16 short e5 spec6 $n = 2$ | 2 | 7.106104e-6, 7.106401e-6 |

- The threaded PBUG results (1.621e-2 to 1.827e-2) are comparable to the
  serial spread (1.587e-2 to 1.761e-2); one threaded run lies 4 % above the
  largest serial one.  With 3 + 1 serial and 3 threaded runs this does not
  separate a threading effect from the run-to-run spread.
- The spread depends on the method: $\approx 2\times10^{-7}$ relative for the
  trapezoid, $4\times10^{-5}$ for spectral (3719 vs. 3713 operator
  applications), about 1 % for uncapped BUG ($n = 4$) and PBUG ($n = 8$), and
  1.59e-2 to 1.83e-2 (±7 %) for uncapped PBUG at $n = 1$ (the seven runs of
  the table), where $\chi_{\mathrm{aux}}$ (104 to 119) and the final state
  bond (36 to 40) vary too.
- The initial state (Néel product) and the exact references (cache) are the
  same in every run, and no step draws random numbers.  The runs differ at
  rounding level: random ITensor index ids (contraction and memory order)
  and the DMRG estimate of $E_0$ used for the shift (from a random MPS;
  equal to the 12 printed decimals).  That the rank decisions of expansion,
  augmentation and truncation amplify these differences is a plausible
  reading, not one tested here.
- For §5: an $n^*$ of BUG or PBUG close to $\varepsilon$ can change between
  runs (hub8 short PBUG: 1.04e-3 at $n = 64$); the kng job records max_err
  for every rep.

---

## 7. Cluster probes

Both ran on `kng` (the user's choice) on 2026-12-17/18 at `commit =
c5dc1f3`, `dirty = 0`: (a) `18760390` (krylovdim × nsweeps) and
`18760396` (`gmres_maxiter`), (b) `18760409`; results in §4 items 6–7,
archives in §9.  The commands below are the ones submitted.
Both are opt-in and change no default.  They and the timing job of §5.2 run
from one worktree of the branch tip, so the shared checkout
`$WORK/imaginary_time_evo` stays on `main` (the scripts take `REPO`; `logs/`
is gitignored, so the manifest keeps `dirty=0`).  The tip must include the
R-34 / R-35 fixes (ceiling and $m_K$ with `gmres_maxiter` $\ge 2$, complete
`time_runs.csv`); `e289a3d`, which the earlier version of this section named,
does not.  Every manifest records the commit:

```bash
cd $WORK/imaginary_time_evo && git fetch origin claude/m7-cost-audit
git worktree add --detach $WORK/ite-m7-audit origin/claude/m7-cost-audit
cd $WORK/ite-m7-audit && git rev-parse HEAD && mkdir -p logs && git status --short | wc -l   # expect 0
```

Submit all three from `$WORK/ite-m7-audit` with `REPO=$WORK/ite-m7-audit` in
front of `sbatch`.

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
  REPO=$WORK/ite-m7-audit sbatch --partition=cluster --array=1-2 --cpus-per-task=1 --mem=8G --time=06:00:00 \
  --job-name=aim-sdiag-U8-b128 hpc/anderson_metts.sbatch
```

A `gmres_maxiter` arm is one more variable:
`ITE_PROBE_KDS=10 ITE_PROBE_MAXITERS=1,2,4 ITE_PROBE_NSWEEPS=1` (3 arms) as a
second submission with its own `OUT`, or the β = 256 analogue with
`ITE_BETA=256` and the β = 256 run directories.  This arm needs the R-34
fix: before it, a solve that ran all `gmres_maxiter` $\ge 2$ cycles counted
fewer than `krylovdim · maxiter` vectors and was never flagged at the ceiling.  A [Mac] smoke test (N_B = 3,
β = 4, arms `kd10_mi1_ns1` / `kd10_mi2_ns1`) ran end to end; at β = 4 no solve
reaches the ceiling, so the two arms are identical.

Budget: 6 arms per task; [kng] a production Dense-X step at β = 128
(evolution + collapse) took 480.50 s on `rome01n2` (`docs/metts.md` §7.2; the
90.4 % there is the Dense-X share of a Z + X step pair, not a share of the
Dense-X step), the replay evolves without the collapse, and the
`nsweeps = 2` arms take about twice as long, so ≈ 1.2 h per task
($3 \times 480 + 3 \times 960$ s) before the up-to-2.2× node spread;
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
ITE_STAGE=sdiag OUT="$OUT" REPO=$WORK/ite-m7-audit sbatch --time=04:00:00 --job-name=zima-sdiag hpc/paper_samenode.sbatch
```

(Adjust the symlink source if the v3 cache lives elsewhere: `ls
$SCRATCH/imaginary_time_evo/runs/*/refs_cache_v3_n16.jls`.)  Send back
`compare_*_sdiag*_solverdiag.csv`, the CSVs, manifest and `sacct`.
`--time` basis [kng]: the three arms took 354 s (GL p6 `hw_auto`, job
18623170), 269 s (`fast-v2`) and 460 s (trapezoid $n = 4$; both job
18131483), cumulative `time` column of their compare CSVs, 18 min together;
×2.2 node spread and ×2 for the diagnostics and three julia start-ups give
≈ 80 min; `--time=04:00:00` (as in the `hpc/paper_samenode.sbatch` header)
leaves 3× that.  [Mac] Pre-flight: the stage function, taken verbatim from
`e289a3d` with `julia` routed through `scripts/jrun`, ran all three arms at
$L = 8$, $\tau_{\max} = 4$, $P = 4$ (exit 0, one `*_solverdiag.csv` row per
panel or substep, no errors in the log).  Questions
it answers: $m_K$ and ceiling fraction per panel at $\Delta\tau\Lambda$ up to
$\approx 8.8\times 10^{3}$ (trapezoid n = 4, last panel $\Delta\tau = 128$,
$\Lambda = 68.88$) and spectral $h\Lambda$ up to $\approx 3.5\times10^{4}$
($h = 512$); whether `fast-v2` (`kr=10`, no `tol_sweep1`) sits at the
ceiling on its largest-$\chi_{\mathrm{stage}}$ panels (peak 165 at $h = 16$
in `18131483`; in `18087302` one panel, $\tau = 8$, reached 200; the five
$\chi_{\mathrm{stage}} = 200$ panels belong to the earlier `:quadrature`
baseline); the global stage residual per panel.


---

## 8. Caveats and open items

1. **System size.**  $L = 16$ ($d = 2$) and $L = 8$ ($d = 4$) are small: the
   state bond stays $\le 168$ (hub8, $\varepsilon = 10^{-5}$; $\le 90$ on heis16) and the expanded or augmented bonds of 1TDVP,
   BUG and PBUG reach the full rank (256 at $L = 16$).  Walltime ratios at
   these sizes do not transfer to $L = 100$, $\chi \approx 108$; there the
   $\chi^3$ terms of §2 dominate and any per-call GMRES overhead (§4) shrinks.
   §5 measures the substep counts each method needs for a given error; the
   cost per substep at $L = 100$ follows §2.  Where other regimes may
   favour TDVP or BUG (real time, large $d$, many cores) is argued in §5.3
   [theory] and not measured.
2. **Hardware.**  [Mac] Apple M4 (4 performance + 6 efficiency cores,
   16 GiB), Julia 1.13.2, OpenBLAS 1 thread, `JULIA_NUM_THREADS = 1`, QN
   block sparsity on, threaded block sparse off.  The scans and pilots ran
   with up to 13 julia processes at a time; no Mac walltime is used.  Every
   timing of §5 and of the COLLAB table comes from kng: each configuration
   from one `hpc/paper_samenode.sbatch` job (`18760388`, Xeon E5-2650L, or
   `18765709`, Xeon E5-2650 v3), min / median / max over 3 reps, warm-up
   excluded, the Parallel BUG multi-core column in the same job as its
   configuration.  Ratios across configurations, and so across the two
   systems, are not used (node factor 1.31–1.58×, workload-dependent,
   §5.2).  The nodes were shared (no `--exclusive`); the three reps of a
   point differ by at most 4.7 %.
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
8. **Probe scope:** the $N_B = 29$ replay covers two trajectories of one
   $\beta$ (128) and the $L = 100$ run one arm per method (§4 items 6–7);
   whether `fast-v2`'s error peak comes from its Krylov cap is not
   separated (no larger-`krylovdim` `fast-v2` arm).
9. **Open items:** the bond shrinking with smaller $\Delta\tau$ in capped
   PBUG and in BUG/PBUG with in-step augmentation only (§6.3–6.4); why the
   library-default expansion does not grow the bond of the hub8 Néel state
   (§6.4).  Both concern `ref/bug_mps.jl` together with
   `ITensorMPS.expand` and are not resolved here.  The
   $\varepsilon = 10^{-5}$ floor of trapezoid and spectral (§6.6) is set
   mainly by the cutoff $10^{-13}$ (Krylov ceiling excluded; four sweeps
   change max_err by less than 0.07 % except heis16 long spectral at
   $n = 2$; at cutoff $10^{-15}$ the trapezoid converges to 1.02e-5 at
   $n = 64$).  Open: the part of the spectral error that still grows with
   $n$ at cutoff $10^{-15}$ (§6.6).
10. **Run-to-run spread.**  Repeats of the same point differ (§6.7): by
   $\approx 2\times10^{-7}$ relative (trapezoid), $4\times10^{-5}$ (spectral),
   about 1 % (uncapped BUG) and up to ±7 % (uncapped PBUG at $n = 1$).  For
   BUG and PBUG an $n^*$ close to $\varepsilon$ can change between runs.

---

## 9. Data and reproduction

**Code.**  `src/solver_diagnostics.jl` (instrumentation, §3);
`ref/m7_crossover.jl` (pilot / scan / time harness, exact references);
`ref/bug_mps.jl` (rank-adaptive and parallel BUG);
`ref/m7_crossover_summary.py` (tables of §4–§5, CSV export, timed-job list;
`--time-root` merges the timing jobs, one job per configuration);
`ref/m7_crossover_time.sh` (sequential timed reps; the kng `m7time` stage
runs it, §5.2); `ref/m7_crossover_time_jobs.txt` (the 40 timed points); `scripts/jrun` (semaphore-gated julia for
every background or batch run on the Mac);
`ref/tdvp_backstep_probe.jl` (§6.1); `ref/probe_solver_diag.jl` and the
`sdiag` / `probe_solver_diag` stages (§7).

**Data.**  Raw outputs (gitignored): `outputs/m7_crossover/{pilot,scan,time}/<config>/`
(`*_runs.csv`, `pilot_perstep.csv`, `log.txt`); `*_oldexpand` = first scan
with the uncapped expansion.  Consolidated copies (tracked):
`test/fig/data/m7_crossover_scan.csv`, `m7_crossover_time.csv` ([kng] §5.2;
columns `job`, `host`, `cpu` name the job of each row),
`m7_crossover_pilot_runs.csv`, `m7_crossover_pilot_perstep.csv`,
`m7_crossover_repro.csv` (repeat test of §6.7, from
`outputs/m7_crossover/repro/`).  Column `ncalls` holds the operator calls
made (note under Table 4.2).  The 30 per-step rows of the heis16 long `trap_sw1`
$n = 1$ runs (kd 10/20/40) are missing: the pilot that ran them was
interrupted before R-35 added a per-row `flush`, and its
`pilot_perstep.csv` is empty (its three run rows are complete).  Exact
reference vectors are cached in `outputs/m7_crossover/cache/` (`*.jls`,
gitignored) and rebuilt on demand.  Columns `source` (`outputs` /
`interrupted`) and `status` (`finished` / `stopped` / `unknown`) of the
merged CSVs say where a row was read and whether its scan reached
$\varepsilon$ or its $n_{\max}$ (header of `ref/m7_crossover_summary.py`).

[kng] probe archives (§4 items 6–7; manifests, `sacct.txt`, CSVs; no
`*.jls`):
`cluster_results/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-solver-diag/`
(`18760390`) and `…-solver-diag-maxiter/` (`18760396`), each
`solver_diag_U8_b128_task{1,2}_{runs,substeps}.csv`;
`cluster_results/paper-itensor-L100-P16-sdiag/` (`18760409`):
`compare_*_sdiag*.csv` (per panel or substep: time, $\chi$, energy, error)
and `compare_*_sdiag*_solverdiag.csv` (per panel or substep: $m_K$, ceiling,
local and global residuals, walltime split).  The array tasks of
`18760390` / `18760396` share one `manifest.txt`; the task-1 manifest is
archived, and the task-2 hosts are in `sacct.txt`.

[kng] timing archives (§5.2; per point `time_runs.csv`, `manifest-m7.txt`,
`log.txt`; per job `manifest.txt`, `manifest-samenode-m7time-<job>.txt`,
`sacct.txt` and the job list; no `*.jls`, no cache):
`cluster_results/m7-time-kng/` (`18760388`, 28 points, plus the log of
the point killed at the time limit) and `cluster_results/m7-time-kng-hub8/`
(`18765709`, 15 points).  The ITensors `warn_order` warnings and their
stack traces (13168 blocks, 40 MB) were removed from the heis16 logs before
archiving; every other line is kept unchanged.  Both jobs ran at `c5dc1f3`,
between R-34 and R-43: in their spectral rows (and in
`m7_crossover_time.csv`) `final_sweep_max_rel_local_res` includes sweep 1
at `tol_sweep1 = 1e-4` (9.7e-5 to 1.3e-4, against 8.6e-10 to 5.0e-7 in the
Mac scans).  No table of this report uses that column.  The $L = 100$
probe `18760409` is not affected (no `tol_sweep1`, no one-site sweeps),
nor are the trapezoid rows (one `linsolve` call per step).

**Reproduce** [Mac] (repository root, through `scripts/jrun`;
`JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 M7_CACHE=outputs/m7_crossover/cache`).
Many points: one `batch` process per slot on one job list (lines
`[KEY=VAL ...] pilot|scan <args>`; header of `ref/m7_crossover.jl`), e.g.
`JRUN_SLOTS=3 scripts/jrun --project=. ref/m7_crossover.jl batch <jobfile>`
started three times.  Single points:

```bash
scripts/jrun --project=. ref/m7_crossover.jl pilot heis16 long outputs/m7_crossover/pilot/heis16_long
```

```bash
scripts/jrun --project=. ref/m7_crossover.jl scan heis16 long e3 outputs/m7_crossover/scan/heis16_long_e3_trap trap
```

```bash
uv run python ref/m7_crossover_summary.py --time-jobs > outputs/m7_crossover/jobs/time_jobs.txt
```

Timings [kng] (§5.2; the job list `ref/m7_crossover_time_jobs.txt` is the
`--time-jobs` output above with a header, committed; submitted from the
branch-tip worktree of §7).  The full list, then the hub8 rerun on its
15-line subset (`m7_jobs_hub8.txt`, archived; the second job reads the reference cache
of the first through a symlink `$OUT/cache` → `…/m7-time-kng/cache`):

```bash
ITE_STAGE=m7time REPO=$WORK/ite-m7-audit sbatch --cpus-per-task=4 --mem=8G --time=06:00:00 --job-name=m7-time hpc/paper_samenode.sbatch
```

```bash
ITE_STAGE=m7time REPO=$WORK/ite-m7-audit OUT=$SCRATCH/imaginary_time_evo/runs/m7-time-kng-hub8 ITE_M7_JOBS=$SCRATCH/imaginary_time_evo/m7_jobs_hub8.txt sbatch --constraint=x86-64-v3 --cpus-per-task=4 --mem=8G --time=06:00:00 --job-name=m7-time-hub8 hpc/paper_samenode.sbatch
```

A full list needs more than 6 h on a slow node (§5.2): split it or raise
`--time`.  Merge and export (a configuration is read from the last
`--time-root` that has it):

```bash
uv run python ref/m7_crossover_summary.py --time-root cluster_results/m7-time-kng --time-root cluster_results/m7-time-kng-hub8 --export test/fig/data
```

`M7_NMIN`, `M7_NMAX`, `M7_CUTOFF` and `M7_PILOT_METHODS` restrict or modify
a run (header of `ref/m7_crossover.jl`).  The job lists and wrappers used
here are in `outputs/m7_crossover/jobs/` (local, not tracked).
