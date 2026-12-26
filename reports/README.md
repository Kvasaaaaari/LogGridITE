# Reports

Read-only analyses and design records that are inputs to the project rather
than part of its production documentation.  They are dated snapshots: they
describe the repository as it was when written and are not maintained
alongside the code.

| Report | Date | Contents |
|---|---|---|
| [`audit-2026-11-02.md`](audit-2026-11-02.md) | 2026-11-02 | full consistency audit (code, comments, documentation, recorded outputs vs Zima et al. arXiv:2606.02930): inventory, P1–P3 findings with evidence, claim matrix, recorded-output audit, list of items that need a rerun, top actions |
| [`paper-L100-dense-postmortem-2026-11-16.md`](paper-L100-dense-postmortem-2026-11-16.md) | 2026-11-16 | archived initial dense ($L = 100$) reproduction snapshot (`P16` Fig. 1 & `P8` Fig. 2) and full four-part root-cause postmortem comparing against the QN campaign |
| [`paper-L100-ablations-2026-12-04.md`](paper-L100-ablations-2026-12-04.md) | 2026-12-04 | archived M3 `v1`/`v2` QN ablations, superseded `v3` Broadwell (`th-cl-hua27`) Fig. 1 timing baseline, and `diag-r1`/`diag-r2` Spectral endpoint, interior & residual diagnostics (file renamed from `paper-L100-phase1-ablations-2026-12-04.md` on 2026-12-12) |
| [`review-2026-12-12.md`](review-2026-12-12.md) | 2026-12-12 | static review of layout, milestone planning and documentation logic after the Condition B/C pruning; what was fixed and what is open |
| [`review-m3b-2026-12-12.md`](review-m3b-2026-12-12.md) | 2026-12-12 | R-1 review of the M3b METTS / Anderson commits `576dda4..42bb033`: ED sector-labelling defect, uncapped QN shift, walltime margin, independent NumPy ED reference values |
| [`local-bench-m4-xeon-2026-12-15.md`](local-bench-m4-xeon-2026-12-15.md) | 2026-12-15 | `ref/bench_local.jl` on Apple M4 (MacBook Air) vs. Xeon W-2245 (`th-ws-7010m27`): output equivalence, Xeon/M4 ratios, thread and QN/dense patterns, caveats, choice of local machine |
| [`m7-cost-audit-2026-12-17.md`](m7-cost-audit-2026-12-17.md) | 2026-12-17 | pre-M7 cost audit: FLOP/memory model of trapezoid, coupled spectral, 1/2TDVP, BUG and parallel BUG; `SolverDiagnostics` instrumentation; measured $m_K$ growth vs. `krylovdim = 10` ceiling; equal-accuracy crossover on L = 16 Heisenberg and L = 8 Hubbard; cluster probes for N_B = 29 and L = 100 |
| [`m8-dm-layout-2026-12-22.md`](m8-dm-layout-2026-12-22.md) | 2026-12-22 | pre-M8 probe on the purified Hubbard chain: interleaved $d = 4$ against fused $d = 16$ sites, and rank-adaptive BUG against two-site `linsolve`; errors and operation counts [Mac] and walltimes (kng job 18848086) at $L = 6$ and $12$ |
| [`m8-dm-layout-lowt-2026-12-23.md`](m8-dm-layout-lowt-2026-12-23.md) | 2026-12-23 | follow-up of the layout probe at lower temperature ($L = 12$ to $\beta = 4$, $L = 6$ to $\beta = 8$): walltimes of BUG and two-site `linsolve` at equal error (kng job 18897119), points missing from the timed grid, stepper recommendation for M8 |
| [`bug-fig1-2026-12-26.md`](bug-fig1-2026-12-26.md) | 2026-12-26 | rank-adaptive BUG on the $L = 100$ Fig. 1 task (kng job 18987840): stable to $\tau = 1024$, second order at the peak (7.6e-3 at $n = 4$, 1.9e-3 at $n = 8$), about ten times slower than the trapezoid at similar peak error; defect of `ref/bug_mps.jl` on long chains, fixed |

No report is a source of truth for the code.  Where a report and an active
document disagree, the active document wins; the map of active documents is
[`STATUS.md`](../STATUS.md) §4.
