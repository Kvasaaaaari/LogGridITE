# Pre-M8 probe at lower temperature: BUG against `linsolve` up to $\beta = 8$

Date: 2026-12-23.  Agent: claude.  Branch `claude/m8-lowt`.
Follow-up of [`m8-dm-layout-2026-12-22.md`](m8-dm-layout-2026-12-22.md), which left one question open:
its walltimes at $\beta = 2$ favoured rank-adaptive BUG, its operation counts did not, and larger
bond dimensions could have brought the walltimes closer to the counts.  Same model, layouts, steppers and
error measure (§2 there), now $L = 12$ to $\beta = 4$ and $L = 6$ to $\beta = 8$, with $\chi$ up to
1087 instead of 266.

All walltimes are from one kng job, 18897119, on one node (`cip-cl-computeb`, Xeon E5-2650 v3, one
Julia and one BLAS thread, three reps after a warm-up, commit `a00a395`, clean tree).

## 1. Summary

1. **BUG stays the faster stepper at moderate accuracy.**  Interleaved, at equal error: 1.6–2.8×
   faster at $L = 12$, $\beta = 4$ for errors of 3.3e-3 to 8e-3, and 2.1–2.3× at $L = 6$,
   $\beta = 8$ for 5e-3 to 8e-3.  The advantage shrinks slowly with $\beta$ and does not reverse there.
2. **At 3e-3 and below there is no clear winner.**  At $L = 6$ the timed ratios fall from 1.4 (3e-3,
   $\beta \le 4$) to 1.0 ($\beta = 8$, or errors near 1e-3), and a cheaper `linsolve` setting was not
   timed (§4).  $L = 12$ has no timed `linsolve` point below 3.3e-3.
3. **Keep the interleaved layout.**  The fused layout loses more as $\beta$ grows: BUG 1.3 → 1.7 →
   2.3× slower at $L = 6$ ($\beta = 2, 4, 8$) and 1.3 → 1.8× at $L = 12$; `linsolve` 3.6–4.0× slower.
4. **Operation counts still do not rank the steppers.**  At 5e-3 the weighted count of `linsolve`
   over BUG is 0.97 ($L = 12$, $\beta = 4$) and 0.72 ($L = 6$, $\beta = 8$); the walltime ratio is 1.8
   and 2.1.

## 2. $L = 12$

*err* is the largest overlap error over the panel edges up to that temperature, *min s* the total
walltime up to it, minimum over the reps.  The reference (`spec6`, $n = 2$, four sweeps, cutoff
$10^{-10}$) differs from tighter ones by up to 7e-4.

| layout | method | $n$ | cutoff | err, $\beta = 2$ | min s | err, $\beta = 4$ | min s |
|---|---|---|---|---|---|---|---|
| inter | bugE5 | 4 | 1e-07 | 8.26e-03 | 51.5 | 9.35e-03 | 134.2 |
| inter | bugE5 | 8 | 1e-08 | 5.59e-03 | 109.6 | 5.70e-03 | 300.4 |
| inter | bugE6 | 8 | 1e-09 | 2.32e-03 | 140.2 | 2.71e-03 | 508.8 |
| inter | spec4 | 2 | 1e-08 | 8.73e-03 | 168.9 | 8.73e-03 | 473.1 |
| inter | spec4 | 4 | 1e-09 | 3.04e-03 | 253.2 | 3.29e-03 | 702.7 |
| super | bugE5 | 4 | 1e-07 | 6.77e-03 | 95.0 | 7.64e-03 | 328.9 |

`linsolve` over BUG at equal error, interleaved, with both walltimes in s (log-log interpolation):

| max err | $\beta = 2$ | $\beta = 4$ |
|---|---|---|
| 8.0e-3 | 3.2 (175 / 55) | 2.8 (490 / 173) |
| 6.0e-3 | 2.0 (195 / 95) | 2.0 (551 / 276) |
| 5.0e-3 | 1.8 (209 / 113) | 1.8 (593 / 330) |
| 4.0e-3 | 1.9 (228 / 120) | 1.7 (649 / 386) |
| 3.3e-3 | 1.9 (245 / 127) | 1.6 (702 / 443) |

## 3. $L = 6$

Errors against dense ED.

| layout | method | $n$ | cutoff | err, $\beta = 2$ | min s | err, $\beta = 4$ | min s | err, $\beta = 8$ | min s |
|---|---|---|---|---|---|---|---|---|---|
| inter | bugE4 | 4 | 1e-07 | 8.72e-03 | 15.9 | 8.72e-03 | 30.1 | 8.72e-03 | 66.6 |
| inter | bugE5 | 4 | 1e-07 | 4.11e-03 | 18.8 | 4.78e-03 | 37.3 | 5.09e-03 | 83.2 |
| inter | bugE5 | 8 | 1e-08 | 2.65e-03 | 40.2 | 2.83e-03 | 81.9 | 3.08e-03 | 190.1 |
| inter | bugE6 | 8 | 1e-09 | 1.02e-03 | 49.1 | 1.19e-03 | 107.0 | 1.24e-03 | 251.5 |
| inter | spec4 | 2 | 1e-07 | 8.70e-03 | 41.3 | 9.60e-03 | 83.1 | 9.60e-03 | 152.0 |
| inter | spec4 | 2 | 1e-08 | 3.23e-03 | 45.2 | 3.28e-03 | 100.6 | 3.28e-03 | 196.3 |
| inter | spec4 | 2 | 1e-09 | 1.04e-03 | 51.0 | 1.04e-03 | 121.3 | 1.04e-03 | 257.7 |
| super | bugE5 | 4 | 1e-07 | 3.41e-03 | 33.6 | 3.96e-03 | 82.3 | 4.20e-03 | 258.2 |
| super | spec4 | 1 | 1e-07 | 5.21e-03 | 155.2 | 5.21e-03 | 365.6 | 5.21e-03 | 698.2 |

| max err | $\beta = 2$ | $\beta = 4$ | $\beta = 8$ |
|---|---|---|---|
| 8.0e-3 | 2.6 (42 / 16) | 2.8 (86 / 31) | 2.3 (159 / 69) |
| 6.0e-3 | 2.5 (43 / 17) | 2.6 (90 / 34) | 2.2 (170 / 78) |
| 5.0e-3 | 2.4 (43 / 18) | 2.5 (93 / 37) | 2.1 (178 / 86) |
| 3.0e-3 | 1.4 (46 / 33) | 1.4 (102 / 75) | 1.0 (200 / 192) |
| 2.0e-3 | 1.1 (48 / 43) | 1.2 (109 / 91) | 1.0 (221 / 217) |
| 1.3e-3 | 1.1 (50 / 47) | 1.1 (117 / 104) | 1.0 (244 / 248) |

Without interpolation, at $\beta = 8$: `bugE5` ($n = 8$) 190 s at 3.1e-3 against `spec4` 196 s at 3.3e-3,
and `bugE6` 252 s at 1.2e-3 against `spec4` 258 s at 1.0e-3.

## 4. Points missing from the timed grid

The job list was chosen from a pilot that left out two useful settings at $L = 6$.  Their errors and
weighted counts [Mac, `ref/dm_lowt_gapcheck_mac.csv`] next to those of the timed neighbours:

| method | $n$ | cutoff | timed | err, $\beta = 2$ | $\beta = 4$ | $\beta = 8$ | weighted count, $\beta = 8$ |
|---|---|---|---|---|---|---|---|
| bugE5 | 4 | 1e-08 | no | 3.14e-03 | 3.60e-03 | 3.60e-03 | 2.9e+11 |
| bugE5 | 8 | 1e-08 | yes | 2.65e-03 | 2.83e-03 | 3.08e-03 | 5.5e+11 |
| spec4 | 1 | 1e-09 | no | 7.95e-04 | 7.95e-04 | 7.95e-04 | 3.3e+11 |
| spec4 | 2 | 1e-09 | yes | 1.04e-03 | 1.04e-03 | 1.04e-03 | 3.9e+11 |

- **BUG between 3.6e-3 and 5e-3** is cheaper than §3 suggests: four substeps with cutoff $10^{-8}$
  reach 3.6e-3 with about half the counted work of eight.  Tightening the cutoff further does not help
  (`bugE6`, $n = 4$, $10^{-9}$: 3.4e-3), so below that error BUG needs more substeps.
- **`linsolve` below 3e-3** is cheaper as well: one substep at $10^{-9}$ is more accurate than two and
  takes 0.6× the operator calls.  At $\beta = 2$ job 18848086 timed one substep at $10^{-9}$ as fast as
  one at $10^{-8}$.  One substep is not safe in general: at cutoff $10^{-8}$ its error jumps from
  3.0e-3 to 8.2e-3 in the last panel, a third of the local solves there stop at the Krylov ceiling at
  either cutoff, and at $L = 12$ it was already too coarse at $\beta = 2$.
- [inference] Timing these points would raise the ratio of §3 between 3.6e-3 and 5e-3 and lower it at
  3e-3 and below.  At $L = 6$ and $\beta \le 4$ the ratios at 5e-3 and above may also be too large by
  10–30 %: at $\beta = 2$ one substep at $10^{-7}$ to $10^{-9}$ was that much cheaper than two, after
  scaling job 18848086 to this node with the points of §5.  This does not close the gap to BUG there.

## 5. Checks

- All 15 points have three complete reps; the spread of the reps is below 8 %.
- Eight points were also in job 18848086 (EPYC 7352, $\beta = 2$).  This node is slower by
  1.27–1.33×, and by 1.14× for `bugE4` at $L = 6$, so the ratios carry over to another CPU to
  within about 5 %, or 17 % for that point.
- `linsolve` errors agree with the pilot to a relative $10^{-8}$, BUG errors to 2 %; the scatter of
  BUG between machines is explained in §5 of the first report.

Limits: $L \le 12$, one $U$, half filling, one thread; $\beta = 8$ only at $L = 6$.

## 6. Consequences for M8

- First stepper: interleaved BUG with expansion cutoff $10^{-5}$ for target errors of about
  4e-3 and above.
- `spec4` as the independent check, and for target errors of 3e-3 and below, where BUG has no clear
  advantage and needs more substeps.  Its substep number has to be checked for each $L$ and temperature.
- The bond expansion takes about half of the BUG time and remains the first target for optimisation.

## 7. Reproduction

`ref/dm_lowt_time_jobs.txt` lists the timed points and the submit command; the job took 6 h 07 min and
3.5 GiB.  Data: `cluster_results/dm-layout-lowt-kng/`.  Tables for $\beta = 2, 4$ (`--panels 4|5`)
and, with the $L = 6$ files only, $\beta = 8$ (`--panels 6`):

```bash
uv run python ref/dm_layout_summary.py timing --panels 5 --counts ref/dm_lowt_counts_colab.csv cluster_results/dm-layout-lowt-kng/L*/dm_layout_panels.csv
```

The pilot counts are in `ref/dm_lowt_counts_colab.csv`.  §4 was run at `bf4a83a` with only the untracked
kng results in the tree:

```bash
DM_MACS=1 scripts/jrun --project=. ref/dm_layout_probe.jl run 6 inter 4 6 1e-8 <outdir> ed bugE5:4:1e-8 bugE6:4:1e-9 spec4:1:1e-9 spec4:2:1e-9
```
