# Local benchmark: Apple M4 vs. Xeon W-2245 (2026-12-15)

Question: which local machine to use for small ($L \le 16$) runs and the
Julia test suite.  Raw medians, setup and printed outputs are in
[`ref/README.md`](../ref/README.md) § Local machine benchmark (the canonical
table); this report holds the comparison only.  Script:
[`ref/bench_local.jl`](../ref/bench_local.jl), `julia --project=.
ref/bench_local.jl 4 5`.

## 1. Equivalence and versions

- Printed outputs agree to all printed digits on both machines: DMRG
  $E = -6.9117371456$, $\chi = 43$ (dense and QN, both BLAS settings);
  trapezoid $E = -6.5058776916$ (dense) and $-6.5058763578$ (QN),
  $\chi = 12$; `svdvals` $\sigma_\max = 63.097482$.  Both machines did the
  same work.
- Same: ITensors 0.9.32, ITensorMPS 0.4.2, bundled OpenBLAS 0.3.30,
  `threads = 1`, `nrep = 5`.
- Different: Julia 1.13.1 (Xeon, module `julia/1.13.1`; `Manifest.toml` is
  1.13.2) vs. 1.13.2 (M4).  Patch-level only; not separated from the
  hardware effect here.
- Different: commit `a607bd4` (Xeon) vs. `7c8a589` (M4); the diff touches only
  `ref/` and `STATUS.md`, no code under `src/` or `test/`.
- Different: default BLAS threads 5 (Xeon) vs. 4 (M4).  This affects only the
  test-suite row; the benchmark sets 1 and 4 threads explicitly.

## 2. Comparison (ratio = Xeon median / M4 median; > 1 means M4 faster)

**Single thread (`blas=1`).**  `dgemm` $n = 2000$: 0.52 (Xeon 1.9× faster,
106.9 vs. 55.7 GFLOP/s best).  `svdvals` $n = 1000$: 1.57.  DMRG dense / QN:
2.33 / 2.33.  Trapezoid dense / QN: 2.55 / 2.37.

**Four BLAS threads (`blas=4`).**  `dgemm`: 0.49 (375.8 vs. 184.1 GFLOP/s
best).  DMRG dense / QN: 3.38 / 2.38.  Trapezoid dense / QN: 2.61 / 2.38.
The 3.38 on dense DMRG comes from the Xeon slowing down with 4 threads
(0.293 → 0.365 s), not from an M4 gain.

**Test suite** (`test/runtests.jl`, 210/210 on both, wall time including
package load and compilation, one run each): 177.9 s vs. 83.4 s, ratio 2.13.
User time / wall time: Xeon 194.6 / 177.9 s, M4 106.1 / 83.4 s, so both runs
are close to single-threaded.

Summary: the Xeon is faster only on the large dense BLAS-3 kernel (`dgemm`
$n = 2000$).  On every MPS kernel at $L = 16$ and on the test suite the M4 is
2.1–3.4× faster.  The MPS kernels at this size do not track `dgemm`
throughput.

## 3. Internal patterns on each machine

| ratio | M4 | Xeon |
|---|---|---|
| `blas=1` / `blas=4`, `dgemm` | 3.27 | 3.49 |
| `blas=1` / `blas=4`, DMRG dense | 1.17 | 0.80 |
| `blas=1` / `blas=4`, DMRG QN | 0.99 | 0.97 |
| `blas=1` / `blas=4`, trapezoid dense | 1.02 | 1.00 |
| `blas=1` / `blas=4`, trapezoid QN | 0.99 | 0.99 |
| QN / dense, DMRG, `blas=1` | 1.63 | 1.64 |
| QN / dense, DMRG, `blas=4` | 1.93 | 1.36 |
| QN / dense, trapezoid, `blas=1` | 3.88 | 3.61 |
| QN / dense, trapezoid, `blas=4` | 4.00 | 3.65 |

Check of the stated M4 observations:

- "`blas=4` gives 3.3× on `dgemm` but only 1.0–1.2× on DMRG and trapezoid":
  confirmed (3.27; DMRG and trapezoid range 0.99–1.17, the two QN rows are
  1% slower with 4 threads).
- "QN is about 1.6× (DMRG) and about 4× (trapezoid) slower than dense":
  confirmed for DMRG at `blas=1` (1.63); at `blas=4` it is 1.93 because dense
  DMRG gains from threading and QN does not.  Trapezoid 3.88 / 4.00 confirmed.

The Xeon shows the same pattern with one difference: 4 BLAS threads give
3.49× on `dgemm` and no gain on the MPS kernels (0.97–1.00), and dense DMRG
becomes 20% slower (0.80) instead of 17% faster.  QN / dense on the Xeon is
1.64 / 1.36 (DMRG) and 3.61 / 3.65 (trapezoid).  On both machines the
$L = 16$ MPS kernels are not limited by BLAS-3 throughput, and extra BLAS
threads do not pay off at $\chi \le 43$.  Inferred from the missing thread
scaling, not profiled: the time likely goes to per-tensor overhead
(contraction dispatch, block-sparse bookkeeping).

## 4. Caveats

- The MacBook Air is fanless; sustained load may throttle.  The benchmark
  kernels run for under 1 s each and the test suite for 83 s, so longer local
  runs may see lower M4 throughput than measured here.
- Each machine was measured in one session, not repeated across sessions or
  days.  Spread within a session: Xeon max/min up to 1.14 (DMRG dense
  `blas=1`); M4 spread not reported.
- The test-suite time includes package loading and JIT compilation; it is a
  time-to-result measure, not a kernel measure.  Single run per machine.
- Placement of the M4's 4 BLAS threads on performance vs. efficiency cores
  was not controlled.
- The Xeon session was restricted to 5 of 8 physical cores; this does not
  affect the `blas=1` and `blas=4` rows.
- Cold `using` time was measured on the Xeon only (5.1–5.3 s).

## 5. Conclusion

For $L \le 16$ benchmarks and `test/runtests.jl`, use the M4 (2.1–3.4×
shorter on every MPS row and on the test suite) with `BLAS.set_num_threads(1)`
or the default; extra BLAS threads change MPS timings by at most 17% at this
size.  The Xeon workstation stays a fallback and the faster machine for large
dense BLAS-3 work (about 2× on `dgemm` $n = 2000$); large-$\chi$ production
runs stay on `kng` (`AGENTS.md`).
