# Heisenberg DMRG benchmark (N = 8)

Spin-1/2 Heisenberg antiferromagnet on an open chain of **N = 8** sites:

```
H = sum_{j=1}^{N-1} [ 0.5 S+_j S-_{j+1} + 0.5 S-_j S+_{j+1} + Sz_j Sz_{j+1} ]
```

N = 8 is small enough that the *exact* ground-state energy can be obtained by
dense diagonalization (2^8 = 256 dimensional Hilbert space), so every DMRG run
below is checked for **accuracy**, not merely timed. That is the main point of
this benchmark: it verifies the toolchain produces physically correct results.

## Files

| File | What |
|---|---|
| `heisenberg_dmrg.jl` | Julia / ITensorMPS version + exact diagonalization reference |
| `heisenberg_dmrg.cc` | C++ / ITensor version (QN-conserving) |
| `Makefile` | Builds the C++ version against the library in `ITensor_libs` |

## How to run

```bash
# Julia (from the working folder)
julia --project=. test/heisenberg_dmrg.jl 8

# C++
cd test && make && ./heisenberg_dmrg 8
```

Both take N as an optional argument (default 8). Note the Julia version is only
exact-diagonalizable for small N — beyond ~14 sites the dense matrix becomes
prohibitive and the reference should be dropped.

## Exact reference

```
E_exact = -3.374932598688      (dense diag, 256 x 256, 0.01 s)
```

## Results

### Julia / ITensorMPS 0.4.2 (dense indices, 1 thread)

| case | E_DMRG | \|E − E_exact\| | time [s] | maxdim |
|---|---|---|---|---|
| maxdim=10 | -3.374931231715 | 1.367e-06 | 0.018 | 10 |
| maxdim=20 | -3.374932598688 | 8.882e-16 | 0.026 | 16 |
| maxdim=50 | -3.374932598688 | 8.882e-16 | 0.015 | 16 |
| maxdim=100 | -3.374932598688 | 8.882e-16 | 0.014 | 16 |
| converged | -3.374932598688 | 1.776e-15 | 0.012 | 16 |

### C++ / ITensor v3 (QN-conserving, clang++ -O2, Accelerate)

| case | E_DMRG | \|E − E_exact\| | time [s] | maxdim |
|---|---|---|---|---|
| maxdim=10 | -3.374929833360 | 2.765e-06 | 0.021 | 8 |
| maxdim=20 | -3.374932598688 | < 5e-13 | 0.023 | 16 |
| maxdim=50 | -3.374932598688 | < 5e-13 | 0.023 | 16 |
| maxdim=100 | -3.374932598688 | < 5e-13 | 0.023 | 16 |
| converged | -3.374932598688 | < 5e-13 | 0.027 | 16 |

## Observations

1. **Both implementations reproduce the exact energy to machine precision.**
   This is the key result: the C++ library and the Julia package agree with each
   other and with dense diagonalization, independently confirming the setup.

2. **DMRG becomes exact at maxdim ≥ 16** — and 16 = 2^4 is precisely the largest
   bond dimension an 8-site chain can require (the middle cut has 4 sites on each
   side). Beyond that the variational ansatz is already exact, so extra sweeps and
   larger `maxdim` change nothing. This is why rows 2–5 are identical.

3. **The `maxdim=10` row differs between the two** (1.4e-06 vs 2.8e-06). This is
   expected and not a discrepancy: the C++ version conserves quantum numbers
   (block-sparse tensors) while the Julia version uses dense indices, so at a
   deliberately truncating `maxdim` the two explore different variational
   manifolds. With QN conservation the C++ run reaches only `maxdim=8`, so it is
   cutting more aggressively and lands slightly higher. To make the comparison
   strictly apples-to-apples, use `siteinds("S=1/2", N; conserve_qns=true)` in the
   Julia script.

4. **Timings are comparable but not meaningful at this size.** Both sit at
   ~0.01–0.03 s, which is dominated by fixed overhead, not by tensor arithmetic —
   an 8-site problem is far too small to benchmark performance. Treat the time
   columns as a sanity check that nothing pathological is happening, not as a
   Julia-vs-C++ performance verdict. A real speed comparison needs N ≳ 50 with
   large bond dimensions.

5. **Julia's first call pays JIT compilation** (~10–13 s). The script therefore
   runs an un-timed warmup whose schedule matches the first timed case; without
   it, the first row reads ~12 s and is pure compilation. C++ has no such cost.

6. Julia printed `8.882e-16` (1 ulp) rather than exactly 0 because the DMRG
   energy is computed as an expectation value over the optimized MPS, whereas
   `E_exact` comes from dense diagonalization — the two differ at round-off level.
