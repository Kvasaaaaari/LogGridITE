# C++ / ITensor DMRG benchmark (N = 8)

Same Heisenberg ground-state check as
[`../mps_bench/README.md`](../mps_bench/README.md), but built against
the C++ ITensor library in `ITensor_libs/ITensor`, with QN-conserving indices.
The QN arrow/flux rules behind the C++ index setup are documented in
[`../../ref/itensor_symmetry.md`](../../ref/itensor_symmetry.md).

```
H = sum_{j=1}^{N-1} [ 0.5 S+_j S-_{j+1} + 0.5 S-_j S+_{j+1} + Sz_j Sz_{j+1} ]
```

## Files

| File | What |
|---|---|
| `heisenberg_dmrg.cc` | C++ / ITensor version (QN-conserving) |
| `Makefile` | Builds it against `ITensor_libs/ITensor` (override with `LIBRARY_DIR=...`) |

## How to build and run

```bash
cd test/cpp_dmrg
make
./heisenberg_dmrg 8        # N defaults to 8
```

`make` mirrors ITensor's `tutorial/project_template/Makefile` and derives the
library location from its own path (`../../../ITensor_libs/ITensor`), so it
survives moving or renaming the project folder.  Override for a different
layout:

```bash
make LIBRARY_DIR=/path/to/ITensor
```

## Exact reference

```
E_exact = -3.374932598688      (dense diag, 256 x 256, 0.01 s)
```

## Results (clang++ -O2, Accelerate)

| case | E_DMRG | \|E − E_exact\| | time [s] | maxdim |
|---|---|---|---|---|
| maxdim=10 | -3.374929833360 | 2.765e-06 | 0.021 | 8 |
| maxdim=20 | -3.374932598688 | < 5e-13 | 0.023 | 16 |
| maxdim=50 | -3.374932598688 | < 5e-13 | 0.023 | 16 |
