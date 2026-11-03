# Running on the LMU physics HPC (kng nodes)

Two moving parts: a Julia **depot** on `$WORK` that must match `Manifest.toml`,
and **batch scripts** that never touch the login nodes for computation.

This runbook executes [`PROJECT.md`](../PROJECT.md) §7 and reproduces the
workstation pilot described in [`docs/benchmarks.md`](../docs/benchmarks.md);
the workstation setup is in [`README.md`](../README.md).

Paths used below (adjust if yours differ):

| Variable | Value |
|---|---|
| `$WORK` | `/project/theorie/z/Zhiyue.Chen` |
| `$SCRATCH` | `/scratch/z/Zhiyue.Chen` |
| repository | `$WORK/zima/imaginary_time_evo` |
| runs | `$SCRATCH/runs/<tag>` |

`$HOME` is for dotfiles only. Job output belongs on `$SCRATCH`; the depot on
`$WORK` (Lustre, survives scratch purges).

## 0. One-time recon

```bash
sinfo -o "%P %a %l %D %N" | head -20      # which partitions can you see?
squeue -u $USER                            # is the queue busy?
module avail julia 2>&1 | tail -5          # julia/1.13.1 is the newest here
```

`Manifest.toml` was generated with Julia 1.13.2, the cluster module is 1.13.1.
Same minor version, so the resolved package set is identical and no re-resolve
is needed. If you ever need bit-exact 1.13.2, install juliaup into `$WORK`
(login node has internet) and set `JULIA_BIN=$WORK/.juliaup/bin/julia`.

## 1. Get the code

```bash
mkdir -p $WORK/zima && cd $WORK/zima
git clone <remote> imaginary_time_evo     # or rsync from the laptop, then `git init`
cd imaginary_time_evo
git tag -l                                # record the commit in the run manifest
```

## 2. Instantiate the depot (login node, needs network)

```bash
./env/instantiate.sh
```

Idempotent. Expect ITensors 0.9.32, ITensorMPS 0.4.2 and friends to download
(~1 GB of artifacts). If Pkg complains about `julia_version`, re-resolve with
`julia --project=. -e 'using Pkg; Pkg.resolve()'` and commit the resulting
`Manifest.toml` — do not silently diverge from the laptop.

## 3. Precompile on a compute node

The precompile cache is keyed by CPU features and Julia version, so building it
on the login node then running on a Xeon node just rebuilds it. Use an
interactive allocation:

```bash
intjob                                     # or: salloc -n1 -c8 --mem=16G -t 01:00:00 -p inter
source env/init_modules.sh
julia --project=. -e 'using Pkg; Pkg.precompile()'
exit
```

That is the only interactive Julia you should ever run on a shared node.

## 4. Validate against the workstation (the important gate)

Run `N=16` and compare with `test/fig/README.md`:

| arm | expected |
|---|---|
| trapezoid `n=4` | χ=34, ~1.4 s |
| spectral `p=4` cutoff 1e-10 | χ=34, ~26.5 s |
| TDVP Δτ=0.1 | χ=21, ~37.3 s |

```bash
cd $WORK/zima/imaginary_time_evo
sbatch hpc/pilot.sbatch
squeue -u $USER
seffx -j <jobid>          # wall time, memory, CPU efficiency
cat logs/zima-pilot-<jobid>.out
cat $SCRATCH/runs/pilot-N16/*.csv
```

If the numbers differ by more than a few percent, stop and diff the environment
(`julia --version`, `Pkg.status()`, `BLAS.get_num_threads()`) before scaling up.

## 5. Scaling scan

```bash
sbatch hpc/scan.sbatch                 # N = 16, 20, 24 from the array directive
```

Then fit the measured wall time and memory against `N` and `χ` — that fit, not a
guess, is what sets `--time`/`--mem` for the production run.

## 6. TDVP arm needs its own environment

`ITensorTDVP 0.4.10` pins `ITensors 0.6.23`, which cannot coexist with our
`ITensors 0.9.32`. The driver therefore spawns a subprocess whose project is
`$ITENSORTDVP_PROJECT` (the job scripts default it to `$WORK/zima/ITensorTDVP.jl`).
Instantiate that directory once, on the login node, in the same way. The
trapezoid and spectral arms do not need it.

## Paper-scale runs: what is still missing

The job scripts above are shaped for the pilot. Before a paper-scale submission
`PROJECT.md` §7 requires checkpointing and a run manifest; both are **not
implemented yet**.  Seeding is a third gap that the project rule also implies:

1. **Checkpoint/restart** — no code path saves ψ, panel index, τ or RNG state.
   A 24 h job that hits `TIMELIMIT` loses everything.
2. **Seeding** — no `Random.seed!` call anywhere, so runs are not reproducible.
3. **Reference state** — `test/fig/compare_exact.jl` is a `2^N` sparse
   exact-evolution, 65536 states at N=16 and 16.7 M at N=24. Above N≈20 the
   "exact" curve is the expensive part, not DMRG.

Also note the spectral stage MPO is dense-only; at large N the memory ceiling
comes from it, not from the MPS bond dimension.

## Gotchas

- `--output=$SCRATCH/...` in a directive does not work: sbatch does not expand
  variables there. Submit from the repo root and keep `--output=logs/...`.
- Batch scripts start in the submit directory unless `--chdir` is given; the
  scripts `cd` explicitly, but SLURM writes the log relative to the submit dir.
- `module` is a shell function: use `#!/bin/bash -l` or `source
  env/init_modules.sh` in every script.
- Never `sbatch` with `--partition=cip` for production work: it is the teaching
  partition and gets preempted by courses.
- Mail notifications only reach `@lmu.de`-internal addresses.
