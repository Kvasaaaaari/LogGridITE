# Running on the LMU physics HPC (kng nodes)

Two moving parts: a Julia **depot** on `$WORK` that must match `Manifest.toml`,
and **batch scripts** that never touch the login nodes for computation.

This runbook executes [`PROJECT.md`](../PROJECT.md) §7 and scales out the
workstation pilot described in [`docs/benchmarks.md`](../docs/benchmarks.md) (and
[`docs/benchmarks_pilot_L16.md`](../docs/benchmarks_pilot_L16.md)) to the paper scale ($L = 100$)
recorded in [`docs/benchmarks_paper_L100.md`](../docs/benchmarks_paper_L100.md);
the workstation setup is in [`README.md`](../README.md).

Paths used below (adjust if yours differ):

| Variable | Value |
|---|---|
| `$WORK` | `/project/theorie/z/Zhiyue.Chen` |
| `$SCRATCH` | `/scratch/z/Zhiyue.Chen` |
| repository (`REPO`) | `$WORK/imaginary_time_evo` |
| runs (`RUNS`) | `$SCRATCH/imaginary_time_evo/runs/<tag>` |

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

From your local machine (Mac):
```bash
# Sync workspace directly to the cluster (using SSH alias kng-sv-clhead04):
rsync -avz --exclude '.git' --exclude '.venv' \
  /Users/kvasaari/Documents/code_projects/imaginary_time_evo/ \
  kng-sv-clhead04:/project/theorie/z/Zhiyue.Chen/imaginary_time_evo/
```

Or on the cluster login node (if cloning from a remote git repository):
```bash
cd $WORK
git clone <remote> imaginary_time_evo
cd imaginary_time_evo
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
cd $WORK/imaginary_time_evo
sbatch hpc/pilot.sbatch
squeue -u $USER
seffx -j <jobid>          # wall time, memory, CPU efficiency
cat logs/zima-pilot-<jobid>.out
cat $SCRATCH/imaginary_time_evo/runs/pilot-N16/*.csv
```

If the numbers differ by more than a few percent, stop and diff the environment
(`julia --version`, `Pkg.status()`, `BLAS.get_num_threads()`) before scaling up.

## 5. Scaling scan

```bash
sbatch hpc/scan.sbatch                 # N = 16, 20, 24 from the array directive
```

Then fit the measured wall time and memory against `N` and `χ` — that fit, not a
guess, is what sets `--time`/`--mem` for the production run.

## 6. Paper-scale runs (Fig. 1 & Fig. 2 at L=100)

Now that the obsolete `O(2^N)` ED reference has been replaced by the high-precision
MPS reference (`ITensorMPS.dmrg` + hybrid fine-step TDVP / spectral collocation)
and `ITensorMPS.tdvp` runs natively in-process:

```bash
# Fig. 1 and Fig. 2 combined
sbatch hpc/paper.sbatch

# Or submit as separate concurrent jobs to maximize cluster throughput:
ITE_FIGS=1 sbatch hpc/paper.sbatch     # Fig. 1: Trapezoid (n=4,8,16), Spectral (p=4,6), Uniform TDVP
ITE_FIGS=2 sbatch hpc/paper.sbatch     # Fig. 2: Explicit Heun & Log-grid TDVP (n=2,4,8,16)
```

### Same-Node Fair-Timing & `v3` Independent Reference (`hpc/paper_samenode.sbatch`)

Because LMU `kng` compute nodes span heterogeneous CPU generations (up to `~2.2×` walltime spread between `th-cl-hua02` and `th-cl-262h03n4` / `th-cl-rome*`), use [`paper_samenode.sbatch`](paper_samenode.sbatch) when comparing CPU times across Fig. 1 and Fig. 2 under identical hardware, matched GMRES tolerance (`1e-6`), pre-shifted `H_s`, and the `v3` independent reference cache (`refs_cache_v3_n16.jls`, `cutoff_ref = 1e-12`, `maxdim_ref = 300`):

```bash
# Inspect node features first to optionally pin a fast CPU class
sinfo -p cluster -N -o "%N %c %m %f %T" | head -30

# Two-stage run: build refs_cache_v3_n16.jls first, then run all Fig. 1 + Fig. 2 curves on one node
JREF=$(ITE_STAGE=ref sbatch --parsable --job-name=zima-ref-v3 hpc/paper_samenode.sbatch)
ITE_STAGE=bench sbatch --dependency=afterok:$JREF --job-name=zima-bench-v3 hpc/paper_samenode.sbatch

# Verify walltime, total CPU, and peak RSS after completion
sacct -j <jobid> --format=JobID,NodeList,Elapsed,TotalCPU,MaxRSS,State
```

The output CSVs and logs are written to `$SCRATCH/runs/paper-L100-P16-*/`.
To regenerate the figures on the cluster:

```bash
python3 test/fig/plot_compare.py $SCRATCH/runs/paper-L100-P16-both 100 1024
```

## Paper-scale runs: considerations & notes

1. **Manifest**: Each job script (`pilot.sbatch`, `scan.sbatch`, `paper.sbatch`) writes a run manifest (`manifest.txt`) containing the hostname, SLURM job ID, commit hash, git dirty status, Julia version, threading, and run parameters to the run directory.
2. **Reference state**: The `O(2^N)` sparse state vector has been replaced by the MPS-native reference evolved directly on the MPS manifold with `cutoff_ref = 1e-12, maxdim_ref = 400`, scaling to $L=100+$.
3. **Dense-only spectral stage**: The spectral stage MPO carries a dense stage index `Index(p, "Stage")`. The physical chain is dense in this setup; the trapezoid and Heun steppers support QN-conserving indices.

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
