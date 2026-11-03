#!/bin/bash -l
# Single-node pilot: one (N, tau_max, P) point of the Fig. 1 driver.
#
#   cd $WORK/zima/imaginary_time_evo
#   sbatch hpc/pilot.sbatch                    # N=16, tau_max=20, P=8
#   N=20 sbatch hpc/pilot.sbatch
#
# Submit from the repository root: `--output` is a relative path and SLURM
# resolves it against the submit directory.  Do NOT use $SCRATCH in a directive
# -- sbatch does not expand shell variables there.
#
# --partition=cluster must be one your account can see; check with `sinfo`.
# --mem/--time are deliberately generous placeholders: fix them after the
# pilot, from `seffx -j <jobid>`.
#SBATCH --job-name=zima-pilot
#SBATCH --partition=cluster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END

set -euo pipefail

N="${N:-16}"
TAU_MAX="${TAU_MAX:-20}"
P="${P:-8}"

REPO="${REPO:-$WORK/zima/imaginary_time_evo}"
RUNS="${RUNS:-$SCRATCH/runs}"
OUT="$RUNS/pilot-N${N}"

cd "$REPO"
# shellcheck source=env/init_modules.sh
source env/init_modules.sh

# One Julia thread per allocated core; BLAS stays single-threaded because the
# hot loops are tensor contractions that already use @threads over sites.
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

# The TDVP arm runs in a subprocess with its own (older, pinned) environment;
# ITensorTDVP 0.4.10 pins ITensors 0.6.23, which cannot coexist with ours.
export ITENSORTDVP_PROJECT="${ITENSORTDVP_PROJECT:-$WORK/zima/ITensorTDVP.jl}"

mkdir -p logs "$OUT"

# Run manifest (PROJECT.md section 7): commit, Julia version, threading, depot.
{
    echo "host=$(hostname)"
    echo "job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-none}"
    echo "date=$(date -Is)"
    echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "dirty=$(git status --porcelain 2>/dev/null | wc -l)"
    echo "julia=$(julia --version)"
    echo "threads=$JULIA_NUM_THREADS blas=1"
    echo "depot=$JULIA_DEPOT_PATH"
    echo "params=N=$N tau_max=$TAU_MAX P=$P"
} | tee "$OUT/manifest.txt"

julia --project=. test/fig/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
