#!/bin/bash -l
# Scaling scan: one array task per system size, same parameters otherwise.
#
#   cd $WORK/zima/imaginary_time_evo
#   sbatch hpc/scan.sbatch                     # array 16,20,24
#   sbatch --array=16,18 hpc/scan.sbatch       # override from the command line
#
# Everything else (tau_max, P, threading) is inherited from pilot.sbatch on
# purpose, so that the only free variable across tasks is N.
#
# Cost grows roughly as chi^3 with chi doubling every ~4 sites, so the large-N
# tasks dominate the accounting.  Start with --time short and let the first
# task's `seffx` report size the rest.
#SBATCH --job-name=zima-scan
#SBATCH --partition=cluster
#SBATCH --array=16,20,24
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=END

set -euo pipefail

N="${SLURM_ARRAY_TASK_ID:?this script is meant to run as a SLURM array}"
TAU_MAX="${TAU_MAX:-20}"
P="${P:-8}"

REPO="${REPO:-$WORK/zima/imaginary_time_evo}"
RUNS="${RUNS:-$SCRATCH/runs}"
OUT="$RUNS/N${N}"

cd "$REPO"
# shellcheck source=env/init_modules.sh
source env/init_modules.sh

export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export ITENSORTDVP_PROJECT="${ITENSORTDVP_PROJECT:-$WORK/zima/ITensorTDVP.jl}"

mkdir -p logs "$OUT"

{
    echo "host=$(hostname)"
    echo "job=${SLURM_ARRAY_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none}"
    echo "partition=${SLURM_JOB_PARTITION:-none}"
    echo "date=$(date -Is)"
    echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "dirty=$(git status --porcelain 2>/dev/null | wc -l)"
    echo "julia=$(julia --version)"
    echo "threads=$JULIA_NUM_THREADS blas=1"
    echo "depot=$JULIA_DEPOT_PATH"
    echo "params=N=$N tau_max=$TAU_MAX P=$P"
} | tee "$OUT/manifest.txt"

julia --project=. test/fig/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
