#!/bin/bash -l
# Paper-scale run: L=100, tau_max=1024, P=16 (reproducing Fig. 1 and Fig. 2 of Zima et al.)
#
# Usage examples:
#   # 1. Fig. 1 Spectral only (p=4,6) — fast (~35-45 min):
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4,6" ITE_RUN_TDVP=0 sbatch --job-name=fig1-spectral hpc/paper.sbatch
#
#   # 2. Fig. 1 Trapezoid n=16 only (~3.5-4 h):
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="16" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 sbatch --job-name=fig1-trap16 hpc/paper.sbatch
#
#   # 3. Fig. 1 full run (automatically skips completed CSVs if ITE_SKIP_EXISTING=1):
#   ITE_FIGS=1 ITE_RUN_TDVP=0 sbatch --job-name=fig1-all hpc/paper.sbatch
#
#   # 4. Fig. 2 only (Heun blowup & log-grid TDVP):
#   ITE_FIGS=2 sbatch --job-name=fig2 hpc/paper.sbatch
#
#SBATCH --job-name=zima-paper
#SBATCH --partition=cluster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END

set -euo pipefail

N="${N:-100}"
ITE_FIGS="${ITE_FIGS:-both}"
ITE_REF_MODE="${ITE_REF_MODE:-hybrid}"
ITE_RUN_TDVP="${ITE_RUN_TDVP:-1}"
ITE_SKIP_EXISTING="${ITE_SKIP_EXISTING:-1}"
ITE_TRAPEZOID_NS="${ITE_TRAPEZOID_NS:-4,8,16}"
ITE_SPECTRAL_PS="${ITE_SPECTRAL_PS:-4,6}"
ITE_HEUN_NS="${ITE_HEUN_NS:-2,4,8,16}"
ITE_TDVP_LOG_NS="${ITE_TDVP_LOG_NS:-2,4,8,16}"

if [ "$ITE_FIGS" = "2" ]; then
    # Fig. 2 demonstrates early-time threshold breakdown (tau <= 20)
    TAU_MAX="${TAU_MAX:-20}"
    P="${P:-8}"
else
    # Fig. 1 runs to tau_max = 1024 across P = 16 logarithmic panels
    TAU_MAX="${TAU_MAX:-1024}"
    P="${P:-16}"
fi

REPO="${REPO:-$WORK/imaginary_time_evo}"
RUNS="${RUNS:-$SCRATCH/imaginary_time_evo/runs}"
TAG="paper-L${N}-P${P}-fig${ITE_FIGS}"
[ "$ITE_FIGS" = "1" ] && [ "$ITE_RUN_TDVP" = "0" ] && TAG="${TAG}-notdvp"
OUT="$RUNS/$TAG"

cd "$REPO"
source env/init_modules.sh

# Isolate writable precompile layer per SLURM job on $SCRATCH while still
# reading shared packages, artifacts, and valid compiled caches from $WORK/.julia
# and Julia's bundled stdlib depots (trailing colon). This prevents concurrent
# jobs on shared Lustre or mixed CPU architectures from corrupting each other's
# .ji build IDs during precompilation.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    JOB_DEPOT="$SCRATCH/imaginary_time_evo/depot/${SLURM_JOB_ID}"
    mkdir -p "$JOB_DEPOT"
    trap 'rm -rf "$JOB_DEPOT"' EXIT
    export JULIA_DEPOT_PATH="${JOB_DEPOT}:${JULIA_DEPOT_PATH}"
fi

export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export ITE_FIGS="$ITE_FIGS"
export ITE_REF_MODE="$ITE_REF_MODE"
export ITE_RUN_TDVP="$ITE_RUN_TDVP"
export ITE_SKIP_EXISTING="$ITE_SKIP_EXISTING"
export ITE_TRAPEZOID_NS="$ITE_TRAPEZOID_NS"
export ITE_SPECTRAL_PS="$ITE_SPECTRAL_PS"
export ITE_HEUN_NS="$ITE_HEUN_NS"
export ITE_TDVP_LOG_NS="$ITE_TDVP_LOG_NS"
[ -n "${ITE_N_REF:-}" ] && export ITE_N_REF

mkdir -p logs "$OUT"

MANIFEST_FILE="$OUT/manifest-${SLURM_JOB_ID:-local}.txt"
{
    echo "host=$(hostname)"
    echo "job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-none}"
    echo "date=$(date -Is)"
    echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "dirty=$(git status --porcelain 2>/dev/null | wc -l)"
    echo "julia=$(julia --version)"
    echo "threads=$JULIA_NUM_THREADS blas=1"
    echo "depot=$JULIA_DEPOT_PATH"
    echo "params=N=$N tau_max=$TAU_MAX P=$P ITE_FIGS=$ITE_FIGS ITE_RUN_TDVP=$ITE_RUN_TDVP ITE_REF_MODE=$ITE_REF_MODE ITE_TRAPEZOID_NS=$ITE_TRAPEZOID_NS ITE_SPECTRAL_PS=$ITE_SPECTRAL_PS ITE_SKIP_EXISTING=$ITE_SKIP_EXISTING"
} | tee "$MANIFEST_FILE"
cp -f "$MANIFEST_FILE" "$OUT/manifest.txt" 2>/dev/null || true

julia --project=. test/fig/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
