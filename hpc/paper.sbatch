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
#   # 5. Parallel Spectral improvement arms on L=100 (shares $OUT + refs_cache_n4.jls):
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
#     ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=quadrature ITE_SPECTRAL_SOLVER=coupled \
#     ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_KRYLOVDIM=15 ITE_SPECTRAL_TAG=init \
#     sbatch --job-name=fig1-spec-init hpc/paper.sbatch
#
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4,6" ITE_RUN_TDVP=0 \
#     ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
#     ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_KRYLOVDIM=15 ITE_SPECTRAL_TAG=modal \
#     sbatch --job-name=fig1-spec-modal hpc/paper.sbatch
#
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
#     ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=auto ITE_SPECTRAL_SOLVER=coupled \
#     ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_KRYLOVDIM=10 ITE_SPECTRAL_TAG=fast \
#     sbatch --job-name=fig1-spec-fast hpc/paper.sbatch
#
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
#     ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=schur \
#     ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_KRYLOVDIM=10 ITE_SPECTRAL_TAG=schur \
#     sbatch --job-name=fig1-spec-schur hpc/paper.sbatch
#
#   # 6. Follow-up Spectral speedup arms (tol relaxation + 2-site/1-site hybrid):
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
#     ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
#     ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_KRYLOVDIM=15 ITE_SPECTRAL_TOL=1e-6 \
#     ITE_SPECTRAL_TAG=modal-tol6 sbatch --job-name=fig1-spec-tol6 hpc/paper.sbatch
#
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
#     ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
#     ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_NSWEEPS_1SITE=1 ITE_SPECTRAL_KRYLOVDIM=15 \
#     ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TOL_SWEEP1=1e-4 ITE_SPECTRAL_TAG=modal-hyb \
#     sbatch --job-name=fig1-spec-hyb hpc/paper.sbatch
#
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
#     ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=auto ITE_SPECTRAL_SOLVER=coupled \
#     ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_KRYLOVDIM=10 ITE_SPECTRAL_TOL=1e-6 \
#     ITE_SPECTRAL_TAG=fast-v2 sbatch --job-name=fig1-spec-fast2 hpc/paper.sbatch
#
#   # 7. Re-build v2 p=6 modal reference cache and run shifted-MPO Trapezoid (L=100):
#   JREF=$(ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 \
#     ITE_BUILD_REF_ONLY=1 ITE_N_REF=4 \
#     sbatch --parsable --job-name=fig1-ref-v2 hpc/paper.sbatch)
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="4,8" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 \
#     ITE_TRAPEZOID_SHIFTED_MPO=1 ITE_TRAPEZOID_INIT=auto ITE_TRAPEZOID_TAG=sh ITE_N_REF=4 \
#     sbatch --dependency=afterok:$JREF --job-name=fig1-trap-sh48 hpc/paper.sbatch
#   ITE_FIGS=1 ITE_TRAPEZOID_NS="16" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 \
#     ITE_TRAPEZOID_SHIFTED_MPO=1 ITE_TRAPEZOID_INIT=auto ITE_TRAPEZOID_TAG=sh ITE_N_REF=4 \
#     sbatch --dependency=afterok:$JREF --job-name=fig1-trap-sh16 hpc/paper.sbatch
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
ITE_TRAPEZOID_NSWEEPS="${ITE_TRAPEZOID_NSWEEPS:-2}"
ITE_TRAPEZOID_KRYLOVDIM="${ITE_TRAPEZOID_KRYLOVDIM:-10}"
ITE_TRAPEZOID_TOL="${ITE_TRAPEZOID_TOL:-1e-12}"
ITE_TRAPEZOID_INIT="${ITE_TRAPEZOID_INIT:-auto}"
ITE_TRAPEZOID_SHIFTED_MPO="${ITE_TRAPEZOID_SHIFTED_MPO:-1}"
ITE_TRAPEZOID_TAG="${ITE_TRAPEZOID_TAG:-}"
ITE_SPECTRAL_PS="${ITE_SPECTRAL_PS:-4,6}"
ITE_SPECTRAL_NSWEEPS="${ITE_SPECTRAL_NSWEEPS:-3}"
ITE_SPECTRAL_NSWEEPS_1SITE="${ITE_SPECTRAL_NSWEEPS_1SITE:-0}"
ITE_SPECTRAL_KRYLOVDIM="${ITE_SPECTRAL_KRYLOVDIM:-15}"
ITE_SPECTRAL_TOL="${ITE_SPECTRAL_TOL:-1e-12}"
ITE_SPECTRAL_TOL_SWEEP1="${ITE_SPECTRAL_TOL_SWEEP1:-}"
ITE_SPECTRAL_INIT="${ITE_SPECTRAL_INIT:-auto}"
ITE_SPECTRAL_ENDPOINT="${ITE_SPECTRAL_ENDPOINT:-auto}"
ITE_SPECTRAL_SOLVER="${ITE_SPECTRAL_SOLVER:-coupled}"
ITE_SPECTRAL_SHIFTED_MPO="${ITE_SPECTRAL_SHIFTED_MPO:-1}"
ITE_SPECTRAL_TAG="${ITE_SPECTRAL_TAG:-}"
ITE_FIG2_SHIFTED_MPO="${ITE_FIG2_SHIFTED_MPO:-1}"
ITE_BUILD_REF_ONLY="${ITE_BUILD_REF_ONLY:-0}"
ITE_HEUN_NS="${ITE_HEUN_NS:-2,4,8,16}"
ITE_TDVP_LOG_NS="${ITE_TDVP_LOG_NS:-2,4,8,16}"
ITE_TDVP_LOG_STOP_ERR="${ITE_TDVP_LOG_STOP_ERR:-0.2}"

# Fig. 1 and Fig. 2 both use tau_max = 1024, P = 16 in Zima et al.
TAU_MAX="${TAU_MAX:-1024}"
P="${P:-16}"
ITE_CONSERVE_QNS="${ITE_CONSERVE_QNS:-1}"
ITE_BLAS_THREADS="${ITE_BLAS_THREADS:-1}"
ITE_THREADED_BLOCKSPARSE="${ITE_THREADED_BLOCKSPARSE:-0}"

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

if [ "$ITE_THREADED_BLOCKSPARSE" = "1" ]; then
    export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
else
    export JULIA_NUM_THREADS=1
fi
export OPENBLAS_NUM_THREADS="${ITE_BLAS_THREADS}"
export OMP_NUM_THREADS=1
export ITE_CONSERVE_QNS="$ITE_CONSERVE_QNS"
export ITE_BLAS_THREADS="$ITE_BLAS_THREADS"
export ITE_THREADED_BLOCKSPARSE="$ITE_THREADED_BLOCKSPARSE"
export ITE_FIGS="$ITE_FIGS"
export ITE_REF_MODE="$ITE_REF_MODE"
export ITE_RUN_TDVP="$ITE_RUN_TDVP"
export ITE_SKIP_EXISTING="$ITE_SKIP_EXISTING"
export ITE_TRAPEZOID_NS="$ITE_TRAPEZOID_NS"
export ITE_TRAPEZOID_NSWEEPS="$ITE_TRAPEZOID_NSWEEPS"
export ITE_TRAPEZOID_KRYLOVDIM="$ITE_TRAPEZOID_KRYLOVDIM"
export ITE_TRAPEZOID_TOL="$ITE_TRAPEZOID_TOL"
export ITE_TRAPEZOID_INIT="$ITE_TRAPEZOID_INIT"
export ITE_TRAPEZOID_SHIFTED_MPO="$ITE_TRAPEZOID_SHIFTED_MPO"
export ITE_TRAPEZOID_TAG="$ITE_TRAPEZOID_TAG"
export ITE_SPECTRAL_PS="$ITE_SPECTRAL_PS"
export ITE_SPECTRAL_NSWEEPS="$ITE_SPECTRAL_NSWEEPS"
export ITE_SPECTRAL_NSWEEPS_1SITE="$ITE_SPECTRAL_NSWEEPS_1SITE"
export ITE_SPECTRAL_KRYLOVDIM="$ITE_SPECTRAL_KRYLOVDIM"
export ITE_SPECTRAL_TOL="$ITE_SPECTRAL_TOL"
export ITE_SPECTRAL_TOL_SWEEP1="$ITE_SPECTRAL_TOL_SWEEP1"
export ITE_SPECTRAL_INIT="$ITE_SPECTRAL_INIT"
export ITE_SPECTRAL_ENDPOINT="$ITE_SPECTRAL_ENDPOINT"
export ITE_SPECTRAL_SOLVER="$ITE_SPECTRAL_SOLVER"
export ITE_SPECTRAL_SHIFTED_MPO="$ITE_SPECTRAL_SHIFTED_MPO"
export ITE_SPECTRAL_TAG="$ITE_SPECTRAL_TAG"
export ITE_FIG2_SHIFTED_MPO="$ITE_FIG2_SHIFTED_MPO"
export ITE_BUILD_REF_ONLY="$ITE_BUILD_REF_ONLY"
export ITE_HEUN_NS="$ITE_HEUN_NS"
export ITE_TDVP_LOG_NS="$ITE_TDVP_LOG_NS"
export ITE_TDVP_LOG_STOP_ERR="$ITE_TDVP_LOG_STOP_ERR"
[ -n "${ITE_N_REF:-}" ] && export ITE_N_REF

mkdir -p logs "$OUT"

if [ -n "$ITE_SPECTRAL_TAG" ]; then
    MANIFEST_FILE="$OUT/manifest-${ITE_SPECTRAL_TAG}-${SLURM_JOB_ID:-local}.txt"
elif [ -n "$ITE_TRAPEZOID_TAG" ]; then
    MANIFEST_FILE="$OUT/manifest-trap-${ITE_TRAPEZOID_TAG}-${SLURM_JOB_ID:-local}.txt"
else
    MANIFEST_FILE="$OUT/manifest-${SLURM_JOB_ID:-local}.txt"
fi
{
    echo "host=$(hostname)"
    echo "cpu=$(lscpu 2>/dev/null | awk -F: '/Model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}')"
    echo "job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-none}"
    echo "date=$(date -Is)"
    echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "dirty=$(git status --porcelain 2>/dev/null | wc -l)"
    echo "julia=$(julia --version)"
    echo "threads=$JULIA_NUM_THREADS blas=$OPENBLAS_NUM_THREADS conserve_qns=$ITE_CONSERVE_QNS"
    echo "depot=$JULIA_DEPOT_PATH"
    echo "params=N=$N tau_max=$TAU_MAX P=$P ITE_FIGS=$ITE_FIGS ITE_RUN_TDVP=$ITE_RUN_TDVP ITE_REF_MODE=$ITE_REF_MODE ITE_BUILD_REF_ONLY=$ITE_BUILD_REF_ONLY ITE_CONSERVE_QNS=$ITE_CONSERVE_QNS ITE_TRAPEZOID_NS=$ITE_TRAPEZOID_NS ITE_TRAPEZOID_NSWEEPS=$ITE_TRAPEZOID_NSWEEPS ITE_TRAPEZOID_KRYLOVDIM=$ITE_TRAPEZOID_KRYLOVDIM ITE_TRAPEZOID_TOL=$ITE_TRAPEZOID_TOL ITE_TRAPEZOID_INIT=$ITE_TRAPEZOID_INIT ITE_TRAPEZOID_SHIFTED_MPO=$ITE_TRAPEZOID_SHIFTED_MPO ITE_TRAPEZOID_TAG=$ITE_TRAPEZOID_TAG ITE_SPECTRAL_PS=$ITE_SPECTRAL_PS ITE_SPECTRAL_NSWEEPS=$ITE_SPECTRAL_NSWEEPS+${ITE_SPECTRAL_NSWEEPS_1SITE}s1 ITE_SPECTRAL_KRYLOVDIM=$ITE_SPECTRAL_KRYLOVDIM ITE_SPECTRAL_TOL=$ITE_SPECTRAL_TOL ITE_SPECTRAL_TOL_SWEEP1=$ITE_SPECTRAL_TOL_SWEEP1 ITE_SPECTRAL_INIT=$ITE_SPECTRAL_INIT ITE_SPECTRAL_ENDPOINT=$ITE_SPECTRAL_ENDPOINT ITE_SPECTRAL_SOLVER=$ITE_SPECTRAL_SOLVER ITE_SPECTRAL_SHIFTED_MPO=$ITE_SPECTRAL_SHIFTED_MPO ITE_SPECTRAL_TAG=$ITE_SPECTRAL_TAG ITE_FIG2_SHIFTED_MPO=$ITE_FIG2_SHIFTED_MPO ITE_SKIP_EXISTING=$ITE_SKIP_EXISTING"
} | tee "$MANIFEST_FILE"
if [ -z "$ITE_SPECTRAL_TAG" ] && [ -z "$ITE_TRAPEZOID_TAG" ]; then
    cp -f "$MANIFEST_FILE" "$OUT/manifest.txt" 2>/dev/null || true
fi

julia --project=. test/fig/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
