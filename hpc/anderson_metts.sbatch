#!/bin/bash -l
# Three-stage resumable SLURM workflow for Anderson Impurity Model + METTS
# (Zima et al., arXiv:2606.02930, Fig. 3 & Appendix D reference benchmark).
#
# Recommended reference-validation workflow (N_B = 29, U = 8, β ∈ {2,8,32,128,256}):
#   # Optional: inspect cluster node features first to pin homogeneous CPU arch:
#   #   sinfo -p cluster -N -o "%N %c %m %f %T"
#   # and pass `--constraint=<feature>` to both prep and metts if desired.
#
#   # 1. Prep stage (runs DMRG once, executes 5-step timing/RSS probe & optional
#   #    TTFX-stripped Electron vs Two-Branch / Trapezoid vs Radau comparison):
#   JPREP=$(ITE_STAGE=prep ITE_U=8 ITE_BETA=32 ITE_PREP_COMPARE=1 \
#     sbatch --parsable --job-name=aim-prep-U8-b32 --time=02:00:00 --mem=8G \
#     hpc/anderson_metts.sbatch)
#
#   # 2. Parallel METTS job array (1 core = 1 independent chain, zero precompile storm):
#   JARR=$(ITE_STAGE=metts ITE_U=8 ITE_BETA=32 ITE_STEPS_PER_CHAIN=100 \
#     sbatch --parsable --dependency=afterok:$JPREP --array=1-32 \
#     --job-name=aim-metts-U8-b32 --time=06:00:00 --mem=4G \
#     hpc/anderson_metts.sbatch)
#
#   # 3. Optional mid-chain resume if any array task stopped cleanly near walltime:
#   #    Resubmit step 2 with --dependency=afterany:$JARR (reads checkpoints/chain_*.jls).
#
#   # 4. Aggregate chains, compute split-R̂, Madras-Sokal τ_int, and 95% CI:
#   ITE_STAGE=aggregate ITE_U=8 ITE_BETA=32 ITE_STEPS_PER_CHAIN=100 ITE_BURN_IN=15 \
#     sbatch --dependency=afterok:$JARR --job-name=aim-agg-U8-b32 --time=00:15:00 --mem=4G \
#     hpc/anderson_metts.sbatch
#
#   Runs made before the rename stay under $SCRATCH/imaginary_time_evo/runs (not moved); the
#   commands below that reuse their caches or checkpoints keep those paths.
#   # 5. Probe A — beta=128 multi-trajectory post-collapse X-state maxdim & dt probe:
#   #    (clean provenance: commit + push locally, then `git pull --ff-only` on kng)
#   OUT="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-probe-x-maxdim" \
#     ITE_STAGE=probe_x_maxdim ITE_U=8 ITE_BETA=128 ITE_MAXDIM=200 ITE_REUSE_DMRG_CACHE=1 \
#     ITE_DMRG_CACHE_PATH="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/dmrg_cache_two_branch_fermion_NB29_U8.jls" \
#     ITE_PROBE_CKPT_DIR="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/checkpoints" \
#     ITE_PROBE_MAXDIMS=200,300,400 ITE_PROBE_N_ALT=8 \
#     sbatch --partition=cluster --array=1-8 --cpus-per-task=1 --mem=12G --time=03:00:00 \
#     --job-name=aim-probex-U8-b128 hpc/anderson_metts.sbatch
#
#   # 5b. Solver-diagnostics probe — does the beta=128 Dense-X trapezoid hit the
#   #     krylovdim = 10 / nsweeps = 1 GMRES ceiling on late panels? (ref/probe_solver_diag.jl;
#   #     replays the probe_x_maxdim post-collapse X state with diagnostics = true):
#   OUT="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-solver-diag" \
#     ITE_STAGE=probe_solver_diag ITE_U=8 ITE_BETA=128 ITE_MAXDIM=200 ITE_REUSE_DMRG_CACHE=1 \
#     ITE_DMRG_CACHE_PATH="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/dmrg_cache_two_branch_fermion_NB29_U8.jls" \
#     ITE_PROBE_CKPT_DIR="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/checkpoints" \
#     ITE_PROBE_KDS=10,20,40 ITE_PROBE_MAXITERS=1 ITE_PROBE_NSWEEPS=1,2 \
#     sbatch --partition=cluster --array=1-2 --cpus-per-task=1 --mem=8G --time=06:00:00 \
#     --job-name=aim-sdiag-U8-b128 hpc/anderson_metts.sbatch
#
#   # 5c. METTS-B — beta=128 single-step Z/X arm probe (ref/probe_zx_arms.jl): the
#   #     step-50 checkpoint Z state under maxdim_qn / n / shift-rule arms and the
#   #     following X state under an n arm (task k reads checkpoints/chain_%04d.jls):
#   OUT="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-probe-zx-arms" \
#     ITE_STAGE=probe_zx_arms ITE_U=8 ITE_BETA=128 ITE_MAXDIM=200 ITE_REUSE_DMRG_CACHE=1 \
#     ITE_DMRG_CACHE_PATH=".../dmrg_cache_two_branch_fermion_NB29_U8.jls" ITE_PROBE_CKPT_DIR=".../checkpoints" \
#     ITE_PROBE_N_ALT=8 ITE_PROBE_MAXDIM_QN_ALT=400 ITE_PROBE_BASES=z,x \
#     sbatch --partition=cluster --array=1-16 --cpus-per-task=1 --mem=8G --time=03:00:00 \
#     --job-name=aim-probezx-U8-b128 hpc/anderson_metts.sbatch
#
#   # 6. Probe B — beta=256 R-21 verification & walltime/saturation gate:
#   ITE_STAGE=prep ITE_U=8 ITE_BETA=256 ITE_MAXDIM=200 ITE_REUSE_DMRG_CACHE=1 \
#     ITE_DMRG_CACHE_PATH="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128/dmrg_cache_two_branch_fermion_NB29_U8.jls" \
#     ITE_PREP_HOT_CHECK=1 ITE_PREP_PROBE_STEPS=6 ITE_PREP_PANEL_LOG=1 \
#     sbatch --partition=cluster --cpus-per-task=1 --mem=6G --time=04:00:00 \
#     --job-name=aim-gate-U8-b256 hpc/anderson_metts.sbatch
#
#SBATCH --job-name=aim-metts
#SBATCH --partition=cluster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=END

set -euo pipefail

ITE_STAGE="${ITE_STAGE:-prep}"
ITE_GEOMETRY="${ITE_GEOMETRY:-two_branch_fermion}"
ITE_STEPPER="${ITE_STEPPER:-trapezoid}"
ITE_BASIS="${ITE_BASIS:-alternating_xz}"
ITE_SEED_MODE="${ITE_SEED_MODE:-mixed}"
ITE_NB="${ITE_NB:-29}"
ITE_U="${ITE_U:-8}"
ITE_BETA="${ITE_BETA:-32}"
ITE_TAU1="${ITE_TAU1:-0.01}"
ITE_N="${ITE_N:-4}"
ITE_SPECTRAL_P="${ITE_SPECTRAL_P:-3}"
ITE_MAXDIM="${ITE_MAXDIM:-200}"
ITE_MAXDIM_QN="${ITE_MAXDIM_QN:-}"
ITE_CUTOFF="${ITE_CUTOFF:-1e-11}"
ITE_NSWEEPS="${ITE_NSWEEPS:-}"
ITE_GMRES_TOL="${ITE_GMRES_TOL:-1e-6}"
ITE_HYBRID_QN="${ITE_HYBRID_QN:-1}"
ITE_DYNAMIC_SHIFT="${ITE_DYNAMIC_SHIFT:-}"
ITE_QN_DYNAMIC_SHIFT="${ITE_QN_DYNAMIC_SHIFT:-1}"
ITE_QN_SUBSTEPS="${ITE_QN_SUBSTEPS:-2}"
ITE_DMRG_NSWEEPS="${ITE_DMRG_NSWEEPS:-24}"
ITE_DMRG_CUTOFF="${ITE_DMRG_CUTOFF:-1e-12}"
ITE_STEPS_PER_CHAIN="${ITE_STEPS_PER_CHAIN:-100}"
ITE_BURN_IN="${ITE_BURN_IN:-15}"
ITE_BASE_SEED="${ITE_BASE_SEED:-20260601}"
ITE_CHECKPOINT_EVERY="${ITE_CHECKPOINT_EVERY:-20}"
ITE_PREP_PROBE_STEPS="${ITE_PREP_PROBE_STEPS:-6}"
ITE_PREP_PANEL_LOG="${ITE_PREP_PANEL_LOG:-1}"
ITE_REUSE_DMRG_CACHE="${ITE_REUSE_DMRG_CACHE:-0}"
ITE_DMRG_CACHE_PATH="${ITE_DMRG_CACHE_PATH:-}"
ITE_PREP_HOT_CHECK="${ITE_PREP_HOT_CHECK:-0}"
ITE_PREP_COMPARE="${ITE_PREP_COMPARE:-0}"
ITE_PREP_MAXDIM_PROBE="${ITE_PREP_MAXDIM_PROBE:-}"
ITE_PREP_MAXDIM_MODE="${ITE_PREP_MAXDIM_MODE:-hot_x}"
ITE_PREP_MAXDIM_NTRAJ="${ITE_PREP_MAXDIM_NTRAJ:-1}"
ITE_PREP_MAXDIM_WARMUP="${ITE_PREP_MAXDIM_WARMUP:-3}"
ITE_PREP_MAXDIM_NSWEEPS_CHECK="${ITE_PREP_MAXDIM_NSWEEPS_CHECK:-}"
ITE_PROBE_CKPT_DIR="${ITE_PROBE_CKPT_DIR:-}"
ITE_PROBE_MAXDIMS="${ITE_PROBE_MAXDIMS:-200,300,400}"
ITE_PROBE_N_ALT="${ITE_PROBE_N_ALT:-8}"
ITE_PROBE_KDS="${ITE_PROBE_KDS:-10,20,40}"
ITE_PROBE_NSWEEPS="${ITE_PROBE_NSWEEPS:-}"
ITE_PROBE_MAXITERS="${ITE_PROBE_MAXITERS:-1}"
ITE_PROBE_BASES="${ITE_PROBE_BASES:-z,x}"
ITE_PROBE_MAXDIM_QN_ALT="${ITE_PROBE_MAXDIM_QN_ALT:-400}"
ITE_THREADED_BLOCKSPARSE="${ITE_THREADED_BLOCKSPARSE:-0}"
ITE_PRECOMPILE="${ITE_PRECOMPILE:-0}"
ITE_WALLTIME_MARGIN_S="${ITE_WALLTIME_MARGIN_S:-600}"

case "$ITE_STAGE" in
    prep|metts|aggregate|probe_x_maxdim|probe_solver_diag|probe_zx_arms) ;;
    *)
        echo "ERROR: unknown ITE_STAGE=$ITE_STAGE (use prep, metts, aggregate, probe_x_maxdim, probe_solver_diag, or probe_zx_arms)" >&2
        exit 1
        ;;
esac

REPO="${REPO:-$WORK/LogGridITE}"
RUNS="${RUNS:-$SCRATCH/LogGridITE/runs}"
GEOM_SLUG="$(printf '%s' "$ITE_GEOMETRY" | tr '_A-Z.' '-a-zp')"
STEP_SLUG="$(printf '%s' "$ITE_STEPPER" | tr '_A-Z.' '-a-zp')"
U_SLUG="$(printf '%s' "$ITE_U" | tr 'A-Z.' 'a-zp')"
B_SLUG="$(printf '%s' "$ITE_BETA" | tr 'A-Z.' 'a-zp')"
TAG="anderson-metts-${GEOM_SLUG}-${STEP_SLUG}-nb${ITE_NB}-u${U_SLUG}-b${B_SLUG}"
OUT="${OUT:-$RUNS/$TAG}"

cd "$REPO"
source env/init_modules.sh

# Strict 1-core-per-chain thread isolation (zero BLAS/OpenMP/blocksparse oversubscription)
export JULIA_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export ITE_BLAS_THREADS=1
export ITE_THREADED_BLOCKSPARSE

# Per-task isolated writable Julia depot & TMPDIR on $SCRATCH across all stages
# (prevents concurrent Lustre .ji corruption; opt-in ITE_PRECOMPILE=1 only for a
# dedicated single-job depot refresh on a chosen architecture).
TASK_TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    JOB_DEPOT="$SCRATCH/LogGridITE/depot/${TASK_TAG}"
    export TMPDIR="$SCRATCH/tmp/aim_${TASK_TAG}"
    mkdir -p "$JOB_DEPOT" "$TMPDIR"
    trap 'rm -rf "$JOB_DEPOT" "$TMPDIR"' EXIT
    if [ "$ITE_STAGE" = "prep" ] && [ "$ITE_PRECOMPILE" = "1" ]; then
        export JULIA_PKG_PRECOMPILE_AUTO=1
    else
        export JULIA_PKG_PRECOMPILE_AUTO=0
        export JULIA_DEPOT_PATH="${JOB_DEPOT}:${JULIA_DEPOT_PATH}"
    fi
fi

export OUT
export ITE_STAGE ITE_GEOMETRY ITE_STEPPER ITE_BASIS ITE_SEED_MODE
export ITE_NB ITE_U ITE_BETA ITE_TAU1 ITE_N ITE_SPECTRAL_P
export ITE_MAXDIM ITE_CUTOFF ITE_GMRES_TOL ITE_HYBRID_QN
export ITE_QN_DYNAMIC_SHIFT ITE_QN_SUBSTEPS ITE_DMRG_NSWEEPS ITE_DMRG_CUTOFF
export ITE_STEPS_PER_CHAIN ITE_BURN_IN ITE_BASE_SEED ITE_CHECKPOINT_EVERY
export ITE_PREP_PROBE_STEPS ITE_PREP_PANEL_LOG ITE_REUSE_DMRG_CACHE ITE_DMRG_CACHE_PATH
export ITE_PREP_HOT_CHECK ITE_PREP_COMPARE
export ITE_PREP_MAXDIM_PROBE ITE_PREP_MAXDIM_MODE ITE_PREP_MAXDIM_NTRAJ
export ITE_PREP_MAXDIM_WARMUP ITE_PREP_MAXDIM_NSWEEPS_CHECK ITE_WALLTIME_MARGIN_S
export ITE_PROBE_CKPT_DIR ITE_PROBE_MAXDIMS ITE_PROBE_N_ALT ITE_PROBE_KDS ITE_PROBE_MAXITERS
export ITE_PROBE_BASES ITE_PROBE_MAXDIM_QN_ALT
[ -n "$ITE_MAXDIM_QN" ] && export ITE_MAXDIM_QN
[ -n "$ITE_PROBE_NSWEEPS" ] && export ITE_PROBE_NSWEEPS
[ -n "$ITE_NSWEEPS" ] && export ITE_NSWEEPS
[ -n "$ITE_DYNAMIC_SHIFT" ] && export ITE_DYNAMIC_SHIFT

mkdir -p logs "$OUT"

CPU_MODEL="$( (lscpu 2>/dev/null || true) | awk -F: '/Model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}' )"
if [ "$ITE_STAGE" = "aggregate" ] || [ "${SLURM_ARRAY_TASK_ID:-1}" = "1" ]; then
    MANIFEST_FILE="$OUT/manifest-${ITE_STAGE}-${TASK_TAG}.txt"
    {
        echo "host=$(hostname)"
        echo "cpu=${CPU_MODEL:-unknown}"
        echo "job=${SLURM_JOB_ID:-none} array_job=${SLURM_ARRAY_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none} partition=${SLURM_JOB_PARTITION:-none}"
        echo "date=$(date -Is)"
        echo "stage=$ITE_STAGE"
        echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "dirty=$(git status --porcelain 2>/dev/null | wc -l)"
        echo "julia=$(julia --version)"
        echo "threads=$JULIA_NUM_THREADS blas=$OPENBLAS_NUM_THREADS mkl=$MKL_NUM_THREADS threaded_blocksparse=$ITE_THREADED_BLOCKSPARSE precompile_auto=${JULIA_PKG_PRECOMPILE_AUTO:-default}"
        echo "depot=$JULIA_DEPOT_PATH"
        echo "params=geometry=$ITE_GEOMETRY stepper=$ITE_STEPPER basis=$ITE_BASIS seed=$ITE_SEED_MODE base_seed=$ITE_BASE_SEED NB=$ITE_NB U=$ITE_U beta=$ITE_BETA tau1=$ITE_TAU1 n=$ITE_N p=$ITE_SPECTRAL_P nsweeps=${ITE_NSWEEPS:-default} maxdim=$ITE_MAXDIM maxdim_qn=${ITE_MAXDIM_QN:-default} cutoff=$ITE_CUTOFF dmrg_nsweeps=$ITE_DMRG_NSWEEPS dmrg_cutoff=$ITE_DMRG_CUTOFF tol=$ITE_GMRES_TOL hybrid_qn=$ITE_HYBRID_QN dynamic_shift=${ITE_DYNAMIC_SHIFT:-default} qn_dynamic_shift=$ITE_QN_DYNAMIC_SHIFT qn_substeps=$ITE_QN_SUBSTEPS steps=$ITE_STEPS_PER_CHAIN burn_in=$ITE_BURN_IN checkpoint_every=$ITE_CHECKPOINT_EVERY reuse_cache=$ITE_REUSE_DMRG_CACHE cache_path=${ITE_DMRG_CACHE_PATH:-default} hot_check=$ITE_PREP_HOT_CHECK panel_log=$ITE_PREP_PANEL_LOG probe_maxdims=$ITE_PROBE_MAXDIMS probe_n_alt=$ITE_PROBE_N_ALT probe_kds=$ITE_PROBE_KDS probe_maxiters=$ITE_PROBE_MAXITERS probe_nsweeps=${ITE_PROBE_NSWEEPS:-default} probe_bases=$ITE_PROBE_BASES probe_maxdim_qn_alt=$ITE_PROBE_MAXDIM_QN_ALT probe_ckpt_dir=${ITE_PROBE_CKPT_DIR:-none} maxdim_probe=${ITE_PREP_MAXDIM_PROBE:-none} maxdim_mode=$ITE_PREP_MAXDIM_MODE maxdim_ntraj=$ITE_PREP_MAXDIM_NTRAJ maxdim_warmup=$ITE_PREP_MAXDIM_WARMUP nsweeps_check=${ITE_PREP_MAXDIM_NSWEEPS_CHECK:-none}"
    } | tee "$MANIFEST_FILE"
    cp -f "$MANIFEST_FILE" "$OUT/manifest.txt" 2>/dev/null || true
fi

ENTRY=scripts/run_anderson_metts.jl
[ "$ITE_STAGE" = "probe_solver_diag" ] && ENTRY=ref/probe_solver_diag.jl
[ "$ITE_STAGE" = "probe_zx_arms" ] && ENTRY=ref/probe_zx_arms.jl
julia --project=. "$ENTRY" "$OUT"
