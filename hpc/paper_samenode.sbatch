#!/bin/bash -l
# Fair same-node sequential L=100 benchmark for BOTH Fig. 1 and Fig. 2 (Zima et al.)
# sharing one v3 independent MPS reference cache (refs_cache_v3_n16.jls).
#
# Runs made before the rename stay under $SCRATCH/imaginary_time_evo/runs (not moved); the
# commands below that reuse their caches or checkpoints keep those paths.
#
# Recommended two-stage submission (isolates ref build from single-node timing):
#   JREF=$(ITE_STAGE=ref sbatch --parsable --job-name=zima-ref-v3 hpc/paper_samenode.sbatch)
#   ITE_STAGE=bench sbatch --dependency=afterok:$JREF --job-name=zima-bench-v3 hpc/paper_samenode.sbatch
#
# Fig. 1 final same-node run reusing an existing refs_cache_v3_n16.jls:
#   ITE_STAGE=fig1 OUT="$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig1-final" \
#     sbatch --time=03:00:00 --job-name=zima-fig1-final hpc/paper_samenode.sbatch
#
# Radau IIA vs Gauss-Legendre same-node L=100 comparison reusing refs_cache_v3_n16.jls:
#   ITE_STAGE=radau OUT="$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-radau" \
#     sbatch --time=03:00:00 --job-name=zima-radau hpc/paper_samenode.sbatch
#
# Inner-solver diagnostics (pre-M7 cost audit; ITE_SOLVER_DIAG=1 writes *_solverdiag.csv with
# per-step m_K, krylovdim-ceiling fraction, local/global residuals and walltime split) for the
# GL p=6 hw_auto anchor, Spectral fast-v2 and Trapezoid n=4, reusing refs_cache_v3_n16.jls:
#   OUT="$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-sdiag"; mkdir -p "$OUT"
#   ln -s "$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig12-samenode/refs_cache_v3_n16.jls" "$OUT/"
#   ITE_STAGE=sdiag OUT="$OUT" sbatch --time=04:00:00 --job-name=zima-sdiag hpc/paper_samenode.sbatch
#
# Pre-M7 cost-audit timings (reports/m7-cost-audit-2026-12-17.md §5; L = 16 Heisenberg and
# L = 8 Hubbard, not the L = 100 settings above): every timed point of the equal-accuracy
# crossover and the Parallel BUG multi-core column (*_mt lines with JULIA_NUM_THREADS=k) run
# one after another in this job via ref/m7_crossover_time.sh (plain julia inside SLURM;
# ITE_M7_REPS reps each, min / median / max; warm-up excluded; 1 thread and BLAS 1 elsewhere):
#   ITE_STAGE=m7time sbatch --cpus-per-task=4 --mem=8G --time=<see report §5> \
#     --job-name=m7-time hpc/paper_samenode.sbatch
# (OUT defaults to $SCRATCH/LogGridITE/runs/m7-time-kng for this stage.)
#
# Pre-M8 density-matrix layout timings (ref/dm_layout_probe.jl; purified Hubbard chain,
# interleaved d = 4 against fused d = 16 sites, BUG against two-site linsolve): every point
# of ITE_DM_JOBS one after another via ref/dm_layout_time.sh, ITE_DM_REPS reps each, warm-up
# excluded, 1 thread and BLAS 1 thread:
#   ITE_STAGE=dmlayout sbatch --cpus-per-task=4 --mem=16G --time=<see the job list> \
#     --job-name=dm-layout hpc/paper_samenode.sbatch
# (OUT defaults to $SCRATCH/LogGridITE/runs/dm-layout-kng for this stage.)
#
# TELUM-1 Phase 0 T4 payoff timings (docs/telum_migration.md §9; Heisenberg L = 32 and
# Hubbard L = 8 DMRG ground states at equal discarded weight, not the L = 100 settings
# above): the ITensor U(1) arm (root env, OpenBLAS), then the Telum SU(2) and U(1) arms
# (env/telum) with MKL, as `using Telum` loads it on x86_64, and again with OpenBLAS
# (T4_BLAS=openblas), one julia process at a time; 1 thread and BLAS 1 thread; T4_TIMING=1
# adds the wall time per two-site update and min / median of 5 reps (warm-up excluded) of
# one effective-operator application and one truncated SVD at the central bond.
# env/telum is precompiled inside the job into the per-job depot layer (2 precompile
# tasks); each Telum process starts from an empty LurCGT Clebsch-Gordan cache, so the
# MKL and OpenBLAS runs pay the same cold first sweep.  Once per
# env/telum/Manifest.toml change, on a login node (git sources, and the lazy MKL_jll,
# IntelOpenMP_jll and oneTBB_jll artifacts that Pkg.instantiate skips):
#   ./env/instantiate_telum.sh
#   ITE_STAGE=telumt4 sbatch --cpus-per-task=4 --mem=16G --time=03:00:00 \
#     --job-name=telum-t4 hpc/paper_samenode.sbatch
# (OUT defaults to $SCRATCH/LogGridITE/runs/telum-t4-kng for this stage;
# ITE_T4_SYSTEMS, ITE_T4_CUTOFFS override heis32,hub8 and 1e-6,1e-8,1e-10.)
#
# REF-V4 (new reference for tau <= 16 at cutoff_ref = 1e-14, then the Fig. 1/2 and Radau
# arms rerun up to tau = 16 against it; TAU_MAX=16 P=10 gives the first 10 panels of the
# 1024 / 16 grid).  `refmerge` checks the new cache against the acceptance table of
# ref/refv4_merge.jl and writes refs_cache_v4_n16.jls (new states up to TAU_MAX, v3 above)
# to OUT; it fails, and afterok holds the arms back, if a value is missed.  ITE_REF_NEW
# and ITE_REF_V3 are the two input caches; ITE_JLS_BACKUP, if set, receives copies of the
# new cache and of v4 under <tag>/ (existing files are never overwritten).  The whole
# chain (ref, refmerge, then fig1, bench and radau) is submitted by hpc/refv4_submit.sh:
#   ITE_STAGE=ref TAU_MAX=16 P=10 ITE_N_REF=16 ITE_CUTOFF_REF=1e-14 OUT=<new, empty> sbatch ...
#   ITE_STAGE=refmerge TAU_MAX=16 P=10 OUT=<same> ITE_REF_NEW=<same>/refs_cache_v3_n16.jls \
#     ITE_REF_V3=<v3 cache> sbatch --dependency=afterok:<ref job> ...
#
# BUG-FIG1 (rank-adaptive BUG on the Fig. 1 task, ref/bug_fig1.jl): one arm per array
# task, taken from ITE_BUG_ARMS by SLURM_ARRAY_TASK_ID (without an array: all arms one
# after another).  All tasks share OUT, which must hold (a link to) refs_cache_v4_n16.jls.
# A task that hit its time limit continues from its checkpoint if the same command is
# submitted again.  Submitted by hpc/bugfig1_submit.sh:
#   ITE_STAGE=bugfig1 ITE_BUG_ARMS="bugF:4 bugF:8 bug:4" OUT=<dir with the link> \
#     sbatch --array=0-2 ... hpc/paper_samenode.sbatch
#
# Optional CPU architecture filter (inspect nodes first with: sinfo -p cluster -N -o "%N %c %m %f %T"):
#   ITE_STAGE=bench sbatch --dependency=afterok:$JREF --constraint=... hpc/paper_samenode.sbatch
#
#SBATCH --job-name=zima-samenode
#SBATCH --partition=cluster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END

set -euo pipefail

N="${N:-100}"
TAU_MAX="${TAU_MAX:-1024}"
P="${P:-16}"
ITE_STAGE="${ITE_STAGE:-bench}"   # ref | refmerge | bench | fig1 | radau | sdiag | m7time | telumt4 | dmlayout | bugfig1 | all
ITE_BUG_ARMS="${ITE_BUG_ARMS:-bugF:4 bugF:8 bug:4}"   # <arm>:<substeps per panel>
ITE_M7_JOBS="${ITE_M7_JOBS:-ref/m7_crossover_time_jobs.txt}"
ITE_M7_REPS="${ITE_M7_REPS:-3}"
ITE_DM_JOBS="${ITE_DM_JOBS:-ref/dm_layout_time_jobs.txt}"
ITE_DM_REPS="${ITE_DM_REPS:-3}"
ITE_T4_SYSTEMS="${ITE_T4_SYSTEMS:-heis32,hub8}"
ITE_T4_CUTOFFS="${ITE_T4_CUTOFFS:-1e-6,1e-8,1e-10}"
ITE_REF_MODE="${ITE_REF_MODE:-hybrid}"
ITE_N_REF="${ITE_N_REF:-16}"
ITE_MAXDIM_REF="${ITE_MAXDIM_REF:-300}"
ITE_CUTOFF_REF="${ITE_CUTOFF_REF:-1e-12}"
ITE_CONSERVE_QNS="${ITE_CONSERVE_QNS:-1}"
ITE_BLAS_THREADS="${ITE_BLAS_THREADS:-1}"
ITE_THREADED_BLOCKSPARSE="${ITE_THREADED_BLOCKSPARSE:-0}"
ITE_TDVP_LOG_STOP_ERR="${ITE_TDVP_LOG_STOP_ERR:-0.2}"

case "$ITE_STAGE" in
    ref|refmerge|bench|fig1|radau|sdiag|m7time|telumt4|dmlayout|bugfig1|all) ;;
    *)
        echo "ERROR: unknown ITE_STAGE=$ITE_STAGE (use ref, refmerge, bench, fig1, radau, sdiag, m7time, telumt4, dmlayout, bugfig1, or all)" >&2
        exit 1
        ;;
esac

REPO="${REPO:-$WORK/LogGridITE}"
RUNS="${RUNS:-$SCRATCH/LogGridITE/runs}"
if [ "$ITE_STAGE" = "m7time" ]; then
    OUT="${OUT:-$RUNS/m7-time-kng}"
fi
if [ "$ITE_STAGE" = "dmlayout" ]; then
    OUT="${OUT:-$RUNS/dm-layout-kng}"
fi
if [ "$ITE_STAGE" = "telumt4" ]; then
    OUT="${OUT:-$RUNS/telum-t4-kng}"
fi
if [ "$ITE_STAGE" = "bugfig1" ]; then
    OUT="${OUT:-$RUNS/paper-itensor-L${N}-P${P}-bugfig1}"
fi
OUT="${OUT:-$RUNS/paper-itensor-L${N}-P${P}-fig12-samenode}"

cd "$REPO"
source env/init_modules.sh

if [ -n "${SLURM_JOB_ID:-}" ]; then
    JOB_DEPOT="$SCRATCH/LogGridITE/depot/${SLURM_JOB_ID}"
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

export ITE_CONSERVE_QNS
export ITE_BLAS_THREADS
export ITE_THREADED_BLOCKSPARSE
export ITE_REF_MODE
export ITE_N_REF
export ITE_MAXDIM_REF
export ITE_CUTOFF_REF
export ITE_TDVP_LOG_STOP_ERR

mkdir -p logs "$OUT"

CPU_MODEL="$( (lscpu 2>/dev/null || true) | awk -F: '/Model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}' )"
MANIFEST_FILE="$OUT/manifest-samenode-${ITE_STAGE}-${SLURM_JOB_ID:-local}.txt"
{
    echo "host=$(hostname)"
    echo "cpu=${CPU_MODEL:-unknown}"
    echo "job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-none} cpus=${SLURM_CPUS_PER_TASK:-1}"
    echo "date=$(date -Is)"
    echo "stage=$ITE_STAGE"
    echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "dirty=$(git status --porcelain 2>/dev/null | wc -l)"
    echo "julia=$(julia --version)"
    echo "threads=$JULIA_NUM_THREADS blas=$OPENBLAS_NUM_THREADS conserve_qns=$ITE_CONSERVE_QNS threaded_blocksparse=$ITE_THREADED_BLOCKSPARSE"
    echo "depot=$JULIA_DEPOT_PATH"
    if [ "$ITE_STAGE" = "dmlayout" ]; then
        echo "dm_jobs=$ITE_DM_JOBS dm_reps=$ITE_DM_REPS dm_u=${DM_U:-4}"
    else
        echo "ref=mode:$ITE_REF_MODE n_ref:$ITE_N_REF maxdim_ref:$ITE_MAXDIM_REF cutoff_ref:$ITE_CUTOFF_REF"
    fi
} | tee "$MANIFEST_FILE"
cp -f "$MANIFEST_FILE" "$OUT/manifest.txt" 2>/dev/null || true

run_ref() {
    echo "================================================================================"
    echo "[$(date -Is)] STAGE ref: building refs_cache_v3_n${ITE_N_REF}.jls"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=1 \
    ITE_SKIP_EXISTING=1 \
    ITE_FIGS=both \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="0" \
    ITE_HEUN_NS="0" \
    ITE_TDVP_LOG_NS="0" \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
}

run_refmerge() {
    local ref_new="${ITE_REF_NEW:?set ITE_REF_NEW to the new cache}"
    local ref_v3="${ITE_REF_V3:?set ITE_REF_V3 to refs_cache_v3_n16.jls}"
    local ref_v4="$OUT/refs_cache_v4_n${ITE_N_REF}.jls"
    echo "================================================================================"
    echo "[$(date -Is)] STAGE refmerge: $ref_v4"
    echo "================================================================================"
    echo "ref_new=$ref_new ref_v3=$ref_v3" | tee -a "$MANIFEST_FILE"
    cp -f "$MANIFEST_FILE" "$OUT/manifest.txt"
    julia --project=. ref/refv4_merge.jl "$ref_new" "$ref_v3" "$ref_v4" "$TAU_MAX"
    if [ -n "${ITE_JLS_BACKUP:-}" ]; then
        # same layout as the runs directory: <backup>/<tag>/<file>
        local src dst backup="$ITE_JLS_BACKUP/$(basename "$OUT")"
        mkdir -p "$backup"
        for src in "$ref_new" "$ref_v4"; do
            dst="$backup/$(basename "$src")"
            if [ -e "$dst" ]; then
                echo "ERROR: $dst exists; not overwritten" >&2
                exit 1
            fi
            cp "$src" "$dst.tmp.$$"
            cmp "$src" "$dst.tmp.$$"
            mv "$dst.tmp.$$" "$dst"
        done
        ls -la "$backup"
    fi
}

run_fig1() {
    local ref_cache="$OUT/refs_cache_v3_n${ITE_N_REF}.jls"
    if [ ! -e "$ref_cache" ]; then
        echo "ERROR: missing reference cache $ref_cache (run ITE_STAGE=ref or symlink refs_cache_v3_n${ITE_N_REF}.jls first)" >&2
        exit 1
    fi

    echo "================================================================================"
    echo "[$(date -Is)] STAGE fig1 (1/5): Fig. 1 Trapezoid (H_s, n=4,8,16, sw=2, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="4,8,16" \
    ITE_TRAPEZOID_NSWEEPS=2 \
    ITE_TRAPEZOID_KRYLOVDIM=10 \
    ITE_TRAPEZOID_TOL=1e-6 \
    ITE_TRAPEZOID_INIT=auto \
    ITE_TRAPEZOID_SHIFTED_MPO=1 \
    ITE_TRAPEZOID_TAG=sh \
    ITE_SPECTRAL_PS="0" \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=0 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE fig1 (2/5): Fig. 1 Trapezoid App. B control (H_s, n=4, sw=1, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="4" \
    ITE_TRAPEZOID_NSWEEPS=1 \
    ITE_TRAPEZOID_KRYLOVDIM=10 \
    ITE_TRAPEZOID_TOL=1e-6 \
    ITE_TRAPEZOID_INIT=auto \
    ITE_TRAPEZOID_SHIFTED_MPO=1 \
    ITE_TRAPEZOID_TAG=sh-sw1 \
    ITE_SPECTRAL_PS="0" \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=0 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE fig1 (3/5): Fig. 1 Spectral p6-hw-auto (H_s, p=6, sw=3+0s1, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="6" \
    ITE_SPECTRAL_NSWEEPS=3 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_ENDPOINT=hw_auto \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=p6-hw-auto \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=0 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE fig1 (4/5): Fig. 1 Spectral p4-hw-auto (H_s, p=4, sw=2+0s1, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="4" \
    ITE_SPECTRAL_NSWEEPS=2 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=10 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_ENDPOINT=hw_auto \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=p4-hw-auto \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=0 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE fig1 (5/5): Fig. 1 Spectral modal-tol6-v2 (H_s, p=6, sw=3+0s1, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="6" \
    ITE_SPECTRAL_NSWEEPS=3 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_ENDPOINT=modal \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=modal-tol6-v2 \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=0 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
}

run_bench() {
    echo "================================================================================"
    echo "[$(date -Is)] STAGE bench (1/6): Fig. 1 Trapezoid (H_s, n=4,8,16, sw=2, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="4,8,16" \
    ITE_TRAPEZOID_NSWEEPS=2 \
    ITE_TRAPEZOID_KRYLOVDIM=10 \
    ITE_TRAPEZOID_TOL=1e-6 \
    ITE_TRAPEZOID_INIT=auto \
    ITE_TRAPEZOID_SHIFTED_MPO=1 \
    ITE_TRAPEZOID_TAG=sh \
    ITE_SPECTRAL_PS="0" \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE bench (2/6): Fig. 1 Trapezoid App. B control (H_s, n=4, sw=1, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="4" \
    ITE_TRAPEZOID_NSWEEPS=1 \
    ITE_TRAPEZOID_KRYLOVDIM=10 \
    ITE_TRAPEZOID_TOL=1e-6 \
    ITE_TRAPEZOID_INIT=auto \
    ITE_TRAPEZOID_SHIFTED_MPO=1 \
    ITE_TRAPEZOID_TAG=sh-sw1 \
    ITE_SPECTRAL_PS="0" \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE bench (3/6): Fig. 1 Spectral modal-tol6-v2 (H_s, p=6, sw=3+0s1, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="6" \
    ITE_SPECTRAL_NSWEEPS=3 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_ENDPOINT=modal \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=modal-tol6-v2 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE bench (4/6): Fig. 1 Spectral modal-hyb-v2 (H_s, p=6, sw=2+1s1, tol=1e-4->1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="6" \
    ITE_SPECTRAL_NSWEEPS=2 \
    ITE_SPECTRAL_NSWEEPS_1SITE=1 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1=1e-4 \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_ENDPOINT=modal \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=modal-hyb-v2 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE bench (5/6): Fig. 1 Spectral fast-v2 (H_s, p=4, sw=2+0s1, tol=1e-6, endpoint=auto)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="4" \
    ITE_SPECTRAL_NSWEEPS=2 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=10 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_ENDPOINT=auto \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=fast-v2 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE bench (6/6): Fig. 2 Explicit Heun & Log-Grid 2-site TDVP (H_s, n=2,4,8,16)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=2 \
    ITE_RUN_TDVP=0 \
    ITE_FIG2_SHIFTED_MPO=1 \
    ITE_HEUN_NS="2,4,8,16" \
    ITE_TDVP_LOG_NS="2,4,8,16" \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
}

run_radau() {
    echo "================================================================================"
    echo "[$(date -Is)] STAGE radau (1/5): Anchor GL p6-hw-auto (H_s, p=6, sw=3, kr=15, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="6" \
    ITE_SPECTRAL_NSWEEPS=3 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_COLLOCATION=gauss_legendre \
    ITE_SPECTRAL_ENDPOINT=hw_auto \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=gl-p6-hw-auto \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE radau (2/5): Radau IIA p=4 sw=2 kr=10 (H_s, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="4" \
    ITE_SPECTRAL_NSWEEPS=2 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=10 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_COLLOCATION=radau_iia \
    ITE_SPECTRAL_ENDPOINT=modal \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=radau-p4-sw2 \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE radau (3/5): Radau IIA p=4 sw=3 kr=15 (H_s, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="4" \
    ITE_SPECTRAL_NSWEEPS=3 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_COLLOCATION=radau_iia \
    ITE_SPECTRAL_ENDPOINT=modal \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=radau-p4-sw3 \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE radau (4/5): Radau IIA p=5 sw=3 kr=15 (H_s, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="5" \
    ITE_SPECTRAL_NSWEEPS=3 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_COLLOCATION=radau_iia \
    ITE_SPECTRAL_ENDPOINT=modal \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=radau-p5-sw3 \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE radau (5/5): Radau IIA p=6 sw=3 kr=15 (H_s, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 \
    ITE_SKIP_EXISTING=0 \
    ITE_FIGS=1 \
    ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="6" \
    ITE_SPECTRAL_NSWEEPS=3 \
    ITE_SPECTRAL_NSWEEPS_1SITE=0 \
    ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TOL_SWEEP1="" \
    ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_COLLOCATION=radau_iia \
    ITE_SPECTRAL_ENDPOINT=modal \
    ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 \
    ITE_SPECTRAL_TAG=radau-p6-sw3 \
    ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
}

run_bugfig1() {
    local ref_cache="$OUT/refs_cache_v4_n${ITE_N_REF}.jls" arm arms
    if [ ! -e "$ref_cache" ]; then
        echo "ERROR: missing reference cache $ref_cache (symlink refs_cache_v4_n${ITE_N_REF}.jls first)" >&2
        exit 1
    fi
    read -ra arms <<< "$ITE_BUG_ARMS"
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
        arms=("${arms[$SLURM_ARRAY_TASK_ID]:?no arm for array task $SLURM_ARRAY_TASK_ID in ITE_BUG_ARMS}")
    fi
    for arm in "${arms[@]}"; do
        echo "================================================================================"
        echo "[$(date -Is)] STAGE bugfig1: ${arm%:*}, n=${arm#*:}"
        echo "================================================================================"
        echo "bug_arm=$arm ref_cache=$(realpath "$ref_cache")" | tee -a "$MANIFEST_FILE"
        julia --project=. ref/bug_fig1.jl "${arm%:*}" "${arm#*:}" "$N" "$TAU_MAX" "$P" "$ref_cache" "$OUT"
    done
}

run_sdiag() {
    local ref_cache="$OUT/refs_cache_v3_n${ITE_N_REF}.jls"
    if [ ! -e "$ref_cache" ]; then
        echo "ERROR: missing reference cache $ref_cache (symlink refs_cache_v3_n${ITE_N_REF}.jls first)" >&2
        exit 1
    fi
    echo "================================================================================"
    echo "[$(date -Is)] STAGE sdiag (1/3): GL p6-hw-auto anchor with solver diagnostics (p=6, sw=3, kr=15, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 ITE_SKIP_EXISTING=0 ITE_FIGS=1 ITE_RUN_TDVP=0 ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="6" ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_NSWEEPS_1SITE=0 ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TOL_SWEEP1="" ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_COLLOCATION=gauss_legendre ITE_SPECTRAL_ENDPOINT=hw_auto ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 ITE_SPECTRAL_TAG=gl-p6-hw-auto-sdiag ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=1 ITE_SOLVER_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE sdiag (2/3): Spectral fast-v2 with solver diagnostics (p=4, sw=2, kr=10, tol=1e-6, endpoint=auto)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 ITE_SKIP_EXISTING=0 ITE_FIGS=1 ITE_RUN_TDVP=0 ITE_TRAPEZOID_NS="0" \
    ITE_SPECTRAL_PS="4" ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_NSWEEPS_1SITE=0 ITE_SPECTRAL_KRYLOVDIM=10 \
    ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TOL_SWEEP1="" ITE_SPECTRAL_INIT=auto \
    ITE_SPECTRAL_COLLOCATION=gauss_legendre ITE_SPECTRAL_ENDPOINT=auto ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_SHIFTED_MPO=1 ITE_SPECTRAL_TAG=fast-v2-sdiag ITE_SPECTRAL_INTERIOR=0 \
    ITE_SPECTRAL_DIAG=0 ITE_SOLVER_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"

    echo "================================================================================"
    echo "[$(date -Is)] STAGE sdiag (3/3): Trapezoid n=4 with solver diagnostics (sw=2, kr=10, tol=1e-6)"
    echo "================================================================================"
    ITE_BUILD_REF_ONLY=0 ITE_SKIP_EXISTING=0 ITE_FIGS=1 ITE_RUN_TDVP=0 ITE_SPECTRAL_PS="0" \
    ITE_TRAPEZOID_NS="4" ITE_TRAPEZOID_NSWEEPS=2 ITE_TRAPEZOID_KRYLOVDIM=10 ITE_TRAPEZOID_TOL=1e-6 \
    ITE_TRAPEZOID_INIT=auto ITE_TRAPEZOID_SHIFTED_MPO=1 ITE_TRAPEZOID_TAG=sdiag ITE_SOLVER_DIAG=1 \
    julia --project=. scripts/compare_heisenberg.jl "$N" "$TAU_MAX" "$P" "$OUT"
}

if [ "$ITE_STAGE" = "ref" ] || [ "$ITE_STAGE" = "all" ]; then
    run_ref
fi
if [ "$ITE_STAGE" = "refmerge" ]; then
    run_refmerge
fi
if [ "$ITE_STAGE" = "bench" ] || [ "$ITE_STAGE" = "all" ]; then
    run_bench
fi
if [ "$ITE_STAGE" = "fig1" ]; then
    run_fig1
fi
if [ "$ITE_STAGE" = "radau" ]; then
    run_radau
fi
if [ "$ITE_STAGE" = "sdiag" ]; then
    run_sdiag
fi
if [ "$ITE_STAGE" = "bugfig1" ]; then
    run_bugfig1
fi
if [ "$ITE_STAGE" = "m7time" ]; then
    echo "================================================================================"
    echo "[$(date -Is)] STAGE m7time: $ITE_M7_JOBS, $ITE_M7_REPS reps per point"
    echo "================================================================================"
    [ -f "$ITE_M7_JOBS" ] || { echo "ERROR: missing job list $ITE_M7_JOBS" >&2; exit 1; }
    cp -f "$ITE_M7_JOBS" "$OUT/"
    M7_OUT="$OUT" M7_CACHE="$OUT/cache" ref/m7_crossover_time.sh "$ITE_M7_JOBS" "$ITE_M7_REPS"
fi
if [ "$ITE_STAGE" = "dmlayout" ]; then
    echo "================================================================================"
    echo "[$(date -Is)] STAGE dmlayout: $ITE_DM_JOBS, $ITE_DM_REPS reps per point"
    echo "================================================================================"
    [ -f "$ITE_DM_JOBS" ] || { echo "ERROR: missing job list $ITE_DM_JOBS" >&2; exit 1; }
    cp -f "$ITE_DM_JOBS" "$OUT/"
    DM_OUT="$OUT" ref/dm_layout_time.sh "$ITE_DM_JOBS" "$ITE_DM_REPS"
fi

if [ "$ITE_STAGE" = "telumt4" ]; then
    echo "================================================================================"
    echo "[$(date -Is)] STAGE telumt4: systems $ITE_T4_SYSTEMS, cutoffs $ITE_T4_CUTOFFS"
    echo "================================================================================"
    # LurCGT keeps its Clebsch-Gordan SQLite cache under $HOME by default and merges a
    # process's cache into LURCGT_GLOBALDB_DIR at exit (atexit hook): give every Telum
    # process its own node-local directory below LURCGT_TMP (removed with the job depot).
    LURCGT_TMP="${TMPDIR:-/tmp}/lurcgt-${SLURM_JOB_ID:-local}"
    trap 'rm -rf "${JOB_DEPOT:-}" "$LURCGT_TMP"' EXIT
    export LURCGT_RUN_MODE=local
    export MKL_NUM_THREADS="${ITE_BLAS_THREADS}" MKL_DYNAMIC=FALSE
    export T4_TIMING=1
    # the T4 scripts append to an existing CSV: refuse to mix two jobs in one file
    for f in "$OUT/t4_itensor.csv" "$OUT/t4_telum_mkl.csv" "$OUT/t4_telum_openblas.csv"; do
        if [ -e "$f" ]; then
            echo "ERROR: $f exists; set OUT to a new directory" >&2
            exit 1
        fi
    done
    {
        echo "telum_manifest_sha256=$(sha256sum env/telum/Manifest.toml | cut -c1-16)"
        echo "lurcgt_dir=$LURCGT_TMP/<step> mkl_threads=$MKL_NUM_THREADS precompile_tasks=2"
    } | tee -a "$MANIFEST_FILE"
    cp -f "$MANIFEST_FILE" "$OUT/manifest.txt"
    # precompile workers default to min(cpus + 1, 16), each a full julia process
    LURCGT_LOCALDB_DIR="$LURCGT_TMP/precompile/local" LURCGT_GLOBALDB_DIR="$LURCGT_TMP/precompile/global" \
        JULIA_NUM_PRECOMPILE_TASKS=2 julia --project=env/telum -e 'using Pkg; Pkg.precompile()'
    julia --project=. ref/telum_t4_itensor.jl "$OUT/t4_itensor.csv" \
        "$ITE_T4_SYSTEMS" "$ITE_T4_CUTOFFS" > "$OUT/t4_itensor.log" 2>&1
    for blas in mkl openblas; do
        LURCGT_LOCALDB_DIR="$LURCGT_TMP/$blas/local" LURCGT_GLOBALDB_DIR="$LURCGT_TMP/$blas/global" \
            T4_BLAS="$blas" julia --project=env/telum ref/telum_t4_payoff.jl "$OUT/t4_telum_${blas}.csv" \
            "$ITE_T4_SYSTEMS" su2,u1 "$ITE_T4_CUTOFFS" > "$OUT/t4_telum_${blas}.log" 2>&1
    done
fi

echo "[$(date -Is)] paper_samenode.sbatch ($ITE_STAGE) finished cleanly on $(hostname)."
