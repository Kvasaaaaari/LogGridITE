#!/bin/bash
# Submit the REF-V4 chain (agent-bridge thread t-206c5bbf) from a clean clone, on a
# login node; it only creates directories and links and calls sbatch.
#
#   hpc/refv4_submit.sh            print the checks and the sbatch commands, submit nothing
#   hpc/refv4_submit.sh submit     submit
#
#   ref       reference for tau <= 4 at cutoff_ref = 1e-14 (128 checkpoints)
#   refmerge  acceptance table, refs_cache_v4_n16.jls, backup       (afterok: ref)
#   fig1, bench, radau  the archived arms up to tau = 4 against ref  (afterok: refmerge)
#
# If a value of the acceptance table is missed, refmerge fails and Slurm cancels the
# arms.  Each arm directory holds a link named refs_cache_v3_n16.jls (the driver's
# hard-coded name) to the new cache, and manifest-ref.txt, which names it.
#
# The arms run at ITE_CUTOFF_REF=1e-12, as in the archive.  They load the reference, so
# there the variable only sets the DMRG cutoff for E0 and thereby the shift of H_s.  At
# 1e-14 E0 moves by -3.5e-10, and that is enough to change E(tau <= 4) of the Spectral
# arms p4-hw-auto, fast-v2, modal-hyb-v2 and modal-tol6-v2 by 7e-7 to 3e-3, above the
# 1e-8 of the acceptance test.  At 1e-12 they reproduce the archived E to 5e-13 and chi
# exactly, as do Spectral p6-hw-auto, Trapezoid n = 4 and Heun n = 8 (Colab probes of
# f673a32, 2026-12-24).  Heun n = 8 at tau = 1.5 (dt above the stability limit, err just
# below 0.1) moves by 1.6e-7 already for a change of E0 by 5e-14.
#
# To keep the chain independent of $WORK, run from a clone on $SCRATCH with
#   export ITE_JULIA_DEPOT=$SCRATCH/julia-depot BACKUP=$SCRATCH/LogGridITE/backup-pending
# (env/instantiate.sh once, then this script) and copy the backup to $WORK afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-print}"
[ "$mode" = print ] || [ "$mode" = submit ] || { echo "usage: $0 [submit]" >&2; exit 2; }

RUNS="${RUNS:-$SCRATCH/LogGridITE/runs}"
V3="${V3:-$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig12-samenode/refs_cache_v3_n16.jls}"
BACKUP="${BACKUP:-$WORK/backup/LogGridITE-runs-jls}"
REF="$RUNS/paper-itensor-L100-P8-ref-c14"
NEW="$REF/refs_cache_v3_n16.jls"

DEPOT="${ITE_JULIA_DEPOT:-$WORK/.julia}"  # as in env/init_modules.sh

fail() { echo "ERROR: $*" >&2; exit 1; }
for path in "$RUNS" "$V3" "$BACKUP" "$DEPOT"; do
    [[ "$path" = /* ]] || fail "RUNS, V3, BACKUP and ITE_JULIA_DEPOT must be absolute paths (got $path)"
done
[ -d "$DEPOT/packages" ] || fail "no Julia packages in $DEPOT (run env/instantiate.sh)"
[ -z "$(git status --porcelain)" ] || fail "checkout is not clean (dirty != 0)"
[ -s "$V3" ] || fail "missing $V3 (restore it from the backup in \$WORK, or set V3=)"
[ ! -e "$BACKUP/$(basename "$REF")" ] || fail "$BACKUP/$(basename "$REF") exists"
for tag in ref-c14 fig1-tau4 fig12-tau4 radau-tau4; do
    [ ! -e "$RUNS/paper-itensor-L100-P8-$tag" ] || fail "$RUNS/paper-itensor-L100-P8-$tag exists"
done
echo "commit $(git rev-parse HEAD), v3 $V3 ($(wc -c < "$V3") bytes)"
echo "depot $DEPOT, backup $BACKUP"

export REPO="$PWD" RUNS ITE_JULIA_DEPOT="$DEPOT" N=100 TAU_MAX=4 P=8 ITE_N_REF=16
echo "export REPO=$REPO RUNS=$RUNS ITE_JULIA_DEPOT=$DEPOT N=$N TAU_MAX=$TAU_MAX P=$P ITE_N_REF=$ITE_N_REF" >&2
CUT_REF=1e-14   # the new reference
CUT_ARMS=1e-12  # E0 of the arms, see the header

# submit <stage> <out> <time> <mem> <dependency or ""> [VAR=value ...]; prints the job id
submit() {
    local stage="$1" out="$2" limit="$3" mem="$4" dep="$5"
    shift 5
    local cmd=(env "ITE_STAGE=$stage" "OUT=$out" "$@" sbatch --parsable "--mem=$mem" "--time=$limit" "--job-name=refv4-$stage")
    [ -z "$dep" ] || cmd+=("--dependency=afterok:$dep" --kill-on-invalid-dep=yes)
    cmd+=(hpc/paper_samenode.sbatch)
    echo "${cmd[*]}" >&2
    if [ "$mode" = submit ]; then "${cmd[@]}"; else echo "<$stage>"; fi
}

arms=(fig1-tau4 fig12-tau4 radau-tau4)
submitted=()
# A failed sbatch must not leave the jobs before it in the queue.
on_error() {
    trap - ERR
    echo "ERROR: submission failed; cancelling: ${submitted[*]:-no jobs}" >&2
    [ "${#submitted[@]}" -eq 0 ] || scancel "${submitted[@]}" || echo "scancel failed, cancel by hand" >&2
    echo "remove before the next attempt: $RUNS/paper-itensor-L100-P8-{ref-c14,fig1-tau4,fig12-tau4,radau-tau4}" >&2
    exit 1
}
if [ "$mode" = submit ]; then
    trap on_error ERR
    mkdir -p logs "$REF"
    for tag in "${arms[@]}"; do
        mkdir -p "$RUNS/paper-itensor-L100-P8-$tag"
        ln -s "$NEW" "$RUNS/paper-itensor-L100-P8-$tag/refs_cache_v3_n16.jls"
    done
fi

ref=$(submit ref "$REF" 06:00:00 16G "" "ITE_CUTOFF_REF=$CUT_REF")
submitted+=("$ref")
if [ "$mode" = submit ]; then
    for tag in "${arms[@]}"; do
        echo "ref_cache=$NEW, job $ref, cutoff_ref $CUT_REF (cutoff_ref $CUT_ARMS in manifest.txt is the DMRG cutoff for E0)" \
            > "$RUNS/paper-itensor-L100-P8-$tag/manifest-ref.txt"
    done
fi
merge=$(submit refmerge "$REF" 01:00:00 32G "$ref" "ITE_CUTOFF_REF=$CUT_REF" \
    "ITE_REF_NEW=$NEW" "ITE_REF_V3=$V3" "ITE_JLS_BACKUP=$BACKUP")
submitted+=("$merge")
fig1=$(submit fig1 "$RUNS/paper-itensor-L100-P8-fig1-tau4" 02:00:00 16G "$merge" "ITE_CUTOFF_REF=$CUT_ARMS")
submitted+=("$fig1")
bench=$(submit bench "$RUNS/paper-itensor-L100-P8-fig12-tau4" 04:00:00 16G "$merge" "ITE_CUTOFF_REF=$CUT_ARMS")
submitted+=("$bench")
radau=$(submit radau "$RUNS/paper-itensor-L100-P8-radau-tau4" 02:00:00 16G "$merge" "ITE_CUTOFF_REF=$CUT_ARMS")
submitted+=("$radau")
echo "ref=$ref refmerge=$merge fig1=$fig1 bench=$bench radau=$radau"
[ "$mode" = submit ] || echo "printed only; run '$0 submit' to submit"
