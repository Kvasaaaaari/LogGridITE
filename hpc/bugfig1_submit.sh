#!/bin/bash
# Submit BUG-FIG1 (agent-bridge thread t-25ce2802) from a clean clone, on a login node;
# it only creates the output directory and a link and calls sbatch.
#
#   hpc/bugfig1_submit.sh            print the checks and the sbatch command, submit nothing
#   hpc/bugfig1_submit.sh submit     submit the array, one task per arm of ARMS
#   ONLY=1 hpc/bugfig1_submit.sh submit   resubmit array task 1 (or a list, 0,2): it
#                                    continues from its checkpoint in OUT
#
# TIME and MEM come from a pilot without reference on Colab (2026-12-26, EPYC 7B12, eight
# processes at once): bugF n = 4 took 100-170 s per step at tau = 20 to 40, one step of
# dt = 64 from the ground state 450 s (chi = 115, expanded 530, augmented 1050); peak RSS
# 2.7 GB, plus about 1 GB for the reference.  That gives roughly 3 h for bugF:4, 5 h for
# bugF:8 and 2 h for bug:4.
#
# Settings: ARMS, TIME, MEM, V4 (reference cache of REF-V4), RUNS, NODES (prefix of the
# node names; th-cl-rome* = EPYC 7352 and 7452, as for the Fig. 1 arms), ITE_JULIA_DEPOT.
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-print}"
[ "$mode" = print ] || [ "$mode" = submit ] || { echo "usage: $0 [submit]" >&2; exit 2; }

ARMS="${ARMS:-bugF:4 bugF:8 bug:4}"
TIME="${TIME:-12:00:00}"
MEM="${MEM:-16G}"
RUNS="${RUNS:-$SCRATCH/LogGridITE/runs}"
V4="${V4:-$RUNS/paper-itensor-L100-P10-ref-c14/refs_cache_v4_n16.jls}"
NODES="${NODES:-th-cl-rome}"
DEPOT="${ITE_JULIA_DEPOT:-$WORK/.julia}"  # as in env/init_modules.sh
OUT="$RUNS/paper-itensor-L100-P16-bugfig1"

fail() { echo "ERROR: $*" >&2; exit 1; }
for path in "$RUNS" "$V4" "$DEPOT"; do
    [[ "$path" = /* ]] || fail "RUNS, V4 and ITE_JULIA_DEPOT must be absolute paths (got $path)"
done
[ -d "$DEPOT/packages" ] || fail "no Julia packages in $DEPOT (run env/instantiate.sh)"
[ -z "$(git status --porcelain)" ] || fail "checkout is not clean (dirty != 0)"
[ -s "$V4" ] || fail "missing $V4 (restore it from the backup in \$WORK, or set V4=)"
read -ra arms <<< "$ARMS"
if [ -n "${ONLY:-}" ]; then
    [ -d "$OUT" ] || fail "$OUT does not exist, nothing to continue"
else
    [ ! -e "$OUT" ] || fail "$OUT exists (ONLY=<task> continues a task in it)"
fi
all_nodes=$(sinfo -h -p cluster -N -o %N | sort -u)
grep -q "^$NODES" <<< "$all_nodes" || fail "no node $NODES* in the partition cluster"
exclude=$(grep -v "^$NODES" <<< "$all_nodes" | paste -sd, - || true)
echo "commit $(git rev-parse HEAD), v4 $V4 ($(wc -c < "$V4") bytes)"
echo "depot $DEPOT, out $OUT, arms ${arms[*]}"

export REPO="$PWD" RUNS OUT ITE_JULIA_DEPOT="$DEPOT" N=100 TAU_MAX=1024 P=16 ITE_N_REF=16
export ITE_STAGE=bugfig1 ITE_BUG_ARMS="$ARMS"
echo "export REPO=$REPO RUNS=$RUNS OUT=$OUT ITE_JULIA_DEPOT=$DEPOT N=$N TAU_MAX=$TAU_MAX P=$P" \
    "ITE_N_REF=$ITE_N_REF ITE_STAGE=$ITE_STAGE ITE_BUG_ARMS='$ITE_BUG_ARMS'" >&2
cmd=(sbatch --parsable "--array=${ONLY:-0-$((${#arms[@]} - 1))}" "--mem=$MEM" "--time=$TIME" --job-name=bug-fig1)
[ -z "$exclude" ] || cmd+=("--exclude=$exclude")
cmd+=(hpc/paper_samenode.sbatch)
echo "${cmd[*]}" >&2
if [ "$mode" = print ]; then
    echo "printed only; run '$0 submit' to submit"
    exit 0
fi
mkdir -p logs "$OUT"
[ -n "${ONLY:-}" ] || ln -s "$V4" "$OUT/refs_cache_v4_n16.jls"
job=$("${cmd[@]}") || { [ -n "${ONLY:-}" ] || rm -r "$OUT"; fail "sbatch failed, nothing submitted"; }
echo "job=$job"
