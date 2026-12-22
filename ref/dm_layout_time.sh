#!/bin/bash
# Timed points of ref/dm_layout_probe.jl (interleaved d = 4 against fused d = 16 Hubbard
# density matrix, BUG against two-site linsolve): one julia process at a time.  Run by
# the dmlayout stage of hpc/paper_samenode.sbatch; launcher as in ref/m7_crossover_time.sh
# (plain julia inside a SLURM job, scripts/jrun otherwise).
# usage (repository root): ref/dm_layout_time.sh <jobfile> [reps]
# <jobfile> lines:
#   ref <L> <taumax> <P> <cutoff>                       reference trajectory
#   run <L> <layout> <taumax> <P> <ed|ref> <method>:<n>:<cutoff>
# `ref` in a run line is the reference file of the same L, taumax and P, which an earlier
# line must have made.  Outputs: $DM_OUT/<L>_<layout>_<method>_n<n>_c<cutoff>/ (a point
# whose done file exists is skipped, an incomplete one is removed and rerun), references
# and the cached L = 6 spectrum: $DM_OUT/cache.  A failed point is reported, the remaining
# points still run, and the script then exits 1.
set -uo pipefail
[ -f "${1:-}" ] || { echo "usage: $0 <jobfile> [reps]" >&2; exit 1; }
jobfile="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
cd "$(dirname "$0")/.." || exit 1
reps=${2:-3}
status=0
if [ -n "${SLURM_JOB_ID:-}" ]; then launch=julia; else launch=scripts/jrun; fi
root=${DM_OUT:-outputs/dm_layout}
export DM_CACHE="$root/cache" JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset DM_MACS DM_TLIMIT
mkdir -p "$DM_CACHE"
probe() { "$launch" --project=. ref/dm_layout_probe.jl "$@" < /dev/null; }
while read -r mode L a b c d e; do
  case "$mode" in
    ''|'#'*) continue;;
    ref)                                    # a = taumax, b = P, c = cutoff
      f="$DM_CACHE/ref_L${L}_t${a}_P${b}.jls"
      [ -f "$f" ] && { echo "exists $f"; continue; }
      if probe ref "$L" "$a" "$b" "$c" "$f" > "${f%.jls}.log" 2>&1; then
        echo "done $f"
      else
        echo "FAILED $f"; status=1
      fi;;
    run)                                    # a = layout, b = taumax, c = P, d = ed|ref, e = method:n:cutoff
      IFS=: read -r method n cutoff <<< "$e"
      out="$root/L${L}_${a}_${method}_n${n}_c${cutoff}"
      [ -f "$out/done" ] && { echo "exists $out"; continue; }
      rm -rf "$out"; mkdir -p "$out"
      refspec=$d
      [ "$d" = ref ] && refspec="$DM_CACHE/ref_L${L}_t${b}_P${c}.jls"
      jobs=(); for _ in $(seq "$reps"); do jobs+=("$method:$n:$cutoff"); done
      if DM_WARMUP=1 probe run "$L" "$a" "$b" "$c" "$cutoff" "$out" "$refspec" "${jobs[@]}" > "$out/log.txt" 2>&1; then
        touch "$out/done"; grep -h "^RUN" "$out/log.txt" | tail -1
      else
        echo "FAILED $out"; status=1
      fi;;
    *) echo "unknown line: $mode $L $a $b $c $d $e"; status=1;;
  esac
done < "$jobfile"
exit $status
