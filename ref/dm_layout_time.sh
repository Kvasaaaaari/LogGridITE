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
# line must have made.  Outputs: $DM_OUT/L<L>_<layout>_t<taumax>_P<P>_U<U>_<method>_n<n>_c<cutoff>/
# (skipped if its done file records at least [reps] reps, otherwise removed and rerun),
# references and the cached L = 6 spectrum: $DM_OUT/cache.  Job 18848086 used shorter names
# without taumax, P and U.  A resumed run can land on another node: dm_layout_summary.py
# refuses to tabulate points from different hosts.  A failed point is reported, the
# remaining points still run, and the script then exits 1.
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
U=${DM_U:-4}
refs=""                                     # lines "L taumax P file", latest reference first
probe() { "$launch" --project=. ref/dm_layout_probe.jl "$@" < /dev/null; }
while read -r mode L a b c d e || [ -n "$mode" ]; do
  case "$mode" in
    ''|'#'*) continue;;
    ref)                                    # a = taumax, b = P, c = cutoff
      f="$DM_CACHE/ref_L${L}_t${a}_P${b}_U${U}_c${c}.jls"
      refs="$L $a $b $f"$'\n'"$refs"
      [ -f "$f" ] && { echo "exists $f"; continue; }
      if probe ref "$L" "$a" "$b" "$c" "$f" > "${f%.jls}.log" 2>&1; then
        echo "done $f"
      else
        echo "FAILED $f"; status=1
      fi;;
    run)                                    # a = layout, b = taumax, c = P, d = ed|ref, e = method:n:cutoff
      IFS=: read -r method n cutoff <<< "$e"
      out="$root/L${L}_${a}_t${b}_P${c}_U${U}_${method}_n${n}_c${cutoff}"
      [ -f "$out/done" ] && [ "$(cat "$out/done")" -ge "$reps" ] && { echo "exists $out"; continue; }
      rm -rf "$out"; mkdir -p "$out"
      refspec=$d
      [ "$d" = ref ] && refspec=$(awk -v k="$L $b $c " 'index($0, k) == 1 {print substr($0, length(k) + 1); exit}' <<< "$refs")
      [ -n "$refspec" ] || { echo "FAILED $out: no ref line for L=$L taumax=$b P=$c above it"; status=1; continue; }
      jobs=(); for _ in $(seq "$reps"); do jobs+=("$method:$n:$cutoff"); done
      if DM_WARMUP=1 probe run "$L" "$a" "$b" "$c" "$cutoff" "$out" "$refspec" "${jobs[@]}" > "$out/log.txt" 2>&1; then
        echo "$reps" > "$out/done"; grep -h "^RUN" "$out/log.txt" | tail -1
      else
        echo "FAILED $out"; status=1
      fi;;
    *) echo "unknown line: $mode $L $a $b $c $d $e"; status=1;;
  esac
done < "$jobfile"
exit $status
