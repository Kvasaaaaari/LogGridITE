#!/bin/bash
# Timed reps for reports/m7-cost-audit-2026-12-17.md §5: one julia process at a
# time; start it only when nothing else is running on the machine.  The report
# uses kng timings only (one hpc/paper_samenode.sbatch job, stage m7time).
# Launcher: plain julia inside a SLURM job (SLURM_JOB_ID set: the allocation is the
# isolation; a sem semaphore under a shared $HOME would couple jobs across nodes, and
# jrun's --heap-size-hint would change GC behaviour in the timings), scripts/jrun
# otherwise.
# usage (repository root):
#   uv run python ref/m7_crossover_summary.py --time-jobs > <jobfile>
#   ref/m7_crossover_time.sh <jobfile> [reps]
# <jobfile> lines: "<env|-> <model> <horizon> <tier> <method> <n>" (<env> one KEY=VAL,
# e.g. JULIA_NUM_THREADS=4 for a *_mt method); outputs go to
# $M7_OUT/time/<model>_<horizon>_<tier>_<method>[_<env>]/ (skipped if its time_runs.csv
# holds all reps; an incomplete one, e.g. from a timed-out job, is removed and rerun;
# M7_OUT defaults to outputs/m7_crossover, M7_CACHE to $M7_OUT/cache).  A failed point is
# reported, the remaining points still run, and the script then exits 1.
set -uo pipefail
[ -f "${1:-}" ] || { echo "usage: $0 <jobfile> [reps]" >&2; exit 1; }
jobfile="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
cd "$(dirname "$0")/.." || exit 1
reps=${2:-3}
status=0
if [ -n "${SLURM_JOB_ID:-}" ]; then launch=julia; else launch=scripts/jrun; fi
root=${M7_OUT:-outputs/m7_crossover}
cache=${M7_CACHE:-$root/cache}
while read -r env model horizon tier method n; do
  case "$env" in ''|'#'*) continue;; esac
  out=$root/time/${model}_${horizon}_${tier}_${method}
  [ "$env" != "-" ] && out=${out}_$(echo "$env" | tr '=' '_')
  mkdir -p "$out"
  if [ -f "$out/time_runs.csv" ] && [ "$(wc -l < "$out/time_runs.csv")" -ge $((reps + 1)) ]; then
    echo "exists $out"; continue
  fi
  rm -f "$out/time_runs.csv" "$out/time_runs.csv.part"
  if ( export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 M7_CACHE="$cache"
       if [ "$env" != "-" ]; then export "$env"; fi
       "$launch" --project=. ref/m7_crossover.jl time "$model" "$horizon" "$tier" "$out" "$method" "$n" "$reps" < /dev/null > "$out/log.txt" 2>&1 ) \
     && [ -f "$out/time_runs.csv" ]; then
    echo "done $env $model $horizon $tier $method n=$n"
  else
    echo "FAILED $env $model $horizon $tier $method n=$n (see $out/log.txt)" >&2
    status=1
  fi
done < "$jobfile"
exit "$status"
