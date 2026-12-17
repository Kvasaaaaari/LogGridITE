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
# <jobfile> lines: "<env|-> <model> <horizon> <tier> <method> <n>"; outputs go to
# outputs/m7_crossover/time/<model>_<horizon>_<tier>_<method>[_<env>]/ (skipped if present).
[ -f "$1" ] || { echo "usage: $0 <jobfile> [reps]" >&2; exit 1; }
jobfile="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
cd "$(dirname "$0")/.." || exit 1
reps=${2:-3}
if [ -n "${SLURM_JOB_ID:-}" ]; then launch=julia; else launch=scripts/jrun; fi
while read -r env model horizon tier method n; do
  out=outputs/m7_crossover/time/${model}_${horizon}_${tier}_${method}
  [ "$env" != "-" ] && out=${out}_$(echo "$env" | tr '=' '_')
  mkdir -p "$out"
  if [ -s "$out/time_runs.csv" ]; then echo "exists $out"; continue; fi
  ( export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 M7_CACHE=outputs/m7_crossover/cache
    [ "$env" != "-" ] && export "$env"
    "$launch" --project=. ref/m7_crossover.jl time "$model" "$horizon" "$tier" "$out" "$method" "$n" "$reps" < /dev/null > "$out/log.txt" 2>&1 )
  echo "done $env $model $horizon $tier $method n=$n"
done < "$jobfile"
exit 0
