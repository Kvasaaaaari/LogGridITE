#!/bin/bash
# Counts-only pilot of the low-temperature follow-up of ref/dm_layout_probe.jl: a base
# reference, two tighter ones (doubled n, cutoff / 10) that measure its error, and
# trajectories of both steppers against the base reference.  No timing: the processes run
# in parallel.  Choose JRUN_SLOTS (8 processes at most) from the memory: at L = 12 and
# taumax = 2 this is a Colab High-RAM job (STATUS.md §8):
#   hpc/colab_session.sh dm-layout-lowt-colab <commit> \
#     'JRUN_SLOTS=8 ref/dm_lowt_pilot.sh out/dm-layout-lowt-colab/L12'
# usage: ref/dm_lowt_pilot.sh <out> [<L>=12 [<taumax>=2 [<P>=5]]]
# Outputs: <out>/ref_*.log, <out>/refs/*.jls, <out>/refdiff.txt (base against the tighter
# references; <file>.part if one was stopped) and <out>/<arm>/dm_layout_panels.csv.
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <out> [<L> [<taumax> [<P>]]]" >&2; exit 2; }
cd "$(dirname "$0")/.." || exit 1
out=$1 L=${2:-12} t=${3:-2} P=${4:-5} status=0
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DM_TLIMIT="${DM_TLIMIT:-5400}"
export PARALLEL=-u                          # sem shows the output while the job runs
mkdir -p "$out/refs"
probe() { scripts/jrun --project=. ref/dm_layout_probe.jl "$@" < /dev/null; }
ref() {                                     # <cutoff> <n>
  JRUN_HEAP=6G probe ref "$L" "$t" "$P" "$1" "$out/refs/n$2_c$1.jls" "$2" > "$out/ref_n$2_c$1.log" 2>&1
}
arm() {                                     # <name> <layout> <method>:<n>:<cutoff>...
  local name=$1 layout=$2; shift 2
  DM_MACS=1 JRUN_HEAP=3G probe run "$L" "$layout" "$t" "$P" 1e-8 "$out/$name" "$base" "$@" > "$out/$name.log" 2>&1 \
    || echo "FAILED $name"
}
base="$out/refs/n2_c1e-10.jls"
ref 1e-10 2 & basepid=$!
ref 1e-10 4 & ref 1e-11 2 &
if wait "$basepid"; then
  echo "[$(date -u +%T)] base reference done"
  arm spec_a inter spec4:2:1e-8 spec4:4:1e-9 &
  arm spec_b inter spec4:2:1e-9 &
  arm bug_a inter bugE5:4:1e-7 bugE5:8:1e-8 &
  arm bug_b inter bugE4:4:1e-7 bugE4:8:1e-8 bugE6:8:1e-9 &
  arm super super bugE5:4:1e-7 bugE5:8:1e-8 spec4:1:1e-7 &
else
  echo "FAILED base reference"; status=1
fi
wait
for f in n4_c1e-10 n2_c1e-11; do
  g="$out/refs/$f.jls"; [ -f "$g" ] || g="$g.part"
  [ -f "$base" ] && [ -f "$g" ] && { echo "$(basename "$base") $(basename "$g")"; probe refdiff "$base" "$g"; }
done > "$out/refdiff.txt" 2>&1
cat "$out/refdiff.txt"; grep -h "^RUN" "$out"/*.log | cut -c1-200
grep -l "ERROR" "$out"/*.log && status=1
exit $status
