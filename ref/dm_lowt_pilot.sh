#!/bin/bash
# Counts-only pilot of the low-temperature follow-up of ref/dm_layout_probe.jl: both
# steppers at L = 6 against ED, or at L = 12 against a reference made here.  For the error
# of that reference it also makes three others (cutoff x 10, cutoff / 10, doubled n); these
# stop after REF_TLIMIT s and keep their finished panels.  No timing: the processes run in
# parallel.  Choose JRUN_SLOTS from the memory (L = 12, taumax = 2: about 5 GiB each, more
# for the tightest reference), a Colab High-RAM job (STATUS.md §8):
#   COLAB_DETACH=1 hpc/colab_session.sh dm-layout-lowt-colab <commit> 'export JRUN_SLOTS=7
#     ref/dm_lowt_pilot.sh out/dm-layout-lowt-colab/L12 12 2 5 &
#     ref/dm_lowt_pilot.sh out/dm-layout-lowt-colab/L6 6 4 6 & wait'
# usage: ref/dm_lowt_pilot.sh <out> <L> <taumax> <P>
# Outputs: <out>/<arm>/dm_layout_panels.csv and <out>/<arm>.log; with a reference also
# <out>/ref_*.log, <out>/refs/*.jls and <out>/refdiff.txt.
set -uo pipefail
[ $# -eq 4 ] || { echo "usage: $0 <out> <L> <taumax> <P>" >&2; exit 2; }
cd "$(dirname "$0")/.." || exit 1
out=$1 L=$2 t=$3 P=$4 status=0
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DM_CACHE="${DM_CACHE:-$out/refs}"
export PARALLEL=-u                          # sem shows the output while the job runs
mkdir -p "$out/refs"
probe() { scripts/jrun --project=. ref/dm_layout_probe.jl "$@" < /dev/null; }
ref() {                                     # <cutoff> <n>
  JRUN_HEAP=6G probe ref "$L" "$t" "$P" "$1" "$out/refs/n$2_c$1.jls" "$2" > "$out/ref_n$2_c$1.log" 2>&1
}
arm() {                                     # <name> <layout> <method>:<n>:<cutoff>...
  local name=$1 layout=$2; shift 2
  DM_MACS=1 DM_TLIMIT="${DM_TLIMIT:-5400}" JRUN_HEAP=3G \
    probe run "$L" "$layout" "$t" "$P" 1e-8 "$out/$name" "$base" "$@" > "$out/$name.log" 2>&1
}
if [ "$L" -le 6 ]; then
  base=ed
  arm spec_a inter spec4:1:1e-7 spec4:2:1e-7 spec4:1:1e-8 spec4:2:1e-8 &
  arm spec_b inter spec4:2:1e-9 spec4:4:1e-9 &
  arm bug_a inter bugE4:2:1e-6 bugE4:4:1e-7 bugE5:4:1e-7 bugE5:8:1e-8 &
  arm bug_b inter bugE4:8:1e-8 bugE6:8:1e-9 &
  arm super_bug super bugE4:4:1e-7 bugE5:4:1e-7 bugE5:8:1e-8 &
  arm super_spec super spec4:1:1e-7 spec4:2:1e-8 &
else
  base="$out/refs/n2_c1e-10.jls"
  ref 1e-10 2 & basepid=$!
  for x in "1e-9 2" "1e-10 4" "1e-11 2"; do DM_TLIMIT="${REF_TLIMIT:-9000}" ref $x & done
  if wait "$basepid" && [ -f "$base" ]; then
    echo "[$(date -u +%T)] L = $L: base reference done"
    arm spec_a inter spec4:2:1e-8 spec4:4:1e-9 &
    arm spec_b inter spec4:2:1e-9 &
    arm bug_a inter bugE5:4:1e-7 bugE5:8:1e-8 &
    arm bug_b inter bugE4:4:1e-7 bugE4:8:1e-8 bugE6:8:1e-9 &
    arm super super bugE5:4:1e-7 bugE5:8:1e-8 spec4:1:1e-7 &
  else
    echo "FAILED base reference"; status=1
  fi
fi
wait
if [ -f "$base" ]; then
  for f in n2_c1e-9 n4_c1e-10 n2_c1e-11; do
    g="$out/refs/$f.jls"; [ -f "$g" ] || g="$g.part"
    [ -f "$g" ] && { echo "$(basename "$base") $(basename "$g")"; probe refdiff "$base" "$g"; }
  done > "$out/refdiff.txt" 2>&1
  cat "$out/refdiff.txt"
fi
grep -h "^RUN" "$out"/*.log | cut -c1-200
grep -l "ERROR" "$out"/*.log && status=1
exit $status
