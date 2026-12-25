#!/bin/bash
# Remote side of the agent-driven Colab runner; hpc/colab_session.sh calls it on a
# Colab High-RAM CPU VM from the root of a `git archive <sha>` of this repository
# (the driver writes the commit id to ./COMMIT).
#
#   hpc/colab_remote.sh setup
#       Julia 1.13.2 via juliaup, GNU parallel (sem, for scripts/jrun) and GNU time,
#       then Pkg.instantiate and Pkg.precompile; durations go to setup_times.txt.
#   hpc/colab_remote.sh run <out> <command>
#       Runs <command> (bash -c, repository root) with JULIA_NUM_THREADS and
#       OPENBLAS_NUM_THREADS (default 1) and JRUN_SLOTS from the environment; writes
#       <out>/manifest-colab.txt, <out>/log.txt and <out>/time.txt (GNU time -v, peak
#       RSS), then <out>.tar.gz with the contents of <out> minus *.jls.
#   hpc/colab_remote.sh detached <tag> <hold hours> <command>
#       setup and run (into out/<tag>) in one process that needs no connection; the exit
#       code goes to out/<tag>.exit, and after the hold time the VM releases itself (the
#       request of google.colab.runtime.unassign()).
#
# Non-timing runs only: Colab walltimes are not used in reports (STATUS.md §8).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.juliaup/bin:$PATH"

case "${1:-}" in
setup)
    t0=$(date +%s)
    command -v juliaup > /dev/null || curl -fsSL https://install.julialang.org | sh -s -- --yes
    juliaup add 1.13.2
    juliaup default 1.13.2
    if ! command -v sem > /dev/null || [ ! -x /usr/bin/time ]; then
        apt-get -qq update && apt-get -qq install -y parallel time > /dev/null
    fi
    t1=$(date +%s)
    julia --project=. -e 'using Pkg; Pkg.instantiate()'
    t2=$(date +%s)
    julia --project=. -e 'using Pkg; Pkg.precompile()'
    t3=$(date +%s)
    printf 'install_s=%d instantiate_s=%d precompile_s=%d\n' \
        $((t1 - t0)) $((t2 - t1)) $((t3 - t2)) | tee setup_times.txt
    ;;
run)
    out=$2
    shift 2
    mkdir -p "$out"
    export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    {
        echo "platform = colab-highmem"
        echo "host = $(hostname)"
        echo "cpu = $(lscpu | sed -n 's/^Model name: *//p')"
        echo "nproc = $(nproc)"
        echo "mem_total_gib = $(free -g | awk '/^Mem:/{print $2}')"
        echo "job = ${COLAB_JOB:-unset}"
        echo "commit = $(cat COMMIT 2> /dev/null || echo unknown)"
        echo "dirty = 0 (git archive of the commit)"
        echo "julia = $(julia --version)"
        echo "threads = julia ${JULIA_NUM_THREADS}, blas ${OPENBLAS_NUM_THREADS}"
        echo "jrun_slots = ${JRUN_SLOTS:-3} outside the command (a JRUN_SLOTS= inside it wins; see manifest-m7.txt)"
        echo "depot = ${JULIA_DEPOT_PATH:-$HOME/.julia}"
        [ -f setup_times.txt ] && echo "setup = $(cat setup_times.txt)"
        echo "start = $(date -u +%FT%TZ)"
        echo "command = $*"
    } > "$out/manifest-colab.txt"
    rc=0
    /usr/bin/time -v -o "$out/time.txt" bash -c "$*" > "$out/log.txt" 2>&1 || rc=$?
    {
        echo "end = $(date -u +%FT%TZ)"
        echo "exit = $rc"
        echo "max_rss_kib = $(sed -n 's/^\s*Maximum resident set size (kbytes): //p' "$out/time.txt")"
    } >> "$out/manifest-colab.txt"
    tar czf "$out.tar.gz" --exclude='*.jls*' -C "$out" .
    tail -n 20 "$out/log.txt"
    cat "$out/manifest-colab.txt"
    exit "$rc"
    ;;
detached)
    tag=$2 hold=$3 rc=0
    shift 3
    mkdir -p "out/$tag"                     # exists also if setup fails, so that the driver can collect
    { hpc/colab_remote.sh setup && COLAB_JOB=$tag hpc/colab_remote.sh run "out/$tag" "$*"; } || rc=$?
    echo "$rc" > "out/$tag.exit.tmp" && mv "out/$tag.exit.tmp" "out/$tag.exit"
    sleep "$(awk -v h="$hold" 'BEGIN {print int(3600 * h)}')"
    addr=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^TBE_RUNTIME_ADDR=//p')
    curl -sS -X POST "http://$addr/unassign"
    ;;
*)
    echo "usage: $0 setup | run <out> <command> | detached <tag> <hold hours> <command>" >&2
    exit 2
    ;;
esac
