#!/bin/bash
# Mac side of the agent-driven Colab runner (google-colab-cli): one Colab High-RAM
# CPU session per call, for non-timing probes only (STATUS.md §8).
#
#   hpc/colab_session.sh <tag> <commit> '<remote command>'
#
# 1. git archive <commit> (committed tree only: dirty = 0), colab new --high-mem,
#    upload, unpack in /content/ite, write the commit id to /content/ite/COMMIT.
# 2. hpc/colab_remote.sh setup, then hpc/colab_remote.sh run out/<tag> '<command>'
#    through `colab exec --timeout 0` (no idle limit); output is streamed here.
# 3. Download out/<tag>.tar.gz and unpack it to cluster_results/<tag>/ (no *.jls;
#    the run log to cluster_results/logs/<tag>.log).
# 4. Always, also on failure: colab usage; colab stop -s <tag>; colab sessions.
#
# Long runs, for a Mac that may sleep or lose its network:
#   COLAB_DETACH=1 hpc/colab_session.sh <tag> <commit> '<remote command>'
#   hpc/colab_session.sh collect <tag>
# With COLAB_DETACH=1 setup and command run on the VM on their own (hpc/colab_remote.sh
# detached); the kernel only runs a loop that keeps Colab from reclaiming the VM.  The
# driver asks every COLAB_POLL_S (120) s over ssh whether the command has ended, restarts
# that loop if needed, and keeps a copy of the outputs so far in $COLAB_PARTIAL
# (~/ite-runs/colab)/<tag>.tar.gz.  Then it does steps 3 and 4, also if the command failed.
# `collect` is that part alone, for a driver that was stopped.  The VM releases itself
# COLAB_HOLD_H (1) h after the end of the command; what is not collected by then is lost,
# except for the last copy.
#
# Inside <command>, start julia through scripts/jrun (JRUN_SLOTS sized from the
# measured peak RSS against the VM's memory).  Never uses `colab drivemount`.
set -euo pipefail
mode=run
[ $# -eq 2 ] && [ "$1" = collect ] && { mode=collect; shift; set -- "$1" HEAD ''; }
[ $# -eq 3 ] || { echo "usage: $0 <tag> <commit> '<remote command>' | $0 collect <tag>" >&2; exit 2; }
tag=$1
cmd=$3
cd "$(dirname "$0")/.."
sha=$(git rev-parse --verify "$2^{commit}")
work=$(mktemp -d)
started=0
keep=0                                      # 1 while a detached run is not collected
run_rc=0

finish() {
    rc=$?
    if [ "$started" = 1 ]; then
        echo "== colab usage (after)"
        colab usage || true
        if [ "$keep" = 1 ]; then
            echo "== $tag is not stopped; fetch it with: hpc/colab_session.sh collect $tag"
        else
            colab stop -s "$tag" || true
            pkill -f "colab exec -s $tag " || true
        fi
    fi
    echo "== colab sessions"
    colab sessions || true
    rm -rf "$work"
    exit "$rc"
}
trap finish EXIT

# Long remote commands go through the kernel: colab exec has no idle limit with --timeout 0.
remote() {
    local log="$work/exec_$1.log"
    shift
    cat > "$work/remote.py" << 'EOF'
import os, subprocess
p = subprocess.Popen(["bash", "-c", os.environ["ITE_REMOTE_CMD"]], cwd="/content/ite",
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
print("ITE_REMOTE_EXIT", p.wait(), flush=True)
EOF
    colab exec -s "$tag" --timeout 0 -f "$work/remote.py" --env "ITE_REMOTE_CMD=$*" | tee "$log"
    grep -q '^ITE_REMOTE_EXIT 0$' "$log"
}

# One command on the VM; gives up after COLAB_VM_TIMEOUT (180) s, since a connection can hang.
# It kills the whole process group: colab starts ssh as a child, which would keep the pipe open.
vm() {
    perl -e 'my $t = shift; my $p = fork // die; if (!$p) { setpgrp; exec @ARGV; exit 127 }
        $SIG{$_} = sub { kill "KILL", -$p } for qw(ALRM INT TERM HUP);
        alarm $t; waitpid $p, 0; exit($? & 127 ? 124 : $? >> 8)' \
        "${COLAB_VM_TIMEOUT:-180}" colab ssh -s "$tag" -- "$1" < /dev/null 2> /dev/null
}

vm_state() {                                # exit <rc> | running <1 if the kernel loop is alive> | dead
    vm "cd /content/ite/out || exit 1
        if [ -f $tag.exit ]; then echo exit \$(cat $tag.exit)
        elif pgrep -f '[c]olab_remote.sh detached' > /dev/null; then
            echo running \$(find . -maxdepth 1 -name $tag.alive -mmin -3 | wc -l)
        else echo dead; fi" | tr -d '\r' | grep -E '^(exit|running|dead)' | tail -n 1
}

keepalive() {                               # keep the kernel busy while the job process exists
    cat > "$work/alive.py" << EOF
import pathlib, subprocess, time
while subprocess.run(["pgrep", "-f", "[c]olab_remote.sh detached"], stdout=subprocess.DEVNULL).returncode == 0:
    pathlib.Path("/content/ite/out/$tag.alive").touch()
    time.sleep(30)
EOF
    pkill -f "colab exec -s $tag " || true  # a client that lost its connection does not exit
    nohup colab exec -s "$tag" --timeout 0 -f "$work/alive.py" > "$work/alive.log" 2>&1 < /dev/null &
}

wait_detached() {                           # sets run_rc; the connection may come and go
    local partial="${COLAB_PARTIAL:-$HOME/ite-runs/colab}" list state
    mkdir -p "$partial"
    while :; do
        state=$(vm_state) || state=
        case "$state" in
        exit*) run_rc=${state#exit }; return;;
        dead) echo "== the job process is gone without an exit code" >&2; run_rc=1 keep=0; return;;
        "running 0") keepalive;;
        running*) ;;
        *)
            if list=$(colab sessions 2> /dev/null) && ! grep -qF "[$tag]" <<< "$list"; then
                keep=0 started=0
                echo "== the VM is gone; outputs up to the last copy: $partial/$tag.tar.gz" >&2
                exit 1
            fi;;
        esac
        [ -n "$state" ] && fetch "$work/partial" && mv "$work/partial" "$partial/$tag.tar.gz"
        sleep "${COLAB_POLL_S:-120}"
    done
}

fetch() {                                   # tar exits with 1 if a file grew while it was read
    vm "tar czf - --exclude='*.jls*' -C /content/ite/out/$tag . || [ \$? = 1 ]" > "$1" &&
        [ -s "$1" ] && tar tzf "$1" > /dev/null 2>&1    # not a truncated copy or a message of colab
}

if [ "$mode" = run ]; then
git archive --format=tar.gz -o "$work/ite.tar.gz" "$sha"
echo "== $tag: commit $sha, archive $(du -h "$work/ite.tar.gz" | cut -f1)"
echo "== colab usage (before)"
colab usage
started=1
colab new -s "$tag" --high-mem
colab upload -s "$tag" "$work/ite.tar.gz" /content/ite.tar.gz
colab ssh -s "$tag" -- "mkdir -p /content/ite && tar xzf /content/ite.tar.gz -C /content/ite && echo $sha > /content/ite/COMMIT" < /dev/null
if [ "${COLAB_DETACH:-0}" = 1 ]; then
    vm "cd /content/ite && mkdir -p out && { setsid nohup hpc/colab_remote.sh detached $tag ${COLAB_HOLD_H:-1} $(printf '%q' "$cmd") > out/$tag.log 2>&1 < /dev/null & }"
    keep=1                                  # from here on the VM releases itself
    sleep 5
else
echo "== setup"
remote setup "hpc/colab_remote.sh setup"
echo "== run"
remote run "COLAB_JOB=$tag hpc/colab_remote.sh run out/$tag $(printf '%q' "$cmd")"
colab download -s "$tag" "/content/ite/out/$tag.tar.gz" "$work/out.tar.gz"
fi
else
    started=1 keep=1
fi
if [ "$keep" = 1 ]; then
    echo "== waiting for $tag"
    wait_detached
    vm "tail -n 30 /content/ite/out/$tag.log" || true
    fetch "$work/out.tar.gz" || fetch "$work/out.tar.gz"
fi
mkdir -p "cluster_results/$tag"
tar xzf "$work/out.tar.gz" --exclude='*.jls*' -C "cluster_results/$tag"
# STATUS.md §8 archive rules: the run log holds nothing that is not in the CSVs
# and manifests, so it goes to the gitignored cluster_results/logs/.
mkdir -p cluster_results/logs
[ -f "cluster_results/$tag/log.txt" ] && mv "cluster_results/$tag/log.txt" "cluster_results/logs/$tag.log"
echo "== cluster_results/$tag:"
ls -la "cluster_results/$tag"
keep=0
exit "$run_rc"
