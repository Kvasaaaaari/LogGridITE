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
# With COLAB_DETACH=1 a lost connection does not stop the VM.  The command runs on in the
# kernel, and the driver asks over ssh every COLAB_POLL_S (120) s whether it has ended, keeps
# a copy of the outputs so far in $COLAB_PARTIAL (~/ite-runs/colab)/<tag>.tar.gz, and then
# does steps 3 and 4 (also if the command failed).  `collect` is that last part alone, for a
# driver that was killed.  The kernel stays busy for COLAB_HOLD_H (6) h after the command,
# so that Colab does not reclaim the VM first; until it is collected it costs compute units.
#
# Inside <command>, start julia through scripts/jrun (JRUN_SLOTS sized from the
# measured peak RSS against the VM's memory).  Never uses `colab drivemount`.
set -euo pipefail
mode=run
[ $# -eq 2 ] && [ "$1" = collect ] && { mode=collect; shift; set -- "$1" HEAD ''; }
[ $# -eq 3 ] || { echo "usage: $0 <tag> <commit> '<remote command>' | $0 collect <tag>" >&2; exit 2; }
tag=$1
cmd=$3
detach=${COLAB_DETACH:-0}
cd "$(dirname "$0")/.."
sha=$(git rev-parse --verify "$2^{commit}")
work=$(mktemp -d)
started=0
keep=0                                      # 1 while a detached run is not collected

finish() {
    rc=$?
    if [ "$started" = 1 ]; then
        echo "== colab usage (after)"
        colab usage || true
        if [ "$keep" = 1 ]; then
            echo "== $tag is NOT stopped; fetch it with: hpc/colab_session.sh collect $tag"
        else
            colab stop -s "$tag" || true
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
import os, subprocess, time
p = subprocess.Popen(["bash", "-c", os.environ["ITE_REMOTE_CMD"]], cwd="/content/ite",
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
print("ITE_REMOTE_EXIT", p.wait(), flush=True)
if os.environ.get("ITE_EXIT_FILE"):
    with open(os.environ["ITE_EXIT_FILE"] + ".tmp", "w") as f:
        f.write(f"{p.returncode}\n")
    os.replace(f.name, os.environ["ITE_EXIT_FILE"])
    time.sleep(3600 * float(os.environ["ITE_HOLD_H"]))
EOF
    if [ "$keep" = 1 ]; then
        nohup colab exec -s "$tag" --timeout 0 -f "$work/remote.py" --env "ITE_REMOTE_CMD=$*" \
            --env "ITE_EXIT_FILE=/content/ite/out/$tag.exit" --env "ITE_HOLD_H=${COLAB_HOLD_H:-6}" \
            > "$log" 2>&1 < /dev/null &
        return
    fi
    colab exec -s "$tag" --timeout 0 -f "$work/remote.py" --env "ITE_REMOTE_CMD=$*" | tee "$log"
    grep -q '^ITE_REMOTE_EXIT 0$' "$log"
}

# one command on the VM; gives up after 3 min, since a connection can hang after a sleep of the Mac
vm() { perl -e 'alarm 180; exec @ARGV' colab ssh -s "$tag" -- "$1" < /dev/null 2> /dev/null; }

# Wait for a detached run; the connection may come and go.  Sets run_rc.
wait_detached() {
    local partial="${COLAB_PARTIAL:-$HOME/ite-runs/colab}" list
    mkdir -p "$partial"
    while :; do
        run_rc=$(vm "cat /content/ite/out/$tag.exit" | tr -d '\r' | grep -E '^[0-9]+$') && return
        if list=$(colab sessions 2> /dev/null) && ! grep -qF "$tag" <<< "$list"; then
            keep=0 started=0
            echo "== $tag is gone; outputs up to the last poll: $partial/$tag.tar.gz" >&2
            exit 1
        fi
        if vm "tar czf - --exclude='*.jls*' -C /content/ite/out/$tag ." > "$work/partial" && [ -s "$work/partial" ]; then
            mv "$work/partial" "$partial/$tag.tar.gz"
        fi
        sleep "${COLAB_POLL_S:-120}"
    done
}

run_rc=0
if [ "$mode" = collect ]; then
    started=1 keep=1
else
git archive --format=tar.gz -o "$work/ite.tar.gz" "$sha"
echo "== $tag: commit $sha, archive $(du -h "$work/ite.tar.gz" | cut -f1)"
echo "== colab usage (before)"
colab usage
started=1
colab new -s "$tag" --high-mem
colab upload -s "$tag" "$work/ite.tar.gz" /content/ite.tar.gz
colab ssh -s "$tag" -- "mkdir -p /content/ite && tar xzf /content/ite.tar.gz -C /content/ite && echo $sha > /content/ite/COMMIT" < /dev/null
echo "== setup"
remote setup "hpc/colab_remote.sh setup"
echo "== run"
[ "$detach" = 1 ] && keep=1
remote run "COLAB_JOB=$tag hpc/colab_remote.sh run out/$tag $(printf '%q' "$cmd")"
fi
[ "$keep" = 1 ] && wait_detached
colab download -s "$tag" "/content/ite/out/$tag.tar.gz" "$work/out.tar.gz"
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
