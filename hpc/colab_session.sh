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
# Inside <command>, start julia through scripts/jrun (JRUN_SLOTS sized from the
# measured peak RSS against the VM's memory).  Never uses `colab drivemount`.
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: $0 <tag> <commit> '<remote command>'" >&2; exit 2; }
tag=$1
cmd=$3
cd "$(dirname "$0")/.."
sha=$(git rev-parse --verify "$2^{commit}")
work=$(mktemp -d)
started=0

finish() {
    rc=$?
    if [ "$started" = 1 ]; then
        echo "== colab usage (after)"
        colab usage || true
        colab stop -s "$tag" || true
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
remote run "COLAB_JOB=$tag hpc/colab_remote.sh run out/$tag $(printf '%q' "$cmd")"
colab download -s "$tag" "/content/ite/out/$tag.tar.gz" "$work/out.tar.gz"
mkdir -p "cluster_results/$tag"
tar xzf "$work/out.tar.gz" --exclude='*.jls' -C "cluster_results/$tag"
# STATUS.md §8 archive rules: the run log holds nothing that is not in the CSVs
# and manifests, so it goes to the gitignored cluster_results/logs/.
mkdir -p cluster_results/logs
[ -f "cluster_results/$tag/log.txt" ] && mv "cluster_results/$tag/log.txt" "cluster_results/logs/$tag.log"
echo "== cluster_results/$tag:"
ls -la "cluster_results/$tag"
