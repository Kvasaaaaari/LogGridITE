#!/bin/bash
# Cluster environment for the Zima2026 reproduction runs.
#
#   source env/init_modules.sh          # source, never execute
#
# Must be sourced inside a login shell (batch jobs use `#!/bin/bash -l`), because
# `module` is a shell function defined by /etc/profile.d, not a binary.
#
# Design notes
# ------------
# * The faculty module tree ships julia/1.13.1; Manifest.toml was generated with
#   1.13.2.  Same minor version, so the resolved package set is identical -- only
#   stdlib patch levels can differ.  Override with JULIA_MODULE=... if you need
#   a different one, or set JULIA_BIN to skip the module system entirely.
# * The depot lives in $WORK: $HOME has a small quota and $SCRATCH is purged.
#   Export ITE_JULIA_DEPOT=<absolute path> for another one, e.g. on $SCRATCH when a
#   node cannot read all of $WORK (2026-12-24: kng-sv-clhead04 had lost OST 20 and
#   with it 1789 of 8483 depot files; kng-sv-clhead02 read them).  Run
#   env/instantiate.sh with it once; sbatch passes the variable on.
# * No MKL.  The campus template init_modules.sh loads Intel MKL because the
#   compiled HPC codes need it; Julia ships its own OpenBLAS and mixing
#   libiomp5 into LD_LIBRARY_PATH causes the classic "OMP Error #15" or silently
#   doubled thread counts.
# * spack is *not* loaded.  Nothing here needs it, and a spack python/gcc in
#   PATH can shadow Julia's build tools.

: "${JULIA_MODULE:=julia/1.13.1}"

module purge
if [ -n "${JULIA_BIN:-}" ]; then
    export PATH="$(dirname "$JULIA_BIN"):$PATH"
    echo "julia: $JULIA_BIN (module system bypassed)"
else
    module load "$JULIA_MODULE"
fi

JULIA_SHARED_DEPOT="${ITE_JULIA_DEPOT:-${WORK:?WORK is not set - is this a cluster login node?}/.julia}"
mkdir -p "$JULIA_SHARED_DEPOT"
# Trailing colon preserves Julia's bundled stdlib depots (share/julia), avoiding
# redundant recompilation of stdlibs like Test and Serialization.
export JULIA_DEPOT_PATH="${JULIA_SHARED_DEPOT}:"

# Precompilation is done explicitly on a compute node (see STATUS.md §8), never
# implicitly when a job starts: on Lustre the first-run cost is minutes and the
# cache is CPU-specific.
export JULIA_PKG_PRECOMPILE_AUTO=0

# Threading is configured per job from $SLURM_CPUS_PER_TASK, not here.
echo "julia: $(command -v julia) [${JULIA_MODULE}]"
echo "depot: $JULIA_DEPOT_PATH"
