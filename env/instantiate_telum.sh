#!/bin/bash
# Populate the Julia depot for the isolated Telum environment env/telum
# (TELUM-1; STATUS.md D1), the counterpart of env/instantiate.sh.
#
#   ./env/instantiate_telum.sh
#
# Run on a LOGIN node (needs HTTPS to GitHub for the Telum and LurCGT git
# sources, to the package server and to the General registry), and only when
# env/telum/Manifest.toml changed or the depot is new.  Idempotent.
#
# Pkg.instantiate() skips artifacts marked `lazy = true`, and on x86_64 Linux
# MKL_jll, IntelOpenMP_jll and oneTBB_jll mark theirs lazy; `using Telum` loads
# MKL, so without this step every job would download them at run time (or fail
# on a compute node without network).  The script fetches those three into the
# shared depot ($WORK/.julia) without loading or precompiling any package
# (precompilation runs on a compute node: STATUS.md §8).
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck source=env/init_modules.sh
source env/init_modules.sh

julia --project=env/telum -e '
using Pkg
Pkg.instantiate()
for p in values(Pkg.dependencies())
    p.name in ("MKL_jll", "IntelOpenMP_jll", "oneTBB_jll") || continue
    toml = joinpath(p.source, "Artifacts.toml")
    for (name, meta) in Pkg.Artifacts.select_downloadable_artifacts(toml; include_lazy=true)
        path = Pkg.Artifacts.ensure_artifact_installed(name, meta, toml)
        println("artifact ", p.name, " ", name, " => ", path)
    end
end
Pkg.status()'
