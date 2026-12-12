#!/bin/bash
# Populate the Julia depot from Manifest.toml.
#
#   ./env/instantiate.sh
#
# Run on a LOGIN node (needs HTTPS to pkg.julialang.org and the General
# registry) and only when Manifest.toml changed or the depot is new.  It is
# idempotent: with an up-to-date depot it only prints Pkg.status().
#
# Precompilation is deliberately NOT done here -- see STATUS.md §8 (precompile):
# the cache must be built on a compute node or it will be rebuilt on the first
# job anyway.
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck source=env/init_modules.sh
source env/init_modules.sh

julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.status()'
