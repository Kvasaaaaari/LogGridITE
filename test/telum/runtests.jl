# Telum runtime tests (TELUM-1 Phase 0, M4 gate T1-T3).
#
#   julia --project=env/telum test/telum/runtests.jl
#
# Runs in the isolated environment `env/telum` (STATUS.md D1); the root test
# suite does not include this directory.  Takes a few minutes, mostly Telum
# compilation.

using Test
using LinearAlgebra
using Random
using Telum

const SUPPORT = joinpath(@__DIR__, "support")
include(joinpath(SUPPORT, "dense.jl"))
include(joinpath(SUPPORT, "mpo.jl"))
include(joinpath(SUPPORT, "dmrg.jl"))
include(joinpath(SUPPORT, "vi_shim.jl"))

# L = 8 Heisenberg ground state energy (ED; same reference as test/mps_bench).
const HEIS8_E0 = -3.374932598688

# Shared fixture: SU(2) Heisenberg L = 8 ground state from the dimer state.
const HEIS8 = let
    H = heisenberg_mpo_su2(8)
    ψ = dimer_mps(H)
    E, log = dmrg2!(ψ, H; nsweeps=8, cutoff=1e-14)
    (; H, ψ, E, log)
end

@testset "Telum runtime (env/telum)" begin
    include("test_primitives.jl")
    include("test_models.jl")
    include("test_local_linsolve.jl")
end
