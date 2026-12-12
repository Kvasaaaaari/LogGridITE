#!/usr/bin/env julia
#
# Exact-diagonalization METTS validation on the 1D spin-1/2 antiferromagnetic
# Heisenberg chain (L = 6, OBC, J = 1).
#
# Validates:
#   1. Solver-agnostic `src/metts.jl` with both `TrapezoidPropagator` and
#      `SpectralPropagator(p = 3, collocation = :radau_iia)`.
#   2. Hybrid QN-Z / real-dense-X evolution against exact full-spectrum ED
#      thermal energy E_ED(β) = Tr(H exp(-β H)) / Tr(exp(-β H)).
#   3. Overdispersed multi-chain aggregation (inter-chain SE, Madras-Sokal
#      τ_int, and Gelman split-R̂).
#   4. Mid-chain checkpoint and resume bit-for-bit reproducibility.
#
# Run:
#   julia --project=. test/mps_bench/metts_heisenberg.jl

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf
using Random
using Test

BLAS.set_num_threads(1)
ITensors.NDTensors.Strided.disable_threads()
ITensors.disable_threaded_blocksparse()

include(joinpath(@__DIR__, "..", "..", "src", "grids.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "trapezoid.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "spectral.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "mcmc_stats.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "metts.jl"))
include(joinpath(@__DIR__, "heisenberg_common.jl"))

using .Grids
using .Trapezoid
using .Spectral
using .MCMCStats
using .METTS

function heisenberg_exact_thermal_energy(L::Int, β::Real)
    Hd = dense_heisenberg(L)
    F = eigen(Symmetric(Hd))
    E = F.values
    E0 = E[1]
    w = exp.(-Float64(β) .* (E .- E0))
    return (; E_ed = sum(w .* E) / sum(w), E0, Emax = E[end], Lambda = E[end] - E0)
end

function run_heisenberg_metts_bench(; L::Int = 6, betas = [2.0, 8.0], n_chains::Int = 4, n_steps::Int = 100, burn_in::Int = 12)
    println("=== Heisenberg METTS ED Validation (L = $L, C = $n_chains, steps = $n_steps, burn_in = $burn_in) ===")
    ref0 = heisenberg_exact_thermal_energy(L, betas[1])
    sites_d = siteinds("S=1/2", L; conserve_qns = false)
    sites_q = siteinds("S=1/2", L; conserve_qns = true)
    H_d = heisenberg_mpo(sites_d; shift = ref0.E0)
    H_q = heisenberg_mpo(sites_q; shift = ref0.E0)

    E0_dmrg, ψ_gs = dmrg_ground_state(heisenberg_mpo(sites_q), neel_mps(sites_q); nsweeps = 8, maxdim = [20, 60], cutoff = 1e-12)
    @assert abs(E0_dmrg - ref0.E0) < 1e-10

    # Measure total energy E = E0 + ⟨ψ|H_E0|ψ⟩ on either QN or dense MPS
    prob = METTSProblem(
        H_dense = H_d,
        sites_dense = sites_d,
        H_qn = H_q,
        sites_qn = sites_q,
        E0 = ref0.E0,
        spectral_width = ref0.Lambda,
        measure_fn = ψ -> ref0.E0 + real(inner(ψ', hasqns(ψ) ? H_q : H_d, ψ)),
    )

    props = [
        ("Trapezoid(n=4,sw=1)", TrapezoidPropagator(tau1 = 0.02, n = 4, maxdim = 64, cutoff = 1e-10, nsweeps = 1, krylovdim = 10, gmres_tol = 1e-6)),
        ("RadauIIA(p=3,sw=2)", SpectralPropagator(tau1 = 0.02, p = 3, collocation = :radau_iia, maxdim = 64, cutoff = 1e-10, nsweeps = 2, krylovdim = 10, gmres_tol = 1e-6)),
    ]
    basis = AlternatingXZBasis()

    @testset "Heisenberg L=$L METTS vs ED" begin
        for β in betas
            ref = heisenberg_exact_thermal_energy(L, β)
            for (pname, prop) in props
                chains = Vector{Vector{Float64}}(undef, n_chains)
                for c in 1:n_chains
                    seed_mode = isodd(c) ? :cold_dmrg : :hot_random
                    rng = Xoshiro(2026 + 10007 * c + round(Int, 100 * β))
                    res = run_metts_chain(prob, β, prop, basis; n_steps, rng, seed_mode, ψ_gs)
                    chains[c] = res.observables
                end
                agg = aggregate_chains(chains; burn_in)
                z_score = abs(agg.mean - ref.E_ed) / max(agg.se, 1e-12)
                @printf(
                    "  β=%-4.1f | %-20s | E_METTS = %+.6f ± %.6f (95%% CI) | E_ED = %+.6f | z=%.2f | τ_int=%.2f | R̂=%.3f\n",
                    β, pname, agg.mean, agg.ci95, ref.E_ed, z_score, agg.tau_int_mean, agg.rhat
                )
                @test z_score <= 3.5
                @test agg.rhat < 1.25
            end
        end

        # Checkpoint / resume bit-for-bit reproducibility check
        mktempdir() do dir
            prop = SpectralPropagator(tau1 = 0.05, p = 3, collocation = :radau_iia, maxdim = 32, cutoff = 1e-10, nsweeps = 2)
            full = run_metts_chain(prob, 2.0, prop, basis; n_steps = 10, rng = Xoshiro(999), seed_mode = :hot_random)
            csv_p = joinpath(dir, "chain.csv")
            ckpt_p = joinpath(dir, "chain.jls")
            part1 = run_metts_chain(
                prob, 2.0, prop, basis;
                n_steps = 5, rng = Xoshiro(999), seed_mode = :hot_random,
                csv_path = csv_p, checkpoint_path = ckpt_p, checkpoint_every = 5
            )
            @test part1.steps_done == 5
            part2 = run_metts_chain(
                prob, 2.0, prop, basis;
                n_steps = 10, rng = Xoshiro(1), seed_mode = :hot_random,
                csv_path = csv_p, checkpoint_path = ckpt_p, checkpoint_every = 5
            )
            @test part2.completed
            @test length(part2.observables) == 10
            @test maximum(abs.(part2.observables .- full.observables)) < 1e-12
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_heisenberg_metts_bench()
end
