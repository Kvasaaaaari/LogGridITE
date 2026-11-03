#!/usr/bin/env julia
#
# TDVP baseline for the Fig. 1 comparison, run in the separate ITensorTDVP
# environment (ITensorTDVP 0.4.10 + ITensors 0.6.23), because that package
# pins an older ITensors version and cannot coexist with the project's
# ITensors 0.9.32.
#
#   julia --project=/path/to/ITensorTDVP.jl test/fig/compare_tdvp.jl \
#         N tau_max dtau maxdim cutoff out.csv
#
# Uniform imaginary-time steps Δτ (the paper uses Δτ = 0.1), unshifted H,
# with the state normalized after every step (otherwise its norm grows as
# e^{|E0|τ}).  The overlap error is against the exact sparse Krylov reference
# in compare_exact.jl.

using ITensorTDVP
using ITensors
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "compare_exact.jl"))

function heisenberg_mpo(sites)
    N = length(sites)
    os = OpSum()
    for j in 1:(N - 1)
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += 1.0, "Sz", j, "Sz", j + 1
    end
    return MPO(os, sites)
end

# dense vector in the same basis as compare_exact.jl (site 1 most significant)
function mps_to_vector(ψ::MPS)
    s = siteinds(ψ)
    N = length(ψ)
    onehots = [[onehot(s[k] => v) for v in 1:2] for k in 1:N]
    v = zeros(ComplexF64, 2^N)
    for cfg in Iterators.product(ntuple(_ -> 1:2, N)...)
        idx = 1 + sum((cfg[k] - 1) * 2^(N - k) for k in 1:N)
        T = ITensor(1.0 + 0.0im)
        for k in 1:N
            T *= ψ[k] * onehots[k][cfg[k]]
        end
        v[idx] = scalar(T)
    end
    return v
end

mps_energy(ψ::MPS, H::MPO) = real(inner(ψ', H, ψ)) / real(inner(ψ, ψ))

function main()
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 16
    τmax = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 20.0
    Δτ = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.1
    maxdim = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 200
    cutoff = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 1e-10
    outcsv = length(ARGS) >= 6 ? ARGS[6] : joinpath(@__DIR__, "data", "compare_tdvp.csv")

    nsteps = round(Int, τmax / Δτ)
    abs(nsteps * Δτ - τmax) < 1e-10 ||
        error("τmax/Δτ must be an integer; got $τmax/$Δτ")

    println("TDVP baseline (ITensorTDVP ", pkgversion(ITensorTDVP),
            ", ITensors ", pkgversion(ITensors), ")")
    println("N=$N τmax=$τmax Δτ=$Δτ nsteps=$nsteps maxdim=$maxdim cutoff=$cutoff")

    sites = siteinds("S=1/2", N)
    H = heisenberg_mpo(sites)
    Hs = sparse_heisenberg(N)
    v0 = neel_vector(N)
    ψ0 = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    normalize!(ψ0)

    # JIT warmup (not timed)
    tdvp(H, -Δτ / 10, copy(ψ0); time_step = -Δτ / 10, nsteps = 1,
         maxdim = 50, cutoff = 1e-10)
    println("(warmup done)")

    ψ = copy(ψ0)
    τ = 0.0
    ttot = 0.0
    rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
    for k in 1:nsteps
        t = @elapsed ψ = tdvp(
            H, -Δτ, ψ; time_step = -Δτ, nsteps = 1, maxdim, cutoff
        )
        normalize!(ψ)
        τ += Δτ
        ttot += t
        ref = exact_state(Hs, v0, τ)
        err = overlap_error(mps_to_vector(ψ), ref)
        push!(rows, (τ, ttot, maxlinkdim(ψ), mps_energy(ψ, H), err))
        if k % 20 == 0 || k == nsteps
            @printf("  step %4d  τ=%7.3f  t=%8.2fs  χ=%3d  err=%.2e\n",
                    k, τ, ttot, maxlinkdim(ψ), err)
            flush(stdout)
        end
    end

    write_compare_csv(outcsv, rows)
    println("wrote ", outcsv)
end

main()
