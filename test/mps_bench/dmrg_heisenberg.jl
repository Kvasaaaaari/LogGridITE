#!/usr/bin/env julia
#
# Heisenberg model DMRG benchmark  (spin-1/2, open boundary)
#
#   H = sum_{j=1}^{N-1} [ 0.5 S+_j S-_{j+1} + 0.5 S-_j S+_{j+1} + Sz_j Sz_{j+1} ]
#
# N defaults to 8. Because 2^8 = 256, the exact ground-state energy is computed
# by dense diagonalization, so every DMRG result below is checked for accuracy
# rather than merely timed.
#
# Usage:  julia --project=. test/mps_bench/dmrg_heisenberg.jl [N]

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

# ---------------------------------------------------------------- exact result
function exact_gs_energy(N::Int)
    Sz = [0.5 0.0; 0.0 -0.5]
    Sp = [0.0 1.0; 0.0 0.0]
    Sm = [0.0 0.0; 1.0 0.0]
    Id = Matrix{Float64}(I, 2, 2)

    op_at(op, k) = reduce(kron, [i == k ? op : Id for i in 1:N])

    H = zeros(2^N, 2^N)
    for j in 1:(N-1)
        H .+= 0.5 .* (op_at(Sp, j) * op_at(Sm, j + 1))
        H .+= 0.5 .* (op_at(Sm, j) * op_at(Sp, j + 1))
        H .+= op_at(Sz, j) * op_at(Sz, j + 1)
    end
    return eigmin(Symmetric(H))
end

# ------------------------------------------------------------------- DMRG run
function heisenberg_mpo(sites)
    N = length(sites)
    os = OpSum()
    for j in 1:(N-1)
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += 1.0, "Sz", j, "Sz", j + 1
    end
    return MPO(os, sites)
end

function run_dmrg(H, sites, maxdims::Vector{Int}, nsweeps::Int)
    N = length(sites)
    state = [isodd(j) ? "Up" : "Dn" for j in 1:N]
    psi0 = MPS(sites, state)

    sweeps = Sweeps(nsweeps)
    maxdim!(sweeps, maxdims...)
    cutoff!(sweeps, 1e-12)
    noise!(sweeps, 1e-6, 1e-8, 0.0)

    t = @elapsed begin
        energy, psi = dmrg(H, psi0, sweeps; outputlevel=0)
    end
    return energy, t, maxlinkdim(psi)
end

# ----------------------------------------------------------------------- main
function main()
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 8

    println("="^72)
    println("Heisenberg DMRG benchmark (Julia / ITensorMPS)")
    println("="^72)
    println("sites N          = $N   (spin-1/2, open boundary)")
    println("ITensors.jl      = ", pkgversion(ITensors))
    println("ITensorMPS.jl    = ", pkgversion(ITensorMPS))
    println("Julia            = ", VERSION)
    println("threads          = ", Threads.nthreads())
    println()

    # exact reference
    t_exact = @elapsed E_exact = exact_gs_energy(N)
    @printf("exact ground state energy (dense diag of %d x %d): %.12f   [%.3f s]\n\n",
            2^N, 2^N, E_exact, t_exact)

    sites = siteinds("S=1/2", N)
    H = heisenberg_mpo(sites)

    # Warm up: the first DMRG call pays Julia's JIT compilation cost (~10 s),
    # which would otherwise dominate the first row of the table. The schedule
    # deliberately matches the first timed case so nothing recompiles later.
    run_dmrg(H, sites, [10, 10, 10, 10, 10], 5)
    println("(JIT warmup done; timings below measure the algorithm only)\n")

    # benchmark: increasing bond dimension, fixed number of sweeps
    cases = [
        ("maxdim=10",  [10, 10, 10, 10, 10],        5),
        ("maxdim=20",  [10, 20, 20, 20, 20],        5),
        ("maxdim=50",  [10, 20, 50, 50, 50],        5),
        ("maxdim=100", [10, 20, 50, 100, 100],      5),
        ("converged",  [10, 20, 50, 100, 200, 200], 6),
    ]

    @printf("%-12s %-18s %-12s %-10s %-8s\n",
            "case", "E_DMRG", "|E-E_exact|", "time [s]", "maxdim")
    println("-"^72)

    for (name, maxdims, nsweeps) in cases
        E, t, md = run_dmrg(H, sites, maxdims, nsweeps)
        @printf("%-12s %-18.12f %-12.3e %-10.3f %-8d\n",
                name, E, abs(E - E_exact), t, md)
    end
    println("-"^72)
    println("done.")
end

main()
