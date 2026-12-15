#!/usr/bin/env julia
#
# Portable steady-state benchmark for comparing local machines on the small
# (L <= 16) workloads of this repository.  Every kernel is warmed up once
# (JIT excluded) and then timed NREP times; min / median / max are printed
# together with a physics output so runs on different machines can be checked
# for equivalence.
#
# Usage (from the repository root):
#   julia --project=. ref/bench_local.jl [nthreads_blas_multi=4] [nrep=5]
#
# Cold-start cost (package load, JIT) is not measured here; time it separately:
#   time julia --project=. -e 'using ImaginaryTimeEvo, ITensors, ITensorMPS'
#   time julia --project=. test/runtests.jl

using ImaginaryTimeEvo
using ITensors, ITensorMPS
using LinearAlgebra
using Printf
using Random
using Statistics

const NT = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 4
const NREP = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 5

function heis_mpo(sites)
    N = length(sites)
    os = OpSum()
    for j in 1:(N - 1)
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += 1.0, "Sz", j, "Sz", j + 1
    end
    return MPO(os, sites)
end
neel(sites) = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:length(sites)])

function timeit(f; nrep = NREP)
    out = f()                       # warmup (JIT)
    ts = Float64[]
    for _ in 1:nrep
        GC.gc()
        t0 = time_ns()
        out = f()
        push!(ts, (time_ns() - t0) / 1e9)
    end
    return ts, out
end

function report(name, ts, extra = "")
    @printf("%-34s min %8.3f  med %8.3f  max %8.3f s   %s\n",
            name, minimum(ts), median(ts), maximum(ts), extra)
    flush(stdout)
end

function run_dmrg(conserve)
    sites = siteinds("S=1/2", 16; conserve_qns = conserve)
    H = heis_mpo(sites)
    ψ0 = neel(sites)
    E, ψ = dmrg(H, ψ0; nsweeps = 6, maxdim = [32, 64, 128, 256, 256, 256],
                cutoff = 1e-12, noise = [1e-6, 1e-7, 1e-8, 0, 0, 0], outputlevel = 0)
    return E, maxlinkdim(ψ)
end

function run_trapezoid(conserve; nsteps = 10, dτ = 0.1)
    sites = siteinds("S=1/2", 16; conserve_qns = conserve)
    H = heis_mpo(sites)
    ψ = neel(sites)
    E0 = -6.911737145574   # L = 16 OBC ground-state energy (shift only)
    for _ in 1:nsteps
        ψ = trapezoid_step(H, ψ, dτ; shift = E0, maxdim = 128, cutoff = 1e-10,
                           nsweeps = 1, krylovdim = 10, gmres_maxiter = 1,
                           gmres_tol = 1e-12).state
    end
    return real(inner(ψ', H, ψ)) / real(inner(ψ, ψ)), maxlinkdim(ψ)
end

function main()
    println("host      : ", gethostname())
    println("cpu       : ", Sys.cpu_info()[1].model, "  (", Sys.CPU_NAME, ")")
    println("julia     : ", VERSION, "   threads = ", Threads.nthreads())
    println("blas      : ", BLAS.get_config().loaded_libs[1].libname)
    println("blas thr  : default = ", BLAS.get_num_threads(), ", multi = ", NT)
    println("ITensors ", pkgversion(ITensors), "  ITensorMPS ", pkgversion(ITensorMPS))
    println("nrep      : ", NREP)
    println()

    Random.seed!(1234)
    n = 2000
    A = randn(n, n); B = randn(n, n); C = similar(A)
    for nt in (1, NT)
        BLAS.set_num_threads(nt)
        ts, _ = timeit(() -> mul!(C, A, B))
        report("dgemm n=$n  blas=$nt", ts,
               @sprintf("%.1f GFLOP/s (best)", 2n^3 / minimum(ts) / 1e9))
    end

    BLAS.set_num_threads(1)
    m = 1000
    S = randn(m, m)
    ts, σ = timeit(() -> svdvals(S))
    report("svdvals n=$m  blas=1", ts, @sprintf("σmax = %.6f", σ[1]))

    for nt in (1, NT), conserve in (false, true)
        BLAS.set_num_threads(nt)
        tag = conserve ? "QN   " : "dense"
        ts, (E, χ) = timeit(() -> run_dmrg(conserve))
        report("dmrg L=16 $tag blas=$nt", ts, @sprintf("E = %.10f  χ = %d", E, χ))
    end

    for nt in (1, NT), conserve in (false, true)
        BLAS.set_num_threads(nt)
        tag = conserve ? "QN   " : "dense"
        ts, (E, χ) = timeit(() -> run_trapezoid(conserve))
        report("trap 10×Δτ=0.1 $tag blas=$nt", ts, @sprintf("E = %.10f  χ = %d", E, χ))
    end
end

main()
