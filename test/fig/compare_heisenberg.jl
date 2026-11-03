#!/usr/bin/env julia
#
# Fig. 1-style comparison for the Heisenberg chain at small N (default 16):
#
#   top    : CPU time vs τ
#   inset  : bond dimension χ vs τ
#   bottom : overlap error vs τ, against the exact sparse Krylov reference
#
# Methods: TDVP (separate ITensorTDVP environment), trapezoid n=4,
# spectral p=4 and p=5 (p=6 is omitted at N=16; the stage solve stalls).
# The panel grid is the paper's P-panel grid; TDVP
# uses uniform Δτ=0.1.  The exact reference is exp(-τH)|Neel> from KrylovKit
# on the sparse Hamiltonian (2^N state vector).
#
# The TDVP baseline is run in a subprocess with the ITensorTDVP project,
# because ITensorTDVP 0.4.10 pins ITensors 0.6.23 and cannot coexist with
# the project's ITensors 0.9.32.
#
# Usage:
#   julia --project=. test/fig/compare_heisenberg.jl [N] [tau_max] [P] [outdir]
#
# Defaults: N=16, tau_max=20, P=4, outdir=test/fig/data.  The recorded
# Fig. 1 runs pass P=8 explicitly.

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "..", "src", "trapezoid.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "spectral.jl"))
include(joinpath(@__DIR__, "..", "mps_bench", "heisenberg_common.jl"))
include(joinpath(@__DIR__, "compare_exact.jl"))

using .Trapezoid, .Spectral

function main()
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 16
    τmax = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 20.0
    P = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 4
    outdir = length(ARGS) >= 4 ? ARGS[4] : joinpath(@__DIR__, "data")
    mkpath(outdir)

    maxdim = 200
    cutoff = 1e-10
    nper = 4            # trapezoid steps per panel (paper's n=4)
    Δτ_tdvp = 0.1

    println("="^84)
    println("Fig. 1 comparison, Heisenberg chain N=$N")
    println("="^84)
    println("τmax=$τmax, P=$P panels, panels = ",
            round.([j == 0 ? 0.0 : τmax / 2^(P - j) for j in 0:P], digits = 3))
    println("maxdim=$maxdim, cutoff=$cutoff, trapezoid n=$nper, TDVP Δτ=$Δτ_tdvp")

    sites = siteinds("S=1/2", N)
    H = heisenberg_mpo(sites)
    Hs = sparse_heisenberg(N)
    v0 = neel_vector(N)
    E0 = exact_ground_energy(Hs, v0)
    @printf("exact E0 = %.12f\n", E0)

    ψ0 = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    ψ0vec = mps_to_vector(ψ0)
    normalize!(ψ0vec)

    refs = Dict{Float64, Vector{Float64}}()
    ref(τ) = get!(refs, τ) do
        exact_state(Hs, v0, τ)
    end

    edges = [j == 0 ? 0.0 : τmax / 2^(P - j) for j in 0:P]
    widths = diff(edges)

    # JIT warmup (not timed)
    Trapezoid.trapezoid_step(H, ψ0, 0.1; shift = E0, maxdim = 50, cutoff = 1e-10)
    Spectral.spectral_step(H, ψ0, 0.1; p = 2, shift = E0, maxdim = 50,
                            cutoff = 1e-10, nsweeps = 2, krylovdim = 10)
    println("(warmup done)\n")

    # ------------------------------------------------------------------
    # trapezoid n=4
    # ------------------------------------------------------------------
    println("-"^84)
    println("Trapezoid, n=$nper steps per panel")
    println("-"^84)
    ψ = copy(ψ0)
    τ = 0.0
    ttot = 0.0
    rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
    for h in widths, k in 1:nper
        dt = h / nper
        te = @elapsed begin
            ψ = Trapezoid.trapezoid_step(H, ψ, dt; shift = E0, maxdim, cutoff).state
        end
        τ += dt
        ttot += te
        err = overlap_error(mps_to_vector(ψ), ref(τ))
        push!(rows, (τ, ttot, maxlinkdim(ψ), mps_energy(ψ, H), err))
        @printf("  step %2d τ=%7.4f t=%8.2fs χ=%3d err=%.2e\n",
                length(rows), τ, ttot, maxlinkdim(ψ), err)
        flush(stdout)
    end
    write_compare_csv(joinpath(outdir, "compare_trapezoid.csv"), rows)

    # ------------------------------------------------------------------
    # spectral p = 4, 5 (one solve per panel)
    # ------------------------------------------------------------------
    for p in (4, 5)
        println("-"^84)
        println("Spectral, p=$p (one system per panel)")
        println("-"^84)
        ψ = copy(ψ0)
        τ = 0.0
        ttot = 0.0
        rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
        for h in widths
            te = @elapsed begin
                ψ = Spectral.spectral_step(H, ψ, h; p, shift = E0, maxdim, cutoff,
                                            nsweeps = 10, krylovdim = 30).state
            end
            τ += h
            ttot += te
            err = overlap_error(mps_to_vector(ψ), ref(τ))
            push!(rows, (τ, ttot, maxlinkdim(ψ), mps_energy(ψ, H), err))
            @printf("  panel %d h=%6.3f τ=%7.4f t=%8.2fs χ=%3d err=%.2e\n",
                    length(rows), h, τ, ttot, maxlinkdim(ψ), err)
            flush(stdout)
        end
        write_compare_csv(joinpath(outdir, "compare_spectral_p$(p).csv"), rows)
    end

    # ------------------------------------------------------------------
    # spectral p=4 with tight truncation: shows the truncation floor
    # ------------------------------------------------------------------
    println("-"^84)
    println("Spectral, p=4, cutoff=1e-14, maxdim=400 (tight truncation)")
    println("-"^84)
    ψ = copy(ψ0)
    τ = 0.0
    ttot = 0.0
    rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
    for h in widths
        te = @elapsed begin
            ψ = Spectral.spectral_step(H, ψ, h; p = 4, shift = E0,
                                        maxdim = 400, cutoff = 1e-14,
                                        nsweeps = 10, krylovdim = 30).state
        end
        τ += h
        ttot += te
        err = overlap_error(mps_to_vector(ψ), ref(τ))
        push!(rows, (τ, ttot, maxlinkdim(ψ), mps_energy(ψ, H), err))
        @printf("  panel %d h=%6.3f τ=%7.4f t=%8.2fs χ=%3d err=%.2e\n",
                length(rows), h, τ, ttot, maxlinkdim(ψ), err)
        flush(stdout)
    end
    write_compare_csv(joinpath(outdir, "compare_spectral_p4_tight.csv"), rows)

    # ------------------------------------------------------------------
    # TDVP subprocess (separate ITensorTDVP environment)
    # ------------------------------------------------------------------
    println("-"^84)
    println("TDVP baseline (ITensorTDVP environment)")
    println("-"^84)
    tdvp_project = get(
        ENV,
        "ITENSORTDVP_PROJECT",
        joinpath(homedir(), "Documents", "code_projects", "ITensor_libs", "ITensorTDVP.jl"),
    )
    tdvp_script = joinpath(@__DIR__, "compare_tdvp.jl")
    tdvp_csv = joinpath(outdir, "compare_tdvp.csv")
    tdvp_reuse = false
    if isfile(tdvp_csv) && filesize(tdvp_csv) > 0
        lines = readlines(tdvp_csv)
        if length(lines) >= 2
            try
                tdvp_reuse = isapprox(
                    parse(Float64, split(lines[end], ",")[1]), τmax; atol = 1e-8
                )
            catch
                tdvp_reuse = false
            end
        end
    end
    if tdvp_reuse
        println("reusing existing ", tdvp_csv)
    elseif isfile(joinpath(tdvp_project, "Project.toml"))
        cmd = `julia --project=$tdvp_project $tdvp_script $N $τmax $Δτ_tdvp $maxdim $cutoff $tdvp_csv`
        println("running: ", cmd)
        try
            run(cmd)
        catch e
            @warn "TDVP subprocess failed; the plot will omit that curve" exception = e
        end
    else
        @warn "ITensorTDVP project not found at $tdvp_project; skipping TDVP. " *
              "Set ITENSORTDVP_PROJECT to override."
    end

    # ------------------------------------------------------------------
    # plot
    # ------------------------------------------------------------------
    println("-"^84)
    println("Plot")
    println("-"^84)
    py = joinpath(@__DIR__, "..", "..", ".venv", "bin", "python")
    plot_script = joinpath(@__DIR__, "plot_compare.py")
    if isfile(py)
        run(`$py $plot_script $outdir $N $τmax`)
    else
        @warn "Python venv not found at $py; run test/fig/plot_compare.py manually."
    end

    println("\ndone. Data in $outdir")
end

main()
