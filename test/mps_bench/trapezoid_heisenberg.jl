#!/usr/bin/env julia
#
# Benchmark / verification of the implicit trapezoid imaginary-time step
# (Zima et al., arXiv:2606.02930, Eq. (4)) on a small Heisenberg chain.
#
#   H = J sum_{j=1}^{N-1} [ 0.5 S+_j S-_{j+1} + 0.5 S-_j S+_{j+1} + Sz_j Sz_{j+1} ]
#
# The chain is small enough (N = 10 by default, 2^N = 1024) that the exact
# imaginary-time-evolved state can be computed by dense diagonalization, so
# every MPS result is checked for accuracy rather than only timed.
#
# The Hamiltonian has a negative spectrum; as in the paper ("by a shift, we
# assume that the ground state energy is 0"), the step is taken with
# H -> H - E0, which leaves the normalized state unchanged but makes the
# linear system (I + Δτ/2 (H-E0)) well conditioned (all eigenvalues >= 1).
#
# Settings follow the paper (App. B/D): one DMRG-style sweep per step,
# GMRES with a Krylov subspace of size 10 (one Krylov cycle, KrylovKit's
# `maxiter = 1`), discarded-weight cutoff 10^-10 for the Heisenberg chain.
# The linear solve is ITensorMPS's exported `linsolve` (two-site sweep,
# projected right-hand side, KrylovKit GMRES); no solver is reimplemented here.
#
# The same step is also run with QN-conserving site indices and compared with
# the dense run; the results agree to machine precision.
#
# Usage:
#   julia --project=. test/mps_bench/trapezoid_heisenberg.jl [N] [n_per_panel] [tau_max] [P]
#
# Defaults: N = 10, n = 4, tau_max = 10, P = 4.  The panel grid is
# {0, tau_max/2^(P-1), ..., tau_max/2, tau_max} with n uniform steps per
# panel, as in the paper.

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "..", "src", "trapezoid.jl"))
using .Trapezoid

include(joinpath(@__DIR__, "heisenberg_common.jl"))

# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------

function main()
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 10
    nper = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4
    τmax = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 10.0
    P = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 4

    N <= 12 || error(
        "the dense reference requires N <= 12 (2^N x 2^N matrix); got N = $N"
    )

    # paper settings
    maxdim = 64
    cutoff = 1e-10
    nsweeps = 1
    krylovdim = 10
    gmres_maxiter = 1
    gmres_tol = 1e-12

    println("="^84)
    println("Implicit trapezoid step for imaginary-time evolution on an MPS")
    println("Heisenberg chain, open boundary, J = 1")
    println("="^84)
    println("N                    = $N")
    println("ITensors.jl          = ", pkgversion(ITensors))
    println("ITensorMPS.jl        = ", pkgversion(ITensorMPS))
    println("Julia                = ", VERSION)
    println("maxdim / cutoff      = $maxdim / $cutoff")
    println("sweeps / Krylov      = $nsweeps / $krylovdim (maxiter = $gmres_maxiter)")
    println()

    sites = siteinds("S=1/2", N)
    H = heisenberg_mpo(sites)
    Hd = dense_heisenberg(N)

    # exact reference
    F = eigen(Symmetric(Hd))
    E0 = F.values[1]
    Emax = F.values[end]
    @printf("exact spectrum       : E0 = %.12f, Emax = %.12f\n", E0, Emax)
    @printf("shift used           : H -> H - E0   (paper: ground state at 0)\n\n")

    ψ0 = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    ψ0vec = mps_to_vector(ψ0)
    normalize!(ψ0vec)
    @printf("initial state        : Neel, <H> = %.12f\n\n", dot(ψ0vec, Hd * ψ0vec))

    # sanity check: MPO and dense Hamiltonian agree in the same basis
    ψr = random_mps(sites; linkdims = 4)
    normalize!(ψr)
    vr = mps_to_vector(ψr)
    normalize!(vr)
    @printf(
        "MPO/dense check      : |<H>_MPO - <H>_dense| = %.2e\n\n",
        abs(mps_energy(ψr, H) - dot(vr, Hd * vr))
    )

    # ------------------------------------------------------------------
    # Test A: a single step, checked against the dense solution of the
    #         same linear system
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test A: one trapezoid step, Δτ = 0.1")
    println("-"^84)

    Δτ = 0.1
    c = Δτ / 2
    M = (1 - c * E0) * I + c * Hd

    bA = trapezoid_rhs(H, ψ0, Δτ; shift = E0, maxdim, cutoff)
    bAv = mps_to_vector(bA)
    xAe = M \ bAv
    normalize!(xAe)

    for ns in (1, 2)
        res = trapezoid_step(
            H, ψ0, Δτ;
            shift = E0, maxdim, cutoff, nsweeps = ns, krylovdim,
            gmres_maxiter, gmres_tol
        )
        xv = mps_to_vector(res.state)
        res_lin = norm(M * xv - bAv) / norm(bAv)
        @printf(
            "  nsweeps = %d : ||Mx-b||/||b|| = %.2e   overlap error vs dense = %.2e   χ = %d\n",
            ns, res_lin, overlap_error(xv, xAe), maxlinkdim(res.state)
        )
    end
    println()

    # ------------------------------------------------------------------
    # Test A2: the same step with QN-conserving site indices must agree
    #          with the dense run (checked through the energy)
    # ------------------------------------------------------------------
    sq = siteinds("S=1/2", N; conserve_qns = true)
    Hq = heisenberg_mpo(sq)
    ψq0 = MPS(sq, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    resq = trapezoid_step(
        Hq, ψq0, Δτ;
        shift = E0, maxdim, cutoff, nsweeps, krylovdim, gmres_maxiter, gmres_tol
    )
    Eq = mps_energy(resq.state, Hq)
    E_dense = dot(xAe, Hd * xAe) / dot(xAe, xAe)
    @printf(
        "  QN-conserving run : E = %.12f, dense = %.12f, |ΔE| = %.1e, χ = %d\n\n",
        Eq, E_dense, abs(Eq - E_dense), maxlinkdim(resq.state)
    )

    # ------------------------------------------------------------------
    # Test B: time evolution on the paper's panel grid
    # ------------------------------------------------------------------
    dτs = panel_grid(τmax, P, nper)
    println("-"^84)
    println("Test B: evolution to τmax = $τmax on $P panels, $nper steps per panel")
    println("        $(length(dτs)) steps, Δτ in [$(minimum(dτs)), $(maximum(dτs))]")
    println("-"^84)

    # warm up JIT (the first trapezoid call pays compilation)
    trapezoid_step(
        H, ψ0, 1e-3;
        shift = E0, maxdim, cutoff, nsweeps, krylovdim,
        gmres_maxiter, gmres_tol
    )
    println("(JIT warmup done; timings below measure the algorithm only)\n")

    @printf(
        "%-5s %-9s %-8s %-14s %-10s %-13s %-10s %-4s %-7s\n",
        "step", "τ", "Δτ", "E(τ)", "|E-E0|", "overlap err", "lin. res", "χ", "t[s]"
    )
    println("-"^84)

    ψ = copy(ψ0)
    τ = 0.0
    ttot = 0.0
    maxlinres = 0.0

    for (k, dτ) in enumerate(dτs)
        τ += dτ
        t = @elapsed res = trapezoid_step(
            H, ψ, dτ;
            shift = E0, maxdim, cutoff, nsweeps, krylovdim,
            gmres_maxiter, gmres_tol
        )
        ttot += t
        ψ = res.state

        E = mps_energy(ψ, H)
        v = mps_to_vector(ψ)
        bv = mps_to_vector(res.rhs)
        cs = dτ / 2
        Mstep = (1 - cs * E0) * I + cs * Hd
        res_lin = norm(Mstep * v - bv) / norm(bv)
        maxlinres = max(maxlinres, res_lin)
        normalize!(v)
        ref = F.vectors * (exp.(-τ .* F.values) .* (F.vectors' * ψ0vec))
        err = overlap_error(v, ref)

        @printf(
            "%-5d %-9.4f %-8.4f %-14.10f %-10.2e %-13.2e %-10.2e %-4d %-7.3f\n",
            k, τ, dτ, E, abs(E - E0), err, res_lin, maxlinkdim(ψ), t
        )
    end

    println("-"^84)
    @printf("total evolution time = %.2f s, max per-step linear residual = %.1e\n\n",
            ttot, maxlinres)

    # final accuracy
    v = mps_to_vector(ψ)
    normalize!(v)
    ref = F.vectors * (exp.(-τmax .* F.values) .* (F.vectors' * ψ0vec))
    @printf("final overlap error at τmax   = %.3e\n", overlap_error(v, ref))
    @printf("final energy / exact E0       = %.12f / %.12f   (ΔE = %.2e)\n\n",
            mps_energy(ψ, H), E0, abs(mps_energy(ψ, H) - E0))

    # ------------------------------------------------------------------
    # Test C: convergence with the number of steps per panel
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test C: convergence of the final state with n (steps per panel)")
    println("-"^84)
    @printf("%-5s %-8s %-13s %-8s %-10s\n", "n", "steps", "overlap err", "χ", "time [s]")
    println("-"^84)
    refn = F.vectors * (exp.(-τmax .* F.values) .* (F.vectors' * ψ0vec))
    for n in (1, 2, 4, 8)
        dτs_n = panel_grid(τmax, P, n)
        ψn = copy(ψ0)
        tn = @elapsed begin
            for dτ in dτs_n
                ψn = trapezoid_step(
                    H, ψn, dτ;
                    shift = E0, maxdim, cutoff, nsweeps, krylovdim,
                    gmres_maxiter, gmres_tol
                ).state
            end
        end
        vn = mps_to_vector(ψn)
        normalize!(vn)
        @printf(
            "%-5d %-8d %-13.2e %-8d %-10.2f\n",
            n, length(dτs_n), overlap_error(vn, refn), maxlinkdim(ψn), tn
        )
    end

    println("-"^84)
    println("done.")
end

main()
