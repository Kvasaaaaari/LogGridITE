#!/usr/bin/env julia
#
# Verification of the explicit Heun (predictor-corrector) step for imaginary
# time evolution, and its contrast with the implicit trapezoid step.
#
#   d|psi>/dtau = -(H - E0)|psi>
#
# Tests:
#   A. one step against the dense polynomial R(h) = I - h A + h^2/2 A^2;
#   B. global second-order convergence to exp(-H tau)|psi0>;
#   C. failure on the paper's logarithmic grid once h exceeds 2/lambda_max,
#      while the implicit trapezoid step remains stable.
#
# Usage:
#   julia --project=. test/mps_bench/heun_heisenberg.jl [N] [tau_max] [P] [n]
#
# Defaults: N = 10, tau_max = 10, P = 4, n = 4.  N <= 12 because the dense
# reference uses the full 2^N x 2^N Hamiltonian.

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "..", "src", "heun.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "trapezoid.jl"))
using .Heun
using .Trapezoid

include(joinpath(@__DIR__, "heisenberg_common.jl"))

function normalized_overlap_error(a::MPS, b::MPS)
    va = mps_to_vector(a)
    vb = mps_to_vector(b)
    normalize!(va)
    normalize!(vb)
    return overlap_error(va, vb)
end

function main()
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 10
    tau_max = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 10.0
    P = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 4
    nper = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 4

    N <= 12 || error("dense reference requires N <= 12; got N = $N")

    maxdim = 64
    cutoff = 1e-10

    println("="^84)
    println("Explicit Heun step vs implicit trapezoid for imaginary-time MPS evolution")
    println("Heisenberg chain, open boundary, J = 1")
    println("="^84)
    println("N                    = $N")
    println("ITensors.jl          = ", pkgversion(ITensors))
    println("ITensorMPS.jl        = ", pkgversion(ITensorMPS))
    println("Julia                = ", VERSION)
    println("maxdim / cutoff      = $maxdim / $cutoff")
    println()

    sites = siteinds("S=1/2", N)
    H = heisenberg_mpo(sites)
    Hd = dense_heisenberg(N)
    F = eigen(Symmetric(Hd))
    E0 = F.values[1]
    Emax = F.values[end]
    A = Hd - E0 * I

    @printf("exact spectrum       : E0 = %.12f, Emax = %.12f\n", E0, Emax)
    @printf("shift                : H -> H - E0, lambda_max = %.12f\n", Emax - E0)
    @printf("Heun threshold       : h_crit = 2/lambda_max = %.6f\n\n", 2 / (Emax - E0))

    psi0 = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    psi0v = mps_to_vector(psi0)
    normalize!(psi0v)

    # ------------------------------------------------------------------
    # A. one step vs the dense polynomial
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test A: one Heun step, dtau = 0.1")
    println("-"^84)
    h = 0.1
    R = I - h * A + (h^2 / 2) * A^2
    exact1 = R * psi0v
    exact1 ./= norm(exact1)

    step = heun_step(H, psi0, h; shift = E0, maxdim, cutoff)
    v = mps_to_vector(step.state)
    normalize!(v)
    @printf("norm (unnormalized)  : MPS %.12e, dense %.12e\n", norm(step.state), norm(R * psi0v))
    @printf("overlap error        : %.3e\n", overlap_error(v, exact1))
    @printf("max link dim         : %d\n\n", maxlinkdim(step.state))

    # same step with QN-conserving site indices, checked through the energy
    sq = siteinds("S=1/2", N; conserve_qns = true)
    Hq = heisenberg_mpo(sq)
    psiq = MPS(sq, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    stepq = heun_step(Hq, psiq, h; shift = E0, maxdim, cutoff)
    Eq = mps_energy(stepq.state, Hq)
    Ed = dot(exact1, Hd * exact1) / dot(exact1, exact1)
    @printf("QN run               : E = %.12f, dense = %.12f, |ΔE| = %.1e, χ = %d\n\n",
        Eq, Ed, abs(Eq - Ed), maxlinkdim(stepq.state))

    # ------------------------------------------------------------------
    # B. global second-order convergence on a uniform grid
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test B: convergence to tau = 1, exact exp(-H tau)|psi0>")
    println("-"^84)
    tau = 1.0
    exact = F.vectors * (exp.(-F.values .* tau) .* (F.vectors' * psi0v))
    exact ./= norm(exact)

    errs = Float64[]
    for n in (4, 8, 16, 32)
        h = tau / n
        psi = copy(psi0)
        for _ in 1:n
            psi = heun_step(H, psi, h; shift = E0, maxdim, cutoff).state
        end
        v = mps_to_vector(psi)
        normalize!(v)
        push!(errs, overlap_error(v, exact))
        @printf("n = %3d, h = %.5f, overlap error = %.3e\n", n, h, errs[end])
    end
    @printf("observed order       : ")
    for k in 2:length(errs)
        @printf("%.2f ", log2(errs[k - 1] / errs[k]))
    end
    println("\n")

    # ------------------------------------------------------------------
    # C. logarithmic grid: Heun becomes unstable, trapezoid does not
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test C: paper grid, tau_max = $tau_max, P = $P, n = $nper per panel")
    println("-"^84)
    dts = panel_grid(tau_max, P, nper)
    @printf("step range           : [%.4f, %.4f], h_crit = %.4f\n",
        minimum(dts), maximum(dts), 2 / (Emax - E0))
    kcrit = findfirst(>(2 / (Emax - E0)), dts)
    @printf("first step above h_crit: %s\n",
        isnothing(kcrit) ? "none" : "step $(kcrit) (h = $(round(dts[kcrit]; digits = 4)))")

    println("\nHeun:")
    psi = copy(psi0)
    blew_up = false
    for (k, h) in enumerate(dts)
        psi = heun_step(H, psi, h; shift = E0, maxdim, cutoff).state
        nrm = norm(psi)
        if !isfinite(nrm) || nrm > 1e6
            @printf("  step %2d: h = %.4f, norm = %.3e -> unstable\n", k, h, nrm)
            blew_up = true
            break
        end
        @printf("  step %2d: h = %.4f, norm = %.3e\n", k, h, nrm)
    end

    println("\nTrapezoid:")
    psit = copy(psi0)
    for (k, h) in enumerate(dts)
        psit = trapezoid_step(H, psit, h;
            shift = E0, maxdim, cutoff, nsweeps = 1,
            krylovdim = 10, gmres_maxiter = 1, gmres_tol = 1e-12
        ).state
        @printf("  step %2d: h = %.4f, norm = %.3e\n", k, h, norm(psit))
    end

    println()
    println("="^84)
    println(blew_up ? "RESULT: Heun failed on the logarithmic grid; trapezoid survived." :
                       "RESULT: Heun did not exceed the norm cutoff in this run.")
    println("="^84)
end

main()
