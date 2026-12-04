#!/usr/bin/env julia
#
# Benchmark / verification of the spectral (Gauss-Legendre collocation) step
# for imaginary-time evolution, the higher-order variant of the trapezoid
# step, on a small Heisenberg chain.
#
# Reference: Zima et al., arXiv:2606.02930, Method section ("implicit,
# A-stable, and spectrally accurate Gauss-Legendre collocation ... a single
# linear system for the Legendre coefficients on each panel").
#
# The reconstruction used here is the coefficient formulation:
#
#   (V ⊗ I + (h/2) S ⊗ (H - shift I)) c = 1 ⊗ |psi_a>
#   |psi_b> = |psi_a> + h shift |c_0> - h H |c_0>
#
# with V[i,m] = P_{m-1}(x_i), S[i,m] = ∫_{-1}^{x_i} P_{m-1}, and the stage
# index as an extra MPS site.  The linear system is solved with
# ITensorMPS.linsolve (the same solver as the trapezoid step); no solver is
# reimplemented.
#
# Uses the shared helpers in heisenberg_common.jl.
#
# Usage:
#   julia --project=. test/mps_bench/spectral_heisenberg.jl [N] [tau_max] [P]
#
# Defaults: N = 10, tau_max = 10, P = 4.

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "..", "src", "trapezoid.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "spectral.jl"))
include(joinpath(@__DIR__, "heisenberg_common.jl"))

using .Trapezoid, .Spectral

# run one method over the panel widths; returns the final state and per-panel rows
function run_evolution(method, H, ψ0, widths; p = 4, shift = 0.0, maxdim = 200,
                       cutoff = 1e-10, nsweeps = 10, krylovdim = 30, nper = 4)
    ψ = copy(ψ0)
    τ = 0.0
    rows = NamedTuple[]
    ttot = 0.0
    for h in widths
        if method === :trapezoid
            t = @elapsed begin
                for _ in 1:nper
                    ψ = Trapezoid.trapezoid_step(
                        H, ψ, h / nper; shift, maxdim, cutoff, nsweeps = 1
                    ).state
                end
            end
        else
            t = @elapsed begin
                ψ = Spectral.spectral_step(
                    H, ψ, h; p, shift, maxdim, cutoff, nsweeps, krylovdim
                ).state
            end
        end
        τ += h
        ttot += t
        push!(rows, (; τ, h, chi = maxlinkdim(ψ), E = mps_energy(ψ, H), t))
    end
    return ψ, rows, ttot
end

function main()
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 10
    τmax = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 10.0
    P = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 4

    N <= 12 || error("the dense reference requires N <= 12; got N = $N")

    maxdim = 200
    cutoff = 1e-10       # paper's Heisenberg discarded weight
    nsweeps = 4
    krylovdim = 20

    println("="^84)
    println("Spectral (Gauss-Legendre collocation) step for imaginary time")
    println("Heisenberg chain, open boundary, J = 1")
    println("="^84)
    println("N                    = $N")
    println("ITensors.jl          = ", pkgversion(ITensors))
    println("ITensorMPS.jl        = ", pkgversion(ITensorMPS))
    println("Julia                = ", VERSION)
    println("maxdim / cutoff      = $maxdim / $cutoff")
    println("spectral solver      = nsweeps $nsweeps, krylovdim $krylovdim")
    println()

    sites = siteinds("S=1/2", N)
    H = heisenberg_mpo(sites)
    Hd = dense_heisenberg(N)
    F = eigen(Symmetric(Hd))
    E0 = F.values[1]
    @printf("exact spectrum       : E0 = %.12f, Emax = %.12f\n", E0, F.values[end])
    @printf("shift used           : H -> H - E0\n\n")

    ψ0 = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    ψ0vec = mps_to_vector(ψ0)
    normalize!(ψ0vec)
    @printf("initial state        : Neel, <H> = %.12f\n\n", real(dot(ψ0vec, Hd * ψ0vec)))

    edges = [j == 0 ? 0.0 : τmax / 2^(P - j) for j in 0:P]
    widths = diff(edges)
    println("panel grid           : ", round.(edges, digits = 4))
    println("panel widths         : ", round.(widths, digits = 4), "\n")

    # ------------------------------------------------------------------
    # Test A: p = 1 must reduce to the implicit midpoint / trapezoid step
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test A: p = 1 versus the trapezoid step (one panel, h = $(widths[1]))")
    println("-"^84)
    h1 = widths[1]
    # cutoff = 0 / large maxdim here: this is an algebra check, not a
    # production truncation setting
    r1 = Spectral.spectral_step(
        H, ψ0, h1; p = 1, shift = E0, maxdim = 400, cutoff = 0.0,
        nsweeps, krylovdim
    )
    t1 = Trapezoid.trapezoid_step(
        H, ψ0, h1; shift = E0, maxdim = 400, cutoff = 0.0, nsweeps = 2
    )
    v1 = mps_to_vector(r1.state); v1 ./= norm(v1)
    vt = mps_to_vector(t1.state); vt ./= norm(vt)
    @printf("  p=1 vs trapezoid: |state difference| = %.2e\n\n", norm(v1 - vt))

    # ------------------------------------------------------------------
    # Test B: one panel versus the dense coefficient system
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test B: one panel p = 4 versus the dense coefficient solve")
    println("-"^84)
    pcheck = 4
    rule = spectral_rule(pcheck)
    c = h1 / 2
    A = rule.V - c * E0 * rule.S
    B = c * rule.S
    Md = kron(A, Matrix(I, 2^N, 2^N)) + kron(B, Hd)
    rhs = reduce(vcat, [ψ0vec for _ in 1:pcheck])
    cd = Md \ rhs
    c0d = cd[1:2^N]
    ψd = mps_to_vector(ψ0) - h1 * (Hd * c0d) + h1 * E0 * c0d
    rb = Spectral.spectral_step(
        H, ψ0, h1; p = pcheck, shift = E0, maxdim = 400, cutoff = 0.0,
        nsweeps, krylovdim
    )
    vb = mps_to_vector(rb.state); vb ./= norm(vb)
    @printf(
        "  |MPS - dense coefficient solve| = %.2e, χ = %d\n\n",
        norm(vb - ψd / norm(ψd)), maxlinkdim(rb.state)
    )

    # ------------------------------------------------------------------
    # Test B2: QN-conserving spectral_step (p = 4) vs dense run
    # ------------------------------------------------------------------
    sq = siteinds("S=1/2", N; conserve_qns = true)
    Hq = heisenberg_mpo(sq)
    ψq0 = neel_mps(sq)
    rq = Spectral.spectral_step(
        Hq, ψq0, h1; p = pcheck, shift = E0, maxdim = 400, cutoff = 0.0,
        nsweeps, krylovdim
    )
    Eq = mps_energy(rq.state, Hq)
    Ed = mps_energy(rb.state, H)
    vq = mps_to_vector(MPS([dense(T) for T in rq.state])); vq ./= norm(vq)
    @printf(
        "  QN-conserving run : |ΔE| = %.2e, overlap vs dense = %.2e, χ_stage = %d, χ_state = %d\n\n",
        abs(Eq - Ed), overlap_error(vq, vb), rq.info.maxlinkdim, rq.info.state_maxlinkdim
    )

    # ------------------------------------------------------------------
    # Test B3: Hairer-Wanner :hw endpoint, return_stage, and diagnostics
    # ------------------------------------------------------------------
    r1_hw = Spectral.spectral_step(
        H, ψ0, h1; p = 1, shift = E0, maxdim = 400, cutoff = 0.0,
        nsweeps, krylovdim, endpoint = :hw
    )
    v1_hw = mps_to_vector(r1_hw.state); v1_hw ./= norm(v1_hw)
    r4_hw = Spectral.spectral_step(
        H, ψ0, h1; p = pcheck, shift = E0, maxdim = 400, cutoff = 0.0,
        nsweeps, krylovdim, endpoint = :hw
    )
    v4_hw = mps_to_vector(r4_hw.state); v4_hw ./= norm(v4_hw)
    rq_hw = Spectral.spectral_step(
        Hq, ψq0, h1; p = pcheck, shift = E0, maxdim = 400, cutoff = 0.0,
        nsweeps, krylovdim, endpoint = :hw, return_stage = true
    )
    vqh = mps_to_vector(MPS([dense(T) for T in rq_hw.state])); vqh ./= norm(vqh)
    rq_mod = Spectral.spectral_step(
        Hq, ψq0, h1; p = pcheck, shift = E0, maxdim = 400, cutoff = 0.0,
        nsweeps, krylovdim, endpoint = :modal
    )
    ψ_x1 = Spectral.eval_stage_mps(rq_hw.stage.Ψ, rq_hw.stage.t, 1.0; maxdim = 400, cutoff = 0.0)
    mnorms = Spectral.stage_mode_norms(rq_hw.stage.Ψ, rq_hw.stage.t)
    mnorms_ref = Float64[norm(Spectral._coefficient(rq_hw.stage.Ψ, rq_hw.stage.t, m)) for m in 1:pcheck]
    rres = Spectral.stage_rel_residual(rq_hw.stage.M, rq_hw.stage.Ψ, rq_hw.stage.rhs)
    _, ψ_gs_q = dmrg(Hq, ψq0; nsweeps = 8, maxdim = [20, 50, 100], cutoff = 1e-13, outputlevel = 0)
    r_gs_hw = Spectral.spectral_step(
        Hq, ψ_gs_q, 16.0; p = pcheck, shift = E0, maxdim = 200, cutoff = 1e-10,
        nsweeps = 2, krylovdim = 10, endpoint = :hw, normalize_state = true
    )
    gs_hw_err = overlap_error(r_gs_hw.state, ψ_gs_q)
    @assert norm(v1_hw - v1) < 1e-10
    @assert norm(v4_hw - vb) < 1e-10
    @assert norm(vqh - vb) < 1e-10
    @assert overlap_error(ψ_x1, rq_mod.state) < 1e-12
    @assert norm(mnorms - mnorms_ref) < 1e-13
    @assert isfinite(rres) && rres < 1e-7
    @assert isfinite(gs_hw_err) && gs_hw_err < 1e-7
    @printf(
        "  Test B3 (:hw/diag): p=1 Δ=%.2e, p=4 Δ=%.2e, QN Δ=%.2e, x=1 Δ=%.2e, norm Δ=%.2e, res=%.2e, gs_err=%.2e\n\n",
        norm(v1_hw - v1), norm(v4_hw - vb), norm(vqh - vb),
        overlap_error(ψ_x1, rq_mod.state), norm(mnorms - mnorms_ref), rres, gs_hw_err
    )

    # JIT warmup (not timed): the first calls of both steppers pay
    # compilation, which would otherwise dominate the timings below.
    Spectral.spectral_step(H, ψ0, 0.1; p = 2, shift = E0, maxdim = 50,
                           cutoff = 1e-10, nsweeps = 2, krylovdim = 10)
    Trapezoid.trapezoid_step(H, ψ0, 0.1; shift = E0, maxdim = 50, cutoff = 1e-10)
    println("(JIT warmup done; timings below measure the algorithms only)\n")

    # ------------------------------------------------------------------
    # Test C: full evolution on the panel grid
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test C: evolution to τmax = $τmax on $P panels")
    println("-"^84)
    ref = F.vectors * (exp.(-τmax .* F.values) .* (F.vectors' * ψ0vec))
    ref ./= norm(ref)

    methods = [
        ("trapezoid n=4", :trapezoid, 4),
        ("spectral p=2", :spectral, 2),
        ("spectral p=4", :spectral, 4),
        ("spectral p=6", :spectral, 6),
        ("spectral p=8", :spectral, 8),
    ]
    @printf(
        "%-15s %-13s %-14s %-5s %-8s\n",
        "method", "overlap err", "E", "χ", "time [s]"
    )
    println("-"^84)
    for (name, method, p) in methods
        ψ, rows, t = run_evolution(
            method, H, ψ0, widths;
            p, shift = E0, maxdim, cutoff, nsweeps, krylovdim, nper = 4
        )
        v = mps_to_vector(ψ); v ./= norm(v)
        err = overlap_error(v, ref)
        @printf(
            "%-15s %-13.2e %-14.10f %-5d %-8.2f\n",
            name, err, mps_energy(ψ, H), maxlinkdim(ψ), t
        )
    end
    println()

    # ------------------------------------------------------------------
    # Test D: tighter truncation exposes the higher-order convergence
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test D: spectral with cutoff = 1e-14, maxdim = 400")
    println("-"^84)
    @printf("%-15s %-13s %-5s %-8s\n", "method", "overlap err", "χ", "time [s]")
    println("-"^84)
    for p in (2, 4, 6, 8)
        ψ, _, t = run_evolution(
            :spectral, H, ψ0, widths;
            p, shift = E0, maxdim = 400, cutoff = 1e-14,
            nsweeps = 6, krylovdim = 25
        )
        v = mps_to_vector(ψ); v ./= norm(v)
        @printf(
            "%-15s %-13.2e %-5d %-8.2f\n",
            "spectral p=$p", overlap_error(v, ref), maxlinkdim(ψ), t
        )
    end
    println()

    # ------------------------------------------------------------------
    # Test E: panel-by-panel table for spectral p = 4 (paper cutoff)
    # ------------------------------------------------------------------
    println("-"^84)
    println("Test E: spectral p = 4, panel by panel (cutoff = $cutoff)")
    println("-"^84)
    @printf(
        "%-4s %-9s %-8s %-14s %-13s %-5s %-8s\n",
        "panel", "τ", "h", "E", "overlap err", "χ", "time [s]"
    )
    println("-"^84)
    ψe = copy(ψ0)
    τe = 0.0
    for (k, h) in enumerate(widths)
        te = @elapsed r = Spectral.spectral_step(
            H, ψe, h; p = 4, shift = E0, maxdim, cutoff, nsweeps, krylovdim
        )
        ψe = r.state
        τe += h
        ve = mps_to_vector(ψe); ve ./= norm(ve)
        refe = F.vectors * (exp.(-τe .* F.values) .* (F.vectors' * ψ0vec))
        @printf(
            "%-4d %-9.4f %-8.4f %-14.10f %-13.2e %-5d %-8.2f\n",
            k, τe, h, mps_energy(ψe, H), overlap_error(ve, refe),
            maxlinkdim(ψe), te
        )
    end
    println()

    println("-"^84)
    println("done.")
end

main()
