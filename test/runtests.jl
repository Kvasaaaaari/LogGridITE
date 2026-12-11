#!/usr/bin/env julia
#
# Executable verification suite for imaginary_time_evo.
# Enforces numerical accuracy against dense ED, QN-conserving parity,
# convergence orders, stability bounds, and typed argument validation across
# all production steppers in src/.
#
# Run: julia --project=. test/runtests.jl

using Test
using ITensors, ITensorMPS
using LinearAlgebra

include(joinpath(@__DIR__, "..", "src", "trapezoid.jl"))
include(joinpath(@__DIR__, "..", "src", "heun.jl"))
include(joinpath(@__DIR__, "..", "src", "spectral.jl"))
using .Trapezoid
using .Heun
using .Spectral

include(joinpath(@__DIR__, "mps_bench", "heisenberg_common.jl"))

@testset "imaginary_time_evo suite" begin
    L = 6
    sites = siteinds("S=1/2", L)
    H = heisenberg_mpo(sites)
    Hd = dense_heisenberg(L)
    F = eigen(Symmetric(Hd))
    E0 = F.values[1]
    Emax = F.values[end]
    Λ = Emax - E0
    H_s = heisenberg_mpo(sites; shift = E0)

    ψ0 = neel_mps(sites)
    ψ0v = mps_to_vector(ψ0)
    normalize!(ψ0v)

    sq = siteinds("S=1/2", L; conserve_qns = true)
    Hq = heisenberg_mpo(sq)
    Hq_s = heisenberg_mpo(sq; shift = E0)
    ψq0 = neel_mps(sq)

    @testset "Heisenberg helpers & MPO shift" begin
        @test isapprox(Emax, heisenberg_emax(L); atol = 1e-12)
        @test maxlinkdim(H_s) <= 5
        @test maxlinkdim(Hq_s) <= 5
        @test isapprox(mps_energy(ψ0, H), real(dot(ψ0v, Hd * ψ0v)); atol = 1e-12)
        @test isapprox(mps_energy(ψ0, H_s), mps_energy(ψ0, H) - E0; atol = 1e-12)
        @test isapprox(mps_energy(ψq0, Hq_s), mps_energy(ψ0, H_s); atol = 1e-12)
        dts = panel_grid(10.0, 4, 4)
        @test length(dts) == 16
        @test isapprox(sum(dts), 10.0; atol = 1e-12)
        @test overlap_error(ψ0, ψ0; metric = :fidelity_sq) == 0.0
        @test overlap_error(ψ0, ψ0; metric = :paper) == 0.0
        @test_throws ArgumentError overlap_error(ψ0, ψ0; metric = :invalid)
    end

    @testset "Trapezoid stepper" begin
        Δτ = 0.1
        c = Δτ / 2
        A = Hd - E0 * I
        exact1 = (I + c * A) \ ((I - c * A) * ψ0v)
        exact1 ./= norm(exact1)
        E_exact1 = real(dot(exact1, Hd * exact1))

        # Single step vs dense ED (explicit shift & pre-shifted H_s)
        res = trapezoid_step(H, ψ0, Δτ; shift = E0, maxdim = 64, cutoff = 1e-14, nsweeps = 2)
        v = mps_to_vector(res.state)
        @test overlap_error(v, exact1) < 1e-6

        res_sh = trapezoid_step(H_s, ψ0, Δτ; shift = 0.0, maxdim = 64, cutoff = 1e-14, nsweeps = 2, spectral_width = Λ)
        @test overlap_error(mps_to_vector(res_sh.state), exact1) < 1e-6

        # QN parity
        resq = trapezoid_step(Hq_s, ψq0, Δτ; shift = 0.0, maxdim = 64, cutoff = 1e-12, nsweeps = 2, spectral_width = Λ)
        @test hasqns(resq.state)
        @test abs(mps_energy(resq.state, Hq) - E_exact1) < 1e-8

        # Normalization & init_guess options
        res_n = trapezoid_step(H_s, ψ0, Δτ; maxdim = 64, cutoff = 1e-12, normalize_state = true, init_guess = :state)
        @test isapprox(norm(res_n.state), 1.0; atol = 1e-12)

        # Second-order convergence O(Δτ^2)
        τ = 0.4
        exact_τ = F.vectors * (exp.(-(F.values .- E0) .* τ) .* (F.vectors' * ψ0v))
        exact_τ ./= norm(exact_τ)
        errs = Float64[]
        for n in (2, 4, 8)
            ψ = copy(ψ0)
            for _ in 1:n
                ψ = trapezoid_step(H_s, ψ, τ / n; maxdim = 64, cutoff = 1e-13, nsweeps = 2, normalize_state = true).state
            end
            push!(errs, overlap_error(mps_to_vector(ψ), exact_τ))
        end
        order = log2(errs[2] / errs[3])
        @test 1.85 <= order <= 2.15

        # Input validation (including Inf/NaN finiteness guards)
        @test_throws ArgumentError trapezoid_step(H, ψ0, 0.0)
        @test_throws ArgumentError trapezoid_step(H, ψ0, -0.1)
        @test_throws ArgumentError trapezoid_step(H, ψ0, Inf)
        @test_throws ArgumentError trapezoid_step(H, ψ0, NaN)
        @test_throws ArgumentError trapezoid_step(H, ψ0, 0.1; shift = Inf)
        @test_throws ArgumentError trapezoid_step(H, ψ0, 0.1; gmres_tol = NaN)
        @test_throws ArgumentError trapezoid_step(Hq, ψ0, 0.1)
        @test_throws ArgumentError trapezoid_step(H, ψ0, 0.1; init_guess = :bogus)
        @test_throws ArgumentError trapezoid_step(H, ψ0, 0.1; add_alg = "bogus")
        @test_throws ArgumentError trapezoid_step(H, ψ0, 0.1; alg = "bogus")
        @test_throws ArgumentError trapezoid_step(H, ψ0, 0.1; nsweeps = 0)
    end

    @testset "Heun explicit stepper" begin
        h = 0.1
        A = Hd - E0 * I
        exact1 = (I - h * A + 0.5 * h^2 * A^2) * ψ0v
        exact1 ./= norm(exact1)
        E_exact1 = real(dot(exact1, Hd * exact1))

        res = heun_step(H, ψ0, h; shift = E0, maxdim = 64, cutoff = 1e-14)
        @test overlap_error(mps_to_vector(res.state), exact1) < 1e-7

        resq = heun_step(Hq_s, ψq0, h; shift = 0.0, maxdim = 64, cutoff = 1e-12)
        @test hasqns(resq.state)
        @test abs(mps_energy(resq.state, Hq) - E_exact1) < 1e-10

        res_n = heun_step(H_s, ψ0, h; maxdim = 64, cutoff = 1e-12, normalize_state = true)
        @test isapprox(norm(res_n.state), 1.0; atol = 1e-12)

        # Conditional stability: blows up above h_crit = 2 / Λ
        h_crit = 2.0 / Λ
        ψ_bad = copy(ψ0)
        for _ in 1:6
            ψ_bad = heun_step(H_s, ψ_bad, 1.8 * h_crit; maxdim = 64, cutoff = 1e-10).state
        end
        @test norm(ψ_bad) > 10.0

        # Input validation (including Inf/NaN finiteness guards)
        @test_throws ArgumentError heun_step(H, ψ0, -0.1)
        @test_throws ArgumentError heun_step(H, ψ0, Inf)
        @test_throws ArgumentError heun_step(H, ψ0, NaN)
        @test_throws ArgumentError heun_step(H, ψ0, 0.1; shift = NaN)
        @test_throws ArgumentError heun_step(Hq, ψ0, 0.1)
        @test_throws ArgumentError heun_step(H, ψ0, 0.1; add_alg = "bogus")
        @test_throws ArgumentError heun_step(H, ψ0, 0.1; alg = "bogus")
    end

    @testset "Spectral Gauss-Legendre stepper" begin
        # Quadrature exactness up to degree 2p - 1
        for p in (1, 2, 4, 6)
            x, w = gauss_legendre(p)
            @test length(x) == p
            @test isapprox(sum(w), 2.0; atol = 1e-13)
            deg = 2p - 2
            @test isapprox(sum(w .* (x .^ deg)), 2.0 / (deg + 1); atol = 1e-12)
        end

        h = 0.2
        A = Hd - E0 * I
        exact_h = F.vectors * (exp.(-(F.values .- E0) .* h) .* (F.vectors' * ψ0v))
        exact_h ./= norm(exact_h)

        # p = 1 exact equivalence with Trapezoid (dense and QN)
        r_trap = trapezoid_step(H_s, ψ0, h; maxdim = 64, cutoff = 1e-14, nsweeps = 3)
        r_sp1 = spectral_step(H_s, ψ0, h; p = 1, maxdim = 64, cutoff = 1e-14, nsweeps = 3)
        @test overlap_error(mps_to_vector(r_trap.state), mps_to_vector(r_sp1.state)) < 1e-6

        r_trap_q = trapezoid_step(Hq_s, ψq0, h; maxdim = 64, cutoff = 1e-14, nsweeps = 3)
        r_sp1_q = spectral_step(Hq_s, ψq0, h; p = 1, maxdim = 64, cutoff = 1e-14, nsweeps = 3)
        @test hasqns(r_sp1_q.state)
        @test abs(mps_energy(r_trap_q.state, Hq) - mps_energy(r_sp1_q.state, Hq)) < 1e-8

        # High-order convergence: p=4 beats p=2 beats p=1
        e1 = overlap_error(mps_to_vector(r_sp1.state), exact_h)
        r_sp2 = spectral_step(H_s, ψ0, h; p = 2, maxdim = 64, cutoff = 1e-14, nsweeps = 4)
        e2 = overlap_error(mps_to_vector(r_sp2.state), exact_h)
        r_sp4 = spectral_step(H_s, ψ0, h; p = 4, maxdim = 64, cutoff = 1e-14, nsweeps = 4, return_stage = true)
        e4 = overlap_error(mps_to_vector(r_sp4.state), exact_h)
        @test e4 < e2 < e1
        @test e4 < 1e-6

        # QN parity for p = 4 (disproves stale "dense-only" docs)
        r_sp4_q = spectral_step(Hq_s, ψq0, h; p = 4, maxdim = 64, cutoff = 1e-14, nsweeps = 4, endpoint = :hw_auto, spectral_width = Λ)
        @test hasqns(r_sp4_q.state)
        @test abs(mps_energy(r_sp4_q.state, Hq) - mps_energy(r_sp4.state, H)) < 1e-7

        # Endpoints & Schur solver parity
        r_hw = spectral_step(H_s, ψ0, h; p = 4, maxdim = 64, cutoff = 1e-14, nsweeps = 4, endpoint = :hw)
        @test overlap_error(mps_to_vector(r_hw.state), exact_h) < 1e-6
        r_schur = spectral_step(H_s, ψ0, h; p = 4, maxdim = 64, cutoff = 1e-14, nsweeps = 4, solver = :schur)
        @test overlap_error(mps_to_vector(r_schur.state), exact_h) < 1e-6

        # Stage diagnostics
        @test haskey(r_sp4, :stage)
        @test length(stage_mode_norms(r_sp4.stage.Ψ, r_sp4.stage.t)) == 4
        @test stage_rel_residual(r_sp4.stage.M, r_sp4.stage.Ψ, r_sp4.stage.rhs) < 1e-6
        ψ_mid = eval_stage_mps(r_sp4.stage.Ψ, r_sp4.stage.t, 0.0; maxdim = 64, cutoff = 1e-12)
        @test norm(ψ_mid) > 0

        # Input validation (including Inf/NaN finiteness guards)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.0)
        @test_throws ArgumentError spectral_step(H, ψ0, Inf)
        @test_throws ArgumentError spectral_step(H, ψ0, NaN)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.2; shift = Inf)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.2; gmres_tol = Inf)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.2; p = 0)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.2; p = 1, endpoint = :modal)
        @test_throws ArgumentError spectral_step(Hq, ψ0, 0.2; p = 2)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.2; endpoint = :bogus)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.2; solver = :bogus)
        @test_throws ArgumentError spectral_step(H, ψ0, 0.2; collocation = :bogus)
        @test_throws ArgumentError spectral_rule(4; collocation = :bogus)
    end

    @testset "Spectral Radau IIA collocation" begin
        # Modified Golub-Welsch nodes, quadrature exactness (degree 2p - 2), and rank-1 S_leg identity
        for p in (1, 2, 3, 4, 6)
            x, w = gauss_radau_iia(p)
            @test length(x) == p
            @test isapprox(x[end], 1.0; atol = 1e-14)
            @test isapprox(sum(w), 2.0; atol = 1e-13)
            if p >= 2
                deg = 2p - 2
                @test isapprox(sum(w .* (x .^ deg)), 2.0 / (deg + 1); atol = 1e-12)
            end
            gl = spectral_rule(p; collocation = :gauss_legendre)
            ra = spectral_rule(p; collocation = :radau_iia)
            expected = copy(gl.S_leg)
            expected[p, p] += 1.0 / (2p - 1)
            @test maximum(abs.(ra.S_leg .- expected)) < 1e-14
        end

        h = 0.25
        A = Hd - E0 * I
        exact_h = F.vectors * (exp.(-(F.values .- E0) .* h) .* (F.vectors' * ψ0v))
        exact_h ./= norm(exact_h)

        # p = 1 Radau IIA (:modal default) equals Backward Euler (I + h H_s)^{-1}
        v_be = (I + h * A) \ ψ0v
        v_be ./= norm(v_be)
        r_ra1 = spectral_step(H_s, ψ0, h; p = 1, collocation = :radau_iia,
                              maxdim = 64, cutoff = 1e-14, nsweeps = 4, spectral_width = Λ)
        @test r_ra1.info.collocation === :radau_iia
        @test r_ra1.info.endpoint === :modal
        @test overlap_error(mps_to_vector(r_ra1.state), v_be) < 1e-6

        # Stiffly accurate modal == quadrature exact parity (cutoff = 0.0) and high-order scaling
        r_ra2 = spectral_step(H_s, ψ0, h; p = 2, collocation = :radau_iia,
                              maxdim = 64, cutoff = 1e-14, nsweeps = 4, spectral_width = Λ)
        r_ra4 = spectral_step(H_s, ψ0, h; p = 4, collocation = :radau_iia,
                              maxdim = 64, cutoff = 0.0, nsweeps = 5, spectral_width = Λ,
                              return_stage = true)
        r_ra4_quad = spectral_step(H_s, ψ0, h; p = 4, collocation = :radau_iia, endpoint = :quadrature,
                                   maxdim = 64, cutoff = 0.0, nsweeps = 5, spectral_width = Λ)
        @test overlap_error(mps_to_vector(r_ra4.state), mps_to_vector(r_ra4_quad.state)) < 1e-10
        @test overlap_error(mps_to_vector(r_ra4.state), exact_h) <
              overlap_error(mps_to_vector(r_ra2.state), exact_h) <
              overlap_error(mps_to_vector(r_ra1.state), exact_h)
        @test overlap_error(mps_to_vector(r_ra4.state), exact_h) < 1e-6
        @test r_ra4.info.stage_rank == linkdim(r_ra4.stage.Ψ, 1)

        # QN parity & Schur parity for Radau IIA
        r_ra4_q = spectral_step(Hq_s, ψq0, h; p = 4, collocation = :radau_iia,
                                maxdim = 64, cutoff = 1e-14, nsweeps = 4, spectral_width = Λ)
        @test hasqns(r_ra4_q.state)
        @test abs(mps_energy(r_ra4_q.state, Hq) - mps_energy(r_ra4.state, H)) < 1e-7
        r_ra4_schur = spectral_step(H_s, ψ0, h; p = 4, collocation = :radau_iia, solver = :schur,
                                    maxdim = 64, cutoff = 1e-14, nsweeps = 4, spectral_width = Λ)
        @test overlap_error(mps_to_vector(r_ra4_schur.state), exact_h) < 1e-6

        # Step-halving global order 2p - 1 = 3 for p = 2
        τ = 0.4
        exact_τ = F.vectors * (exp.(-(F.values .- E0) .* τ) .* (F.vectors' * ψ0v))
        exact_τ ./= norm(exact_τ)
        errs_ra2 = Float64[]
        for n in (1, 2, 4)
            ψ = copy(ψ0)
            for _ in 1:n
                ψ = spectral_step(H_s, ψ, τ / n; p = 2, collocation = :radau_iia,
                                  maxdim = 64, cutoff = 1e-14, nsweeps = 4,
                                  spectral_width = Λ, normalize_state = true).state
            end
            push!(errs_ra2, overlap_error(mps_to_vector(ψ), exact_τ))
        end
        ord_ra2 = log2(errs_ra2[2] / errs_ra2[3])
        @test 2.75 <= ord_ra2 <= 3.25

        # Reject Gauss-Legendre-only endpoints under :radau_iia
        @test_throws ArgumentError spectral_step(H_s, ψ0, h; p = 4, collocation = :radau_iia, endpoint = :hw)
        @test_throws ArgumentError spectral_step(H_s, ψ0, h; p = 4, collocation = :radau_iia, endpoint = :hw_auto)
        @test_throws ArgumentError spectral_step(H_s, ψ0, h; p = 4, collocation = :radau_iia, endpoint = :auto)
    end
end
