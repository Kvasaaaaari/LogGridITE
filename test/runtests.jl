#!/usr/bin/env julia
#
# Executable verification suite for LogGridITE.
# Enforces numerical accuracy against dense ED, QN-conserving parity,
# convergence orders, stability bounds, and typed argument validation across
# all production steppers in src/.
#
# Run: julia --project=. test/runtests.jl

using Test
using ImaginaryTimeEvo
using ITensors, ITensorMPS
using LinearAlgebra
using Random
using Statistics

include(joinpath(@__DIR__, "mps_bench", "heisenberg_common.jl"))
include(joinpath(@__DIR__, "mps_bench", "anderson_common.jl"))

module _AndersonProbeDriverTest
    include(joinpath(@__DIR__, "..", "scripts", "run_anderson_metts.jl"))
end

module _ProbeZXArmsTest
    include(joinpath(@__DIR__, "..", "ref", "probe_zx_arms.jl"))
end

@testset "LogGridITE suite" begin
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

    @testset "Solver diagnostics (R-26)" begin
        # ψ1: an entangled state, so the stiff step below has a non-trivial solve
        ψ1 = trapezoid_step(H_s, ψ0, 0.2; maxdim = 64, cutoff = 1e-12).state
        ψ1v = mps_to_vector(ψ1)
        for (Δτ, kd) in ((0.2, 10), (4.0, 2))
            kw = (; maxdim = 64, cutoff = 1e-12, nsweeps = 2, krylovdim = kd, spectral_width = Λ)
            r0 = trapezoid_step(H_s, ψ1, Δτ; kw...)
            r1 = trapezoid_step(H_s, ψ1, Δτ; kw..., diagnostics = true)
            @test norm(r1.state - r0.state) == 0.0          # numerics unchanged
            @test !haskey(r0.info, :diag)
            d = r1.info.diag
            lg = d.log
            @test d.summary.n_local == 2 * 2 * (L - 1)       # 2 sweeps x (forward + backward)
            @test all(lg.m_K .<= kd)
            @test all(lg.nsite .== 2)
            @test lg.sweep == repeat([1, 2]; inner = 2 * (L - 1))
            @test d.summary.nmatvec == sum(lg.ncalls)
            @test d.summary.numops == sum(lg.numops)
            # KrylovKit's numops omits the scalar-type probe call and the restarts
            # (one cycle here), so ncalls = numops + 1 and m_K = numops - 2
            # (see src/solver_diagnostics.jl)
            @test lg.ncalls == lg.numops .+ max.(lg.numiter, 1)
            @test all((lg.numiter .== 0) .| (lg.m_K .== lg.numops .- 2))
            # global residual vs dense (exact here: maxdim exceeds the full rank)
            c = Δτ / 2
            A = I + c * (Hd - E0 * I)
            dense_res = norm(A * mps_to_vector(r1.state) - mps_to_vector(r1.rhs)) / norm(mps_to_vector(r1.rhs))
            @test abs(d.global_rel_residual - dense_res) <= 1e-7 + 1e-3 * dense_res
            @test d.t_rhs >= 0 && d.t_linsolve >= d.summary.t_matvec
        end
        # silent Krylov cap: krylovdim = 2 on the stiff step must hit the ceiling
        r_cap = trapezoid_step(H_s, ψ1, 4.0; maxdim = 64, cutoff = 1e-12, krylovdim = 2, spectral_width = Λ, diagnostics = true)
        @test r_cap.info.diag.summary.frac_at_ceiling > 0
        @test r_cap.info.diag.summary.mK_max == 2
        # with restarts (R-34): KrylovKit does not count the operator application of
        # each restart, so m_K = numops + numiter - 3 and the ceiling is krylovdim * maxiter
        r_cap2 = trapezoid_step(
            H_s, ψ1, 4.0; maxdim = 64, cutoff = 1e-12, krylovdim = 2, gmres_maxiter = 2,
            gmres_tol = 1e-14, spectral_width = Λ, diagnostics = true
        )
        lg2, S2 = r_cap2.info.diag.log, r_cap2.info.diag.summary
        @test lg2.maxiter == 2
        @test any(.!lg2.converged .& (lg2.numiter .== 2))
        @test lg2.ncalls == lg2.numops .+ max.(lg2.numiter, 1)
        @test all((lg2.numiter .== 0) .| (lg2.m_K .== lg2.numops .+ lg2.numiter .- 3))
        @test all(lg2.m_K .<= 2 * 2)
        @test S2.mK_max == 4
        @test S2.frac_at_ceiling > 0
        @test S2.frac_at_ceiling == count(.!lg2.converged .& (lg2.m_K .>= 4)) / S2.n_local

        # spectral: coupled and Schur, with 2-site + 1-site sweeps (three linsolve calls)
        for solver in (:coupled, :schur)
            kw = (;
                p = 4, maxdim = 128, cutoff = 1e-12, spectral_width = Λ, solver, endpoint = :hw_auto,
                nsweeps = 2, nsweeps_1site = 1, tol_sweep1 = 1e-4, gmres_tol = 1e-8,
            )
            s0 = spectral_step(H_s, ψ1, 2.0; kw...)
            s1 = spectral_step(H_s, ψ1, 2.0; kw..., diagnostics = true, return_stage = solver === :coupled)
            @test norm(s1.state - s0.state) == 0.0
            d = s1.info.diag
            @test sort(unique(d.log.nsite)) == [1, 2]
            @test all(d.log.m_K .<= 20)
            @test d.global_rel_residual < 1e-5
            # final sweep of every linear system (every Schur block, R-34): the last
            # call of each system, here the 1-site polish; sweep 1 at tol_sweep1 and
            # the remaining 2-site sweeps are excluded (R-43)
            systems = unique(d.log.system)
            @test solver === :coupled ? length(systems) == 1 : length(systems) >= 2  # one per Schur block
            for s in systems
                @test length(unique(d.log.call[d.log.system .== s])) == 3
            end
            lastcall = Dict(s => maximum(d.log.call[d.log.system .== s]) for s in systems)
            fin = [c == lastcall[s] for (s, c) in zip(d.log.system, d.log.call)]
            @test all(d.log.nsite[fin] .== 1)
            @test !any(fin .& (d.log.nsite .== 2))
            rel = d.log.normres ./ d.log.normb
            lin = d.log.kind .=== :linsolve
            @test d.summary.final_sweep_max_rel_local_res == maximum(rel[fin .& lin])
            first_calls = [c == minimum(d.log.call[d.log.system .== s]) for (s, c) in zip(d.log.system, d.log.call)]
            @test maximum(rel[first_calls .& lin]) > d.summary.final_sweep_max_rel_local_res
            if solver === :coupled
                @test d.global_rel_residual == stage_rel_residual(s1.stage.M, s1.stage.Ψ, s1.stage.rhs)
                @test unique(d.log.call) == [1, 2, 3]
            end
        end

        # TDVP: instrumented exponentiate updater leaves the state unchanged
        tkw = (; nsteps = 1, maxdim = 64, cutoff = 1e-12, updater_kwargs = (; krylovdim = 30, tol = 1e-12, ishermitian = true))
        for nsite in (1, 2)
            lg = LocalSolveLog(; krylovdim = 30, maxiter = 1)
            t1 = tdvp(H_s, -0.3, ψ1; nsite, tkw..., updater = instrumented_exponentiate_updater(lg), (observer!) = timing_observer(lg))
            t0 = tdvp(H_s, -0.3, ψ1; nsite, tkw...)
            @test norm(t1 - t0) == 0.0
            S = summarize_local_solves(lg)
            # one symmetric sweep: 2-site has 2(L-1) forward + 2(L-2) backward 1-site steps;
            # 1-site has 2L forward site steps + 2(L-1) backward bond steps
            @test S.n_local == (nsite == 2 ? 2 * (L - 1) + 2 * (L - 2) : 2 * L + 2 * (L - 1))
            @test count(==(nsite - 1), lg.nsite) == (nsite == 2 ? 2 * (L - 2) : 2 * (L - 1))
            @test all(lg.sweep .== 1)
        end
        @test linear_rel_residual(H_s, ψ1, ψ1, 1.0, 0.0) < 1e-7
    end

    @testset "Logarithmic grids & pole guards" begin
        edges_p = panel_edges(1024.0, 16)
        @test length(edges_p) == 17
        @test edges_p[1] == 0.0 && edges_p[end] == 1024.0
        @test isapprox(edges_p[2], 1024.0 / 2^15; atol = 1e-14)

        g512 = panel_grid_by_tau1(512.0; tau1 = 0.01, n = 4)
        @test g512.edges[1] == 0.0 && g512.edges[2] == 0.01 && g512.edges[end] == 512.0
        @test length(g512.edges) == 18 # 17 panels: 0, 0.01, ..., 327.68, 512.0
        @test isapprox(g512.edges[end - 1], 327.68; atol = 1e-12)
        @test length(g512.dts) == 68
        @test isapprox(sum(g512.dts), 512.0; atol = 1e-12)
        @test isapprox(sum(panel_widths_by_tau1(512.0; tau1 = 0.01)), 512.0; atol = 1e-12)

        # Sliver merge guard & small τmax <= tau1
        @test panel_edges_by_tau1(0.005; tau1 = 0.01) == [0.0, 0.005]
        e_merged = panel_edges_by_tau1(0.0205; tau1 = 0.01, min_last_ratio = 0.25)
        @test e_merged == [0.0, 0.01, 0.0205]
        @test_throws ArgumentError panel_edges_by_tau1(0.0)
        @test_throws ArgumentError panel_grid_by_tau1(1.0; n = 0)

        # Explicit positive-semidefinite pole guards
        @test_throws ArgumentError trapezoid_step(H_s, ψ0, 2.0; shift = 1.0, check_hpd_shift = true)
        @test_throws ArgumentError spectral_step(H_s, ψ0, 2.0; p = 3, collocation = :radau_iia, shift = 5.0, check_hpd_shift = true)
        r_zero_cut = trapezoid_step(Hq_s, ψq0, 0.1; shift = 0.1, maxdim = 64, cutoff = 0.0, nsweeps = 1, check_hpd_shift = true)
        @test r_zero_cut.info.state_maxlinkdim == r_zero_cut.info.maxlinkdim
    end

    @testset "MCMC statistical diagnostics" begin
        rng = Xoshiro(2026)
        # i.i.d. white noise: τ_int ≈ 0.5
        iid = randn(rng, 2000)
        st_iid = autocorrelation_time(iid)
        @test 0.45 <= st_iid.tau_int <= 0.75
        @test st_iid.n_eff > 1300.0

        # AR(1) with φ = 0.6 => exact τ_int = 0.5 * (1 + φ)/(1 - φ) = 2.0
        φ = 0.6
        ar = Vector{Float64}(undef, 4000)
        ar[1] = randn(rng)
        for t in 2:length(ar)
            ar[t] = φ * ar[t - 1] + sqrt(1 - φ^2) * randn(rng)
        end
        st_ar = autocorrelation_time(ar)
        @test 1.3 <= st_ar.tau_int <= 2.8
        bins = binning_analysis(ar; min_bins = 16)
        @test length(bins) >= 4
        @test bins[end].se > bins[1].se

        # Student-t critical values
        @test isapprox(student_t_975(1), 12.7062047; atol = 1e-6)
        @test isapprox(student_t_975(100), 1.9839715; atol = 1e-5)

        # Split-R̂ distinguishes mixed vs trapped chains
        mixed = [randn(Xoshiro(100 + c), 400) for c in 1:4]
        trapped = [randn(Xoshiro(100 + c), 400) .+ (c <= 2 ? 0.0 : 4.0) for c in 1:4]
        @test split_rhat(mixed) < 1.05
        @test split_rhat(trapped) > 2.0
        agg = aggregate_chains(mixed; burn_in = 20)
        @test agg.n_chains == 4 && agg.n_samples_total == 4 * 380
        @test isfinite(agg.se_interchain) && isfinite(agg.se_pooled)
        # Equal-length weighted SE must match exact std(chain_means)/sqrt(C)
        @test isapprox(agg.se_interchain, std(agg.chain_means; corrected = true) / sqrt(4); rtol = 1e-12)
        # Unequal chain lengths stay finite and positive
        unequal = [mixed[1][1:120], mixed[2][1:200], mixed[3][1:300], mixed[4][1:400]]
        agg_u = aggregate_chains(unequal; burn_in = 20)
        @test agg_u.n_samples_total == 100 + 180 + 280 + 380
        @test isfinite(agg_u.se_interchain) && agg_u.se_interchain > 0.0
    end

    @testset "Anderson dual-geometry & METTS engine" begin
        # Frozen 29-site adapol bath & MPO bond dimensions
        bath29 = load_anderson_bath()
        @test bath29.N_B == 29
        @test isapprox(sum(bath29.V2), 1.0; atol = 1e-5)
        @test bath29.eps[15] == 0.0
        @test maxlinkdim(anderson_mpo(anderson_sites(29; geometry = :electron), bath29.eps, bath29.V, 8.0; geometry = :electron).H) == 6
        H_tb29 = anderson_mpo(anderson_sites(29; geometry = :two_branch_fermion), bath29.eps, bath29.V, 8.0; geometry = :two_branch_fermion).H
        @test maxlinkdim(H_tb29) == 4 && linkdim(H_tb29, 30) == 3

        # Real orthogonal collapse matrices stay Float64 and unitary
        for d in (2, 4)
            Hmat = real_hadamard_matrix(d)
            @test eltype(Hmat) === Float64
            @test maximum(abs.(Hmat' * Hmat - I)) < 1e-14
            Qmat = real_random_orthogonal_matrix(Xoshiro(d), d)
            @test eltype(Qmat) === Float64
            @test maximum(abs.(Qmat' * Qmat - I)) < 1e-14
        end

        # Small N_B = 3, 4 exact block-diagonal ED parity vs independent NumPy ED (R-12)
        bath3 = small_anderson_bath(3)
        ed3 = anderson_exact_thermal(bath3.eps, bath3.V, 8.0, [2.0, 8.0])
        @test ed3.gs_N == 4 && ed3.gs_Sz == 0.0 && ed3.gs_parity_even
        @test isapprox(ed3.by_beta[2.0].D_gc, 0.0351447513; atol = 1e-9)
        @test isapprox(ed3.by_beta[2.0].D_parity_gs, 0.0352844491; atol = 1e-9)
        @test isapprox(ed3.by_beta[2.0].D_canonical, 0.0448877545; atol = 1e-9)
        @test isapprox(ed3.by_beta[8.0].D_gc, 0.0556086414; atol = 1e-9)
        @test isapprox(ed3.by_beta[8.0].D_parity_gs, 0.0594013349; atol = 1e-9)
        @test isapprox(ed3.by_beta[8.0].D_canonical, 0.0617728346; atol = 1e-9)

        bath4 = small_anderson_bath(4)
        ed4 = anderson_exact_thermal(bath4.eps, bath4.V, 8.0, [2.0, 8.0])
        @test ed4.gs_N == 5 && abs(ed4.gs_Sz) == 0.5 && !ed4.gs_parity_even
        @test isapprox(ed4.by_beta[2.0].D_gc, 0.0347625887; atol = 1e-9)
        @test isapprox(ed4.by_beta[2.0].D_parity_gs, 0.0347615188; atol = 1e-9)
        @test isapprox(ed4.by_beta[2.0].D_canonical, 0.0385789476; atol = 1e-9)
        @test isapprox(ed4.by_beta[8.0].D_gc, 0.0540720473; atol = 1e-9)
        @test isapprox(ed4.by_beta[8.0].D_parity_gs, 0.0534006967; atol = 1e-9)
        @test isapprox(ed4.by_beta[8.0].D_canonical, 0.0544670256; atol = 1e-9)

        tb3 = build_anderson_metts_problem(bath3.eps, bath3.V, 8.0; geometry = :two_branch_fermion, hybrid_qn = true)
        el3 = build_anderson_metts_problem(bath3.eps, bath3.V, 8.0; geometry = :electron, hybrid_qn = true)
        @test abs(tb3.E0 - ed3.E0) < 1e-10
        @test abs(el3.E0 - ed3.E0) < 1e-10
        @test abs(tb3.D0 - ed3.D0) < 1e-8
        @test abs(el3.D0 - ed3.D0) < 1e-8
        @test tb3.variance < 1e-10
        @test tb3.Lambda >= ed3.Lambda - 1e-10

        # R-15: METTSProblem rejects mismatched local site types between sites_dense and sites_qn
        bad_spin_qn = siteinds("S=1/2", length(tb3.sites_dense); conserve_qns = true)
        @test_throws ArgumentError METTSProblem(
            H_dense = tb3.prob.H_dense,
            sites_dense = tb3.sites_dense,
            H_qn = tb3.prob.H_qn,
            sites_qn = bad_spin_qn,
            E0 = tb3.E0,
            spectral_width = tb3.Lambda,
            measure_fn = tb3.prob.measure_fn,
        )

        # Z-sector conservation at β = 1024 (N_up = 1, N_dn = 1 vs GS N = 4) + R-13 shift diagnostics
        ϕ_exc = product_mps_from_sample(tb3.sites_qn, [1, 1, 1, 2, 2, 1, 1, 1])
        flux_exc = flux(ϕ_exc)
        E_sec_rel, ψ_sec = dmrg(tb3.prob.H_qn, ϕ_exc; nsweeps = 8, maxdim = [20, 60], cutoff = 1e-12, outputlevel = 0)
        D_sec = measure_double_occupancy(ψ_sec, tb3.meta)
        ev_r = evolve_metts(tb3.prob, ϕ_exc, 1024.0, SpectralPropagator(tau1 = 0.02, p = 3, collocation = :radau_iia, maxdim = 64, cutoff = 1e-10, nsweeps = 2))
        @test ev_r.used_qn && flux(ev_r.state) == flux_exc
        @test abs(ev_r.energy_rel - E_sec_rel) < 1e-6
        @test abs(measure_double_occupancy(ev_r.state, tb3.meta) - D_sec) < 1e-6
        @test ev_r.qn_bisections == 0
        # max_qn_shift_ratio uses E_fin >= E_min(sector) (a lower bound on pole proximity,
        # not a proof of pole safety; the post-step energy-monotonicity guard enforces safety,
        # while < 1.0 stays a regression guard for this reference trajectory).
        @test isfinite(ev_r.max_qn_shift_ratio) && 0.0 <= ev_r.max_qn_shift_ratio < 1.0

        # Multi-scale excited QN-sector cooling regression (N_B = 5, L = 12):
        # catches Radau IIA 1/z algebraic stalling when sector E_min > E0.
        bath5 = small_anderson_bath(5)
        tb5 = build_anderson_metts_problem(bath5.eps, bath5.V, 8.0; geometry = :two_branch_fermion, hybrid_qn = true, dmrg_maxdim = [20, 60])
        samp5 = fill(1, tb5.meta.L)
        pos_u5 = [s for (b, s) in tb5.meta.bath_up_map if bath5.eps[b] > 0.0]
        pos_d5 = [s for (b, s) in tb5.meta.bath_dn_map if bath5.eps[b] > 0.0]
        samp5[pos_u5[1]] = 2; samp5[pos_d5[1]] = 2
        samp5[tb5.meta.j_up] = 2; samp5[tb5.meta.j_dn] = 2
        ϕ5 = product_mps_from_sample(tb5.sites_qn, samp5)
        E5_sec, ψ5_sec = dmrg(tb5.prob.H_qn, ϕ5; nsweeps = 10, maxdim = [20, 60, 100], cutoff = 1e-12, outputlevel = 0)
        D5_sec = measure_double_occupancy(ψ5_sec, tb5.meta)
        @test E5_sec > 0.2
        ev5_r = evolve_metts(tb5.prob, ϕ5, 256.0, SpectralPropagator(tau1 = 0.01, p = 3, collocation = :radau_iia, maxdim = 100, cutoff = 1e-10, nsweeps = 2, gmres_tol = 1e-7))
        ev5_t = evolve_metts(tb5.prob, ϕ5, 256.0, TrapezoidPropagator(tau1 = 0.01, n = 4, maxdim = 100, cutoff = 1e-10, nsweeps = 1, gmres_tol = 1e-7))
        @test abs(ev5_r.energy_rel - E5_sec) < 1e-5
        @test abs(measure_double_occupancy(ev5_r.state, tb5.meta) - D5_sec) < 1e-5
        @test abs(ev5_t.energy_rel - E5_sec) < 1e-5
        @test abs(measure_double_occupancy(ev5_t.state, tb5.meta) - D5_sec) < 1e-5

        # R-20 & R-21: QN dynamic-shift dual pole guard (bisection, depth-2 error,
        # bisection-budget exhaustion, and safe_shift_eta validation) for both
        # TrapezoidPropagator and SpectralPropagator.
        @test_throws ArgumentError evolve_metts(tb3.prob, ϕ_exc, 1.0, TrapezoidPropagator(safe_shift_eta = 0.0))
        @test_throws ArgumentError evolve_metts(tb3.prob, ϕ_exc, 1.0, TrapezoidPropagator(safe_shift_eta = 1.0))
        @test_throws ArgumentError evolve_metts(tb3.prob, ϕ_exc, 1.0, SpectralPropagator(safe_shift_eta = 1.0))

        samp_hi = fill(1, tb3.meta.L)
        for (b, s) in tb3.meta.bath_up_map
            bath3.eps[b] > 0.0 && (samp_hi[s] = 2)
        end
        for (b, s) in tb3.meta.bath_dn_map
            bath3.eps[b] > 0.0 && (samp_hi[s] = 2)
        end
        samp_hi[tb3.meta.j_up] = 2
        samp_hi[tb3.meta.j_dn] = 2
        ϕ_hi = product_mps_from_sample(tb3.sites_qn, samp_hi)

        # Trapezoid: bisection triggers & recovers cleanly; extreme dt fails loudly at depth 2
        prop_t_bis = TrapezoidPropagator(tau1 = 0.5, n = 1, maxdim = 64, cutoff = 1e-10, nsweeps = 1)
        ev_t_bis = evolve_metts(tb3.prob, ϕ_hi, 1.0, prop_t_bis)
        @test ev_t_bis.qn_bisections >= 1
        @test 0.0 <= ev_t_bis.max_qn_shift_ratio < 1.0
        prop_t_fail = TrapezoidPropagator(tau1 = 2.0, n = 1, maxdim = 64, cutoff = 1e-10, nsweeps = 1)
        @test_throws ErrorException evolve_metts(tb3.prob, ϕ_hi, 4.0, prop_t_fail)
        @test_throws ErrorException ImaginaryTimeEvo.METTS._trapezoid_substep(
            tb3.prob.H_qn, ϕ_hi, 0.5, prop_t_bis, tb3.prob, true, 0, Ref(0), Tuple{Float64, Float64}[]
        )

        # Spectral (Radau IIA): bisection triggers & recovers cleanly; extreme h fails loudly at depth 2
        prop_s_bis = SpectralPropagator(tau1 = 0.5, p = 3, collocation = :radau_iia, maxdim = 64, cutoff = 1e-10, nsweeps = 2, qn_substeps = 1)
        ev_s_bis = evolve_metts(tb3.prob, ϕ_hi, 1.0, prop_s_bis)
        @test ev_s_bis.qn_bisections >= 1
        @test 0.0 <= ev_s_bis.max_qn_shift_ratio < 1.0
        prop_s_fail = SpectralPropagator(tau1 = 4.0, p = 3, collocation = :radau_iia, maxdim = 64, cutoff = 1e-10, nsweeps = 2, qn_substeps = 1)
        @test_throws ErrorException evolve_metts(tb3.prob, ϕ_hi, 8.0, prop_s_fail)
        max_re_mu3 = maximum(real.(eigvals(spectral_rule(3; collocation = :radau_iia).S_leg)))
        @test_throws ErrorException ImaginaryTimeEvo.METTS._spectral_substep(
            tb3.prob.H_qn, ϕ_hi, 0.5, prop_s_bis, tb3.prob, true, true, max_re_mu3, 0, Ref(0), Tuple{Float64, Float64}[]
        )

        # Hybrid QN-Z / Dense-X METTS chain + WindowedXZBasis + atomic checkpoint/resume parity (incl. corrupt tail)
        prop = SpectralPropagator(tau1 = 0.05, p = 3, collocation = :radau_iia, maxdim = 32, cutoff = 1e-10, nsweeps = 2)
        core = anderson_core_sites(bath3.eps, tb3.meta; energy_window = 0.1)
        basis_w = WindowedXZBasis(core; outer_rot_prob = 0.5)
        full = run_metts_chain(tb3.prob, 2.0, prop, basis_w; n_steps = 8, rng = Xoshiro(314), seed_mode = :hot_random)
        @test length(full.observables) == 8
        @test any(r -> r.used_qn, full.records) && any(r -> !r.used_qn, full.records)
        @test all(r -> 0.0 <= r.observable <= 1.0 + 1e-10, full.records)

        mktempdir() do dir
            csv_p = joinpath(dir, "c.csv")
            ckpt_p = joinpath(dir, "c.jls")
            p1 = run_metts_chain(tb3.prob, 2.0, prop, basis_w; n_steps = 4, rng = Xoshiro(314), seed_mode = :hot_random, csv_path = csv_p, checkpoint_path = ckpt_p, checkpoint_every = 4)
            # Simulate SIGKILL leaving a partial truncated trailing row past the checkpoint
            open(csv_p, "a") do io
                write(io, "5,0.041,1.2e-2,12,12,1,0.12,CORRUPT")
            end
            p2 = run_metts_chain(tb3.prob, 2.0, prop, basis_w; n_steps = 8, rng = Xoshiro(1), seed_mode = :hot_random, csv_path = csv_p, checkpoint_path = ckpt_p, checkpoint_every = 4)
            @test p1.steps_done == 4 && p2.completed && p2.steps_done == 8
            @test maximum(abs.(p2.observables .- full.observables)) < 1e-12
            # Verify atomic rewrite scrubbed the corrupt line and produced exact 1 header + 8 data lines
            @test length(readlines(csv_p)) == 9
            @test startswith(first(readlines(csv_p)), "step,observable,energy_rel,peak_chi_state,peak_chi_stage,used_qn,evolve_s,collapse_s,qn_bisections,max_qn_shift_ratio")

            # R-14: dynamic walltime margin halts chain early and writes checkpoint
            ckpt_w = joinpath(dir, "w.jls")
            pw = run_metts_chain(
                tb3.prob, 2.0, prop, basis_w;
                n_steps = 8, rng = Xoshiro(314), seed_mode = :hot_random,
                checkpoint_path = ckpt_w, checkpoint_every = 8,
                walltime_limit_s = 1.0, walltime_margin_s = 10.0,
            )
            @test !pw.completed && pw.steps_done == 1
            @test pw.max_step_s > 0.0 && pw.eff_walltime_margin_s >= 10.0
            @test isfile(ckpt_w)
        end

        # Per-panel timing/chi recording in evolve_metts and run_metts_chain
        prop_tp = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 32, cutoff = 1e-10, nsweeps = 1)
        ev_tp = evolve_metts(tb3.prob, ϕ_exc, 2.0, prop_tp; record_panels = true)
        edges_tp = panel_edges_by_tau1(1.0; tau1 = 0.05)
        @test length(ev_tp.panel_records) == length(edges_tp) - 1
        @test [pr.panel_idx for pr in ev_tp.panel_records] == collect(1:(length(edges_tp) - 1))
        @test isapprox(ev_tp.panel_records[end].tau_end, 1.0; atol = 1e-12)
        @test all(pr -> pr.dt > 0.0 && pr.wall_s >= 0.0 && pr.chi_end >= 1, ev_tp.panel_records)

        ev_sp = evolve_metts(tb3.prob, ϕ_exc, 2.0, prop; record_panels = true)
        @test length(ev_sp.panel_records) == length(edges_tp) - 1
        @test isapprox(ev_sp.panel_records[end].tau_end, 1.0; atol = 1e-12)
        @test all(pr -> pr.dt > 0.0 && pr.wall_s >= 0.0 && pr.chi_end >= 1, ev_sp.panel_records)

        ch_pan = run_metts_chain(tb3.prob, 2.0, prop_tp, AlternatingXZBasis(); n_steps = 2, rng = Xoshiro(77), seed_mode = :cold_dmrg, ψ_gs = tb3.ψ_gs, record_panels = true)
        @test length(ch_pan.panel_records) == 2 * (length(edges_tp) - 1)
        @test any(pr -> pr.used_qn, ch_pan.panel_records) && any(pr -> !pr.used_qn, ch_pan.panel_records)
    end

    @testset "Anderson probe_x_maxdim & prep panel smoke test (N_B = 3)" begin
        drv = _AndersonProbeDriverTest

        mktempdir() do dir
            # Stage prep with 4 alternating steps, hot_check=1, and per-panel logging
            cfg_prep = withenv(
                "ITE_STAGE" => "prep",
                "ITE_NB" => "3",
                "ITE_U" => "8",
                "ITE_BETA" => "4",
                "ITE_TAU1" => "0.05",
                "ITE_N" => "2",
                "ITE_MAXDIM" => "32",
                "ITE_CUTOFF" => "1e-11",
                "ITE_DMRG_NSWEEPS" => "6",
                "ITE_PREP_PROBE_STEPS" => "4",
                "ITE_PREP_PANEL_LOG" => "1",
                "ITE_PREP_HOT_CHECK" => "1",
                "ITE_REUSE_DMRG_CACHE" => "0",
            ) do
                drv._parse_config([dir])
            end
            drv.run_stage_prep(cfg_prep)
            prep_panels_csv = joinpath(dir, "probe_steps_panels_U8_b4.csv")
            hot_csv = joinpath(dir, "probe_hot_qn_U8_b4.csv")
            @test isfile(prep_panels_csv)
            @test isfile(hot_csv)
            @test first(readlines(prep_panels_csv)) == "step,used_qn,panel_idx,tau_end,dt,wall_s,chi_end"
            @test length(readlines(prep_panels_csv)) == 1 + 4 * (length(panel_edges_by_tau1(2.0; tau1 = 0.05)) - 1)

            # R-23(1)-(2): probe_x_maxdim must fail when ITE_PROBE_CKPT_DIR is absent or
            # when exact chain_%04d.jls is missing (no warmup or positional fallbacks)
            cache_file = joinpath(dir, "dmrg_cache_two_branch_fermion_NB3_U8.jls")
            cfg_no_ckpt = withenv(
                "ITE_STAGE" => "probe_x_maxdim",
                "ITE_NB" => "3",
                "ITE_U" => "8",
                "ITE_BETA" => "4",
                "ITE_TAU1" => "0.05",
                "ITE_N" => "2",
                "ITE_MAXDIM" => "32",
                "ITE_CUTOFF" => "1e-11",
                "ITE_REUSE_DMRG_CACHE" => "1",
                "ITE_DMRG_CACHE_PATH" => cache_file,
                "ITE_PROBE_CKPT_DIR" => "",
                "ITE_PROBE_MAXDIMS" => "32,48,64",
                "ITE_PROBE_N_ALT" => "8",
                "ITE_CHAIN_ID" => "1",
            ) do
                drv._parse_config([joinpath(dir, "probe_x_no_ckpt")])
            end
            @test_throws ErrorException drv.run_stage_probe_x_maxdim(cfg_no_ckpt)

            # Build a step-11 direct-X checkpoint for chain_0001.jls
            ckpt_dir = joinpath(dir, "ckpts")
            mkpath(ckpt_dir)
            ckpt_file = joinpath(ckpt_dir, "chain_0001.jls")
            bath3_p = small_anderson_bath(3)
            tb3_p = build_anderson_metts_problem(bath3_p.eps, bath3_p.V, 8.0; geometry = :two_branch_fermion, hybrid_qn = true, dmrg_nsweeps = 6)
            prop_ckpt = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 32, cutoff = 1e-11, nsweeps = 1)
            run_metts_chain(
                tb3_p.prob, 4.0, prop_ckpt, AlternatingXZBasis();
                n_steps = 11, rng = Xoshiro(99), seed_mode = :cold_dmrg, ψ_gs = tb3_p.ψ_gs,
                checkpoint_path = ckpt_file, checkpoint_every = 11,
            )

            # Task 2 must fail when only chain_0001.jls exists (no positional fallback, R-23(2))
            cfg_missing_task2 = withenv(
                "ITE_STAGE" => "probe_x_maxdim",
                "ITE_NB" => "3",
                "ITE_U" => "8",
                "ITE_BETA" => "4",
                "ITE_TAU1" => "0.05",
                "ITE_N" => "2",
                "ITE_MAXDIM" => "32",
                "ITE_CUTOFF" => "1e-11",
                "ITE_REUSE_DMRG_CACHE" => "1",
                "ITE_DMRG_CACHE_PATH" => cache_file,
                "ITE_PROBE_CKPT_DIR" => ckpt_dir,
                "ITE_PROBE_MAXDIMS" => "32,48,64",
                "ITE_PROBE_N_ALT" => "8",
                "ITE_CHAIN_ID" => "2",
            ) do
                drv._parse_config([joinpath(dir, "probe_x_missing_t2")])
            end
            @test_throws ErrorException drv.run_stage_probe_x_maxdim(cfg_missing_task2)

            # Stage probe_x_maxdim on step-11 direct_x checkpoint with unsaturated maxdims + n_alt=8 arm
            probe_ckpt_out = joinpath(dir, "probe_x_ckpt")
            cfg_probe_ckpt = withenv(
                "ITE_STAGE" => "probe_x_maxdim",
                "ITE_NB" => "3",
                "ITE_U" => "8",
                "ITE_BETA" => "4",
                "ITE_TAU1" => "0.05",
                "ITE_N" => "2",
                "ITE_MAXDIM" => "32",
                "ITE_CUTOFF" => "1e-11",
                "ITE_REUSE_DMRG_CACHE" => "1",
                "ITE_DMRG_CACHE_PATH" => cache_file,
                "ITE_PROBE_CKPT_DIR" => ckpt_dir,
                "ITE_PROBE_MAXDIMS" => "32,48,64",
                "ITE_PROBE_N_ALT" => "8",
                "ITE_CHAIN_ID" => "1",
            ) do
                drv._parse_config([probe_ckpt_out])
            end
            res_pc = drv.run_stage_probe_x_maxdim(cfg_probe_ckpt)

            @test isfile(res_pc.task_csv)
            @test isfile(res_pc.paired_csv)
            @test basename(res_pc.task_csv) == "probe_x_maxdim_U8_b4_task1.csv"
            @test haskey(res_pc.panel_csvs, 32) && isfile(res_pc.panel_csvs[32])
            @test haskey(res_pc.panel_csvs, 64) && isfile(res_pc.panel_csvs[64])
            @test !isnothing(res_pc.ts_panel_csv) && isfile(res_pc.ts_panel_csv)
            @test res_pc.provenance == "checkpoint:chain_0001.jls:step=11:direct_x"
            @test res_pc.seed == "checkpoint_direct"

            # Verify exact CSV schemas and row counts (3 maxdim arms + 1 time-step arm)
            task_lines = readlines(res_pc.task_csv)
            @test length(task_lines) == 5
            @test task_lines[1] == "task_id,seed,arm,maxdim,n_sub,wall_s,peak_chi,final_chi,D,E_rel,max_rss_mib,dD_vs_ref,dE_vs_ref,infidelity_vs_ref,init_provenance"

            paired_lines = readlines(res_pc.paired_csv)
            @test length(paired_lines) == 2
            @test paired_lines[1] == "task_id,seed,ref_maxdim,dD_32_64,dD_48_64,dE_32_64,dE_48_64,infidelity_32_64,infidelity_48_64,dD_n8_n2_md32,dE_n8_n2_md32,infidelity_n8_n2_md32,init_provenance"

            n_panels = length(panel_edges_by_tau1(2.0; tau1 = 0.05)) - 1
            for pcsv in (res_pc.panel_csvs[32], res_pc.panel_csvs[64], res_pc.ts_panel_csv)
                plines = readlines(pcsv)
                @test plines[1] == "panel_idx,tau_end,dt,wall_s,chi_end"
                @test length(plines) == 1 + n_panels
            end

            # Unsaturated maxdim arms (first 3 rows, n = 2) must yield machine-precision zero truncation error
            md_rows = res_pc.rows[1:3]
            ts_row = res_pc.rows[4]
            @test all(r -> r.peak_chi < 32 && r.final_chi < 32 && r.n_sub == 2, md_rows)
            @test all(r -> abs(r.dD_vs_ref) <= 1e-12 && abs(r.dE_vs_ref) <= 1e-10, md_rows)
            @test all(r -> 0.0 <= r.infidelity_vs_ref <= 1e-12, md_rows)
            @test md_rows[end].infidelity_vs_ref == 0.0 && md_rows[end].dD_vs_ref == 0.0
            @test all(r -> isfinite(r.wall_s) && r.wall_s >= 0.0 && isfinite(r.max_rss_mib), res_pc.rows)
            # Time-step arm (n = 8 at maxdim = 32) recorded cleanly against n = 2 baseline
            @test ts_row.arm == "md32_n8" && ts_row.maxdim == 32 && ts_row.n_sub == 8
            @test !isnothing(res_pc.ts_paired)
            @test isfinite(res_pc.ts_paired.dD) && isfinite(res_pc.ts_paired.dE) && res_pc.ts_paired.infidelity >= 0.0

            # R-24: Saturated maxdim (4, 8, 16) + step-12 Z-basis checkpoint (qn_z_to_x branch),
            # cross-checked against an independent dense-vector overlap contraction.
            ckpt_z_dir = joinpath(dir, "ckpts_z")
            mkpath(ckpt_z_dir)
            ckpt_z_file = joinpath(ckpt_z_dir, "chain_0001.jls")
            run_metts_chain(
                tb3_p.prob, 4.0, prop_ckpt, AlternatingXZBasis();
                n_steps = 12, rng = Xoshiro(99), seed_mode = :cold_dmrg, ψ_gs = tb3_p.ψ_gs,
                checkpoint_path = ckpt_z_file, checkpoint_every = 12,
            )
            probe_z_out = joinpath(dir, "probe_x_qn_z_sat")
            cfg_probe_z = withenv(
                "ITE_STAGE" => "probe_x_maxdim",
                "ITE_NB" => "3",
                "ITE_U" => "8",
                "ITE_BETA" => "4",
                "ITE_TAU1" => "0.05",
                "ITE_N" => "2",
                "ITE_MAXDIM" => "4",
                "ITE_CUTOFF" => "1e-11",
                "ITE_REUSE_DMRG_CACHE" => "1",
                "ITE_DMRG_CACHE_PATH" => cache_file,
                "ITE_PROBE_CKPT_DIR" => ckpt_z_dir,
                "ITE_PROBE_MAXDIMS" => "4,8,16",
                "ITE_PROBE_N_ALT" => "0",
                "ITE_CHAIN_ID" => "1",
            ) do
                drv._parse_config([probe_z_out])
            end
            res_pz = drv.run_stage_probe_x_maxdim(cfg_probe_z)
            @test res_pz.provenance == "checkpoint:chain_0001.jls:step=12:qn_z_to_x"
            @test res_pz.seed == "checkpoint_rng"
            @test length(res_pz.rows) == 3
            @test res_pz.rows[1].maxdim == 4 && res_pz.rows[1].peak_chi == 4
            @test res_pz.rows[1].infidelity_vs_ref > 1e-5
            @test res_pz.rows[3].maxdim == 16 && res_pz.rows[3].infidelity_vs_ref == 0.0

            # Independent dense-vector overlap check on the exact same post-collapse X state
            init_z = drv._prepare_post_x_state(tb3_p, cfg_probe_z, 1)
            @test init_z.provenance == res_pz.provenance
            ev4 = evolve_metts(tb3_p.prob, init_z.ϕ_x, 4.0, drv._make_propagator(merge(cfg_probe_z, (; maxdim = 4))))
            ev16 = evolve_metts(tb3_p.prob, init_z.ϕ_x, 4.0, drv._make_propagator(merge(cfg_probe_z, (; maxdim = 16))))
            sites_d = tb3_p.prob.sites_dense
            v4 = vec(Array(prod(ev4.state), sites_d...))
            v16 = vec(Array(prod(ev16.state), sites_d...))
            ov_dense = abs(dot(v4, v16))^2 / (real(dot(v4, v4)) * real(dot(v16, v16)))
            infid_dense = max(0.0, 1.0 - ov_dense)
            @test isapprox(res_pz.rows[1].infidelity_vs_ref, infid_dense; rtol = 1e-7, atol = 1e-12)
        end
    end

    @testset "METTS-A: separate QN-Z maxdim_qn & discarded weight (N_B = 3)" begin
        drv = _AndersonProbeDriverTest
        bath3a = small_anderson_bath(3)
        tb3a = build_anderson_metts_problem(bath3a.eps, bath3a.V, 8.0; geometry = :two_branch_fermion, hybrid_qn = true, dmrg_nsweeps = 6)
        csv_hdr = "step,observable,energy_rel,peak_chi_state,peak_chi_stage,used_qn,evolve_s,collapse_s,qn_bisections,max_qn_shift_ratio,truncerr_sum,truncerr_max"

        # (a) Default behaviour unchanged: chain values of `main` at 7c2e49d (same script,
        #     seeds and parameters; columns step, observable, energy_rel, peak_chi_state,
        #     used_qn, max_qn_shift_ratio).  ITE_MAXDIM_QN unset -> maxdim_qn == maxdim.
        main_ref = Dict(
            32 => [
                (1, 5.269814074713036e-02, 8.035450707967738e-02, 6, 1, 2.274172e-02),
                (2, 5.974949280560067e-02, 1.548101137697948e-01, 14, 0, 0.0),
                (3, 5.878853883821705e-02, 7.074509961594093e-01, 6, 1, 1.458061e-01),
                (4, 3.857129090157344e-02, 5.311031328834213e-01, 16, 0, 0.0),
                (5, 2.485494264836586e-02, 2.885745249755916e-01, 6, 1, 9.125236e-03),
                (6, 3.932227217132688e-02, 4.466795462999333e-01, 14, 0, 0.0),
            ],
            4 => [
                (1, 5.411755369343976e-02, 8.762645167676900e-02, 4, 1, 2.261229e-02),
                (2, 6.008770699219850e-02, 1.578750881702699e-01, 4, 0, 0.0),
                (3, 5.721065396900918e-02, 7.576862814566917e-01, 4, 1, 1.381915e-01),
                (4, 3.742139287009349e-02, 5.387096648412858e-01, 4, 0, 0.0),
                (5, 2.485932229486422e-02, 2.890908099617504e-01, 4, 1, 9.036668e-03),
                (6, 3.820285908103340e-02, 4.720814477043495e-01, 4, 0, 0.0),
            ],
        )
        cfg_def = withenv("ITE_MAXDIM" => "32", "ITE_MAXDIM_QN" => nothing) do
            drv._parse_config([mktempdir()])
        end
        @test cfg_def.maxdim_qn == cfg_def.maxdim == 32
        @test drv._make_propagator(cfg_def).maxdim_qn == 32
        cfg_qn = withenv("ITE_MAXDIM" => "32", "ITE_MAXDIM_QN" => "48") do
            drv._parse_config([mktempdir()])
        end
        @test cfg_qn.maxdim == 32 && cfg_qn.maxdim_qn == 48
        mktempdir() do dir
            for md in (32, 4)
                prop_def = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = md, cutoff = 1e-11, nsweeps = 1)
                prop_eq = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = md, maxdim_qn = md, cutoff = 1e-11, nsweeps = 1)
                csv = joinpath(dir, "chain_md$(md).csv")
                r_def = run_metts_chain(tb3a.prob, 4.0, prop_def, AlternatingXZBasis(); n_steps = 6,
                    rng = Xoshiro(7), seed_mode = :cold_dmrg, ψ_gs = tb3a.ψ_gs, csv_path = csv)
                r_eq = run_metts_chain(tb3a.prob, 4.0, prop_eq, AlternatingXZBasis(); n_steps = 6,
                    rng = Xoshiro(7), seed_mode = :cold_dmrg, ψ_gs = tb3a.ψ_gs)
                for (rec, ref) in zip(r_def.records, main_ref[md])
                    @test rec.step == ref[1]
                    @test isapprox(rec.observable, ref[2]; rtol = 1e-9, atol = 1e-13)
                    @test isapprox(rec.energy_rel, ref[3]; rtol = 1e-9, atol = 1e-13)
                    @test rec.peak_chi_state == ref[4] && rec.used_qn == (ref[5] == 1)
                    @test isapprox(rec.max_qn_shift_ratio, ref[6]; rtol = 1e-5, atol = 1e-12)
                end
                # explicit maxdim_qn == maxdim is the same code path, bit for bit
                @test [r.observable for r in r_eq.records] == [r.observable for r in r_def.records]
                @test [r.truncerr_sum for r in r_eq.records] == [r.truncerr_sum for r in r_def.records]
                # (d) chain CSV header and round trip of the new columns
                lines = readlines(csv)
                @test lines[1] == csv_hdr
                @test length(lines) == 7 && all(l -> length(split(l, ',')) == 12, lines)
                back = ImaginaryTimeEvo.METTS._read_csv_records(csv)
                @test !back.had_bad_lines
                @test [r.truncerr_max for r in back.records] ≈ [r.truncerr_max for r in r_def.records] rtol = 1e-5
                # a row cut after column 11 is a bad line, not an old-format row (R-48)
                cut = joinpath(dirname(csv), "cut.csv")
                write(cut, join(vcat(lines[1:(end - 1)], join(split(lines[end], ',')[1:11], ',')), '\n'))
                back_cut = ImaginaryTimeEvo.METTS._read_csv_records(cut)
                @test back_cut.had_bad_lines && length(back_cut.records) == 5
            end
        end

        # (b) maxdim_qn != maxdim changes only the QN-Z branch
        sites_q = tb3a.prob.sites_qn
        Lq = length(sites_q)
        ϕ_z = product_mps_from_sample(sites_q, [isodd(j) ? 1 : 2 for j in 1:Lq])
        ϕ_x = seed_initial_state(Xoshiro(5), tb3a.prob; mode = :hot_x_random).state
        @test hasqns(ϕ_z) && !hasqns(ϕ_x)
        p4 = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 4, cutoff = 1e-11)
        p4_q16 = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 4, maxdim_qn = 16, cutoff = 1e-11)
        p16_q4 = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 16, maxdim_qn = 4, cutoff = 1e-11)
        p16 = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 16, cutoff = 1e-11)
        ez4, ez4q16, ez16q4 = (evolve_metts(tb3a.prob, ϕ_z, 4.0, p) for p in (p4, p4_q16, p16_q4))
        ex4, ex4q16, ex16q4, ex16 = (evolve_metts(tb3a.prob, ϕ_x, 4.0, p) for p in (p4, p4_q16, p16_q4, p16))
        @test ez4.peak_chi_state == 4 && ez4q16.peak_chi_state > 4
        @test ez4q16.energy_rel != ez4.energy_rel
        # the QN branch sees only maxdim_qn ...
        @test ez16q4.energy_rel == ez4.energy_rel && ez16q4.truncerr_sum == ez4.truncerr_sum
        @test inner(ez16q4.state, ez4.state) ≈ 1.0 atol = 1e-12
        # ... and the dense branch only maxdim
        @test ex4q16.energy_rel == ex4.energy_rel && ex4q16.truncerr_sum == ex4.truncerr_sum
        @test ex16q4.energy_rel == ex16.energy_rel && ex16q4.peak_chi_state == ex16.peak_chi_state
        @test_throws ArgumentError evolve_metts(tb3a.prob, ϕ_z, 4.0, TrapezoidPropagator(maxdim_qn = 0))
        @test_throws ArgumentError evolve_metts(tb3a.prob, ϕ_z, 4.0, TrapezoidPropagator(qn_shift_rule = :foo))

        # (c) discarded weight: no truncation below the cap (cutoff = 0) gives 0; a forced
        #     small maxdim_qn gives > 0 on the QN branch only; with cutoff > 0 and no bond
        #     at the cap, every per-bond weight is <= cutoff.
        p_exact = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 64, cutoff = 0.0)
        p_q2 = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 64, maxdim_qn = 2, cutoff = 0.0)
        ez_exact = evolve_metts(tb3a.prob, ϕ_z, 4.0, p_exact)
        ex_exact = evolve_metts(tb3a.prob, ϕ_x, 4.0, p_exact)
        @test ez_exact.peak_chi_state < 64 && ex_exact.peak_chi_state < 64
        @test ez_exact.truncerr_max <= 1e-14 && ex_exact.truncerr_max <= 1e-14
        ez_q2 = evolve_metts(tb3a.prob, ϕ_z, 4.0, p_q2)
        ex_q2 = evolve_metts(tb3a.prob, ϕ_x, 4.0, p_q2)
        @test ez_q2.peak_chi_state == 2 && ez_q2.truncerr_max > 1e-8 && ez_q2.truncerr_sum >= ez_q2.truncerr_max
        @test ex_q2.truncerr_sum == ex_exact.truncerr_sum
        ex64 = evolve_metts(tb3a.prob, ϕ_x, 4.0, TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 64, cutoff = 1e-11))
        @test ex64.peak_chi_state < 64 && 0.0 < ex64.truncerr_max <= 1e-11
        # trapezoid_step reports the same discarded weight with diagnostics = true
        Hq3 = tb3a.prob.H_qn
        st_plain = trapezoid_step(Hq3, ϕ_z, 0.4; maxdim = 2, cutoff = 1e-11)
        st_diag = trapezoid_step(Hq3, ϕ_z, 0.4; maxdim = 2, cutoff = 1e-11, diagnostics = true)
        @test st_plain.info.n_trunc >= length(ϕ_z) - 1
        @test st_plain.info.truncerr_max > 0 && st_plain.info.truncerr_sum >= st_plain.info.truncerr_max
        @test st_diag.info.truncerr_sum == st_plain.info.truncerr_sum
        @test st_diag.info.n_trunc == st_plain.info.n_trunc

        # (d) aggregate: per-basis saturation against maxdim_qn (QN-Z) and maxdim (dense),
        #     new summary columns, and old 10-column chain CSVs still parse (NaN weights)
        mktempdir() do dir
            run_dir = joinpath(dir, "agg_qn")
            mkpath(joinpath(run_dir, "chains"))
            for cid in 1:2
                open(joinpath(run_dir, "chains", "chain_$(lpad(cid, 4, '0')).csv"), "w") do io
                    println(io, csv_hdr)
                    for st in 1:6
                        used_qn = isodd(st) ? 1 : 0
                        # QN-Z: chi 150 = maxdim_qn on st = 1 of both chains (2 of 6 Z rows);
                        # dense: chi 120 = maxdim on st = 2 of chain 1 (1 of 6 X rows).
                        chi = used_qn == 1 ? (st == 1 ? 150 : 140) : ((st == 2 && cid == 1) ? 120 : 110)
                        obs = 0.059 + 1e-4 * cid + 1e-5 * st
                        tmax = used_qn == 1 ? 3e-9 : 7e-10
                        println(io, "$st,$obs,0.03,$chi,$chi,$used_qn,1.0,0.01,0,0.1,1e-8,$tmax")
                    end
                end
            end
            cfg_agg = withenv(
                "ITE_STAGE" => "aggregate", "ITE_NB" => "3", "ITE_U" => "8", "ITE_BETA" => "4",
                "ITE_STEPS_PER_CHAIN" => "6", "ITE_BURN_IN" => "2",
                "ITE_MAXDIM" => "120", "ITE_MAXDIM_QN" => "150",
            ) do
                drv._parse_config([run_dir])
            end
            res = drv.run_stage_aggregate(cfg_agg)
            @test res.sat_rate_qn ≈ 2 / 6 && res.sat_rate_dense ≈ 1 / 6 && res.sat_rate ≈ 3 / 12
            @test res.truncerr_max_qn ≈ 3e-9 && res.truncerr_max_dense ≈ 7e-10
            sl = readlines(res.summary_path)
            row = Dict(split(sl[1], ',') .=> split(sl[2], ','))
            @test endswith(sl[1], ",qn_pole_gate,maxdim_qn,maxdim_sat_rate_qn,maxdim_sat_rate_dense,truncerr_max_qn,truncerr_max_dense")
            @test parse(Int, row["maxdim"]) == 120 && parse(Int, row["maxdim_qn"]) == 150
            @test parse(Float64, row["maxdim_sat_rate_qn"]) ≈ 2 / 6 atol = 1e-6
            @test parse(Float64, row["maxdim_sat_rate_dense"]) ≈ 1 / 6 atol = 1e-6
            @test parse(Float64, row["maxdim_sat_rate"]) ≈ 3 / 12 atol = 1e-6
            # same chains, old 10-column format: weights unknown -> NaN, rates unchanged
            old_dir = joinpath(dir, "agg_old")
            mkpath(joinpath(old_dir, "chains"))
            for f in readdir(joinpath(run_dir, "chains"))
                open(joinpath(old_dir, "chains", f), "w") do io
                    for l in readlines(joinpath(run_dir, "chains", f))
                        println(io, join(split(l, ',')[1:10], ','))
                    end
                end
            end
            res_old = drv.run_stage_aggregate(merge(cfg_agg, (; outdir = old_dir)))
            @test isnan(res_old.truncerr_max_qn) && isnan(res_old.truncerr_max_dense)
            @test res_old.sat_rate_qn ≈ res.sat_rate_qn && res_old.sat_rate_dense ≈ res.sat_rate_dense
            # dense-only chains: the QN-Z weight is NaN (not 0), the dense one is kept (R-48)
            dense_dir = joinpath(dir, "agg_dense")
            mkpath(joinpath(dense_dir, "chains"))
            for f in readdir(joinpath(run_dir, "chains"))
                open(joinpath(dense_dir, "chains", f), "w") do io
                    for l in readlines(joinpath(run_dir, "chains", f))
                        c = split(l, ',')
                        c[1] == "step" || (c[6] = "0")
                        println(io, join(c, ','))
                    end
                end
            end
            res_dense = drv.run_stage_aggregate(merge(cfg_agg, (; outdir = dense_dir)))
            @test isnan(res_dense.truncerr_max_qn) && res_dense.truncerr_max_dense ≈ 3e-9
        end
    end

    @testset "METTS-B: probe_zx_arms reproduces production steps (N_B = 3)" begin
        drvB = _ProbeZXArmsTest
        mktempdir() do dir
            bath3b = small_anderson_bath(3)
            tb3b = build_anderson_metts_problem(bath3b.eps, bath3b.V, 8.0; geometry = :two_branch_fermion, hybrid_qn = true, dmrg_nsweeps = 6)
            cache_file = joinpath(dir, "dmrg_cache_two_branch_fermion_NB3_U8.jls")
            drvB._atomic_serialize(cache_file, (; E0 = tb3b.E0, D0 = tb3b.D0, ψ_gs = tb3b.ψ_gs, geometry = :two_branch_fermion, U = 8.0, N_B = 3))
            env = [
                "ITE_STAGE" => "probe_zx_arms", "ITE_NB" => "3", "ITE_U" => "8", "ITE_BETA" => "4",
                "ITE_TAU1" => "0.05", "ITE_N" => "2", "ITE_MAXDIM" => "4", "ITE_MAXDIM_QN" => nothing,
                "ITE_CUTOFF" => "1e-11", "ITE_REUSE_DMRG_CACHE" => "1", "ITE_DMRG_CACHE_PATH" => cache_file,
                "ITE_PROBE_N_ALT" => "4", "ITE_PROBE_MAXDIM_QN_ALT" => "16", "ITE_PROBE_BASES" => "z,x",
                "ITE_CHAIN_ID" => "1",
            ]
            hdr = "task_id,basis,arm,maxdim,maxdim_qn,n_sub,qn_shift_rule,status,wall_s,peak_chi,final_chi,D,E_rel,truncerr_sum,truncerr_max,qn_bisections,max_qn_shift_ratio,max_rss_mib,dD_vs_prod,dE_vs_prod,infidelity_vs_prod,infidelity_vs_ref,ref_arm,init_provenance"
            cfg0 = withenv(env..., "ITE_PROBE_CKPT_DIR" => joinpath(dir, "none")) do
                drvB.parse_zx_config([joinpath(dir, "out_none")])
            end
            @test_throws ErrorException drvB.run_probe_zx_arms(cfg0)
            prop = drvB._make_propagator(cfg0)
            # n_ck = 12: Z checkpoint (even step); n_ck = 11: X checkpoint (odd step)
            for (n_ck, first_b) in ((12, "z"), (11, "x"))
                ckdir = joinpath(dir, "ck$(n_ck)")
                mkpath(ckdir)
                run_metts_chain(tb3b.prob, 4.0, prop, AlternatingXZBasis(); n_steps = n_ck, rng = Xoshiro(99),
                    seed_mode = :cold_dmrg, ψ_gs = tb3b.ψ_gs, checkpoint_path = joinpath(ckdir, "chain_0001.jls"),
                    checkpoint_every = n_ck)
                # uninterrupted reference chain: steps n_ck + 1 (first basis) and n_ck + 2 (other)
                full = run_metts_chain(tb3b.prob, 4.0, prop, AlternatingXZBasis(); n_steps = n_ck + 2,
                    rng = Xoshiro(99), seed_mode = :cold_dmrg, ψ_gs = tb3b.ψ_gs)
                cfg = withenv(env..., "ITE_PROBE_CKPT_DIR" => ckdir) do
                    drvB.parse_zx_config([joinpath(dir, "out$(n_ck)")])
                end
                res = drvB.run_probe_zx_arms(cfg)
                lines = readlines(res.csv)
                @test lines[1] == hdr && length(lines) == 8
                @test basename(res.csv) == "probe_zx_arms_U8_b4_task1.csv"
                rows = Dict(r.arm => r for r in res.rows)
                @test sort(collect(keys(rows))) == sort(["z_prod", "z_ref", "z_mdqn16", "z_n4", "z_clamped", "x_prod", "x_n4"])
                @test all(r -> r.status == "ok", res.rows)
                other_b = first_b == "z" ? "x" : "z"
                @test res.provenance[Symbol(first_b)] == "checkpoint:chain_0001.jls:step=$(n_ck):direct_$(first_b)"
                @test res.provenance[Symbol(other_b)] == "checkpoint:chain_0001.jls:step=$(n_ck):$(first_b)_prod_to_$(other_b)"
                for (b, rec) in ((first_b, full.records[n_ck + 1]), (other_b, full.records[n_ck + 2]))
                    rp = rows["$(b)_prod"]
                    @test rec.used_qn == (b == "z")
                    # Production arm == production code path, bit for bit.  Exception: a
                    # checkpointed dense X state (odd step) is rebound to the probe's fresh
                    # site indices (as on a production resume), and dense contractions then
                    # round differently (relative ~1e-11 here); the production beta = 128
                    # checkpoints are at step 50, i.e. Z, where both paths are exact.
                    if n_ck == 11 && b == "x"
                        @test isapprox(rp.D, rec.observable; rtol = 1e-9)
                        @test isapprox(rp.E_rel, rec.energy_rel; rtol = 1e-9)
                        @test isapprox(rp.truncerr_sum, rec.truncerr_sum; rtol = 1e-3)
                    else
                        @test rp.D == rec.observable && rp.E_rel == rec.energy_rel
                        @test rp.truncerr_sum == rec.truncerr_sum
                        @test rp.max_qn_shift_ratio == rec.max_qn_shift_ratio
                    end
                    @test rp.peak_chi == rec.peak_chi_state && rp.qn_bisections == rec.qn_bisections
                    @test 0.0 <= rp.infidelity_vs_prod <= 1e-14 && rp.dD_vs_prod == 0.0
                end
                @test rows["z_ref"].infidelity_vs_ref <= 1e-14 && rows["x_n4"].infidelity_vs_ref <= 1e-14
                @test rows["z_prod"].infidelity_vs_ref >= 0.0 && isfinite(rows["z_prod"].infidelity_vs_ref)
                @test rows["z_prod"].maxdim_qn == 4 && rows["z_mdqn16"].maxdim_qn == 16 && rows["z_ref"].maxdim_qn == 16
                @test rows["z_n4"].n_sub == 4 && rows["z_ref"].n_sub == 4 && rows["x_n4"].n_sub == 4 && rows["x_prod"].n_sub == 2
                @test rows["z_clamped"].qn_shift_rule == "clamped" && rows["z_prod"].qn_shift_rule == "unclamped"
                @test all(r -> r.basis == string(r.arm[1]) && r.ref_arm == (r.basis == "z" ? "z_ref" : "x_n4"), res.rows)
                @test all(r -> isfinite(r.dD_vs_prod) && r.wall_s >= 0.0, res.rows)
                # the refined arms really change the state (production Z saturates at 4)
                @test rows["z_prod"].peak_chi == 4 && rows["z_mdqn16"].peak_chi > 4
                @test rows["z_mdqn16"].infidelity_vs_prod > 1e-10 && rows["z_n4"].infidelity_vs_prod > 1e-10
                @test rows["x_n4"].infidelity_vs_prod > 1e-10
                @test rows["z_prod"].truncerr_max > rows["z_mdqn16"].truncerr_max
            end
            # option validation
            cfg_bad = withenv(env..., "ITE_PROBE_CKPT_DIR" => joinpath(dir, "ck12"), "ITE_PROBE_MAXDIM_QN_ALT" => "4") do
                drvB.parse_zx_config([joinpath(dir, "out_bad")])
            end
            @test_throws ArgumentError drvB.run_probe_zx_arms(cfg_bad)

            # qn_shift_rule = :clamped takes effect when E_before > safe_shift_eta / c
            ϕ_hot = product_mps_from_sample(tb3b.prob.sites_qn, [j <= 2 ? 2 : 1 for j in 1:length(tb3b.prob.sites_qn)])
            p_un = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 16, cutoff = 1e-11)
            p_cl = TrapezoidPropagator(tau1 = 0.05, n = 2, maxdim = 16, cutoff = 1e-11, qn_shift_rule = :clamped)
            e_un = evolve_metts(tb3b.prob, ϕ_hot, 16.0, p_un)
            e_cl = evolve_metts(tb3b.prob, ϕ_hot, 16.0, p_cl)
            @test e_un.used_qn && e_cl.used_qn
            @test abs(e_cl.energy_rel - e_un.energy_rel) > 1e-8
        end
    end

    @testset "R-22 aggregate post-burn-in QN pole-ratio gate" begin
        drv = _AndersonProbeDriverTest
        hdr = "step,observable,energy_rel,peak_chi_state,peak_chi_stage,used_qn,evolve_s,collapse_s,qn_bisections,max_qn_shift_ratio"

        mktempdir() do dir
            # 1. Pass case: hot step-1 transient (srat = 1.85 > 0.6) inside burn_in = 2 is accepted;
            #    all post-burn-in steps stay <= 0.35 <= safe_shift_eta = 0.6
            pass_dir = joinpath(dir, "pass_run")
            mkpath(joinpath(pass_dir, "chains"))
            for cid in 1:2
                open(joinpath(pass_dir, "chains", "chain_$(lpad(cid, 4, '0')).csv"), "w") do io
                    println(io, hdr)
                    for st in 1:6
                        srat = (st == 1 && cid == 2) ? 1.85 : (isodd(st) ? 0.35 : 0.0)
                        used_qn = isodd(st) ? 1 : 0
                        obs = 0.059 + 1e-4 * cid + 1e-5 * st
                        println(io, "$st,$obs,0.03,120,120,$used_qn,1.0,0.01,0,$srat")
                    end
                end
            end
            cfg_pass = withenv(
                "ITE_STAGE" => "aggregate",
                "ITE_NB" => "3",
                "ITE_U" => "8",
                "ITE_BETA" => "4",
                "ITE_STEPS_PER_CHAIN" => "6",
                "ITE_BURN_IN" => "2",
                "ITE_SAFE_SHIFT_ETA" => "0.6",
            ) do
                drv._parse_config([pass_dir])
            end
            res_pass = drv.run_stage_aggregate(cfg_pass)
            @test res_pass.qn_pole_gate_passed
            @test res_pass.post_bi_qn_srat_violations == 0
            @test isapprox(res_pass.post_bi_max_qn_srat, 0.35; atol = 1e-12)
            lines_pass = readlines(res_pass.summary_path)
            @test length(lines_pass) == 2
            cols_pass = split(lines_pass[1], ',')
            vals_pass = split(lines_pass[2], ',')
            row_pass = Dict(cols_pass .=> vals_pass)
            @test row_pass["qn_pole_gate"] == "PASS"
            @test parse(Int, row_pass["post_bi_qn_srat_violations"]) == 0
            @test isapprox(parse(Float64, row_pass["post_bi_max_qn_srat"]), 0.35; atol = 1e-6)
            @test isapprox(parse(Float64, row_pass["safe_shift_eta"]), 0.6; atol = 1e-6)

            # 2. Fail case: one post-burn-in step exceeds safe_shift_eta = 0.6 -> writes FAIL
            #    + count to metts_summary.csv and throws an ErrorException (non-zero CLI exit)
            fail_dir = joinpath(dir, "fail_run")
            mkpath(joinpath(fail_dir, "chains"))
            for cid in 1:2
                open(joinpath(fail_dir, "chains", "chain_$(lpad(cid, 4, '0')).csv"), "w") do io
                    println(io, hdr)
                    for st in 1:6
                        srat = (st == 5 && cid == 1) ? 0.75 : (isodd(st) ? 0.25 : 0.0)
                        used_qn = isodd(st) ? 1 : 0
                        obs = 0.059 + 1e-4 * cid + 1e-5 * st
                        println(io, "$st,$obs,0.03,120,120,$used_qn,1.0,0.01,0,$srat")
                    end
                end
            end
            cfg_fail = withenv(
                "ITE_STAGE" => "aggregate",
                "ITE_NB" => "3",
                "ITE_U" => "8",
                "ITE_BETA" => "4",
                "ITE_STEPS_PER_CHAIN" => "6",
                "ITE_BURN_IN" => "2",
                "ITE_SAFE_SHIFT_ETA" => "0.6",
            ) do
                drv._parse_config([fail_dir])
            end
            @test_throws ErrorException drv.run_stage_aggregate(cfg_fail)
            fail_summary = joinpath(fail_dir, "metts_summary.csv")
            @test isfile(fail_summary)
            lines_fail = readlines(fail_summary)
            row_fail = Dict(split(lines_fail[1], ',') .=> split(lines_fail[2], ','))
            @test row_fail["qn_pole_gate"] == "FAIL"
            @test parse(Int, row_fail["post_bi_qn_srat_violations"]) == 1
            @test isapprox(parse(Float64, row_fail["post_bi_max_qn_srat"]), 0.75; atol = 1e-6)
        end
    end

    include(joinpath(@__DIR__, "test_refv4_merge.jl"))
    include(joinpath(@__DIR__, "test_bug_fig1.jl"))
end
