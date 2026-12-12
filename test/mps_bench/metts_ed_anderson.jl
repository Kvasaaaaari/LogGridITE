#!/usr/bin/env julia
#
# Stratified falsification and exact-diagonalization validation suite for the
# Anderson Impurity Model + METTS engine.
#
# Verifies:
#   1. Dual-geometry parity (`:two_branch_fermion` with separate NfUp/NfDn QNs
#      vs `:electron` Wolf star vs exact full-spectrum ED) on N_B = 3, 4.
#   2. Grand-canonical thermal unbiasedness at β ∈ {2, 8, 16} (overdispersed
#      multi-chain METTS vs exact D_GC(β)), explicitly contrasting against the
#      canonical-sector bias (+27.7% at β = 2) and parity-locked bias (+0.40% at
#      β = 2, +6.82% at β = 8). (At β = 32 on finite N_B = 3, the odd-parity
#      Boltzmann weight drops to p_odd ≈ 9e-4 < 1/200, requiring thousands of
#      Z-steps to avoid zero-jump variance collapse.)
#   3. Excited Z-sector conservation & pole-guard verification at β = 1024
#      (τ_max = 512) for both Trapezoid and L-stable Radau IIA.
#   4. Frozen 29-site `adapol` bath integrity and L = 30 / L = 60 MPO bond-dim
#      verification (MPO construction only; respects local L <= 16 compute rule).
#
# Run:
#   julia --project=. test/mps_bench/metts_ed_anderson.jl

using ImaginaryTimeEvo
using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf
using Random
using Test

BLAS.set_num_threads(1)
ITensors.NDTensors.Strided.disable_threads()
ITensors.disable_threaded_blocksparse()

include(joinpath(@__DIR__, "anderson_common.jl"))

function run_anderson_ed_validation(; U::Float64 = 8.0, betas = [2.0, 8.0, 16.0], n_chains::Int = 4, n_steps::Int = 116, burn_in::Int = 16)
    println("=== Anderson Impurity Model METTS ED Validation (U = $U) ===")

    @testset "Anderson METTS ED falsification & parity suite" begin
        # ------------------------------------------------------------------
        # 1. Dual-geometry ground-state parity & spectral width bound
        # ------------------------------------------------------------------
        for N_B in (3, 4)
            bath = small_anderson_bath(N_B)
            ed = anderson_exact_thermal(bath.eps, bath.V, U, betas)

            tb = build_anderson_metts_problem(bath.eps, bath.V, U; geometry = :two_branch_fermion, hybrid_qn = true)
            el = build_anderson_metts_problem(bath.eps, bath.V, U; geometry = :electron, hybrid_qn = true)

            @printf(
                "\n[Test 1] N_B=%d | E0(ED)=%.8f, TwoBranch=%.8f (var=%.2e, D_H=%d), Electron=%.8f (var=%.2e, D_H=%d)\n",
                N_B, ed.E0, tb.E0, tb.variance, maxlinkdim(tb.prob.H_qn),
                el.E0, el.variance, maxlinkdim(el.prob.H_qn)
            )
            @test abs(tb.E0 - ed.E0) < 1e-10
            @test abs(el.E0 - ed.E0) < 1e-10
            @test abs(tb.D0 - ed.D0) < 1e-8
            @test abs(el.D0 - ed.D0) < 1e-8
            @test tb.variance < 1e-10
            @test el.variance < 1e-10
            @test maxlinkdim(tb.prob.H_qn) <= 4
            @test maxlinkdim(el.prob.H_qn) <= 6
            @test tb.Lambda >= ed.Lambda - 1e-10
        end

        # ------------------------------------------------------------------
        # 2. Grand-canonical unbiasedness vs exact ED & parity-locked bias
        # ------------------------------------------------------------------
        bath3 = small_anderson_bath(3)
        ed3 = anderson_exact_thermal(bath3.eps, bath3.V, U, betas)
        tb3 = build_anderson_metts_problem(bath3.eps, bath3.V, U; geometry = :two_branch_fermion, hybrid_qn = true)
        el3 = build_anderson_metts_problem(bath3.eps, bath3.V, U; geometry = :electron, hybrid_qn = true)

        println("\n[Test 2] Grand-canonical METTS vs Exact ED (N_B=3, U=$U, C=$n_chains overdispersed chains):")
        # Demonstrate sector-trapping biases against exact block-diagonal ED:
        # at β = 2 canonical (N, Sz) locking errs by +27.7% and parity locking by +0.40%;
        # at β = 8 parity locking errs by +6.82% and canonical locking by +11.1%.
        rel_par_b2 = (ed3.by_beta[2.0].D_parity_gs - ed3.by_beta[2.0].D_gc) / ed3.by_beta[2.0].D_gc
        rel_can_b2 = (ed3.by_beta[2.0].D_canonical - ed3.by_beta[2.0].D_gc) / ed3.by_beta[2.0].D_gc
        rel_par_b8 = (ed3.by_beta[8.0].D_parity_gs - ed3.by_beta[8.0].D_gc) / ed3.by_beta[8.0].D_gc
        @test 0.003 < rel_par_b2 < 0.005
        @test rel_can_b2 > 0.25
        @test rel_par_b8 > 0.06

        arms = [
            ("TwoBranch+Trap(n=4)", tb3, TrapezoidPropagator(tau1 = 0.02, n = 4, maxdim = 64, cutoff = 1e-10, nsweeps = 1, krylovdim = 10, gmres_tol = 1e-6)),
            ("TwoBranch+Radau(p=3)", tb3, SpectralPropagator(tau1 = 0.02, p = 3, collocation = :radau_iia, maxdim = 64, cutoff = 1e-10, nsweeps = 2, krylovdim = 10, gmres_tol = 1e-6)),
            ("Electron+Trap(n=4)", el3, TrapezoidPropagator(tau1 = 0.02, n = 4, maxdim = 64, cutoff = 1e-10, nsweeps = 1, krylovdim = 10, gmres_tol = 1e-6)),
        ]
        basis = AlternatingXZBasis()

        for β in betas
            ref = ed3.by_beta[β]
            for (aname, bundle, prop) in arms
                chains = Vector{Vector{Float64}}(undef, n_chains)
                for c in 1:n_chains
                    seed_mode = isodd(c) ? :cold_dmrg : :hot_random
                    rng = Xoshiro(777 + 10007 * c + round(Int, 100 * β))
                    res = run_metts_chain(bundle.prob, β, prop, basis; n_steps, rng, seed_mode, ψ_gs = bundle.ψ_gs)
                    chains[c] = res.observables
                end
                agg = aggregate_chains(chains; burn_in)
                z_gc = abs(agg.mean - ref.D_gc) / max(agg.se, 1e-12)
                @printf(
                    "  β=%-4.1f | %-20s | D_METTS=%.6f ± %.6f | D_GC=%.6f (D_par=%.6f) | z=%.2f | τ_int=%.2f | R̂=%.3f\n",
                    β, aname, agg.mean, agg.ci95, ref.D_gc, ref.D_parity_gs, z_gc, agg.tau_int_mean, agg.rhat
                )
                @test z_gc <= 3.5
                @test agg.rhat < 1.25
            end
        end

        # ------------------------------------------------------------------
        # 3. Excited Z-sector conservation & pole-guard check at β = 1024
        # ------------------------------------------------------------------
        println("\n[Test 3] Excited Z-sector (N_up=1, N_dn=1 vs GS N=4) conservation at β = 1024 (τ_max = 512):")
        # Build exact N_up=1, N_dn=1 sector ground state energy via DMRG in that sector
        # Site layout for TwoBranch N_B=3 (L=8): 1..3 = bath_up, 4 = d_up, 5 = d_dn, 6..8 = bath_dn
        samp_exc = [1, 1, 1, 2, 2, 1, 1, 1] # only impurity doubly occupied -> N_up=1, N_dn=1
        ϕ_exc = product_mps_from_sample(tb3.sites_qn, samp_exc)
        flux_exc = flux(ϕ_exc)
        E_sec_rel, ψ_sec = dmrg(tb3.prob.H_qn, ϕ_exc; nsweeps = 10, maxdim = [20, 60], cutoff = 1e-12, outputlevel = 0)
        D_sec = measure_double_occupancy(ψ_sec, tb3.meta)

        for (sname, prop) in [
            ("Trap(n=4,sw=1)", TrapezoidPropagator(tau1 = 0.01, n = 4, maxdim = 64, cutoff = 1e-10, nsweeps = 1, krylovdim = 10, gmres_tol = 1e-8)),
            ("Radau(p=3,sw=2)", SpectralPropagator(tau1 = 0.01, p = 3, collocation = :radau_iia, maxdim = 64, cutoff = 1e-10, nsweeps = 2, krylovdim = 10, gmres_tol = 1e-8)),
        ]
            ev = evolve_metts(tb3.prob, ϕ_exc, 1024.0, prop)
            D_ev = measure_double_occupancy(ev.state, tb3.meta)
            @printf(
                "  %-16s | used_qn=%s | flux preserved=%s | E_rel=%.8f (exact sector E_min-E0=%.8f, diff=%.2e) | |ΔD|=%.2e\n",
                sname, string(ev.used_qn), string(flux(ev.state) == flux_exc),
                ev.energy_rel, E_sec_rel, abs(ev.energy_rel - E_sec_rel), abs(D_ev - D_sec)
            )
            @test ev.used_qn
            @test flux(ev.state) == flux_exc
            @test abs(ev.energy_rel - E_sec_rel) < 1e-6
            @test abs(D_ev - D_sec) < 1e-6
        end

        # Test 3b: Multi-scale excited QN sector (N_B = 7, L = 16) cooling falsification:
        # verifies Radau(qn_dynamic_shift=true, qn_substeps=2) and Trap(n=4) match exact sector
        # ground state at β = 128, whereas unshifted Radau(qn_dynamic_shift=false) stalls (>10% D error).
        println("\n[Test 3b] Multi-scale excited QN-sector cooling (N_B=7, L=16, β=128):")
        bath7 = small_anderson_bath(7)
        tb7 = build_anderson_metts_problem(bath7.eps, bath7.V, U; geometry = :two_branch_fermion, hybrid_qn = true, dmrg_maxdim = [20, 60, 120])
        samp7 = fill(1, tb7.meta.L)
        pos_u7 = [s for (b, s) in tb7.meta.bath_up_map if bath7.eps[b] > 0.0]
        pos_d7 = [s for (b, s) in tb7.meta.bath_dn_map if bath7.eps[b] > 0.0]
        samp7[pos_u7[1]] = 2; samp7[pos_d7[1]] = 2
        samp7[tb7.meta.j_up] = 2; samp7[tb7.meta.j_dn] = 2
        ϕ7 = product_mps_from_sample(tb7.sites_qn, samp7)
        E7_sec, ψ7_sec = dmrg(tb7.prob.H_qn, ϕ7; nsweeps = 10, maxdim = [20, 60, 120], cutoff = 1e-12, outputlevel = 0)
        D7_sec = measure_double_occupancy(ψ7_sec, tb7.meta)
        ev7_tr = evolve_metts(tb7.prob, ϕ7, 128.0, TrapezoidPropagator(tau1 = 0.01, n = 4, maxdim = 120, cutoff = 1e-10, nsweeps = 1, gmres_tol = 1e-8))
        ev7_rd = evolve_metts(tb7.prob, ϕ7, 128.0, SpectralPropagator(tau1 = 0.01, p = 3, collocation = :radau_iia, maxdim = 120, cutoff = 1e-10, nsweeps = 2, gmres_tol = 1e-8))
        ev7_bad = evolve_metts(tb7.prob, ϕ7, 128.0, SpectralPropagator(tau1 = 0.01, p = 3, collocation = :radau_iia, maxdim = 120, cutoff = 1e-10, nsweeps = 2, gmres_tol = 1e-8, qn_dynamic_shift = false))
        D7_tr = measure_double_occupancy(ev7_tr.state, tb7.meta)
        D7_rd = measure_double_occupancy(ev7_rd.state, tb7.meta)
        D7_bad = measure_double_occupancy(ev7_bad.state, tb7.meta)
        @printf(
            "  N_B=7 (ΔE=%.4f) | Trap: dE=%.2e |ΔD|=%.2e | Radau(qn_dyn): dE=%.2e |ΔD|=%.2e | Radau(unshifted bad): dE=%.2e rel_err(D)=%.1f%%\n",
            E7_sec, abs(ev7_tr.energy_rel - E7_sec), abs(D7_tr - D7_sec),
            abs(ev7_rd.energy_rel - E7_sec), abs(D7_rd - D7_sec),
            abs(ev7_bad.energy_rel - E7_sec), 100.0 * abs(D7_bad - D7_sec) / D7_sec
        )
        @test abs(ev7_tr.energy_rel - E7_sec) < 1e-6 && abs(D7_tr - D7_sec) < 1e-6
        @test abs(ev7_rd.energy_rel - E7_sec) < 1e-6 && abs(D7_rd - D7_sec) < 1e-6
        @test abs(D7_bad - D7_sec) / D7_sec > 0.05

        # Verify explicit pole guards fire when called with unsafe positive residual shift
        ϕ_d = seed_initial_state(Xoshiro(11), tb3.prob; mode = :hot_x_random).state
        @test_throws ArgumentError trapezoid_step(tb3.prob.H_dense, ϕ_d, 2.0; shift = 1.5, check_hpd_shift = true)
        @test_throws ArgumentError spectral_step(tb3.prob.H_dense, ϕ_d, 2.0; p = 3, collocation = :radau_iia, shift = 5.0, check_hpd_shift = true)

        # ------------------------------------------------------------------
        # 4. Frozen 29-site adapol bath integrity & MPO bond dimensions
        # ------------------------------------------------------------------
        println("\n[Test 4] Frozen 29-site adapol bath integrity & MPO compression check:")
        bath29 = load_anderson_bath()
        @test bath29.N_B == 29
        @test isapprox(sum(bath29.V2), 1.0; atol = 1e-5)
        @test maximum(abs.(bath29.eps .+ reverse(bath29.eps))) < 1e-14
        @test maximum(abs.(bath29.V .- reverse(bath29.V))) < 1e-14
        @test bath29.eps[15] == 0.0

        s_el29 = anderson_sites(29; geometry = :electron, conserve_qns = true)
        H_el29 = anderson_mpo(s_el29, bath29.eps, bath29.V, U; geometry = :electron).H
        s_tb29 = anderson_sites(29; geometry = :two_branch_fermion, conserve_qns = true)
        H_tb29 = anderson_mpo(s_tb29, bath29.eps, bath29.V, U; geometry = :two_branch_fermion).H
        @printf(
            "  N_B=29 | sum(V^2)=%.10f | Electron(L=30) D_H=%d | TwoBranch(L=60) D_H=%d (center=%d)\n",
            sum(bath29.V2), maxlinkdim(H_el29), maxlinkdim(H_tb29), linkdim(H_tb29, 30)
        )
        @test maxlinkdim(H_el29) == 6
        @test maxlinkdim(H_tb29) == 4
        @test linkdim(H_tb29, 30) == 3
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_anderson_ed_validation()
end
