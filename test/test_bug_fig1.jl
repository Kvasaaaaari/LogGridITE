# Tests of ref/bug_fig1.jl (BUG-FIG1): error against a fresh reference, CSV layout, resume,
# stop rule, and the step against that of ref/m7_crossover.jl.
# Included by test/runtests.jl; also runs alone: julia --project=. test/test_bug_fig1.jl

using ITensors, ITensorMPS
using Serialization
using Test

module _BugFig1Test
    include(joinpath(@__DIR__, "..", "ref", "bug_fig1.jl"))
end

@testset "BUG basis change on long chains" begin
    # The old basis of a node, in augmented rows, is an isometry, so every core keeps norm
    # 1.  With M_k contracted instead of built as [I; 0] the defect doubled per site: 2e-10
    # at L = 24, 4e-3 at L = 48, NaN at L = 100.
    B = _BugFig1Test
    L = 48
    sites = siteinds("S=1/2", L; conserve_qns = true)
    H_s = B.heisenberg_mpo(sites; shift = -0.4431 * L)
    ψ = B.neel_mps(sites)
    for _ in 1:2
        ψ, st = B.bug_fig1_step("bugF", H_s, ψ, 0.05; maxdim = 32, cutoff = 1e-10)
        @test maximum(x -> abs(x - 1), st.log.normb) < 1e-12
    end
    # M = Û† Uold and F = Û† Ũ hold for the returned tensors
    U = orthogonalize(random_mps(sites, [isodd(j) ? "Up" : "Dn" for j in 1:L]; linkdims = 4), L)[5]
    a = only(inds(U; tags = "l=5"))
    K = prime(random_itensor(flux(U), inds(U)...), a)
    Uhat, Ut, M, F = B.BUGMPS._augment(U, a, K, uniqueinds(U, a); tag = "Link,bugnew,l=5", rank_tol = 1e-28, new_dir_tol = 1e-12)
    @test !isnothing(Ut) && dim(M) > dim(a)^2
    @test norm(M - dag(Uhat) * U) < 1e-13 && norm(F - dag(Uhat) * Ut) < 1e-13
end

@testset "BUG-FIG1 driver" begin
    B = _BugFig1Test
    m = B.fig1_model(8; maxdim_ref = 64, cutoff_ref = 1e-14)
    τmax, P = 1.0, 3
    steps8 = B.fig1_steps(τmax, P, 8)
    @test [s.tau for s in steps8 if s.substep == 8] == [0.25, 0.5, 1.0]
    @test sum(s.dt for s in steps8) ≈ τmax
    @test Set(B.tau_key(s.tau) for s in B.fig1_steps(τmax, P, 4)) ⊆ Set(B.tau_key(s.tau) for s in steps8)

    # Fresh reference: small two-site TDVP steps at full rank (chi <= 16 for L = 8).
    refs = Dict{Float64, MPS}()
    ψ = m.ψ0
    for s in steps8
        nsub = ceil(Int, s.dt / 0.02)
        ψ = tdvp(m.H_s, -s.dt, ψ; nsteps = nsub, cutoff = 1e-15, normalize = true,
            updater_kwargs = (; krylovdim = 30, tol = 1e-13))
        refs[B.tau_key(s.tau)] = ψ
    end

    mktempdir() do dir
        run(arm, n, sub; kw...) = B.run_bug_fig1(m, refs, arm, n; τmax, P, outdir = mkpath(joinpath(dir, sub)), kw...)
        table(sub, arm, n) = begin
            lines = readlines(joinpath(dir, sub, "bug_fig1_$(arm)_n$(n).csv"))
            @test lines[1] == B.BUG_FIG1_HEADER
            names = split(lines[1], ',')
            @test all(l -> count(==(','), l) == length(names) - 1, lines)
            [Dict(names .=> parse.(Float64, split(l, ','))) for l in lines[2:end]]
        end
        redirect_stdout(devnull) do
            @test run("bugF", 4, "full") == "complete"
            @test run("bugF", 8, "full") == "complete"
            @test run("bug", 4, "full") == "complete"
        end
        r4, r8 = table("full", "bugF", 4), table("full", "bugF", 8)
        @test length(r4) == 12 && length(r8) == 24
        @test [r["tau"] for r in r8] ≈ [s.tau for s in steps8]
        e4, e8 = maximum(r["err"] for r in r4), maximum(r["err"] for r in r8)
        @test e4 < 2e-3
        @test e8 < 0.6 * e4                            # first order at least
        for r in r8
            # the expanded bond may exceed the full rank 16; the QR in the step removes that
            @test r["chi"] <= min(r["chi_exp"], r["chi_aug"]) && r["chi_aug"] <= 16
            @test 0 <= r["trunc_max"] <= r["trunc_sum"] <= 7e-10    # 7 bonds, cutoff 1e-10
            @test r["frac_unconverged"] == 0
            @test r["t_expand"] + r["t_evolve"] + r["t_basis"] + r["t_env"] + r["t_trunc"] <= r["wall_s"] + 1e-3
        end

        # A run cut after 5 steps and continued gives the uninterrupted curve, also if the
        # job died between the row and the checkpoint of a step.
        redirect_stdout(devnull) do
            @test run("bugF", 4, "cut"; max_steps = 5) == "paused"
            csv = joinpath(dir, "cut", "bug_fig1_bugF_n4.csv")
            write(csv, read(csv, String) * last(readlines(csv)) * "\n")
            @test run("bugF", 4, "cut") == "complete"
        end
        cut = table("cut", "bugF", 4)
        @test [r["tau"] for r in cut] == [r["tau"] for r in r4]
        @test maximum(abs(a["E"] - b["E"]) for (a, b) in zip(cut, r4)) < 1e-6
        @test maximum(abs(a["err"] - b["err"]) for (a, b) in zip(cut, r4)) < 0.05 * e4

        # stop rule, no silent mixing of runs, missing reference
        redirect_stdout(devnull) do
            @test run("bugF", 4, "stop"; stop_err = 1e-9) == "stopped"
            @test run("bugF", 4, "stop"; stop_err = 1e-9) == "stopped"
            @test_throws ErrorException run("bugF", 4, "stop"; cutoff = 1e-8)
            rm(joinpath(dir, "stop", "ckpt_bugF_n4.jls"))
            @test_throws ErrorException run("bugF", 4, "stop")
        end
        @test length(readlines(joinpath(dir, "stop", "bug_fig1_bugF_n4.csv"))) == 2
        redirect_stdout(devnull) do
            @test B.run_bug_fig1(m, nothing, "bugF", 4; τmax, P, outdir = mkpath(joinpath(dir, "none"))) == "complete"
        end
        @test all(isnan(r["err"]) for r in table("none", "bugF", 4))
        path = joinpath(dir, "refs.jls")
        serialize(path, refs)
        @test length(B.load_refs(path, m.sites, steps8)) == 24
        @test_throws ErrorException B.load_refs(path, m.sites, B.fig1_steps(τmax, P, 16))
    end

    # Same step as ref/m7_crossover.jl, there with one bond cap for state and expansion.
    ψ = refs[0.5]
    for arm in ("bugF", "bug")
        a, st = B.bug_fig1_step(arm, m.H_s, ψ, 0.125; maxdim = B.MAXDIM, cutoff = 1e-10)
        b, s7 = B.step!(arm, m, ψ, 0.125, m.Λ, 1e-10)
        @test B.overlap_error(a, b; metric = :paper) < 1e-7
        @test maxlinkdim(a) == maxlinkdim(b)
        @test st.chi_aug == s7.chi_aux
    end
    @test_throws ArgumentError B.bug_fig1_step("pbug", m.H_s, ψ, 0.125; maxdim = 20, cutoff = 1e-10)
end
