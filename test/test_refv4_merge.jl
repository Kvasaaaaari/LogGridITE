# Tests of ref/refv4_merge.jl (REF-V4): acceptance table, merge, refusal to overwrite.
# Included by test/runtests.jl; also runs alone: julia --project=. test/test_refv4_merge.jl

using ITensors, ITensorMPS
using Serialization
using Test

module _RefV4MergeTest
    include(joinpath(@__DIR__, "..", "ref", "refv4_merge.jl"))
end

@testset "REF-V4 reference merge" begin
    M = _RefV4MergeTest
    good = [(tau = a.tau, E_new = a.E_1em14, err_v3 = a.err_v3) for a in M.REFV4_ACCEPT]
    with(i; kw...) = [j == i ? merge(r, (; kw...)) : r for (j, r) in enumerate(good)]
    @test isempty(M.refv4_acceptance(good))
    @test length(M.refv4_acceptance(good[1:5])) == 1
    @test length(M.refv4_acceptance(with(3; E_new = good[3].E_new + 2e-6))) == 1
    # the archived v3 energy at tau = 1/8 (job 18131482) misses both energy columns
    @test length(M.refv4_acceptance(with(3; E_new = -30.1605351693))) == 2
    @test isempty(M.refv4_acceptance(with(6; err_v3 = 1.6e-4)))
    @test length(M.refv4_acceptance(with(6; err_v3 = 1.8e-4))) == 1
    @test length(M.refv4_acceptance(with(6; E_new = NaN, err_v3 = NaN))) == 3

    # Two caches with their own site indices, as two julia processes write them.
    L = 6
    s3 = siteinds("S=1/2", L; conserve_qns = true)
    s4 = siteinds("S=1/2", L; conserve_qns = true)
    neel = [isodd(j) ? "Up" : "Dn" for j in 1:L]
    v3 = Dict(τ => random_mps(s3, neel; linkdims = 3) for τ in (1.0, 2.0, 4.0, 8.0))
    new = Dict(τ => random_mps(s4, neel; linkdims = 4) for τ in (1.0, 2.0, 4.0))
    merged = M.refv4_merge(new, v3)
    @test keys(merged) == keys(v3)
    @test all(siteinds(ψ) == s3 for ψ in values(merged))
    @test merged[8.0] === v3[8.0]
    @test inner(merged[2.0], replace_siteinds(new[2.0], s3)) ≈ inner(new[2.0], new[2.0])
    @test_throws ArgumentError M.refv4_merge(Dict(1.0 => new[1.0], 2.0 => new[2.0]), v3)
    @test_throws ArgumentError M.refv4_merge(merge(new, Dict(3.0 => new[1.0])), v3)

    mktempdir() do dir
        p_new, p_v3, p_v4 = joinpath.(dir, ("new.jls", "v3.jls", "v4.jls"))
        open(io -> serialize(io, new), p_new, "w")
        open(io -> serialize(io, v3), p_v3, "w")
        input_bytes = read(p_v3)
        @test redirect_stdout(() -> M.refv4_main([p_new, p_v3, p_v4]), devnull) == 0
        back = open(deserialize, p_v4)
        @test keys(back) == keys(v3)
        @test M.same_tensors(back[8.0], v3[8.0])
        @test !M.same_tensors(back[4.0], v3[4.0])
        @test read(p_v3) == input_bytes
        check = readlines(joinpath(dir, "refv4_check.csv"))
        @test check[1] == "tau,E_new,E_v3,chi_new,chi_v3,err_v3_vs_new"
        @test length(check) == 4
        @test_throws ErrorException M.refv4_main([p_new, p_v3, p_v4])
        @test_throws ErrorException M.refv4_main([p_v3, p_v3, joinpath(dir, "x.jls")])

        # a NaN state above the table's range, and a dangling link in place of v4
        nan = copy(new[4.0])
        nan[1] = NaN * nan[1]
        p_nan = joinpath(dir, "nan.jls")
        open(io -> serialize(io, merge(new, Dict(4.0 => nan))), p_nan, "w")
        @test redirect_stdout(() -> M.refv4_main([p_nan, p_v3, joinpath(dir, "y.jls")]), devnull) == 1
        @test !ispath(joinpath(dir, "y.jls"))
        symlink(joinpath(dir, "nowhere"), joinpath(dir, "z.jls"))
        @test_throws ErrorException M.refv4_main([p_new, p_v3, joinpath(dir, "z.jls")])

        # L = 100 states that miss the table: exit status 1, check file but no v4
        s100 = siteinds("S=1/2", 100; conserve_qns = true)
        ψ100 = MPS(s100, [isodd(j) ? "Up" : "Dn" for j in 1:100])
        early = Dict(a.tau => ψ100 for a in M.REFV4_ACCEPT)
        q_new, q_v3, q_v4 = joinpath.(dir, ("new100.jls", "v3_100.jls", "v4_100.jls"))
        open(io -> serialize(io, early), q_new, "w")
        open(io -> serialize(io, merge(early, Dict(8.0 => ψ100))), q_v3, "w")
        @test redirect_stdout(() -> M.refv4_main([q_new, q_v3, q_v4]), devnull) == 1
        @test !ispath(q_v4)
        @test length(readlines(joinpath(dir, "refv4_check.csv"))) == 7
    end
end
