# T1: Telum primitives against dense arrays (Float64 and ComplexF64).
#
# Templates are tensors with several sectors and multiplicities: the SU(2)
# Heisenberg L = 8 ground state (site tensor, two-site tensor) and a
# U(1)_N x SU(2)_S Hubbard L = 4 state.  `randomize` keeps their sector
# structure and draws random reduced tensors.

_inds(q::AbstractTLArray) = collect(copy(q).inds)
_spaces(q::AbstractTLArray) = collect(copy(q).spaces)
"""Dense array of `q` with its legs permuted to the order of `inds_ref`."""
dense_in(q::AbstractTLArray, inds_ref) = permutedims(dense(q), leg_perm(_inds(q), collect(inds_ref)))

const PRIM_RNG = Random.Xoshiro(20261221)

const HUB4 = let
    Hh = hubbard_mpo(4; t=1.0, U=4.0, mu=2.0)
    ψh, _ = init_mps_ed(Hh, 8)
    (; H=Hh, ψ=ψh)
end

const TEMPLATES = (
    ("SU2 site", HEIS8.ψ[4]),
    ("SU2 two-site", copy(HEIS8.ψ[4] * HEIS8.ψ[5])),
    ("U1xSU2 two-site", copy(HUB4.ψ[2] * HUB4.ψ[3])),
)

@testset "T1 primitives" begin
    for (name, tmpl) in TEMPLATES, T in (Float64, ComplexF64)
        @testset "$name $T" begin
            a = randomize(PRIM_RNG, tmpl, T)
            b = randomize(PRIM_RNG, tmpl, T)
            da, db = dense(a, ComplexF64), dense(b, ComplexF64)
            @test eltype(a) == T

            # +, also with the second operand's legs permuted
            @test dense_in(a + b, _inds(a)) ≈ da + db
            p = reverse(1:ndims(b))
            @test dense_in(a + permutedims(b, Tuple(p)), _inds(a)) ≈ da + db

            # scalar *, real and complex scalars
            for c in (-1.7, 0.3 - 0.8im)
                @test dense_in(c * a, _inds(a)) ≈ c .* da
            end

            # inner product and norm
            @test (a' * b)[] ≈ dot(da, db)
            @test norm(a) ≈ norm(da)
            @test real((a' * a)[]) ≈ norm(a)^2
        end
    end

    @testset "contraction $Ta x $Tb" for Ta in (Float64, ComplexF64), Tb in (Float64, ComplexF64)
        A = randomize(PRIM_RNG, HEIS8.ψ[4], Ta)
        B = randomize(PRIM_RNG, HEIS8.ψ[5], Tb)
        C = A * B
        Cd, cinds, _ = dense_contract(dense(A, ComplexF64), _inds(A), _spaces(A),
                                      dense(B, ComplexF64), _inds(B), _spaces(B))
        @test eltype(C) == promote_type(Ta, Tb)
        @test dense_in(C, cinds) ≈ Cd
        # Hubbard tensors (U(1)_N x SU(2)_S): environment-like contraction with an MPO tensor
        X = randomize(PRIM_RNG, HUB4.ψ[2], Ta)
        W = HUB4.H[2]
        XW = X * W
        XWd, xwinds, _ = dense_contract(dense(X, ComplexF64), _inds(X), _spaces(X),
                                        dense(W, ComplexF64), _inds(W), _spaces(W))
        @test dense_in(XW, xwinds) ≈ XWd
    end

    @testset "oplus $T" for T in (Float64, ComplexF64)
        a = randomize(PRIM_RNG, HEIS8.ψ[4], T)
        b = randomize(PRIM_RNG, HEIS8.ψ[4], T)
        # vector oplus along the right bond leg: Gram matrices over that leg add up
        C = oplus(AbstractTLArray[a, b], 3)
        gram(x) = Array(contract_sparse(x, conj.(x), (3,), (3,)))
        @test gram(dense_in(C, _inds(a))) ≈ gram(dense(a, ComplexF64)) + gram(dense(b, ComplexF64))
        dims(q, leg) = Dict(first.(q.spaces[leg]) .=> last.(q.spaces[leg]))
        @test dims(C, 3) == mergewith(+, dims(a, 3), dims(b, 3))
        @test norm(C)^2 ≈ norm(a)^2 + norm(b)^2
        # matrix oplus, block diagonal on (left bond, right bond): singular values are the union
        M = Matrix{AbstractTLArray}(undef, 2, 2)
        M[1, 1] = a
        M[2, 2] = b
        Cb = oplus(M, (1, 3))
        sv(x) = sort(svdvals(reshape(x, size(x, 1) * size(x, 2), :)); rev=true)
        @test sv(dense_in(Cb, _inds(a))) ≈ sort(vcat(sv(dense(a, ComplexF64)), sv(dense(b, ComplexF64))); rev=true)
    end

    @testset "truncation_rank rules" begin
        # per-state weights p = s^2 = [.5, .2, .1, .1, .05, .05] (U(1): d = 1)
        s = sqrt.([0.5, 0.2, 0.1, 0.1, 0.05, 0.05]); d = ones(Int, 6)
        @test truncation_rank(s, d; cutoff=0.12) == 4
        @test truncation_rank(s, d; cutoff=0.12, rule=:itensor) == 4
        # the cut falls inside the degenerate pair (.05, .05): :exact splits it,
        # :itensor (NDTensors truncate!) drops it whole
        @test truncation_rank(s, d; cutoff=0.07) == 5
        @test truncation_rank(s, d; cutoff=0.07, rule=:itensor) == 4
        @test truncation_rank(s, d; cutoff=0.0) == 6
        @test truncation_rank(s, d; cutoff=0.0, maxdim=3) == 3
        @test truncation_rank(s, d; cutoff=1.0) == 1
        # multiplets: weight d s^2, maxdim counts states, maxmult multiplets
        sm = sqrt.([0.3, 0.1, 0.05]); dm = [1, 3, 5]      # weights .3, .3, .25
        @test truncation_rank(sm, dm; cutoff=0.3) == 2
        @test truncation_rank(sm, dm; cutoff=0.0, maxdim=8) == 2
        @test truncation_rank(sm, dm; cutoff=0.0, maxmult=1) == 1
        # at least one multiplet, even if it alone exceeds maxdim or maxmult = 0
        @test truncation_rank([1.0, 0.5], [3, 1]; maxdim=2) == 1
        @test truncation_rank(sm, dm; cutoff=0.0, maxmult=0) == 1
        @test_throws ArgumentError truncation_rank(sm, dm; rule=:other)
    end

    @testset "truncated svd $name $T" for (name, tmpl) in TEMPLATES[2:3], T in (Float64, ComplexF64)
        Θ = randomize(PRIM_RNG, tmpl, T)
        lids = [1, 2]
        r = svd(Θ, lids, "svdL", "svdR"; get_lists=true)
        entries = sort(vcat(r.kept_list, r.trunc_list); by=e -> -e[1])
        # list entries are per-state singular values with multiplet degeneracy d
        @test sum(e[2] * e[1]^2 for e in entries) ≈ norm(Θ)^2
        sv_states = reduce(vcat, [fill(e[1], e[2]) for e in entries])
        Θd = dense(Θ, ComplexF64)
        sd = svdvals(reshape(Θd, size(Θd, 1) * size(Θd, 2), :))
        @test sv_states ≈ sd[1:length(sv_states)]
        @test all(sd[length(sv_states)+1:end] .< 1e-10 * sd[1])
        @test norm(Θ - r.U * r.S * r.Vd) < 1e-10 * norm(Θ)

        # Nkeep counts multiplets; the reconstruction error is the discarded weight
        k = max(1, length(entries) ÷ 2)
        rk = svd(Θ, lids, "svdL", "svdR"; Nkeep=k, get_lists=true)
        @test length(rk.kept_list) == k
        disc = sum(e[2] * e[1]^2 for e in rk.trunc_list)
        @test norm(Θ - rk.U * rk.S * rk.Vd)^2 ≈ disc rtol = 1e-8
        bond = findleg(rk.U; itag="svdL")
        @test size(dense(rk.U), bond) == sum(e[2] for e in rk.kept_list)

        # adapter: ITensor cutoff (relative discarded weight) and maxdim (states)
        for cutoff in (1e-1, 1e-2)
            U, S, Vd, info = svd_truncate(Θ, lids, "svdL", "svdR"; cutoff)
            w = [e[2] * e[1]^2 for e in entries]
            @test info.discarded <= cutoff
            @test info.nmult == length(entries) || sum(w[info.nmult:end]) / sum(w) > cutoff
            @test norm(Θ - U * S * Vd)^2 / norm(Θ)^2 ≈ info.discarded rtol = 1e-8 atol = 1e-14
        end
        maxdim = sum(e[2] for e in entries) ÷ 2
        U, S, Vd, info = svd_truncate(Θ, lids, "svdL", "svdR"; cutoff=0.0, maxdim)
        @test info.nstates <= maxdim
        @test info.nmult == length(entries) || info.nstates + entries[info.nmult+1][2] > maxdim
        @test size(dense(U), findleg(U; itag="svdL")) == info.nstates
    end
end
