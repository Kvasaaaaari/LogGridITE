# T3: one two-site local linear solve (a0 I + a1 H_eff) x = b with KrylovKit
# through the VectorInterface shim, against a dense solve.

using KrylovKit

"""Right environments down to bond `i + 1`, starting from `environments(mpo, mps)`."""
function local_environments(mpo, mps, i)
    env = environments(mpo, mps)
    for k in length(mps):-1:i+2
        update_right!(env, mpo, mps, k)
    end
    return env
end

"""
Dense matrix of the two-site effective operator on the legs of `x`
(rows: output legs in `x`'s order, columns: input legs, i.e. `x`'s legs with
flipped direction), contracted with the `*` leg rule on dense arrays.
"""
function dense_heff2(Hl, Wi, Wj, Hr, x)
    D, inds, spaces = dense(Hl, ComplexF64), _inds(Hl), _spaces(Hl)
    for W in (Wi, Wj, Hr)
        D, inds, spaces = dense_contract(D, inds, spaces, dense(W, ComplexF64), _inds(W), _spaces(W))
    end
    out = _inds(x)
    flip(ix) = TLIndex(String(ix.itags), ix.dir == '+' ? '-' : '+', ix.plev, 0, ix.dual)
    p = vcat(leg_perm(inds, out), leg_perm(inds, flip.(out)))
    D = permutedims(D, p)
    n = prod(size(D)[1:length(out)])
    return reshape(D, n, n)
end

@testset "T3 local linear solve (KrylovKit $(pkgversion(KrylovKit)) + shim)" begin
    H = HEIS8.H
    i = 4
    ψ = canonicalize!(copy(HEIS8.ψ), i)

    # mixed canonical form keeps the leg orientation (left bond and site in,
    # right bond out) and the state; dense sites are isometries
    @test all([ix.dir for ix in copy(A).inds] == ['+', '+', '-'] for A in ψ)
    @test abs(expect_mpo(H, ψ) - HEIS8.E) <= 1e-12
    @test abs(norm2_mps(ψ) - 1) <= 1e-12
    for k in 1:i-1
        d = dense(ψ[k]); M = reshape(d, :, size(d, 3))
        @test M' * M ≈ I atol = 1e-12
    end
    for k in i+2:length(ψ)
        d = dense(ψ[k]); M = reshape(d, size(d, 1), :)
        @test M * M' ≈ I atol = 1e-12
    end

    env = local_environments(H, ψ, i)
    Hl, Hr = env[i], env[i+3]
    op = x -> apply_heff2(Hl, H[i], H[i+1], Hr, x)
    Θ = copy(ψ[i] * ψ[i+1])
    Hd = dense_heff2(Hl, H[i], H[i+1], Hr, Θ)
    @test norm(Hd - Hd') <= 1e-12 * norm(Hd)

    # shim sanity: zerovector keeps the leg spaces, inner matches dense
    z = VI.zerovector(Θ, ComplexF64)
    @test eltype(z) == ComplexF64 && norm(z) == 0
    @test VI.inner(Θ, Θ) ≈ norm(Θ)^2

    # the operator agrees with its dense matrix
    xr = randomize(PRIM_RNG, Θ, Float64)
    @test vec(dense_in(op(xr), _inds(Θ))) ≈ Hd * vec(dense_in(xr, _inds(Θ)))

    @testset "$T, a0 = $a0, a1 = $a1" for T in (Float64, ComplexF64), (a0, a1) in ((1.0, 0.1), (0.4, 0.25))
        b = randomize(PRIM_RNG, Θ, T)
        b = b / norm(b)
        x, info = linsolve(op, b, VI.zerovector(b), GMRES(; krylovdim=30, maxiter=20, tol=1e-12), a0, a1)
        @test info.converged == 1
        r = a0 * x + a1 * op(x) - b
        @test norm(r) / norm(b) <= 1e-11
        bd = vec(dense_in(b, _inds(Θ)))
        xd = (a0 * I + a1 * Hd) \ bd
        @test norm(vec(dense_in(x, _inds(Θ))) - xd) <= 1e-10 * norm(xd)
    end

    @testset "eigsolve through the shim" begin
        vals, vecs, info = eigsolve(op, Θ, 1, :SR; ishermitian=true, tol=1e-12, krylovdim=30)
        @test info.converged >= 1
        @test vals[1] ≈ eigmin(Hermitian(Hd)) atol = 1e-10
        @test abs(vals[1] - HEIS8.E) <= 1e-10          # converged DMRG: local = global energy
    end
end
