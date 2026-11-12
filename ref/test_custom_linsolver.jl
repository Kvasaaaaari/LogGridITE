#!/usr/bin/env julia
#
# Verification of the reference (custom) linear solver in `custom_linsolver.jl`
# against ITensorMPS's exported `linsolve`, and against the production
# trapezoid step in `../src/trapezoid.jl`.
#
# The two solvers implement the same algorithm (two-site DMRG sweep, right-
# hand side projected into the basis of x, GMRES local solves, SVD truncation
# by discarded weight).  They must therefore give the same state for the same
# settings, up to round-off.
#
# Checks
#   1. one trapezoid step,  N = 10 dense       : custom vs linsolve vs dense
#   2. one trapezoid step,  N = 8  QN          : custom vs linsolve
#   3. large step,          N = 10 dense       : custom vs linsolve
#   4. solvers on a random system A x = b      : custom vs linsolve
#   5. GMRES unit check                        : gmres_solve on a dense system
#
# Usage:
#   cd ref && julia --project=.. test_custom_linsolver.jl
#
# (run from this folder: julia --project=.. test_custom_linsolver.jl)

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "custom_linsolver.jl"))
include(joinpath(@__DIR__, "..", "src", "trapezoid.jl"))

using .CustomLinsolver
const Prod = Trapezoid

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

function heisenberg_mpo(sites)
    N = length(sites)
    os = OpSum()
    for j in 1:(N - 1)
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += 1.0, "Sz", j, "Sz", j + 1
    end
    return MPO(os, sites)
end

function dense_heisenberg(N::Int)
    Sz = [0.5 0.0; 0.0 -0.5]
    Sp = [0.0 1.0; 0.0 0.0]
    Sm = [0.0 0.0; 1.0 0.0]
    Id = Matrix{Float64}(I, 2, 2)
    op_at(op, k) = reduce(kron, [i == k ? op : Id for i in 1:N])
    H = zeros(2^N, 2^N)
    for j in 1:(N - 1)
        H .+= 0.5 .* (op_at(Sp, j) * op_at(Sm, j + 1))
        H .+= 0.5 .* (op_at(Sm, j) * op_at(Sp, j + 1))
        H .+= op_at(Sz, j) * op_at(Sz, j + 1)
    end
    return H
end

# dense vector of an MPS; site 1 is the most significant tensor factor
function mps_to_vector(ψ::MPS)
    s = siteinds(ψ)
    N = length(ψ)
    onehots = [[onehot(s[k] => v) for v in 1:2] for k in 1:N]
    v = zeros(2^N)
    for cfg in Iterators.product(ntuple(_ -> 1:2, N)...)
        idx = 1 + sum((cfg[k] - 1) * 2^(N - k) for k in 1:N)
        T = ITensor(1.0)
        for k in 1:N
            T *= ψ[k] * onehots[k][cfg[k]]
        end
        v[idx] = scalar(T)
    end
    return v
end

mps_energy(ψ::MPS, H::MPO) = real(inner(ψ', H, ψ)) / inner(ψ, ψ)

# overlap "distance" between two states, insensitive to the norm
function state_distance(a::MPS, b::MPS)
    na, nb = norm(a), norm(b)
    return norm(a / na - b / nb)
end

function overlap_error(a::MPS, b::MPS)
    ov = abs(inner(a, b)) / (norm(a) * norm(b))
    return sqrt(max(0.0, 1 - ov^2))
end

# linsolve with the paper's settings, as used in src/trapezoid.jl
function lib_linsolve(H, b, a0, a1; maxdim = 64, cutoff = 1e-10, nsweeps = 1,
                      krylovdim = 10, gmres_maxiter = 1, gmres_tol = 1e-12)
    return ITensorMPS.linsolve(
        H, b, copy(b), a0, a1;
        nsweeps, maxdim, cutoff,
        updater_kwargs = (;
            krylovdim,
            maxiter = gmres_maxiter,
            tol = gmres_tol,
            verbosity = 0,
        )
    )
end

function run_trapezoid(step!, H, ψ, Δτ; shift, maxdim, cutoff, nsweeps = 1, krylovdim = 10)
    if step! === :custom
        return CustomLinsolver.trapezoid_step(
            H, ψ, Δτ; shift, maxdim, cutoff, nsweeps, krylovdim
        )
    else
        return Prod.trapezoid_step(
            H, ψ, Δτ; shift, maxdim, cutoff, nsweeps, krylovdim
        )
    end
end

# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

function main()
    println("="^84)
    println("Reference custom linear solver vs ITensorMPS.linsolve")
    println("="^84)
    println("ITensors     = ", pkgversion(ITensors))
    println("ITensorMPS   = ", pkgversion(ITensorMPS))
    println("Julia        = ", VERSION)
    println()

    # ------------------------------------------------------------------
    # 1. one step, N = 10, dense (compare also with the dense solution)
    # ------------------------------------------------------------------
    N = 10
    Δτ = 0.1
    maxdim, cutoff, nsweeps, krylovdim = 64, 1e-10, 1, 10

    sites = siteinds("S=1/2", N)
    H = heisenberg_mpo(sites)
    ψ0 = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    Hd = dense_heisenberg(N)
    E0 = minimum(eigvals(Symmetric(Hd)))
    c = Δτ / 2
    bA = Prod.trapezoid_rhs(H, ψ0, Δτ; shift = E0, maxdim, cutoff)
    bAv = mps_to_vector(bA)
    xdense = ((1 - c * E0) * I + c * Hd) \ bAv
    xdense ./= norm(xdense)

    println("-"^84)
    println("1. one trapezoid step, N = $N, Δτ = $Δτ, dense")
    println("-"^84)

    res_custom = run_trapezoid(:custom, H, ψ0, Δτ; shift = E0, maxdim, cutoff, nsweeps, krylovdim)
    res_prod = run_trapezoid(:prod, H, ψ0, Δτ; shift = E0, maxdim, cutoff, nsweeps, krylovdim)

    for (name, res) in (("custom ", res_custom), ("linsolve", res_prod))
        v = mps_to_vector(res.state)
        v ./= norm(v)
        @printf(
            "  %s : state distance vs dense = %.3e, energy = %.12f, chi = %d\n",
            name, norm(v - xdense), mps_energy(res.state, H), maxlinkdim(res.state)
        )
    end
    @printf(
        "  custom vs linsolve: |state difference| = %.3e, overlap error = %.3e\n\n",
        state_distance(res_custom.state, res_prod.state),
        overlap_error(res_custom.state, res_prod.state)
    )

    # ------------------------------------------------------------------
    # 2. QN-conserving site indices, N = 8
    # ------------------------------------------------------------------
    println("-"^84)
    println("2. one trapezoid step, N = 8, QN-conserving site indices")
    println("-"^84)
    sq = siteinds("S=1/2", 8; conserve_qns = true)
    Hq = heisenberg_mpo(sq)
    ψq0 = MPS(sq, [isodd(j) ? "Up" : "Dn" for j in 1:8])
    Hdq = dense_heisenberg(8)
    E0q = minimum(eigvals(Symmetric(Hdq)))
    rq_custom = run_trapezoid(:custom, Hq, ψq0, 0.1; shift = E0q, maxdim, cutoff, nsweeps, krylovdim)
    rq_prod = run_trapezoid(:prod, Hq, ψq0, 0.1; shift = E0q, maxdim, cutoff, nsweeps, krylovdim)
    @printf(
        "  custom vs linsolve: |state difference| = %.3e, overlap error = %.3e, chi = %d / %d\n\n",
        state_distance(rq_custom.state, rq_prod.state),
        overlap_error(rq_custom.state, rq_prod.state),
        maxlinkdim(rq_custom.state), maxlinkdim(rq_prod.state)
    )

    # ------------------------------------------------------------------
    # 3. large step on an evolved state, N = 10
    # ------------------------------------------------------------------
    println("-"^84)
    println("3. large step Δτ = 1.25 on a state evolved to τ ≈ 2.5, N = $N")
    println("-"^84)
    ψ = copy(ψ0)
    for dτ in fill(0.3125, 8)
        ψ = Prod.trapezoid_step(H, ψ, dτ; shift = E0, maxdim, cutoff).state
    end
    Δτ2 = 1.25
    r_custom = run_trapezoid(:custom, H, ψ, Δτ2; shift = E0, maxdim, cutoff, nsweeps, krylovdim)
    r_prod = run_trapezoid(:prod, H, ψ, Δτ2; shift = E0, maxdim, cutoff, nsweeps, krylovdim)
    @printf(
        "  custom vs linsolve: |state difference| = %.3e, overlap error = %.3e, chi = %d / %d\n",
        state_distance(r_custom.state, r_prod.state),
        overlap_error(r_custom.state, r_prod.state),
        maxlinkdim(r_custom.state), maxlinkdim(r_prod.state)
    )
    @printf(
        "  custom solver diagnostics: max local res = %.2e, discarded = %.2e, matvecs = %d\n\n",
        r_custom.info.maxlocalres, r_custom.info.maxdiscarded, r_custom.info.nmatvec
    )

    # ------------------------------------------------------------------
    # 4. solvers on a random linear system A x = b (not a trapezoid system)
    # ------------------------------------------------------------------
    println("-"^84)
    println("4. generic linear system A x = b, N = 8 (H used as A, no shift)")
    println("-"^84)
    s8 = siteinds("S=1/2", 8)
    H8 = heisenberg_mpo(s8)
    b8 = random_mps(s8; linkdims = 4)
    normalize!(b8)
    a0, a1 = 4.0, 1.0
    xc = CustomLinsolver.linsolve_mps(H8, b8, a0, a1; maxdim, cutoff, nsweeps, krylovdim)
    xl = lib_linsolve(H8, b8, a0, a1; maxdim, cutoff, nsweeps, krylovdim)
    # residual of the full operator via the library
    info = xc[2]
    @printf(
        "  custom vs linsolve: |state difference| = %.3e, overlap error = %.3e, chi = %d / %d\n",
        state_distance(xc[1], xl), overlap_error(xc[1], xl),
        maxlinkdim(xc[1]), maxlinkdim(xl)
    )
    @printf(
        "  custom: max local res = %.2e, discarded = %.2e, matvecs = %d\n\n",
        info.maxlocalres, info.maxdiscarded, info.nmatvec
    )

    # ------------------------------------------------------------------
    # 5. GMRES unit check on a two-site system (dense reference)
    # ------------------------------------------------------------------
    println("-" ^ 84)
    println("5. gmres_solve unit check: two-site operator")
    println("-" ^ 84)
    s2 = siteinds("S=1/2", 2)
    V = random_itensor(s2[1], s2[2])
    V = V * random_itensor(s2[1]', s2[2]')
    rhs = random_itensor(s2[1], s2[2])
    Aop = Θ -> Θ + 0.5 * mapprime(V * Θ, 1 => 0)

    # dense matrices in the (s1, s2) basis
    basis = [onehot(s2[1] => a) * onehot(s2[2] => b) for a in 1:2 for b in 1:2]
    Amat = [scalar(Aop(e) * f) for f in basis, e in basis]
    bvec = [scalar(rhs * f) for f in basis]
    xref = Amat \ bvec

    xg, ginfo = CustomLinsolver.gmres_solve(Aop, rhs; krylovdim = 10, maxiter = 1)
    xgvec = [scalar(xg * f) for f in basis]
    @printf(
        "  residual = %.2e, converged = %s, matvecs = %d, |x - x_dense| = %.2e\n",
        ginfo.residual, ginfo.converged, ginfo.nmatvec, norm(xgvec - xref)
    )
    println()
    println("done.")
end

main()
