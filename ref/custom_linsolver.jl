# ---------------------------------------------------------------------------
# Reference (educational) linear solver for (a0 I + a1 H)|x> = |b>, written
# as an explicit two-site DMRG-style sweep, and used as an alternative to
# ITensorMPS's exported `linsolve`.
#
# ---------------------------------------------------------------------------
# READ THIS FIRST
# ---------------------------------------------------------------------------
# This file is a REFERENCE IMPLEMENTATION, kept for documentation, numerical
# experiments and teaching.  It is NOT the production code path.
#
# ITensorMPS already ships this solver as the exported function
# `ITensorMPS.linsolve` (see ITensorMPS `src/solvers/linsolve.jl`), which uses
#     ProjMPO + ReducedLinearProblem + ReducedConstantTerm   (projected problem)
#     KrylovKit GMRES local solves
#     replacebond!                                           (SVD + truncation)
# The implementation below reproduces the same algorithm (Appendix B of
# Zima et al., arXiv:2606.02930) from scratch with the documented ITensor
# interface.  The production code, `src/trapezoid.jl`, delegates to
# `ITensorMPS.linsolve`; use this file only when you want to see / modify the
# internals of the sweep or of the GMRES.
#
# The two solvers agree to round-off on the trapezoid linear systems used in
# `test_custom_linsolver.jl` (see custom_linsolver.md, Sec. 8).
# ---------------------------------------------------------------------------
#
# What is implemented
# -------------------
#   gmres_solve      restarted GMRES for ITensors (matrix-free local solver)
#   linsolve_mps!    (a0 I + a1 H)|x> = |b> by two-site DMRG-style sweeps:
#                      - x in mixed-canonical form at each bond,
#                      - b projected into the same basis (b_eff),
#                      - local problem solved with gmres_solve,
#                      - SVD split and truncation (cutoff / maxdim).
#   linsolve_mps     out-of-place wrapper returning (x, info)
#   trapezoid_step   the trapezoid step of Zima et al. Eq. (4) built on top
#                    of the solver above (so that it can be compared
#                    side by side with src/trapezoid.jl)
# ---------------------------------------------------------------------------
module CustomLinsolver

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf

export gmres_solve, linsolve_mps!, linsolve_mps, trapezoid_step, trapezoid_rhs

# ===========================================================================
# GMRES on ITensors
# ===========================================================================

"""
    gmres_solve(A, b; x0=nothing, krylovdim=10, maxiter=1, tol=1e-12)

Solve `A(x) = b` for ITensors with restarted GMRES.

`A` is a matrix-free linear map acting on the index space of `b` (it must
return an ITensor with the same indices).  Starting from `x0` (or the zero
tensor), GMRES builds a Krylov subspace of dimension `krylovdim`, solves the
small least-squares problem, updates the iterate, and restarts at most
`maxiter` times.  This is the local solver used in the two-site DMRG-style
linear solve below; the paper uses `krylovdim = 10` with a single GMRES
call (KrylovKit's `maxiter = 1`, i.e. one Krylov cycle).

`maxiter` is the maximum number of GMRES cycles (the same convention as
KrylovKit's `maxiter`, which ITensorMPS uses for `linsolve`); each cycle
builds a Krylov subspace of dimension `krylovdim`.  `maxiter = 2` therefore
corresponds to one *restart* after the first cycle.

Return `(x, info)` where `info = (; residual, nmatvec, niter, converged)`.
`residual` is `norm(b - A(x)) / norm(b)`.

The Arnoldi process uses modified Gram-Schmidt with one reorthogonalization
pass, which is enough for these small local problems.
"""
function gmres_solve(
        A, b::ITensor;
        x0 = nothing,
        krylovdim::Int = 10,
        maxiter::Int = 1,
        tol::Real = 1e-12
    )
    T = promote_type(eltype(b), Float64)
    RT = real(T)
    bnorm = norm(b)

    x = isnothing(x0) ? ITensor(zero(T), inds(b)) : copy(x0)
    if bnorm == 0
        return x, (; residual = 0.0, nmatvec = 0, niter = 0, converged = true)
    end

    nmatvec = 0
    niter = 0
    res = one(RT)

    for cycle in 1:maxiter
        r = b - A(x)
        nmatvec += 1
        β = norm(r)
        res = β / bnorm
        res <= tol && break

        V = ITensor[r / β]
        H = zeros(T, krylovdim + 1, krylovdim)
        k = 0

        for j in 1:krylovdim
            w = A(V[j])
            nmatvec += 1

            # modified Gram-Schmidt ...
            for i in 1:j
                h = inner(V[i], w)
                H[i, j] = h
                w = w - h * V[i]
            end
            # ... plus one reorthogonalization pass
            for i in 1:j
                h = inner(V[i], w)
                H[i, j] += h
                w = w - h * V[i]
            end

            H[j + 1, j] = norm(w)
            k = j

            # happy breakdown: the Krylov space is invariant
            abs(H[j + 1, j]) <= eps(RT) * bnorm && break

            push!(V, w / H[j + 1, j])
        end

        # solve the small least-squares problem  min || β e_1 - H[1:k+1,1:k] y ||
        Hk = H[1:(k + 1), 1:k]
        g = zeros(T, k + 1)
        g[1] = β
        y = Hk \ g

        for i in 1:k
            x = x + y[i] * V[i]
        end

        niter = cycle
        res = norm(g - Hk * y) / bnorm
        res <= tol && break
    end

    # report the true residual (one extra matvec)
    res = norm(b - A(x)) / bnorm
    nmatvec += 1

    return x, (; residual = real(res), nmatvec, niter, converged = res <= tol)
end

# ===========================================================================
# A1: right-hand side  b = (I - Δτ/2 (H - shift I))|ψ>
# ===========================================================================

"""
    trapezoid_rhs(H, ψ, Δτ; shift=0.0, maxdim, cutoff,
                  alg="densitymatrix", add_alg=nothing)

Right-hand side of the implicit trapezoid step, `(I - Δτ/2 (H - shift I))|ψ>`,
built with the density-matrix MPO-MPS product and a compressed direct sum.
Identical in spirit to `src/trapezoid.jl:trapezoid_rhs`.
"""
function trapezoid_rhs(
        H::MPO, ψ::MPS, Δτ::Real;
        shift::Real = 0.0,
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        alg::String = "densitymatrix",
        add_alg::Union{Nothing, String} = nothing
    )
    c = Δτ / 2
    Hψ = apply(H, ψ; alg, maxdim, cutoff)
    ψscaled = (1 + c * shift) * ψ

    # ITensorMPS's `directsum` requires matching index directions and is not
    # available for QN-conserving MPSs; fall back to the density-matrix
    # addition in that case.
    if isnothing(add_alg)
        add_alg = hasqns(ψ) ? "densitymatrix" : "directsum"
    end

    if add_alg == "directsum"
        b = +(ψscaled, (-c) * Hψ; alg = "directsum")
        return truncate(b; maxdim, cutoff)
    elseif add_alg == "densitymatrix"
        return +(ψscaled, (-c) * Hψ; alg = "densitymatrix", maxdim, cutoff)
    else
        error("unknown add_alg = $add_alg (use \"directsum\" or \"densitymatrix\")")
    end
end

# ===========================================================================
# A2: two-site DMRG-style linear solve
# ===========================================================================

# Environment over sites 1..k-1 of the MPO-MPS network  <x| H x .
_left_mpo_env(L::ITensor, x::MPS, H::MPO, k::Int) =
    L * x[k] * H[k] * dag(prime(x[k]))

# Overlap environment over sites 1..k-1 between the fixed MPS b and the
# basis MPS x.  Following ITensorMPS's ReducedConstantTerm, the bra tensor is
# `dag(prime(b[k], "Link"))`: the site index stays unprimed (so it contracts
# with the basis x[k]) while b's link index is primed and daggered, so it is
# kept distinct from x's link index.  Using `dag` (rather than `conj`) is what
# makes this work with QN-conserving tensors.
_left_overlap_env(L::ITensor, b::MPS, x::MPS, k::Int) =
    L * x[k] * dag(prime(b[k], "Link"))

"""
    linsolve_mps!(x, H, b, a0, a1; maxdim, cutoff, nsweeps=1, ...)

Solve `(a0 * I + a1 * H)|x> = |b>` for the MPS `x` in place, using
two-site DMRG-style sweeps with GMRES local solves.

At bond `(j, j+1)` the state `x` is in mixed-canonical form; with
`|x> = sum Θ |X_L> |s_j s_{j+1}> |X_R>` the local problem is

    (a0 I + a1 H_eff) Θ = b_eff ,
    H_eff Θ = X_L† H X_L ⊗ X_R† H X_R  contracted with H[j] H[j+1] ,
    b_eff   = (X_L ⊗ I ⊗ I ⊗ X_R)† |b> .

`b_eff` is obtained from overlap environments built with the *current basis*
`x` but the *fixed* right-hand side `b`, so `b` is projected into the same
basis as `x`, as in the paper.  The local problem is solved with
[`gmres_solve`](@ref) starting from the current local tensor (and, on the
first sweep, from the forward-Euler initial guess `x = b`).  The solution is
split by SVD and truncated with `cutoff` (discarded weight) and `maxdim`.

A "sweep" is one full pass: a forward (left-to-right) sweep followed by a
backward (right-to-left) sweep, as in `ITensorMPS.linsolve`/`dmrg`.  The
environments are updated incrementally, so a sweep costs `O(N)` environment
contractions.

Returns a named tuple

    (; maxlocalres, maxdiscarded, nmatvec, nsweeps, maxlinkdim)

with the largest local GMRES residual, the largest discarded weight, the
number of local GMRES matvecs, and the final bond dimension.
"""
function linsolve_mps!(
        x::MPS, H::MPO, b::MPS, a0::Number, a1::Number;
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        nsweeps::Int = 1,
        krylovdim::Int = 10,
        gmres_maxiter::Int = 1,
        gmres_tol::Real = 1e-12,
        outputlevel::Int = 0
    )
    N = length(x)
    (length(H) == N && length(b) == N) ||
        throw(DimensionMismatch("x, H and b must have the same number of sites"))

    maxlocalres = 0.0
    maxdiscarded = 0.0
    nmatvec = 0

    for sweep in 1:nsweeps
        # A DMRG sweep is one full pass: left -> right, then right -> left.
        resf, disf, nmvf = _sweep_forward!(
            x, H, b, a0, a1, maxdim, cutoff,
            krylovdim, gmres_maxiter, gmres_tol, outputlevel
        )
        resb, disb, nmvb = _sweep_backward!(
            x, H, b, a0, a1, maxdim, cutoff,
            krylovdim, gmres_maxiter, gmres_tol, outputlevel
        )
        maxlocalres = max(maxlocalres, resf, resb)
        maxdiscarded = max(maxdiscarded, disf, disb)
        nmatvec += nmvf + nmvb
        if outputlevel >= 1
            @printf(
                "  sweep %d: max local res = %.2e, discarded weight = %.2e, maxdim = %d\n",
                sweep, max(resf, resb), max(disf, disb), maxlinkdim(x)
            )
        end
    end

    return (;
        maxlocalres,
        maxdiscarded,
        nmatvec,
        nsweeps,
        maxlinkdim = maxlinkdim(x),
    )
end

"""
    linsolve_mps(H, b, a0, a1; kwargs...)

Out-of-place wrapper around [`linsolve_mps!`](@ref); returns `(x, info)`.
"""
function linsolve_mps(H::MPO, b::MPS, a0::Number, a1::Number; kwargs...)
    x = copy(b)
    info = linsolve_mps!(x, H, b, a0, a1; kwargs...)
    return x, info
end

# ---------------------------------------------------------------------------
# forward sweep: left -> right
# ---------------------------------------------------------------------------
function _sweep_forward!(
        x, H, b, a0, a1, maxdim, cutoff,
        krylovdim, gmres_maxiter, gmres_tol, outputlevel
    )
    N = length(x)
    orthogonalize!(x, 1)          # x[2..N] right-orthogonal, center at site 1

    # Right MPO environments R[k] = environment of sites k..N.
    # Bond (j,j+1) uses R[j+2].
    R = Vector{ITensor}(undef, N + 1)
    R[N + 1] = ITensor(1.0)
    for k in N:-1:1
        R[k] = R[k + 1] * x[k] * H[k] * dag(prime(x[k]))
    end

    # Right overlap environments <X_R|b>, same indexing convention.
    Rb = Vector{ITensor}(undef, N + 1)
    Rb[N + 1] = ITensor(1.0)
    for k in N:-1:1
        Rb[k] = Rb[k + 1] * x[k] * dag(prime(b[k], "Link"))
    end

    L = ITensor(1.0)              # environment of sites 1..j-1
    Lb = ITensor(1.0)             # overlap environment of sites 1..j-1
    maxres = 0.0
    maxdis = 0.0
    nmatvec = 0

    for j in 1:(N - 1)
        Θ = x[j] * x[j + 1]
        # projected right-hand side, in the same basis as Θ
        b_eff = dag(
            Lb * dag(prime(b[j], "Link")) * dag(prime(b[j + 1], "Link")) * Rb[j + 2]
        )

        A = Θ -> a0 * Θ + a1 * mapprime(L * H[j] * Θ * H[j + 1] * R[j + 2], 1 => 0)
        Θ, ginfo = gmres_solve(
            A, b_eff;
            x0 = Θ, krylovdim, maxiter = gmres_maxiter, tol = gmres_tol
        )
        nmatvec += ginfo.nmatvec
        maxres = max(maxres, ginfo.residual)

        # split Θ = U S V with U left-orthogonal; move the center to j+1
        linds = j == 1 ? (siteind(x, 1),) : (linkind(x, j - 1), siteind(x, j))
        U, S, V, spec = svd(Θ, linds...; maxdim, cutoff)
        x[j] = U
        x[j + 1] = S * V
        maxdis = max(maxdis, spec.truncerr)

        # update the left environments with the new left-orthogonal x[j]
        L = _left_mpo_env(L, x, H, j)
        Lb = _left_overlap_env(Lb, b, x, j)

        if outputlevel >= 2
            @printf(
                "    bond (%d,%d): res = %.2e, truncerr = %.2e, chi = %d\n",
                j, j + 1, ginfo.residual, spec.truncerr, dim(linkind(x, j))
            )
        end
    end

    return maxres, maxdis, nmatvec
end

# ---------------------------------------------------------------------------
# backward sweep: right -> left
# ---------------------------------------------------------------------------
function _sweep_backward!(
        x, H, b, a0, a1, maxdim, cutoff,
        krylovdim, gmres_maxiter, gmres_tol, outputlevel
    )
    N = length(x)
    orthogonalize!(x, N)          # x[1..N-1] left-orthogonal, center at site N

    # Left MPO environments L[k] = environment of sites 1..k-1.
    # Bond (j,j+1) uses L[j].
    L = Vector{ITensor}(undef, N + 1)
    L[1] = ITensor(1.0)
    for k in 1:N
        L[k + 1] = L[k] * x[k] * H[k] * dag(prime(x[k]))
    end

    # Left overlap environments <X_L|b>, same indexing convention.
    Lb = Vector{ITensor}(undef, N + 1)
    Lb[1] = ITensor(1.0)
    for k in 1:N
        Lb[k + 1] = Lb[k] * x[k] * dag(prime(b[k], "Link"))
    end

    R = ITensor(1.0)              # environment of sites j+2..N
    Rb = ITensor(1.0)             # overlap environment of sites j+2..N
    maxres = 0.0
    maxdis = 0.0
    nmatvec = 0

    for j in (N - 1):-1:1
        Θ = x[j] * x[j + 1]
        b_eff = dag(
            Lb[j] * dag(prime(b[j], "Link")) * dag(prime(b[j + 1], "Link")) * Rb
        )

        A = Θ -> a0 * Θ + a1 * mapprime(L[j] * H[j] * Θ * H[j + 1] * R, 1 => 0)
        Θ, ginfo = gmres_solve(
            A, b_eff;
            x0 = Θ, krylovdim, maxiter = gmres_maxiter, tol = gmres_tol
        )
        nmatvec += ginfo.nmatvec
        maxres = max(maxres, ginfo.residual)

        # split Θ = U S V with V right-orthogonal; move the center to j
        linds = j == 1 ? (siteind(x, 1),) : (linkind(x, j - 1), siteind(x, j))
        U, S, V, spec = svd(Θ, linds...; maxdim, cutoff)
        x[j] = U * S
        x[j + 1] = V
        maxdis = max(maxdis, spec.truncerr)

        # update the right environments with the new right-orthogonal x[j+1]
        R = R * x[j + 1] * H[j + 1] * dag(prime(x[j + 1]))
        Rb = Rb * x[j + 1] * dag(prime(b[j + 1], "Link"))

        if outputlevel >= 2
            @printf(
                "    bond (%d,%d): res = %.2e, truncerr = %.2e, chi = %d\n",
                j, j + 1, ginfo.residual, spec.truncerr, dim(linkind(x, j))
            )
        end
    end

    return maxres, maxdis, nmatvec
end

# ===========================================================================
# Full trapezoid step (Eq. 4 of Zima et al.) built on the solver above
# ===========================================================================

"""
    trapezoid_step(H, ψ, Δτ; shift=0.0, maxdim=200, cutoff=1e-10,
                   nsweeps=1, krylovdim=10, gmres_maxiter=1, gmres_tol=1e-12,
                   alg="densitymatrix", add_alg=nothing,
                   normalize_state=false, outputlevel=0)

One implicit trapezoid step of imaginary time,

    (I + Δτ/2 (H - shift I)) |ψ_new> = (I - Δτ/2 (H - shift I)) |ψ> ,

using this file's [`linsolve_mps!`](@ref) instead of `ITensorMPS.linsolve`.
Returns `(; state, rhs, info)`.
"""
function trapezoid_step(
        H::MPO, ψ::MPS, Δτ::Real;
        shift::Real = 0.0,
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        nsweeps::Int = 1,
        krylovdim::Int = 10,
        gmres_maxiter::Int = 1,
        gmres_tol::Real = 1e-12,
        alg::String = "densitymatrix",
        add_alg::Union{Nothing, String} = nothing,
        normalize_state::Bool = false,
        outputlevel::Int = 0
    )
    c = Δτ / 2

    if outputlevel >= 1
        @printf("trapezoid step (custom solver): Δτ = %.6g, shift = %.6g\n", Δτ, shift)
    end

    b = trapezoid_rhs(H, ψ, Δτ; shift, maxdim, cutoff, alg, add_alg)
    x = copy(b)

    # (1 - c*shift) I + c H  =  I + c (H - shift I)
    info = linsolve_mps!(
        x, H, b, 1 - c * shift, c;
        maxdim, cutoff, nsweeps, krylovdim,
        gmres_maxiter, gmres_tol, outputlevel
    )

    if normalize_state
        normalize!(x)
    end

    return (; state = x, rhs = b, info)
end

end # module CustomLinsolver
