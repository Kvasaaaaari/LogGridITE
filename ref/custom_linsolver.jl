# ---------------------------------------------------------------------------
# Reference (educational) linear solver for (a0 I + a1 H)|x> = |b>, written
# as an explicit two-site / one-site DMRG-style sweep, and used as an
# alternative to ITensorMPS's exported `linsolve` (and as the algorithmic
# blueprint for the Phase 2 Telum.jl linear solver).
#
# ---------------------------------------------------------------------------
# READ THIS FIRST
# ---------------------------------------------------------------------------
# This file is a REFERENCE IMPLEMENTATION, kept for documentation, numerical
# experiments, teaching, and Telum.jl porting validation.  It is NOT the
# Phase 1 production code path.
#
# ITensorMPS already ships this solver as the exported function
# `ITensorMPS.linsolve` (see ITensorMPS `src/solvers/linsolve.jl`), which uses
#     ProjMPO + ReducedLinearProblem + ReducedConstantTerm   (projected problem)
#     KrylovKit GMRES local solves
#     replacebond! / factorize                               (SVD / QR)
# The implementation below reproduces the same algorithm (Appendix B of
# Zima et al., arXiv:2606.02930) from scratch with the documented ITensor
# interface.  The production code, `src/trapezoid.jl`, delegates to
# `ITensorMPS.linsolve`; use this file only when you want to see / modify the
# internals of the sweep or of the GMRES, or port the sweep to Telum.jl.
#
# The two solvers agree to machine/round-off precision across dense, QN, stiff,
# complex, multi-sweep, one-site, and spectral-stage Heisenberg systems in
# `test_custom_linsolver.jl` (see custom_linsolver.md, Sec. 9).
# ---------------------------------------------------------------------------
#
# What is implemented
# -------------------
#   gmres_solve      restarted Givens-QR GMRES for ITensors (matrix-free,
#                    complex-promoting, KrylovKit-matched tolerance)
#   linsolve_mps!    (a0 I + a1 H)|x> = |b> by 2-site or 1-site DMRG-style
#                    sweeps with incremental cached L/R & Lb/Rb environments
#   linsolve_mps     out-of-place wrappers (4-arg and 5-arg with explicit x0)
#   trapezoid_rhs    right-hand side (I - Δτ/2 (H - shift I))|ψ> matching
#                    src/trapezoid.jl (including QN shift add_cutoff scaling)
#   trapezoid_step   the trapezoid step of Zima et al. Eq. (4) with
#                    init_guess=:auto / spectral_width matching src/trapezoid.jl
# ---------------------------------------------------------------------------
module CustomLinsolver

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf

export gmres_solve, linsolve_mps!, linsolve_mps, trapezoid_step, trapezoid_rhs

# ===========================================================================
# GMRES on ITensors (KrylovKit-matched Givens-QR restarted GMRES)
# ===========================================================================

"""
    gmres_solve(A, b; x0=nothing, krylovdim=10, maxiter=1,
                tol=1e-12, atol=1e-12, rtol=1e-12,
                recompute_residual=true)

Solve `A(x) = b` for ITensors with restarted GMRES using incremental Givens
rotations and modified Gram-Schmidt with reorthogonalization.

`A` is a matrix-free linear map acting on the index space of `b` (it must
return an ITensor with the same indices; complex promotion from `A` on a real
`b` is handled automatically).  Starting from `x0` (or the zero tensor),
GMRES builds an Arnoldi subspace of dimension up to `krylovdim`, exits early
once the Givens residual norm drops below `eff_tol`, updates `x`, and restarts
at most `maxiter` cycles (`maxiter = 1` = one Krylov cycle, matching KrylovKit).

Tolerance convention matches `KrylovKit.linsolve`:
- When `tol !== nothing`, `eff_tol = Float64(tol)` is an absolute residual
  norm target `||b - A(x)|| <= eff_tol` (matching `ITensorMPS.linsolve` when
  `updater_kwargs = (; tol = ...)` is forwarded).
- When `tol === nothing`, `eff_tol = max(Float64(atol), Float64(rtol) * norm(b))`.

Return `(x, info)` where
`info = (; residual, abs_residual, nmatvec, niter, converged)`, with
`residual = norm(b - A(x)) / norm(b)` (or `abs_residual` when `norm(b) == 0`).
"""
function gmres_solve(
        A, b::ITensor;
        x0 = nothing,
        krylovdim::Int = 10,
        maxiter::Int = 1,
        tol::Union{Nothing, Real} = 1e-12,
        atol::Real = 1e-12,
        rtol::Real = 1e-12,
        recompute_residual::Bool = true
    )
    krylovdim >= 1 || throw(ArgumentError("krylovdim must be >= 1"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be >= 1"))

    bnorm = norm(b)
    eff_tol = isnothing(tol) ? max(Float64(atol), Float64(rtol) * bnorm) : Float64(tol)

    T0 = promote_type(eltype(b), Float64)
    if isnothing(x0)
        x = ITensor(zero(T0), inds(b))
        r = copy(b) # A(0) = 0 by linearity
        nmatvec = 0
    else
        x = copy(x0)
        r = b - A(x)
        nmatvec = 1
    end

    β = norm(r)
    if β <= eff_tol || β == 0
        rel = bnorm > 0 ? Float64(β / bnorm) : Float64(β)
        return x, (; residual = rel, abs_residual = Float64(β), nmatvec, niter = 0, converged = β <= eff_tol)
    end

    T = promote_type(T0, eltype(r))
    RT = real(T)
    niter = 0
    res_norm = Float64(β)

    for cycle in 1:maxiter
        niter = cycle
        V = ITensor[r / β]
        R = zeros(T, krylovdim + 1, krylovdim)
        g = zeros(T, krylovdim + 1)
        g[1] = T(β)
        gs = Vector{LinearAlgebra.Givens{T}}(undef, krylovdim)
        k = 0
        singular_stop = false

        for j in 1:krylovdim
            w = A(V[j])
            nmatvec += 1

            # Dynamically promote scalar working type if A introduces complex entries.
            Tw = promote_type(T, eltype(w))
            if Tw !== T
                T = Tw
                RT = real(T)
                R = Matrix{T}(R)
                g = Vector{T}(g)
                gs_new = Vector{LinearAlgebra.Givens{T}}(undef, krylovdim)
                for idx in 1:(j - 1)
                    gs_new[idx] = LinearAlgebra.Givens{T}(gs[idx])
                end
                gs = gs_new
            end

            col = zeros(T, j + 1)
            # Modified Gram-Schmidt ...
            for i in 1:j
                h = convert(T, inner(V[i], w))
                col[i] = h
                w = w - h * V[i]
            end
            # ... plus one reorthogonalization pass
            for i in 1:j
                h = convert(T, inner(V[i], w))
                col[i] += h
                w = w - h * V[i]
            end
            h_sub = norm(w)
            col[j + 1] = T(h_sub)
            col_norm = norm(col)

            # Apply previous Givens rotations to the new Hessenberg column
            for i in 1:(j - 1)
                lmul!(gs[i], col)
            end
            R[1:(j - 1), j] = @view col[1:(j - 1)]

            # Check for Krylov breakdown / singularity, matching KrylovKit
            if hypot(col[j], col[j + 1]) < eff_tol
                G, g_next = givens(zero(T), g[j], j + 1, j)
                gs[j] = G
                g[j] = zero(T)
                g[j + 1] = g_next
                R[j, j] = zero(T)
                k = j
                res_norm = Float64(abs(g[j + 1]))
                singular_stop = true
                break
            else
                G, rjj = givens(col[j], col[j + 1], j, j + 1)
                gs[j] = G
                R[j, j] = rjj
                lmul!(G, g)
                k = j
                res_norm = Float64(abs(g[j + 1]))
            end

            # Early convergence or invariant Krylov subspace ("happy breakdown")
            if res_norm <= eff_tol || h_sub <= eps(RT) * max(col_norm, bnorm)
                break
            end

            if j < krylovdim
                push!(V, w / h_sub)
            end
        end

        # Solve the triangular least-squares system min || g[1:k+1] - R[1:k+1, 1:k] y ||
        k_solve = (singular_stop && iszero(R[k, k]) && iszero(g[k])) ? (k - 1) : k
        if k_solve >= 1
            y = UpperTriangular(@view R[1:k_solve, 1:k_solve]) \ (@view g[1:k_solve])
            for i in 1:k_solve
                x = x + y[i] * V[i]
            end
        end

        if res_norm <= eff_tol
            if recompute_residual
                r = b - A(x)
                nmatvec += 1
                res_norm = Float64(norm(r))
                β = res_norm
                res_norm <= eff_tol && break
            else
                break
            end
        elseif cycle < maxiter
            r = b - A(x)
            nmatvec += 1
            res_norm = Float64(norm(r))
            β = res_norm
            res_norm <= eff_tol && break
        elseif recompute_residual
            r = b - A(x)
            nmatvec += 1
            res_norm = Float64(norm(r))
        end
    end

    rel = bnorm > 0 ? Float64(res_norm / bnorm) : Float64(res_norm)
    return x, (; residual = rel, abs_residual = res_norm, nmatvec, niter, converged = res_norm <= eff_tol)
end

# ===========================================================================
# A1: right-hand side  b = (I - Δτ/2 (H - shift I))|ψ>
# ===========================================================================

function _trapezoid_rhs_with_norm(
        H::MPO, ψ::MPS, Δτ::Real;
        shift::Real = 0.0,
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        alg::String = "densitymatrix",
        add_alg::Union{Nothing, String} = nothing
    )
    Δτ > 0 || throw(ArgumentError("Δτ must be positive"))
    c = Δτ / 2
    Hψ = apply(H, ψ; alg, maxdim, cutoff)
    Hψ_norm = norm(Hψ)
    ψscaled = (1 + c * shift) * ψ

    # ITensorMPS's `directsum` requires matching index directions and is not
    # available for QN-conserving MPSs when arrow directions differ; fall back
    # to the density-matrix addition in that case.
    if isnothing(add_alg)
        add_alg = hasqns(ψ) ? "densitymatrix" : "directsum"
    end

    rhs = if add_alg == "directsum"
        b = +(ψscaled, (-c) * Hψ; alg = "directsum")
        truncate(b; maxdim, cutoff)
    elseif add_alg == "densitymatrix"
        add_cutoff = if shift == 0.0
            cutoff
        else
            # Counteract incoherent Tr(ρ_ψ + ρ_Hψ) ≈ 2 (c*shift)^2 inflation.
            trace_scale = (1 + c * shift)^2 * real(inner(ψ, ψ)) + (c * Hψ_norm)^2
            max(1e-15, Float64(cutoff) / max(1.0, trace_scale))
        end
        +(ψscaled, (-c) * Hψ; alg = "densitymatrix", maxdim, cutoff = add_cutoff)
    else
        error("unknown add_alg = $add_alg (use \"directsum\" or \"densitymatrix\")")
    end
    return (; rhs, Hψ_norm)
end

"""
    trapezoid_rhs(H, ψ, Δτ; shift=0.0, maxdim, cutoff,
                  alg="densitymatrix", add_alg=nothing)

Right-hand side of the implicit trapezoid step, `(I - Δτ/2 (H - shift I))|ψ>`,
built with the density-matrix MPO-MPS product and a compressed direct sum
(or dynamic-range-corrected density-matrix sum for QN-conserving MPSs).
Matches `src/trapezoid.jl:trapezoid_rhs`.
"""
function trapezoid_rhs(
        H::MPO, ψ::MPS, Δτ::Real;
        shift::Real = 0.0,
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        alg::String = "densitymatrix",
        add_alg::Union{Nothing, String} = nothing
    )
    return _trapezoid_rhs_with_norm(
        H, ψ, Δτ; shift, maxdim, cutoff, alg, add_alg
    ).rhs
end

# ===========================================================================
# A2: two-site / one-site DMRG-style linear solve
# ===========================================================================

_sweep_val(param::Number, ::Int) = param
function _sweep_val(param::AbstractVector, sweep::Int)
    return sweep <= length(param) ? param[sweep] : param[end]
end

# Environment over sites 1..k of the MPO-MPS network  <x| H |x>.
_left_mpo_env(L::ITensor, x::MPS, H::MPO, k::Int) =
    L * x[k] * H[k] * dag(prime(x[k]))

# Environment over sites k..N of the MPO-MPS network  <x| H |x>.
_right_mpo_env(R::ITensor, x::MPS, H::MPO, k::Int) =
    R * x[k] * H[k] * dag(prime(x[k]))

# Overlap environment between fixed RHS MPS `b` and basis MPS `x`.
# Following ITensorMPS's ReducedConstantTerm, the bra tensor is
# `dag(prime(b[k], "Link"))`: site indices stay unprimed (to contract with
# x[k]) while b's link indices are primed and daggered so they stay distinct
# from x's link indices.  Using `dag` preserves QN arrow consistency.
_left_overlap_env(Lb::ITensor, b::MPS, x::MPS, k::Int) =
    Lb * x[k] * dag(prime(b[k], "Link"))

_right_overlap_env(Rb::ITensor, b::MPS, x::MPS, k::Int) =
    Rb * x[k] * dag(prime(b[k], "Link"))

# Projected local operator (a0 I + a1 H_eff)(Θ), matching ProjMPO contraction
# order (reversing when left environment is a scalar so boundary sites contract
# from the right first).
function _apply_local_op(Θ::ITensor, L::ITensor, Hs, R::ITensor, a0::Number, a1::Number)
    if a1 == 0
        return a0 * Θ
    end
    HΘ = Θ
    if dim(L) == 1
        HΘ = HΘ * R
        for h in reverse(Hs)
            HΘ = HΘ * h
        end
        HΘ = HΘ * L
    else
        HΘ = HΘ * L
        for h in Hs
            HΘ = HΘ * h
        end
        HΘ = HΘ * R
    end
    HΘ = noprime(HΘ)
    return a0 == 0 ? a1 * HΘ : a0 * Θ + a1 * HΘ
end

# Projected two-site or one-site RHS `b_eff`, matching ReducedConstantTerm.
function _project_rhs(Lb::ITensor, bs, Rb::ITensor)
    T = ITensor(true)
    if dim(Lb) == 1
        T = T * Rb
        for bk in reverse(bs)
            T = T * dag(prime(bk, "Link"))
        end
        T = T * Lb
    else
        T = T * Lb
        for bk in bs
            T = T * dag(prime(bk, "Link"))
        end
        T = T * Rb
    end
    return dag(T)
end

"""
    linsolve_mps!(x, H, b, a0, a1; maxdim=200, mindim=1, cutoff=1e-10,
                  nsweeps=1, nsite=2, krylovdim=10, gmres_maxiter=1,
                  gmres_tol=1e-12, gmres_atol=1e-12, gmres_rtol=1e-12,
                  normalize=false, outputlevel=0)

Solve `(a0 * I + a1 * H)|x> = |b>` for the MPS `x` in place, using
two-site (`nsite=2`) or one-site (`nsite=1`) DMRG-style sweeps with GMRES
local solves and incremental cached environments.

`maxdim`, `mindim`, and `cutoff` accept either a scalar or a vector per sweep
(repeating the final entry if shorter than `nsweeps`, matching `ITensorMPS`).

Returns a named tuple

    (; maxlocalres, maxdiscarded, nmatvec, nsweeps, nsite, maxlinkdim)

with the largest local relative GMRES residual, the largest discarded weight,
the number of local GMRES matvecs, and the final bond dimension.
"""
function linsolve_mps!(
        x::MPS, H::MPO, b::MPS, a0::Number, a1::Number;
        maxdim::Union{Int, AbstractVector{Int}} = 200,
        mindim::Union{Int, AbstractVector{Int}} = 1,
        cutoff::Union{Real, AbstractVector{<:Real}} = 1e-10,
        nsweeps::Int = 1,
        nsite::Int = 2,
        krylovdim::Int = 10,
        gmres_maxiter::Int = 1,
        gmres_tol::Union{Nothing, Real} = 1e-12,
        gmres_atol::Real = 1e-12,
        gmres_rtol::Real = 1e-12,
        normalize::Bool = false,
        outputlevel::Int = 0
    )
    N = length(x)
    (length(H) == N && length(b) == N) ||
        throw(DimensionMismatch("x, H and b must have the same number of sites"))
    nsite in (1, 2) || throw(ArgumentError("nsite must be 1 or 2"))
    N >= nsite || throw(ArgumentError("system size N=$N must be >= nsite=$nsite"))
    nsweeps >= 0 || throw(ArgumentError("nsweeps must be non-negative"))

    maxlocalres = 0.0
    maxdiscarded = 0.0
    nmatvec = 0

    nsweeps == 0 && return (;
        maxlocalres, maxdiscarded, nmatvec, nsweeps, nsite, maxlinkdim = maxlinkdim(x)
    )

    # Incremental environment caches:
    #   L[j]  = MPO environment over sites 1..(j-1)   (L[1]   = 1)
    #   R[k]  = MPO environment over sites k..N       (R[N+1] = 1)
    #   Lb[j], Rb[k] follow the same indexing for <x|b>.
    L = Vector{ITensor}(undef, N + 1)
    R = Vector{ITensor}(undef, N + 1)
    Lb = Vector{ITensor}(undef, N + 1)
    Rb = Vector{ITensor}(undef, N + 1)
    L[1] = ITensor(1.0)
    Lb[1] = ITensor(1.0)
    R[N + 1] = ITensor(1.0)
    Rb[N + 1] = ITensor(1.0)

    # Right-orthogonalize once before sweep 1 and build only the right
    # environments needed at the start of the forward pass (sites (1+nsite)..N).
    orthogonalize!(x, 1)
    for k in N:-1:(1 + nsite)
        R[k] = _right_mpo_env(R[k + 1], x, H, k)
        Rb[k] = _right_overlap_env(Rb[k + 1], b, x, k)
    end

    for sweep in 1:nsweeps
        md = _sweep_val(maxdim, sweep)
        mnd = _sweep_val(mindim, sweep)
        cut = _sweep_val(cutoff, sweep)

        if nsite == 2
            resf, disf, nmvf = _sweep_forward_2site!(
                x, H, b, L, R, Lb, Rb, a0, a1, md, mnd, cut,
                krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
                normalize, outputlevel
            )
            resb, disb, nmvb = _sweep_backward_2site!(
                x, H, b, L, R, Lb, Rb, a0, a1, md, mnd, cut,
                krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
                normalize, outputlevel
            )
        else
            resf, disf, nmvf = _sweep_forward_1site!(
                x, H, b, L, R, Lb, Rb, a0, a1,
                krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
                normalize, outputlevel
            )
            resb, disb, nmvb = _sweep_backward_1site!(
                x, H, b, L, R, Lb, Rb, a0, a1,
                krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
                normalize, outputlevel
            )
        end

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

    # At the end of the backward sweep, the orthogonality center is at site 1.
    ITensorMPS.setleftlim!(x, 0)
    ITensorMPS.setrightlim!(x, 2)

    return (;
        maxlocalres,
        maxdiscarded,
        nmatvec,
        nsweeps,
        nsite,
        maxlinkdim = maxlinkdim(x),
    )
end

"""
    linsolve_mps(H, b, x0, a0, a1; kwargs...)
    linsolve_mps(H, b, a0, a1; kwargs...)

Out-of-place wrappers around [`linsolve_mps!`](@ref); return `(x, info)`.
The 4-argument form initializes `x0 = copy(b)`.
"""
function linsolve_mps(H::MPO, b::MPS, x0::MPS, a0::Number, a1::Number; kwargs...)
    x = copy(x0)
    info = linsolve_mps!(x, H, b, a0, a1; kwargs...)
    return x, info
end

function linsolve_mps(H::MPO, b::MPS, a0::Number, a1::Number; kwargs...)
    return linsolve_mps(H, b, b, a0, a1; kwargs...)
end

# ---------------------------------------------------------------------------
# 2-site forward & backward sweeps (no redundant re-orthogonalization)
# ---------------------------------------------------------------------------
function _sweep_forward_2site!(
        x, H, b, L, R, Lb, Rb, a0, a1, maxdim, mindim, cutoff,
        krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
        normalize, outputlevel
    )
    N = length(x)
    maxres = 0.0
    maxdis = 0.0
    nmatvec = 0

    for j in 1:(N - 1)
        Θ = x[j] * x[j + 1]
        b_eff = _project_rhs(Lb[j], (b[j], b[j + 1]), Rb[j + 2])
        A = Θ_ -> _apply_local_op(Θ_, L[j], (H[j], H[j + 1]), R[j + 2], a0, a1)

        Θ, ginfo = gmres_solve(
            A, b_eff;
            x0 = Θ, krylovdim, maxiter = gmres_maxiter,
            tol = gmres_tol, atol = gmres_atol, rtol = gmres_rtol,
            recompute_residual = false
        )
        nmatvec += ginfo.nmatvec
        maxres = max(maxres, ginfo.residual)
        normalize && (Θ /= norm(Θ))

        linds = uniqueinds(x[j], x[j + 1])
        ltags = tags(linkind(x, j))
        U, S, V, spec = svd(
            Θ, linds...;
            maxdim, mindim, cutoff, lefttags = ltags, righttags = ltags
        )
        x[j] = U
        x[j + 1] = S * V
        normalize && (x[j + 1] /= norm(x[j + 1]))
        maxdis = max(maxdis, spec.truncerr)

        # Update left environments for bond j+1 -> site j is left-orthonormal
        L[j + 1] = _left_mpo_env(L[j], x, H, j)
        Lb[j + 1] = _left_overlap_env(Lb[j], b, x, j)

        if outputlevel >= 2
            @printf(
                "    bond (%d,%d): res = %.2e, truncerr = %.2e, chi = %d\n",
                j, j + 1, ginfo.residual, spec.truncerr, dim(linkind(x, j))
            )
        end
    end

    return maxres, maxdis, nmatvec
end

function _sweep_backward_2site!(
        x, H, b, L, R, Lb, Rb, a0, a1, maxdim, mindim, cutoff,
        krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
        normalize, outputlevel
    )
    N = length(x)
    maxres = 0.0
    maxdis = 0.0
    nmatvec = 0

    # At entry, x[1..N-1] are left-orthonormal and L[1..N-1], Lb[1..N-1]
    # are already cached from the forward pass; R[N+1] = Rb[N+1] = 1.
    for j in (N - 1):-1:1
        Θ = x[j] * x[j + 1]
        b_eff = _project_rhs(Lb[j], (b[j], b[j + 1]), Rb[j + 2])
        A = Θ_ -> _apply_local_op(Θ_, L[j], (H[j], H[j + 1]), R[j + 2], a0, a1)

        Θ, ginfo = gmres_solve(
            A, b_eff;
            x0 = Θ, krylovdim, maxiter = gmres_maxiter,
            tol = gmres_tol, atol = gmres_atol, rtol = gmres_rtol,
            recompute_residual = false
        )
        nmatvec += ginfo.nmatvec
        maxres = max(maxres, ginfo.residual)
        normalize && (Θ /= norm(Θ))

        linds = uniqueinds(x[j], x[j + 1])
        ltags = tags(linkind(x, j))
        U, S, V, spec = svd(
            Θ, linds...;
            maxdim, mindim, cutoff, lefttags = ltags, righttags = ltags
        )
        x[j] = U * S
        x[j + 1] = V
        normalize && (x[j] /= norm(x[j]))
        maxdis = max(maxdis, spec.truncerr)

        # Update right environments for site j+1 (now right-orthonormal)
        R[j + 1] = _right_mpo_env(R[j + 2], x, H, j + 1)
        Rb[j + 1] = _right_overlap_env(Rb[j + 2], b, x, j + 1)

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
# 1-site forward & backward sweeps (used for trailing 1-site polish)
# ---------------------------------------------------------------------------
function _sweep_forward_1site!(
        x, H, b, L, R, Lb, Rb, a0, a1,
        krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
        normalize, outputlevel
    )
    N = length(x)
    maxres = 0.0
    nmatvec = 0

    for j in 1:N
        Θ = x[j]
        b_eff = _project_rhs(Lb[j], (b[j],), Rb[j + 1])
        A = Θ_ -> _apply_local_op(Θ_, L[j], (H[j],), R[j + 1], a0, a1)

        Θ, ginfo = gmres_solve(
            A, b_eff;
            x0 = Θ, krylovdim, maxiter = gmres_maxiter,
            tol = gmres_tol, atol = gmres_atol, rtol = gmres_rtol,
            recompute_residual = false
        )
        nmatvec += ginfo.nmatvec
        maxres = max(maxres, ginfo.residual)
        normalize && (Θ /= norm(Θ))

        if j < N
            linds = uniqueinds(x[j], x[j + 1])
            ltags = tags(linkind(x, j))
            Q, Rmat = factorize(Θ, linds...; ortho = "left", tags = ltags)
            x[j] = Q
            x[j + 1] = Rmat * x[j + 1]
            normalize && (x[j + 1] /= norm(x[j + 1]))
            L[j + 1] = _left_mpo_env(L[j], x, H, j)
            Lb[j + 1] = _left_overlap_env(Lb[j], b, x, j)
        else
            x[j] = Θ
        end

        if outputlevel >= 2
            @printf("    site (%d): res = %.2e\n", j, ginfo.residual)
        end
    end

    return maxres, 0.0, nmatvec
end

function _sweep_backward_1site!(
        x, H, b, L, R, Lb, Rb, a0, a1,
        krylovdim, gmres_maxiter, gmres_tol, gmres_atol, gmres_rtol,
        normalize, outputlevel
    )
    N = length(x)
    maxres = 0.0
    nmatvec = 0

    for j in N:-1:1
        Θ = x[j]
        b_eff = _project_rhs(Lb[j], (b[j],), Rb[j + 1])
        A = Θ_ -> _apply_local_op(Θ_, L[j], (H[j],), R[j + 1], a0, a1)

        Θ, ginfo = gmres_solve(
            A, b_eff;
            x0 = Θ, krylovdim, maxiter = gmres_maxiter,
            tol = gmres_tol, atol = gmres_atol, rtol = gmres_rtol,
            recompute_residual = false
        )
        nmatvec += ginfo.nmatvec
        maxres = max(maxres, ginfo.residual)
        normalize && (Θ /= norm(Θ))

        if j > 1
            rinds = uniqueinds(x[j], x[j - 1])
            ltags = tags(linkind(x, j - 1))
            Q, Rmat = factorize(Θ, rinds...; ortho = "left", tags = ltags)
            x[j] = Q
            x[j - 1] = x[j - 1] * Rmat
            normalize && (x[j - 1] /= norm(x[j - 1]))
            R[j] = _right_mpo_env(R[j + 1], x, H, j)
            Rb[j] = _right_overlap_env(Rb[j + 1], b, x, j)
        else
            x[j] = Θ
        end

        if outputlevel >= 2
            @printf("    site (%d): res = %.2e\n", j, ginfo.residual)
        end
    end

    return maxres, 0.0, nmatvec
end

# ===========================================================================
# Full trapezoid step (Eq. 4 of Zima et al.) built on the solver above
# ===========================================================================

"""
    trapezoid_step(H, ψ, Δτ; shift=0.0, maxdim=200, cutoff=1e-10,
                   nsweeps=1, krylovdim=10, gmres_maxiter=1, gmres_tol=1e-12,
                   alg="densitymatrix", add_alg=nothing,
                   init_guess=:auto, spectral_width=nothing,
                   normalize_state=false, outputlevel=0)

One implicit trapezoid step of imaginary time,

    (I + Δτ/2 (H - shift I)) |ψ_new> = (I - Δτ/2 (H - shift I)) |ψ> ,

using this file's [`linsolve_mps!`](@ref) instead of `ITensorMPS.linsolve`,
and matching `src/trapezoid.jl`'s `:auto` stiffness-guarded initial guess and
QN `add_cutoff` dynamic-range scaling.  Returns `(; state, rhs, info)`.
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
        init_guess::Symbol = :auto,
        spectral_width::Union{Nothing, Real} = nothing,
        normalize_state::Bool = false,
        outputlevel::Int = 0
    )
    Δτ > 0 || throw(ArgumentError("Δτ must be positive"))
    c = Δτ / 2

    if outputlevel >= 1
        @printf("trapezoid step (custom solver): Δτ = %.6g, shift = %.6g\n", Δτ, shift)
    end

    b, Hψ_norm = _trapezoid_rhs_with_norm(H, ψ, Δτ; shift, maxdim, cutoff, alg, add_alg)

    x = if init_guess === :state
        copy(ψ)
    elseif init_guess === :rhs
        copy(b)
    elseif init_guess === :auto
        use_state = if !isnothing(spectral_width)
            c * Float64(spectral_width) > 1.0
        elseif shift != 0.0
            c * abs(shift) > 1.0
        else
            nψ = norm(ψ)
            (nψ > 0 ? c * Hψ_norm / nψ : Inf) > 0.5
        end
        use_state ? copy(ψ) : copy(b)
    else
        error("unknown init_guess = $init_guess (use :auto, :state, or :rhs)")
    end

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
