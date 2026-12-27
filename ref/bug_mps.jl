# ---------------------------------------------------------------------------
# Reference (experimental) BUG integrators for MPS imaginary-time evolution
#
#     d|ψ>/dτ = -H_s |ψ>,   one step  |ψ(τ+h)> ≈ e^{-h H_s} |ψ(τ)> ,
#
# for the M7 cost/accuracy probe (COLLAB.md §7).  NOT production code: it
# lives in ref/ per AGENTS.md and is used only by ref/m7_crossover.jl.
#
# Library check (AGENTS.md): ITensors 0.9 / ITensorMPS 0.4 ship TDVP
# (`tdvp`, projector splitting) and global Krylov basis expansion (`expand`),
# but no basis-update & Galerkin (BUG) integrator.  Everything below is built
# from ITensor contractions, `qr`, `svd`, `directsum` and
# `KrylovKit.exponentiate` (the local exponential used by `ITensorMPS.tdvp`).
#
# Both integrators are the tree-tensor-network (TTN) algorithms specialised
# to an MPS read as a caterpillar tree rooted at the last site L: node k has
# the physical leaf s_k (never truncated, so never augmented) and the subtree
# of sites 1..k-1 as children.  The right blocks used in every subproblem are
# the right-canonical tensors Q_{k+1..L} of the step's initial state ψ⁰.
#
# rank_adaptive_bug_step   first-order rank-adaptive BUG
#   (Ceruti, Kusch, Lubich, BIT 62 (2022) [matrix]; Ceruti, Lubich, Sulz,
#    SINUM 61 (2023) [rank-adaptive TTN]).
#   One left-to-right sweep; at node k the core Ĉ_k⁰ = M_{k-1} C_k⁰ (left bond
#   already augmented to ≤ 2χ, right bond χ in the Q basis) is evolved by
#   e^{-h H_eff}; the augmented basis is Û_k = orth[M_{k-1} A_k⁰, Ĉ_k(h)]
#   (≤ 2χ columns), M_k = Û_k† M_{k-1} A_k⁰ = [I; 0].  At the root the evolved core is
#   the Galerkin (S-)step in the augmented bases.  Then an SVD truncation
#   sweep over the ≤ 2χ bonds.  No backward (exp(+h H)) substep.
#
# parallel_bug_step        first-order parallel BUG
#   (Ceruti, Kusch, Lubich, SISC 46 (2024) [matrix]; the TTN version is
#    specialised here from the matrix algorithm and the TTN BUG recursion).
#   Citations are quoted from memory and were not checked against the
#   journals in this repository; verify before reusing them in a paper.
#   All L local evolutions C̄_k(h) = e^{-h H_eff^{old}} C_k⁰ use only ψ⁰'s
#   environments (old bases, rank χ) and are independent (threaded with
#   `threaded = true`).  Assembly: Û_k = [A_k⁰ | Ũ_k], Ũ_k ⊥ A_k⁰ from the
#   evolved subtree; the augmented core is the block tensor
#   [C̄_k(h) ; Ũ_{k-1}† Ĉ_{k-1} Q_k] (blocks with two new indices are zero,
#   which on a caterpillar never occurs).  No step rejection is implemented.
#
# Each step returns `(; state, log, info)` where `log` is a
# `SolverDiagnostics.LocalSolveLog` of the local exponentials (m_K = number of
# operator applications) and `info` has the augmented and truncated bond
# dimensions and walltime split (evolve / basis (QR+SVD) / env / truncate).
# The rank-adaptive step adds the discarded weight of its truncation sweep (sum and
# maximum over the bonds).
# ---------------------------------------------------------------------------
module BUGMPS

using ITensors
using ITensorMPS
using KrylovKit: KrylovKit
using LinearAlgebra
using ImaginaryTimeEvo.SolverDiagnostics: LocalSolveLog

export rank_adaptive_bug_step, parallel_bug_step

# environment over sites 1..k (ket A, bra dag(A'))
_left_env(Lprev::ITensor, A::ITensor, W::ITensor) = Lprev * A * W * dag(prime(A))
# environment over sites k..L
_right_env(Rnext::ITensor, Q::ITensor, W::ITensor) = Rnext * Q * W * dag(prime(Q))

# one-site effective Hamiltonian on C with environments Lenv (sites < k) and
# Renv (sites > k)
function _heff(Lenv::ITensor, W::ITensor, Renv::ITensor)
    return function (C::ITensor)
        y = Lenv * C
        y = y * W
        y = y * Renv
        return noprime(y)
    end
end

function _evolve!(
        log::Union{Nothing, LocalSolveLog}, Lenv, W, Renv, C::ITensor, h::Real;
        krylovdim::Int, tol::Real
    )
    t0 = time_ns()
    acc = Ref(UInt64(0))
    A = _heff(Lenv, W, Renv)
    Atimed = function (v)
        t1 = time_ns()
        y = A(v)
        acc[] += time_ns() - t1
        return y
    end
    y, info = KrylovKit.exponentiate(Atimed, -h, C; ishermitian = true, krylovdim, tol, eager = true)
    t1 = time_ns()
    if !isnothing(log)
        push!(log.kind, :exponentiate)
        push!(log.nsite, 1)
        push!(log.call, 1)
        push!(log.system, 1)
        push!(log.sweep, 1)
        push!(log.bond, 0)
        push!(log.numiter, info.numiter)
        push!(log.numops, info.numops)
        push!(log.ncalls, info.numops)  # exponentiate: KrylovKit counts every call
        push!(log.m_K, info.numops)
        push!(log.normres, Float64(info.normres))
        push!(log.normb, Float64(norm(C)))
        push!(log.converged, info.converged >= 1)
        push!(log.localdim, dim(C))
        push!(log.t_env, 0.0)
        push!(log.t_matvec, acc[] / 1e9)
        push!(log.t_local, (t1 - t0) / 1e9)
        push!(log.t_factor, 0.0)
    end
    return y
end

# Augmented basis Û = [Uold | Ũ] with Ũ an orthonormal basis of
# (I - Uold Uold†) K (rows = `rowinds`, Uold an isometry with column index
# `a_old`).  The threshold for a new direction is absolute (relative to ‖K‖):
# when Uold already spans the rows, (I - Uold Uold†) K is rounding noise and
# must not add columns.  Two projection passes keep Ũ ⊥ Uold to rounding.
# Both column indices come from QR, so their QN arrows agree for `directsum`.
# Returns `(Uhat, Ut, M, F)` with M = Û† Uold = [I; 0] and F = Û† Ũ = [0; I], or
# `(Uold, nothing, nothing, nothing)` when nothing is added.  M and F are built from this
# structure, not contracted: M enters the old basis of the next node, and with a
# contracted M the Gram matrix of that basis is squared at every node, so its rounding
# error doubles from site to site and reaches order 1 after about 50 sites.
function _augment(Uold::ITensor, a_old::Index, K::ITensor, rowinds; tag, rank_tol, new_dir_tol)
    P = K - Uold * (dag(Uold) * K)
    nK = norm(K)
    norm(P) > new_dir_tol * nK || return Uold, nothing, nothing, nothing
    U0, S0, _ = svd(P, rowinds...; cutoff = rank_tol, lefttags = tag)
    sv = [S0[n, n] for n in 1:minimum(dims(S0))]
    keep = count(>(new_dir_tol * nK), sv)
    keep > 0 || return Uold, nothing, nothing, nothing
    U0 = noprime(U0)
    if keep < length(sv)
        U0, _, _ = svd(P, rowinds...; maxdim = keep, lefttags = tag)
    end
    U0 = U0 - Uold * (dag(Uold) * U0)
    Ut, _ = qr(U0, rowinds...; tags = tag)
    ut = only(uniqueinds(Ut, U0))
    Uhat, u = directsum(Uold => a_old, Ut => ut; tags = replace(tag, "new" => ""))
    D1, D2 = ITensors.directsum_projectors(eltype(Uold), eltype(Ut), a_old, ut, u)
    return Uhat, Ut, dag(D1), dag(D2)
end

# right-canonical copy of ψ with its Q tensors and right environments
function _right_canonical(H::MPO, ψ::MPS)
    L = length(ψ)
    ψ0 = orthogonalize(ψ, 1)
    R = Vector{ITensor}(undef, L + 1)
    R[L + 1] = ITensor(1.0)
    for j in L:-1:2
        R[j] = _right_env(R[j + 1], ψ0[j], H[j])
    end
    return ψ0, R
end

"""
    rank_adaptive_bug_step(H, ψ, h; maxdim, cutoff, krylovdim=30, tol=1e-12,
                           rank_tol=1e-28, new_dir_tol=1e-12, normalize=true)

One first-order rank-adaptive BUG step `|ψ> -> e^{-h H}|ψ>` (see file header).
`cutoff`/`maxdim` truncate the augmented state; a new basis direction is
added only where `‖(I - U_old U_old†) K‖` exceeds `new_dir_tol * ‖K‖`.
"""
function rank_adaptive_bug_step(
        H::MPO, ψ::MPS, h::Real;
        maxdim::Int, cutoff::Real, krylovdim::Int = 30, tol::Real = 1e-12,
        rank_tol::Real = 1e-28, new_dir_tol::Real = 1e-12, normalize::Bool = true,
        log::LocalSolveLog = LocalSolveLog(; krylovdim, maxiter = 1)
    )
    L = length(ψ)
    t_start = time_ns()
    ψ0, R = _right_canonical(H, ψ)
    t_env = (time_ns() - t_start) / 1e9
    t_evolve = 0.0
    t_basis = 0.0
    out = Vector{ITensor}(undef, L)
    Lhat = ITensor(1.0)
    M = nothing                       # M_{k-1}: (û_{k-1}, a_{k-1})
    C = ψ0[1]                         # C_k⁰ of ψ⁰ in the old left basis
    for k in 1:L
        Chat0 = isnothing(M) ? C : M * C
        t0 = time_ns()
        Ck = _evolve!(log, Lhat, H[k], R[k + 1], Chat0, h; krylovdim, tol)
        t1 = time_ns()
        t_evolve += (t1 - t0) / 1e9
        if k == L
            out[L] = Ck
            break
        end
        # old left-canonical tensor A_k⁰ and the next old core C_{k+1}⁰
        rowinds_old = uniqueinds(C, ψ0[k + 1])
        A0, Rk = qr(C, rowinds_old...; tags = tags(linkind(ψ0, k)))
        Cnext = Rk * ψ0[k + 1]
        Uold = isnothing(M) ? A0 : M * A0         # old basis in augmented rows
        rowinds = uniqueinds(Uold, Rk)
        a_old = commonind(A0, Rk)
        # Û_k = orth[Uold, Ĉ_k(h)] = [Uold | Ũ_k]
        # M_k: (û_k, a_k); nothing (identity) if not augmented
        Uhat, _, M, _ = _augment(Uold, a_old, Ck, rowinds; tag = "Link,bugnew,l=$k", rank_tol, new_dir_tol)
        out[k] = Uhat
        t2 = time_ns()
        t_basis += (t2 - t1) / 1e9
        Lhat = _left_env(Lhat, Uhat, H[k])
        t_env += (time_ns() - t2) / 1e9
        C = Cnext
    end
    t0 = time_ns()
    ψ1 = MPS(out)
    ITensorMPS.setleftlim!(ψ1, L - 1)
    ITensorMPS.setrightlim!(ψ1, L + 1)
    chi_aug = maxlinkdim(ψ1)
    truncerr = Float64[]              # discarded weight of each bond, relative to its norm²
    truncate!(ψ1; maxdim, cutoff, callback = (; truncation_error, kw...) -> push!(truncerr, truncation_error))
    normalize && normalize!(ψ1)
    t_trunc = (time_ns() - t0) / 1e9
    info = (;
        chi_aug, chi = maxlinkdim(ψ1), t_evolve, t_basis, t_env, t_trunc,
        trunc_sum = sum(truncerr; init = 0.0), trunc_max = maximum(truncerr; init = 0.0),
    )
    return (; state = ψ1, log, info)
end

"""
    parallel_bug_step(H, ψ, h; maxdim, cutoff, krylovdim=30, tol=1e-12,
                      rank_tol=1e-28, normalize=true, threaded=false)

One first-order parallel BUG step (see file header).  With `threaded = true`
the L independent local evolutions run under `Threads.@threads`.
"""
function parallel_bug_step(
        H::MPO, ψ::MPS, h::Real;
        maxdim::Int, cutoff::Real, krylovdim::Int = 30, tol::Real = 1e-12,
        rank_tol::Real = 1e-28, new_dir_tol::Real = 1e-12, normalize::Bool = true,
        threaded::Bool = false,
        log::LocalSolveLog = LocalSolveLog(; krylovdim, maxiter = 1)
    )
    L = length(ψ)
    t_start = time_ns()
    ψ0, R = _right_canonical(H, ψ)
    # left-canonical tensors A_k⁰, cores C_k⁰ and old left environments
    A0 = Vector{ITensor}(undef, L - 1)
    Rmat = Vector{ITensor}(undef, L - 1)
    C0 = Vector{ITensor}(undef, L)
    Lold = Vector{ITensor}(undef, L)
    Lold[1] = ITensor(1.0)
    C0[1] = ψ0[1]
    t_basis = 0.0
    for k in 1:(L - 1)
        A0[k], Rmat[k] = qr(C0[k], uniqueinds(C0[k], ψ0[k + 1])...; tags = tags(linkind(ψ0, k)))
        C0[k + 1] = Rmat[k] * ψ0[k + 1]
        Lold[k + 1] = _left_env(Lold[k], A0[k], H[k])
    end
    t_env = (time_ns() - t_start) / 1e9

    # (1) independent Galerkin evolutions with old bases (rank χ)
    t0 = time_ns()
    Cbar = Vector{ITensor}(undef, L)
    logs = [LocalSolveLog(; krylovdim, maxiter = 1) for _ in 1:L]
    if threaded
        Threads.@threads for k in 1:L
            Cbar[k] = _evolve!(logs[k], Lold[k], H[k], R[k + 1], C0[k], h; krylovdim, tol)
        end
    else
        for k in 1:L
            Cbar[k] = _evolve!(logs[k], Lold[k], H[k], R[k + 1], C0[k], h; krylovdim, tol)
        end
    end
    for lg in logs, f in (:kind, :nsite, :call, :system, :sweep, :bond, :numiter, :numops, :ncalls, :m_K, :normres, :normb,
                          :converged, :localdim, :t_env, :t_matvec, :t_local, :t_factor)
        append!(getfield(log, f), getfield(lg, f))
    end
    t_evolve = (time_ns() - t0) / 1e9

    # (2) assembly of augmented bases and cores, left to right
    t0 = time_ns()
    out = Vector{ITensor}(undef, L)
    Chat = Cbar[1]               # Ĉ_1: (s_1, l_1), parent bond in the Q basis
    Uold = A0[1]                 # old basis A_1⁰ in augmented rows: (s_1, a_1)
    for k in 1:(L - 1)
        rowinds = uniqueinds(Uold, Rmat[k])
        a_k = commonind(A0[k], Rmat[k])
        # E = Û_k† Uold = [I; 0]: (û_k, a_k),  F = Û_k† Ũ_k = [0; I]: (û_k, ũ_k)
        Uhat, Ut, E, F = _augment(Uold, a_k, Chat, rowinds; tag = "Link,pbugnew,l=$k", rank_tol, new_dir_tol)
        if isnothing(Ut)
            # no new direction at bond k: Û_k = Uold, the core keeps its old block
            out[k] = Uold
            Chat = Cbar[k + 1]
            k + 1 <= L - 1 && (Uold = A0[k + 1])
            continue
        end
        out[k] = Uhat
        # Ĉ_{k+1} = [C̄_{k+1} on the a_k block ; Ũ_k† Ĉ_k Q_{k+1} on the ũ_k block]
        N = dag(Ut) * (Chat * ψ0[k + 1])
        Chat = E * Cbar[k + 1] + F * N
        k + 1 <= L - 1 && (Uold = E * A0[k + 1])
    end
    out[L] = Chat
    t_basis += (time_ns() - t0) / 1e9

    t0 = time_ns()
    ψ1 = MPS(out)
    ITensorMPS.setleftlim!(ψ1, L - 1)
    ITensorMPS.setrightlim!(ψ1, L + 1)
    chi_aug = maxlinkdim(ψ1)
    orthogonalize!(ψ1, L)
    truncate!(ψ1; maxdim, cutoff)
    normalize && normalize!(ψ1)
    t_trunc = (time_ns() - t0) / 1e9
    info = (; chi_aug, chi = maxlinkdim(ψ1), t_evolve, t_basis, t_env, t_trunc)
    return (; state = ψ1, log, info)
end

end # module BUGMPS
