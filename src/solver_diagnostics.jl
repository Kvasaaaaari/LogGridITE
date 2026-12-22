# ---------------------------------------------------------------------------
# Opt-in diagnostics for the local Krylov solves inside ITensorMPS sweeps
# (R-26 in COLLAB.md §6).
#
# `trapezoid_step` and `spectral_step` call `ITensorMPS.linsolve` with
# `verbosity = 0`, so a local GMRES solve that stops at `krylovdim` before
# `tol` is not reported, and the global residual of the MPS linear system is
# not computed.  This module records, per local solve,
#
#   numiter, numops (= operator applications), m_K (Krylov vectors built),
#   ‖r_loc‖ and ‖b_eff‖, converged, and the walltime split
#   env (environment update before the solve) / matvec / GMRES other
#   (Gram-Schmidt, projected RHS) / factor (SVD or QR after the solve),
#
# without changing the numerics: the updater below is
# `ITensorMPS.linsolve_updater` with the operator wrapped in a timing closure,
# and the observer only reads a clock.
#
# Library check (AGENTS.md): `ITensorMPS.linsolve` and `ITensorMPS.tdvp`
# accept a custom `updater` and an `observer!` (ITensorMPS
# `src/solvers/linsolve.jl`, `alternating_update.jl`, `sweep_update.jl`); the
# per-solve `KrylovKit.ConvergenceInfo` is returned by the updater but
# discarded by `alternating_update`.  No ITensor/KrylovKit routine records it,
# so this file only wraps those hooks.  It uses two non-exported ITensorMPS
# accessors, `ITensorMPS.operator` and `ITensorMPS.constant_term`, which are
# the ones `ITensorMPS.linsolve_updater` itself calls (ITensorMPS 0.4).
#
# Operator-call and Krylov-vector counts (KrylovKit 0.10): `KrylovKit.info.numops`
# undercounts the operator applications of a GMRES `linsolve` in two ways.
#   (i)  `linsolve(f, b, x0, a0, a1; kwargs...)` calls `apply_scalartype`,
#        which applies `f` once to `x0` when `Base.promote_op` cannot infer the
#        scalar type (it cannot for ITensors: `promote_op(inner, ITensor,
#        ITensor) == Any`); `ITensorMPS.linsolve_updater` pays the same call,
#        so this is a real cost of every local solve, not one of the wrapper.
#   (ii) `linsolve/gmres.jl` counts the initial residual (1), the first
#        Arnoldi vector (1), every `expand!` (1 each) and every explicit
#        residual (1 each), but not the operator application of
#        `initialize!(iter, fact)` on each restart.
# The wrapper therefore counts the calls itself (`ncalls`, which also enters
# `t_matvec`), and the number of Krylov vectors built over all cycles is
#   m_K = numops + numiter - 3   (numiter >= 1),   m_K = 0   (numiter == 0),
# i.e. numops minus the initial and one explicit residual, plus the
# `numiter - 1` uncounted restarts.  A restart that follows a failed
# explicit-residual check (estimated residual below `tol`, explicit one
# above) adds one more explicit residual, so in that rare case m_K exceeds
# the vector count by one per such restart.  A solve is at the ceiling when
# it is not converged and built `krylovdim * maxiter` vectors.
# ---------------------------------------------------------------------------
module SolverDiagnostics

using ITensors
using ITensorMPS
using KrylovKit: KrylovKit
using LinearAlgebra
using Statistics: mean

export LocalSolveLog,
       instrumented_linsolve,
       instrumented_exponentiate_updater,
       timing_observer,
       summarize_local_solves,
       linear_rel_residual,
       TruncationObserver

"""
    LocalSolveLog(; krylovdim, maxiter)

Per-local-solve record filled by [`instrumented_linsolve`](@ref) (or by the
updater from [`instrumented_exponentiate_updater`](@ref)).  Times are in
seconds.  `kind[k]` is `:linsolve` or `:exponentiate`; `nsite[k]` is the
number of sites of the local problem (0 for the TDVP backward bond step);
`call[k]` counts the `linsolve`/`tdvp` calls sharing the log, `system[k]` the
linear systems (one per `trapezoid_step`, one per stage system of
`spectral_step`, whose sweep-1 / remaining-sweep / 1-site calls continue one
system; 1 for `tdvp` and BUG), and `sweep[k]`, `bond[k]` are taken from the
ITensorMPS observer (0 when not observed).
`numops[k]` is KrylovKit's count; `ncalls[k]` the operator applications
actually made (see the file header: `ncalls = numops + max(numiter, 1)` for
a GMRES solve with the scalar-type probe call, `ncalls = numops` for
`exponentiate`).
"""
mutable struct LocalSolveLog
    krylovdim::Int
    maxiter::Int
    kind::Vector{Symbol}
    nsite::Vector{Int}
    call::Vector{Int}
    system::Vector{Int}
    sweep::Vector{Int}
    bond::Vector{Int}
    numiter::Vector{Int}
    numops::Vector{Int}
    ncalls::Vector{Int}
    m_K::Vector{Int}
    normres::Vector{Float64}
    normb::Vector{Float64}
    converged::Vector{Bool}
    localdim::Vector{Int}
    t_env::Vector{Float64}
    t_matvec::Vector{Float64}
    t_local::Vector{Float64}
    t_factor::Vector{Float64}
    t_mark::UInt64
    t_upd_end::UInt64
    pending::Bool
    ncall::Int
    nsystem::Int
end

function LocalSolveLog(; krylovdim::Int, maxiter::Int)
    return LocalSolveLog(
        krylovdim, maxiter, Symbol[], Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[],
        Float64[], Float64[], Bool[], Int[], Float64[], Float64[], Float64[], Float64[],
        time_ns(), time_ns(), false, 0, 0
    )
end

_nsite(problem) = ITensorMPS.nsite(problem)

# Close the record of the previous local solve: everything between the end
# of its updater call and now is the factorization (SVD / QR) and, in
# 1-site sweeps, the orthogonality-center move.
function _close_pending!(log::LocalSolveLog, t::UInt64)
    if log.pending
        log.t_factor[end] = (t - log.t_upd_end) / 1e9
        log.pending = false
    end
    log.t_mark = t
    return log
end

struct _TimingObserver
    log::LocalSolveLog
end

function ITensorMPS.update_observer!(o::_TimingObserver; sweep = 0, bond = 0, kwargs...)
    t = time_ns()
    log = o.log
    if log.pending
        log.sweep[end] = sweep
        log.bond[end] = bond
        # the TDVP backward bond step shares the observer call of its site step
        if length(log.sweep) >= 2 && log.sweep[end - 1] == 0 && log.call[end - 1] == log.call[end]
            log.sweep[end - 1] = sweep
            log.bond[end - 1] = bond
        end
    end
    _close_pending!(log, t)
    return o
end

function _record!(
        log::LocalSolveLog, kind::Symbol, nsite::Int, info, normb::Real, localdim::Int,
        t_start::UInt64, t_end::UInt64, t_mv::UInt64, ncalls::Int
    )
    # A previous solve whose observer call was skipped (e.g. the backward bond
    # step of 1-site TDVP, which shares one observer call with the forward
    # site update) is closed here with its post-solve time as `t_factor`;
    # this solve then has no separately measured environment time.
    t_env = log.pending ? 0.0 : (t_start - log.t_mark) / 1e9
    _close_pending!(log, t_start)
    numiter = info.numiter
    numops = info.numops
    m_K = kind === :linsolve ? (numiter == 0 ? 0 : max(numops + numiter - 3, 0)) : numops
    push!(log.kind, kind)
    push!(log.nsite, nsite)
    push!(log.call, max(log.ncall, 1))
    push!(log.system, max(log.nsystem, 1))
    push!(log.sweep, 0)
    push!(log.bond, 0)
    push!(log.numiter, numiter)
    push!(log.numops, numops)
    push!(log.ncalls, ncalls)
    push!(log.m_K, m_K)
    push!(log.normres, Float64(info.normres))
    push!(log.normb, Float64(normb))
    push!(log.converged, info.converged >= 1)
    push!(log.localdim, localdim)
    push!(log.t_env, t_env)
    push!(log.t_matvec, t_mv / 1e9)
    push!(log.t_local, (t_end - t_start) / 1e9)
    push!(log.t_factor, 0.0)
    log.t_upd_end = t_end
    log.pending = true
    return log
end

# Wrap an operator so that its walltime accumulates in `acc` and its calls in
# `ncall` (every call, including those KrylovKit does not count).
function _timed(A, acc::Base.RefValue{UInt64}, ncall::Base.RefValue{Int})
    return function (v)
        t0 = time_ns()
        y = A(v)
        acc[] += time_ns() - t0
        ncall[] += 1
        return y
    end
end

function _linsolve_updater(log::LocalSolveLog)
    return function (problem, init; internal_kwargs, coefficients, kwargs...)
        t_start = time_ns()
        A = ITensorMPS.operator(problem)
        b = ITensorMPS.constant_term(problem)
        acc = Ref(UInt64(0))
        ncall = Ref(0)
        x, info = KrylovKit.linsolve(
            _timed(A, acc, ncall), b, init, coefficients[1], coefficients[2]; kwargs...
        )
        t_end = time_ns()
        _record!(
            log, :linsolve, _nsite(problem), info, norm(b), dim(init), t_start, t_end, acc[],
            ncall[]
        )
        return x, (; info)
    end
end

"""
    instrumented_exponentiate_updater(log)

Drop-in replacement for the default `ITensorMPS.tdvp` updater
(`KrylovKit.exponentiate`) that records every local exponential in `log`
(`m_K = numops`, the number of operator applications).  Pass it as
`tdvp(H, t, ψ; updater = instrumented_exponentiate_updater(log),
(observer!) = timing_observer(log), ...)`.
"""
function instrumented_exponentiate_updater(log::LocalSolveLog)
    return function (operator, init; internal_kwargs, kwargs...)
        t_start = time_ns()
        acc = Ref(UInt64(0))
        ncall = Ref(0)
        state, info = KrylovKit.exponentiate(
            _timed(operator, acc, ncall), internal_kwargs.time_step, init; kwargs...
        )
        t_end = time_ns()
        _record!(
            log, :exponentiate, ITensorMPS.nsite(operator), info, norm(init), dim(init),
            t_start, t_end, acc[], ncall[]
        )
        return state, (; info)
    end
end

"""
    timing_observer(log)

Observer for `ITensorMPS.alternating_update` (`linsolve`, `tdvp`) that closes
the current record of `log`: the time between the end of the local solve and
the observer call is the SVD/QR factorization (`t_factor`).
"""
timing_observer(log::LocalSolveLog) = _TimingObserver(log)

"""
    TruncationObserver()

Observer for `ITensorMPS.alternating_update` (`linsolve`, `tdvp`) that reads
the `spec` (`ITensors.Spectrum`) of every two-site bond update and records
`n` (number of truncated bond updates), `sum` and `max` of `spec.truncerr`.
`truncerr` is the discarded weight of that SVD, relative to the norm of the
two-site tensor (ITensors' default `use_relative_cutoff = true`), from both
`cutoff` and `maxdim`.  It only reads keyword arguments, so the numerics are
unchanged.  Truncations outside `alternating_update` (e.g. the MPO-MPS
`apply` and the `+`/`truncate` of a right-hand side) are not seen.
"""
mutable struct TruncationObserver
    n::Int
    sum::Float64
    max::Float64
end
TruncationObserver() = TruncationObserver(0, 0.0, 0.0)

function ITensorMPS.update_observer!(o::TruncationObserver; spec = nothing, kwargs...)
    if !isnothing(spec)
        e = Float64(spec.truncerr)
        o.n += 1
        o.sum += e
        o.max = max(o.max, e)
    end
    return o
end

"""
    instrumented_linsolve(log, A, b, x0, a0, a1; updater_kwargs, continue_system = false,
                          kwargs...)

`ITensorMPS.linsolve(A, b, x0, a0, a1; ...)` with every local GMRES solve
recorded in `log`.  `kwargs` (`nsweeps`, `nsite`, `maxdim`, `cutoff`,
`outputlevel`) are forwarded unchanged.  Each call starts a new linear system
in `log.system` unless `continue_system = true` (a later stage of the same
system, e.g. the remaining sweeps after sweep 1 of `spectral_step`).  An
optional `observer` (e.g. a [`TruncationObserver`](@ref)) is called after the
timing observer at every bond update.  Returns `(x, t_total)` with the walltime
of the whole call in seconds.
"""
function instrumented_linsolve(
        log::LocalSolveLog, A::MPO, b::MPS, x0::MPS, a0::Number, a1::Number;
        updater_kwargs = (;), continue_system::Bool = false, observer = nothing, kwargs...
    )
    t0 = time_ns()
    log.t_mark = t0
    log.pending = false
    log.ncall += 1
    if !continue_system || log.nsystem == 0
        log.nsystem += 1
    end
    x = ITensorMPS.linsolve(
        A, b, x0, a0, a1;
        updater = _linsolve_updater(log),
        updater_kwargs,
        (observer!) = isnothing(observer) ? _TimingObserver(log) :
            ITensorMPS.compose_observers(_TimingObserver(log), observer),
        kwargs...
    )
    t1 = time_ns()
    _close_pending!(log, t1)
    return x, (t1 - t0) / 1e9
end

"""
    summarize_local_solves(log)

Aggregate a [`LocalSolveLog`](@ref):

- `n_local`, `nmatvec` (operator applications actually made, `sum(ncalls)`),
  `numops` (KrylovKit's count, `sum(numops)`; smaller than `nmatvec` for
  GMRES, see the file header), `mK_max`, `mK_mean`;
- `frac_at_ceiling`: fraction of solves that stopped unconverged after
  `krylovdim * maxiter` Krylov vectors (the silent cap of R-26);
- `frac_unconverged`, `max_rel_local_res`, `mean_rel_local_res`
  (`‖r_loc‖ / ‖b_eff‖`);
- `final_sweep_max_rel_local_res`, `final_sweep_frac_at_ceiling`: the same
  over the final sweep of every linear system in the log, i.e. the last sweep
  of the last call of each `system` (every Schur block of a
  `spectral_step(...; solver = :schur)` panel; for a system solved in
  several calls, such as sweep 1 at `tol_sweep1` followed by the remaining
  sweeps, only the last call counts; early sweeps start far from the
  solution, so their local residuals are larger by construction);
- `t_env`, `t_matvec`, `t_gmres_other` (`t_local - t_matvec`), `t_factor`
  (seconds, summed).
"""
function summarize_local_solves(log::LocalSolveLog)
    n = length(log.numops)
    if n == 0
        return (;
            n_local = 0, nmatvec = 0, numops = 0, mK_max = 0, mK_mean = 0.0, frac_at_ceiling = 0.0,
            frac_unconverged = 0.0, max_rel_local_res = 0.0, mean_rel_local_res = 0.0,
            final_sweep_max_rel_local_res = 0.0, final_sweep_frac_at_ceiling = 0.0,
            t_env = 0.0, t_matvec = 0.0, t_gmres_other = 0.0, t_factor = 0.0,
        )
    end
    rel = [nb > 0 ? r / nb : r for (r, nb) in zip(log.normres, log.normb)]
    cap = log.krylovdim * log.maxiter
    at_ceiling = [
        (k === :linsolve) && !c && (m >= cap)
            for (k, c, m) in zip(log.kind, log.converged, log.m_K)
    ]
    lin = log.kind .=== :linsolve
    # final sweep of each linear system: the last (call, sweep) pair of the system
    last = Dict{Int, Tuple{Int, Int}}()
    for (s, c, sw) in zip(log.system, log.call, log.sweep)
        last[s] = max(get(last, s, (c, sw)), (c, sw))
    end
    fin = [(c, sw) == last[s] for (s, c, sw) in zip(log.system, log.call, log.sweep)]
    fin_lin = fin .& lin
    return (;
        n_local = n,
        nmatvec = sum(log.ncalls),
        numops = sum(log.numops),
        mK_max = maximum(log.m_K),
        mK_mean = mean(log.m_K),
        frac_at_ceiling = count(at_ceiling) / n,
        frac_unconverged = count(!, log.converged) / n,
        max_rel_local_res = any(lin) ? maximum(rel[lin]) : 0.0,
        mean_rel_local_res = any(lin) ? mean(rel[lin]) : 0.0,
        final_sweep_max_rel_local_res = any(fin_lin) ? maximum(rel[fin_lin]) : 0.0,
        final_sweep_frac_at_ceiling = count(at_ceiling .& fin) / max(count(fin), 1),
        t_env = sum(log.t_env),
        t_matvec = sum(log.t_matvec),
        t_gmres_other = sum(log.t_local) - sum(log.t_matvec),
        t_factor = sum(log.t_factor),
    )
end

"""
    linear_rel_residual(H, x, b, a0, a1)

Global relative residual `‖(a0 I + a1 H)|x> - |b>‖ / ‖|b>‖` of an MPS linear
system, from exact MPS inner products (no MPO-MPS `apply` truncation):

    ‖Ax‖² = |a0|²⟨x|x⟩ + 2 Re(conj(a0) a1 ⟨x|H|x⟩) + |a1|²⟨Hx|Hx⟩,
    ⟨b|Ax⟩ = a0⟨b|x⟩ + a1⟨b|H|x⟩,

for Hermitian `H`.  Cost `O(L χ³ D²)` from `inner(H, x, H, x)`.  The
expansion subtracts near-equal numbers, so the result is floored near
`sqrt(eps(Float64)) ≈ 1e-8` times `‖Ax‖ / ‖b‖` (same floor as
`Spectral.stage_rel_residual`).
"""
function linear_rel_residual(H::MPO, x::MPS, b::MPS, a0::Number, a1::Number)
    nb2 = real(inner(b, b))
    nb2 > 0 || return NaN
    xx = real(inner(x, x))
    xHx = inner(x', H, x)
    Hx2 = real(inner(H, x, H, x))
    bx = inner(b, x)
    bHx = inner(b', H, x)
    Ax2 = abs2(a0) * xx + 2 * real(conj(a0) * a1 * xHx) + abs2(a1) * Hx2
    bAx = a0 * bx + a1 * bHx
    r2 = Ax2 - 2 * real(bAx) + nb2
    return sqrt(max(r2, 0.0) / nb2)
end

end # module SolverDiagnostics
