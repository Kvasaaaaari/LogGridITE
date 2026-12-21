# ---------------------------------------------------------------------------
# Implicit trapezoid step for imaginary-time evolution of an MPS
#
#   (I + Δτ/2 H) |ψ^(k)> = (I - Δτ/2 H) |ψ^(k-1)>                 (Zima Eq. 4)
#
# Reference:
#   J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, J. Kaye,
#   "Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
#   Logarithmic Grids", arXiv:2606.02930, Eq. (4) and Appendix B.
#
# The step is split into the two operations described in the paper:
#
#   A1.  b = (I - Δτ/2 (H - shift I))|ψ> is formed with the density-matrix
#        MPO-MPS algorithm (ITensorMPS `apply`, alg = "densitymatrix"), and
#        the sum with |ψ> is taken as a direct sum of bond spaces followed by
#        compression (ITensorMPS `+` with alg = "directsum" and `truncate`;
#        for QN-conserving MPSs the density-matrix addition is used instead,
#        because ITensorMPS's direct sum is not available there).
#
#   A2.  (a0 I + a1 H)|x> = |b>, with a0 = 1 - Δτ shift/2 and a1 = Δτ/2,
#        is solved by ITensorMPS's exported `linsolve`.  That function is
#        exactly the two-site DMRG-style linear solver described in the
#        paper's Appendix B: it builds a `ProjMPO` and a `ReducedLinearProblem`
#        (so the right-hand side is projected into the same mixed-canonical
#        basis as the current iterate), solves each local problem with
#        KrylovKit's GMRES, and SVD-splits/truncates the local solution with
#        `cutoff` (discarded weight) and `maxdim`.  The `:auto` initial
#        guess uses `|b>` when non-stiff and switches to `|ψ>` once stiff to
#        avoid high-energy amplification.
#
#   A3.  the state can be normalized after the step (`normalize_state`) and
#        the Hamiltonian shifted by an energy (`shift`), as in the paper's
#        Anderson/METTS runs.
#
# No linear-solver machinery is reimplemented here.  `trapezoid_step` only
# builds the right-hand side, sets the coefficients and the solver options,
# and calls ITensorMPS's solver; the trapezoid-specific logic is the shift,
# the RHS, the initial guess and the post-processing.
#
# A detailed explanation is in docs/trapezoid.md.
# ---------------------------------------------------------------------------
module Trapezoid

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf
using ..SolverDiagnostics: LocalSolveLog, instrumented_linsolve, summarize_local_solves,
                           linear_rel_residual, TruncationObserver

export trapezoid_rhs, trapezoid_step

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
    (isfinite(Δτ) && Δτ > 0) || throw(ArgumentError("Δτ must be finite and positive"))
    isfinite(shift) || throw(ArgumentError("shift must be finite"))
    length(H) == length(ψ) ||
        throw(ArgumentError("H and ψ must have the same length (got $(length(H)) vs $(length(ψ)))"))
    hasqns(H) == hasqns(ψ) ||
        throw(ArgumentError("H and ψ must both conserve QNs or both be dense"))
    maxdim >= 1 || throw(ArgumentError("maxdim must be >= 1"))
    (isfinite(cutoff) && cutoff >= 0) || throw(ArgumentError("cutoff must be finite and >= 0"))
    alg in ("densitymatrix", "naive", "zipup") ||
        throw(ArgumentError("unknown alg = $alg (use \"densitymatrix\", \"naive\", or \"zipup\")"))
    c = Δτ / 2
    Hψ = apply(H, ψ; alg, maxdim, cutoff)
    Hψ_norm = norm(Hψ)
    ψscaled = (1 + c * shift) * ψ

    # ITensorMPS's `directsum` requires matching index directions and is not
    # available for QN-conserving MPSs; fall back to the density-matrix
    # addition (which also performs a direct sum of the local spaces, followed
    # by a density-matrix compression) in that case.
    if isnothing(add_alg)
        add_alg = hasqns(ψ) ? "densitymatrix" : "directsum"
    end

    rhs = if add_alg == "directsum"
        # direct sum of bond spaces, then compression
        b = +(ψscaled, (-c) * Hψ; alg = "directsum")
        truncate(b; maxdim, cutoff)
    elseif add_alg == "densitymatrix"
        add_cutoff = if shift == 0.0 || cutoff == 0.0
            Float64(cutoff)
        else
            # Counteract incoherent Tr(ρ_ψ + ρ_Hψ) ≈ 2 (c*shift)^2 inflation.
            trace_scale = (1 + c * shift)^2 * real(inner(ψ, ψ)) + (c * Hψ_norm)^2
            max(1e-15, Float64(cutoff) / max(1.0, trace_scale))
        end
        +(ψscaled, (-c) * Hψ; alg = "densitymatrix", maxdim, cutoff = add_cutoff)
    else
        throw(ArgumentError("unknown add_alg = $add_alg (use \"directsum\" or \"densitymatrix\")"))
    end
    return (; rhs, Hψ_norm)
end

"""
    trapezoid_rhs(H, ψ, Δτ; shift=0.0, maxdim, cutoff,
                  alg="densitymatrix", add_alg=nothing)

Form the right-hand side of the implicit trapezoid step,

    |b> = (I - Δτ/2 (H - shift I)) |ψ>  ,

by applying the MPO `H` to the MPS `ψ` with ITensor's density-matrix
MPO-MPS algorithm, adding the result to `ψ` as a direct sum of bond spaces,
and compressing the sum back to bond dimension `maxdim` / discarded weight
`cutoff`.

`shift` implements the spectral shift `H -> H - shift*I`.  The paper shifts
the Hamiltonian so that the ground-state energy is zero; for the
antiferromagnetic Heisenberg model (`H` negative definite) pre-shifting the
MPO (`H_s = H - E0 * I` with `shift = 0.0`) is strongly preferred—especially
for QN-conserving MPSs—because both `apply(H, ψ)` and incoherent
`densitymatrix` addition (`ρ1 + ρ2`) otherwise lose dynamic range when
`c * |shift| >> 1`.  When `shift != 0` on the `"densitymatrix"` addition
path, `add_cutoff` is tightened inversely with `(1 + c*shift)^2 ||ψ||^2 +
c^2 ||Hψ||^2` to prevent `Tr(ρ1 + ρ2)` from inflating the truncation floor.

Keywords:

- `maxdim`, `cutoff`: bond dimension and discarded-weight cutoff used both
  for the MPO-MPS product and for the compression of the sum.  ITensor's
  `cutoff` is the (relative) sum of discarded squared singular values, i.e.
  exactly the "discarded weight" of the paper.
- `alg`: algorithm for the MPO-MPS product, `"densitymatrix"` (default) or
  `"naive"`/`"zipup"`, see `ITensorMPS.apply`.
- `add_alg`: `"directsum"` (direct sum followed by `truncate`, as in the
  paper) or `"densitymatrix"` (compression during the addition).  The
  default `nothing` selects `"directsum"` for dense MPSs and
  `"densitymatrix"` for QN-conserving MPSs, for which ITensorMPS's
  `directsum` is not available.

See also [`trapezoid_step`](@ref).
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
# A2/A3: linear solve with ITensorMPS.linsolve, then optional post-processing
# ===========================================================================

"""
    trapezoid_step(H, ψ, Δτ; shift=0.0, maxdim=200, cutoff=1e-10,
                   nsweeps=1, krylovdim=10, gmres_maxiter=1, gmres_tol=1e-12,
                   alg="densitymatrix", add_alg=nothing,
                   init_guess=:auto, spectral_width=nothing,
                   normalize_state=false, diagnostics=false, outputlevel=0)

Advance the MPS `ψ` by one implicit trapezoid step of positive imaginary time `Δτ > 0`,

    (I + Δτ/2 (H - shift I)) |ψ_new> = (I - Δτ/2 (H - shift I)) |ψ> ,

i.e. Eq. (4) of Zima et al.

Steps:

1. [`trapezoid_rhs`](@ref) forms `|b>` with the density-matrix MPO-MPS
   algorithm and compresses the direct sum.
2. `|x>` initial guess (`init_guess`): `:rhs` uses `|b>` (forward-Euler
   half-step); `:state` uses `|ψ>`; `:auto` (default) uses `|ψ>` once
   stiff and `|b>` otherwise.  If `spectral_width` is provided (recommended
   when passing a pre-shifted MPO `H_s` with `shift = 0.0`), stiffness is
   measured via `(Δτ/2) * spectral_width > 1.0` so late-time eigenstates
   (`||H_s ψ|| -> 0`) do not revert to `|b>`.  Otherwise it falls back to
   `(Δτ/2) * abs(shift) > 1.0` (when `shift != 0`) or
   `(Δτ/2) * ||H ψ|| / ||ψ|| > 0.5`.
3. The linear system `(a0 I + a1 H)|x> = |b>` with `a0 = 1 - Δτ shift/2` and
   `a1 = Δτ/2` is solved by `ITensorMPS.linsolve`, the two-site DMRG-style
   solver with projected right-hand side and KrylovKit GMRES local solves
   that is described in the paper's Appendix B.  `nsweeps`, `maxdim` and
   `cutoff` are forwarded to it; `krylovdim`, `gmres_maxiter` and
   `gmres_tol` are forwarded to KrylovKit through `updater_kwargs`.
4. Optionally the state is normalized (`normalize_state = true`; the paper
   does this for the Anderson/METTS calculations).

Returns a named tuple `(; state, rhs, info)` with the new MPS `state`, the
right-hand side `rhs` (useful for residual checks) and a small `info`
named tuple containing `nsweeps`, the final `maxlinkdim`, and the discarded
weight of the `linsolve` sweeps: `n_trunc` bond updates with sum
`truncerr_sum` and maximum `truncerr_max` of the per-bond relative discarded
weight (`SolverDiagnostics.TruncationObserver`; the truncations of the
right-hand side, step 1, are not included).

With `diagnostics = true` the numerics are unchanged and `info` gains a field
`diag` with the per-local-solve record `log`
(`SolverDiagnostics.LocalSolveLog`: `numiter`, `numops`, `ncalls`, `m_K`, local
residuals, walltime split), its `summary`
(`SolverDiagnostics.summarize_local_solves`), the walltimes `t_rhs` (A1:
`apply` + addition) and `t_linsolve` (A2), and the global relative residual
`global_rel_residual = ‖(a0 I + a1 H)x - b‖ / ‖b‖` of the returned (not yet
normalized) solution, computed by `SolverDiagnostics.linear_rel_residual` in
`t_residual` seconds.

See also [`trapezoid_rhs`](@ref) and `ITensorMPS.linsolve`.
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
        check_hpd_shift::Bool = false,
        diagnostics::Bool = false,
        outputlevel::Int = 0
    )
    (isfinite(Δτ) && Δτ > 0) || throw(ArgumentError("Δτ must be finite and positive"))
    isfinite(shift) || throw(ArgumentError("shift must be finite"))
    nsweeps >= 1 || throw(ArgumentError("nsweeps must be >= 1"))
    krylovdim >= 1 || throw(ArgumentError("krylovdim must be >= 1"))
    gmres_maxiter >= 1 || throw(ArgumentError("gmres_maxiter must be >= 1"))
    (isfinite(gmres_tol) && gmres_tol > 0) || throw(ArgumentError("gmres_tol must be finite and positive"))
    (isnothing(spectral_width) || (isfinite(spectral_width) && spectral_width >= 0)) ||
        throw(ArgumentError("spectral_width must be finite and >= 0"))
    c = Δτ / 2
    if check_hpd_shift && (1 - c * shift <= 0)
        throw(
            ArgumentError(
                "pole/indefiniteness guard triggered for positive-semidefinite MPO: " *
                "1 - (Δτ/2)*shift = $(1 - c * shift) <= 0 (Δτ=$Δτ, shift=$shift)"
            )
        )
    end

    if outputlevel >= 1
        @printf("trapezoid step: Δτ = %.6g, shift = %.6g\n", Δτ, shift)
    end

    t_rhs0 = time_ns()
    b, Hψ_norm = _trapezoid_rhs_with_norm(H, ψ, Δτ; shift, maxdim, cutoff, alg, add_alg)
    t_rhs = (time_ns() - t_rhs0) / 1e9

    x0 = if init_guess === :state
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
        throw(ArgumentError("unknown init_guess = $init_guess (use :auto, :state, or :rhs)"))
    end

    # (1 - c*shift) I + c H = I + c (H - shift I)
    #
    # `linsolve` is the documented ITensorMPS solver for (a0 + a1*A)x = b:
    # two-site DMRG sweeps, b projected into the basis of x, and KrylovKit
    # GMRES local solves.  `verbosity = 0` suppresses KrylovKit's warnings
    # when a local GMRES cycle reaches its Krylov dimension before `tol`.
    a0 = 1 - c * shift
    updater_kwargs = (;
        krylovdim,
        maxiter = gmres_maxiter,
        tol = gmres_tol,
        verbosity = 0,
    )
    diag = nothing
    # Reads the discarded weight of every linsolve bond update (no numerical effect).
    trunc = TruncationObserver()
    if diagnostics
        log = LocalSolveLog(; krylovdim, maxiter = gmres_maxiter)
        x, t_linsolve = instrumented_linsolve(
            log, H, b, x0, a0, c; nsweeps, maxdim, cutoff, updater_kwargs, outputlevel,
            observer = trunc,
        )
        t_res0 = time_ns()
        global_rel_residual = linear_rel_residual(H, x, b, a0, c)
        t_residual = (time_ns() - t_res0) / 1e9
        diag = (;
            log, summary = summarize_local_solves(log), t_rhs, t_linsolve,
            global_rel_residual, t_residual,
        )
    else
        x = ITensorMPS.linsolve(
            H, b, x0, a0, c; nsweeps, maxdim, cutoff, updater_kwargs, outputlevel,
            (observer!) = trunc,
        )
    end

    if normalize_state
        normalize!(x)
    end

    χ_fin = maxlinkdim(x)
    info = (;
        nsweeps, maxlinkdim = χ_fin, state_maxlinkdim = χ_fin, shift = Float64(shift),
        n_trunc = trunc.n, truncerr_sum = trunc.sum, truncerr_max = trunc.max,
    )
    return (;
        state = x,
        rhs = b,
        info = diagnostics ? merge(info, (; diag)) : info,
    )
end

end # module Trapezoid
