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
#        `cutoff` (discarded weight) and `maxdim`.  The initial guess is
#        |b> itself, the forward-Euler half-step.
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

export trapezoid_rhs, trapezoid_step

# ===========================================================================
# A1: right-hand side  b = (I - Δτ/2 (H - shift I))|ψ>
# ===========================================================================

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
antiferromagnetic Heisenberg model (`H` negative definite) this shift is
essential for the conditioning of `I + Δτ/2 H`, and the benchmark uses
`shift = E0`.  For the Anderson/METTS calculations the paper instead
normalizes the state and updates the shift by the energy of the new state
after each step (Appendix D); passing that energy as `shift` here implements
the same procedure.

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
    c = Δτ / 2
    Hψ = apply(H, ψ; alg, maxdim, cutoff)
    ψscaled = (1 + c * shift) * ψ

    # ITensorMPS's `directsum` requires matching index directions and is not
    # available for QN-conserving MPSs; fall back to the density-matrix
    # addition (which also performs a direct sum of the local spaces, followed
    # by a density-matrix compression) in that case.
    if isnothing(add_alg)
        add_alg = hasqns(ψ) ? "densitymatrix" : "directsum"
    end

    if add_alg == "directsum"
        # direct sum of bond spaces, then compression
        b = +(ψscaled, (-c) * Hψ; alg = "directsum")
        return truncate(b; maxdim, cutoff)
    elseif add_alg == "densitymatrix"
        return +(ψscaled, (-c) * Hψ; alg = "densitymatrix", maxdim, cutoff)
    else
        error("unknown add_alg = $add_alg (use \"directsum\" or \"densitymatrix\")")
    end
end

# ===========================================================================
# A2/A3: linear solve with ITensorMPS.linsolve, then optional post-processing
# ===========================================================================

"""
    trapezoid_step(H, ψ, Δτ; shift=0.0, maxdim=200, cutoff=1e-10,
                   nsweeps=1, krylovdim=10, gmres_maxiter=1, gmres_tol=1e-12,
                   alg="densitymatrix", add_alg=nothing,
                   init_guess=:auto, normalize_state=false, outputlevel=0)

Advance the MPS `ψ` by one implicit trapezoid step of imaginary time `Δτ`,

    (I + Δτ/2 (H - shift I)) |ψ_new> = (I - Δτ/2 (H - shift I)) |ψ> ,

i.e. Eq. (4) of Zima et al.

Steps:

1. [`trapezoid_rhs`](@ref) forms `|b>` with the density-matrix MPO-MPS
   algorithm and compresses the direct sum.
2. `|x>` initial guess (`init_guess`): `:rhs` uses `|b>` (forward-Euler
   half-step); `:state` uses `|ψ>`; `:auto` (default) uses `|b>` when
   `(Δτ/2) * abs(shift) <= 1.0` and switches to the uncontaminated `|ψ>` in
   the stiff large-step regime (`(Δτ/2) * abs(shift) > 1.0`), avoiding
   high-energy mode amplification in the initial guess.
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
named tuple containing `nsweeps` and the final `maxlinkdim`.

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
        normalize_state::Bool = false,
        outputlevel::Int = 0
    )
    c = Δτ / 2

    if outputlevel >= 1
        @printf("trapezoid step: Δτ = %.6g, shift = %.6g\n", Δτ, shift)
    end

    b = trapezoid_rhs(H, ψ, Δτ; shift, maxdim, cutoff, alg, add_alg)

    x0 = if init_guess === :state || (init_guess === :auto && c * abs(shift) > 1.0)
        copy(ψ)
    elseif init_guess === :rhs || init_guess === :auto
        copy(b)
    else
        error("unknown init_guess = $init_guess (use :auto, :state, or :rhs)")
    end

    # (1 - c*shift) I + c H = I + c (H - shift I)
    #
    # `linsolve` is the documented ITensorMPS solver for (a0 + a1*A)x = b:
    # two-site DMRG sweeps, b projected into the basis of x, and KrylovKit
    # GMRES local solves.  `verbosity = 0` suppresses KrylovKit's warnings
    # when a local GMRES cycle reaches its Krylov dimension before `tol`.
    x = ITensorMPS.linsolve(
        H, b, x0, 1 - c * shift, c;
        nsweeps,
        maxdim,
        cutoff,
        updater_kwargs = (;
            krylovdim,
            maxiter = gmres_maxiter,
            tol = gmres_tol,
            verbosity = 0,
        ),
        outputlevel
    )

    if normalize_state
        normalize!(x)
    end

    return (; state = x, rhs = b, info = (; nsweeps, maxlinkdim = maxlinkdim(x)))
end

end # module Trapezoid
