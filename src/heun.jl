# ---------------------------------------------------------------------------
# Heun (explicit trapezoid / predictor-corrector) step for imaginary-time
# evolution of an MPS
#
# For the ODE  d|psi>/dtau = -(H - s I)|psi>  (Zima Eq. 2, with the spectral
# shift s), Heun's method is
#
#   |psi_tilde> = (I - h (H - s I)) |psi>
#   |psi_new>   = |psi> - (h/2) (H - s I) (|psi> + |psi_tilde>)
#               = (I - h A + h^2/2 A^2) |psi>,   A = H - s I.
#
# It is the explicit predictor-corrector analogue of the implicit trapezoid
# rule (Zima Eq. 4): the unknown endpoint in the trapezoid average is replaced
# by a forward-Euler prediction.  Only MPO-MPS applications and compressed MPS
# sums are needed; there is no linear solve.
#
# Stability (real spectrum, H shifted so that s = E0 and A is positive
# semidefinite): the amplification factor for a mode A|v> = lambda|v> is
#
#   R(z) = 1 - z + z^2/2,   z = lambda h.
#
# On the positive real axis |R(z)| <= 1 only for 0 <= z <= 2, so Heun is
# stable for h <= 2 / lambda_max.  This is the same real-axis threshold as
# forward Euler; Heun is not A-stable.  Consequently it cannot follow the
# exponentially growing steps of the paper's logarithmic grid to arbitrarily
# large propagation time.  The paper's Appendix A derives the threshold for
# forward Euler and the A-stability of the trapezoid rule; it does not print
# the Heun polynomial, so the threshold used here is the standard real-axis
# result for the scheme above.
#
# Library check (AGENTS.md): neither ITensors.jl/ITensorMPS.jl nor the Julia
# standard library provides a Heun stepper for MPS.  This file only composes
# `apply`, `+`, `truncate` and (optionally) `normalize!`; it does not
# reimplement an MPO-MPS product or a linear solver.
# ---------------------------------------------------------------------------
module Heun

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf

export heun_step

# Compressed MPS sum.  Dense and QN MPSs need different addition algorithms:
# ITensorMPS's direct sum is not available for QN-conserving MPSs.
function _add(a::MPS, b::MPS; maxdim::Int, cutoff::Real, add_alg)
    alg = isnothing(add_alg) ? (hasqns(a) ? "densitymatrix" : "directsum") : add_alg
    if alg == "directsum"
        return truncate(+(a, b; alg = "directsum"); maxdim, cutoff)
    elseif alg == "densitymatrix"
        return +(a, b; alg = "densitymatrix", maxdim, cutoff)
    else
        throw(ArgumentError("unknown add_alg = $alg (use \"directsum\" or \"densitymatrix\")"))
    end
end

"""
    heun_step(H, psi, dtau; shift=0.0, maxdim=200, cutoff=1e-10,
              alg="densitymatrix", add_alg=nothing,
              normalize_state=false, outputlevel=0)

Advance the MPS `psi` by one explicit Heun step of imaginary time `dtau` for

    d|psi>/dtau = -(H - shift I)|psi> .

The predictor and corrector are

    |p> = (I - dtau A) |psi>
    |x> = |psi> - (dtau/2) A (|psi> + |p>),   A = H - shift I,

and the returned `state` is `|x>` (optionally normalized).  `predictor` is
returned for diagnostics.  The step uses two MPO-MPS applications and no
linear solve.

Keywords `maxdim`, `cutoff`, `alg` and `add_alg` have the same meaning as in
[`Trapezoid.trapezoid_step`](@ref): `alg` selects the MPO-MPS algorithm and
`add_alg` selects the compressed-sum algorithm (`"directsum"` for dense MPSs,
`"densitymatrix"` for QN-conserving MPSs by default).

The scheme is explicit and therefore **not A-stable**: on a positive
semidefinite spectrum it is stable only while `dtau * lambda_max <= 2`.
"""
function heun_step(
        H::MPO, psi::MPS, dtau::Real;
        shift::Real = 0.0,
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        alg::String = "densitymatrix",
        add_alg::Union{Nothing, String} = nothing,
        normalize_state::Bool = false,
        outputlevel::Int = 0
    )
    (isfinite(dtau) && dtau > 0) || throw(ArgumentError("dtau must be finite and positive"))
    isfinite(shift) || throw(ArgumentError("shift must be finite"))
    length(H) == length(psi) ||
        throw(ArgumentError("H and psi must have the same length (got $(length(H)) vs $(length(psi)))"))
    hasqns(H) == hasqns(psi) ||
        throw(ArgumentError("H and psi must both conserve QNs or both be dense"))
    maxdim >= 1 || throw(ArgumentError("maxdim must be >= 1"))
    (isfinite(cutoff) && cutoff >= 0) || throw(ArgumentError("cutoff must be finite and >= 0"))
    alg in ("densitymatrix", "naive", "zipup") ||
        throw(ArgumentError("unknown alg = $alg (use \"densitymatrix\", \"naive\", or \"zipup\")"))
    h = dtau

    if outputlevel >= 1
        @printf("heun step: dtau = %.6g, shift = %.6g\n", h, shift)
    end

    # Forward-Euler predictor: |pred> = (1 + h * shift) |psi> - h H |psi>
    Hpsi = apply(H, psi; alg, maxdim, cutoff)
    pred = _add((1 + h * shift) * psi, (-h) * Hpsi; maxdim, cutoff, add_alg)

    # Corrector: |state> = (1 + (h/2)*shift)|psi> + (h/2)*shift|pred> - (h/2)(H|psi> + H|pred>)
    Hpred = apply(H, pred; alg, maxdim, cutoff)
    Hsum = _add(Hpsi, Hpred; maxdim, cutoff, add_alg)
    state = if shift == 0
        _add(psi, (-0.5 * h) * Hsum; maxdim, cutoff, add_alg)
    else
        base = _add((1 + 0.5 * h * shift) * psi, (0.5 * h * shift) * pred; maxdim, cutoff, add_alg)
        _add(base, (-0.5 * h) * Hsum; maxdim, cutoff, add_alg)
    end
    if normalize_state
        normalize!(state)
    end

    return (; state, predictor = pred, info = (; dtau = h, shift, maxlinkdim = maxlinkdim(state)))
end

end # module Heun
