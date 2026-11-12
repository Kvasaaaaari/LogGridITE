# ---------------------------------------------------------------------------
# Spectral (Gauss-Legendre collocation) step for imaginary-time evolution
#
# Reference: J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet,
# J. Kaye, "Fast Tensor Network Imaginary Time Evolution by Implicit Stepping
# on Logarithmic Grids", arXiv:2606.02930, Method section:
#
#   "we also explore a scheme which replaces the trapezoid approximation with
#    an implicit, A-stable, and spectrally accurate Gauss-Legendre collocation
#    approach.  The solution is approximated in time by a Legendre polynomial
#    expansion ... and the coefficients of the expansion are obtained by
#    enforcing the integral equation (3) ... at the Gauss-Legendre nodes.
#    This leads to a single linear system for the Legendre coefficients on
#    each panel."
#
# ---------------------------------------------------------------------------
# Library check (per AGENTS.md)
# ---------------------------------------------------------------------------
# Before writing this file, the installed sources of ITensors.jl,
# ITensorMPS.jl, NDTensors.jl and the Julia stdlib were searched for
#   - Gauss-Legendre nodes/weights,
#   - Legendre polynomials / Vandermonde / integrals,
#   - spectral or collocation ODE solvers.
# None exists in those libraries.  `QuadGK` and `SpecialFunctions` are only
# transitive dependencies and do not provide a Gauss-Legendre rule of fixed
# order; they are not used.  The rule below is the standard Golub-Welsch
# construction using `LinearAlgebra.eigen(SymTridiagonal(...))`.
#
# Everything else is a library call:
#   - `ITensorMPS.linsolve` solves the stage system (two-site DMRG sweeps,
#     projected RHS, KrylovKit GMRES),
#   - `apply` for the MPO-MPS products,
#   - `+` / `truncate` for compressed MPS sums (including the `+` used for
#     the panel endpoint),
#   - `orthogonalize!`, `onehot`, `linkind`, `siteind` for the stage MPS.
# Only the Gauss-Legendre rule, the Legendre matrices, the combined MPO
# (stage site + physical chain) and the coefficient extraction are new; all
# are thin builders around existing ITensor operations.
# ---------------------------------------------------------------------------
# Reconstruction used here
# ---------------------------------------------------------------------------
# Unknowns are the Legendre coefficients c_m, m=0..p-1, of the solution on a
# panel [a,b]:
#
#   psi(s) = sum_m P_m(x) c_m,      x = 2(s-a)/h - 1,   h = b-a.
#
# Enforcing the integral equation at the Gauss nodes x_i gives
#
#   psi(x_i) + (h/2) sum_m S_{im} H c_m = psi_a,
#   psi(x_i) = sum_m V_{im} c_m,
#
# i.e. the single p x p block system (coefficient form)
#
#   (V ⊗ I + (h/2) S ⊗ H) c = 1 ⊗ psi_a,
#   V_{im} = P_m(x_i),   S_{im} = ∫_{-1}^{x_i} P_m(x) dx.
#
# With the spectral shift H -> H - s I:
#
#   ((V - (h/2)s S) ⊗ I + (h/2) S ⊗ H) c = 1 ⊗ psi_a.
#
# Preconditioning by V^{-1} ⊗ I places both the ket and bra stage indices in
# the orthonormal-like Legendre polynomial mode basis (so two-site DMRG SVD
# truncation on the stage bond preserves the leading Legendre modes rather
# than mixing nodal rows with modal columns):
#
#   ((I_p - (h/2)s S_leg) ⊗ I + (h/2) S_leg ⊗ H) c = e_1 ⊗ psi_a,
#   S_leg = V^{-1} S,   e_1 = [1, 0, ..., 0]^T.
#
# The endpoint follows from ∫_{-1}^{1} P_m = 2 δ_{m0}:
#
#   psi_b = psi_a - h (H - sI) c_0
#         = psi_a + h s c_0 - h H c_0,
#   c_0 = (1/2) sum_i w_i psi(x_i) = the m=0 coefficient.
#
# This is Option 1 of the reconstruction: the stage index is an extra MPS
# site of dimension p, and the whole panel is one linear system for the
# coefficient MPS.  Option 2 (diagonalise the nodal matrix Q = S V^{-1} and
# solve p decoupled complex systems) was tested and rejected: the eigenvector
# matrix of Q is ill-conditioned (cond ~ 8e3 at p=8) and the resulting
# cancellation makes p>=8 unreliable.
#
# The stage formulation is dense-only in this version: the extra stage index
# is a dense `Index(p)`, so mixing it with QN-conserving physical indices is
# not supported.  The physical chain itself may be QN-free; the trapezoid
# module covers the QN case.
# ---------------------------------------------------------------------------
module Spectral

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf

export spectral_rule, gauss_legendre, spectral_step

# ===========================================================================
# Gauss-Legendre rule and Legendre data
# ===========================================================================

"""
    gauss_legendre(p)

Return the `p` Gauss-Legendre nodes `x` and weights `w` on `[-1, 1]`.

Golub-Welsch: the nodes are the eigenvalues of the symmetric tridiagonal
Jacobi matrix with zero diagonal and off-diagonal
`β_k = k / sqrt(4k^2 - 1)`, and the weights are `2 * (first eigenvector
component)^2`.  No Gauss-Legendre rule exists in ITensors/ITensorMPS or the
Julia stdlib; `LinearAlgebra.eigen(SymTridiagonal(...))` is the only library
call used.
"""
function gauss_legendre(p::Int)
    p >= 1 || throw(ArgumentError("p must be positive"))
    p == 1 && return [0.0], [2.0]
    β = [k / sqrt(4k^2 - 1) for k in 1:(p - 1)]
    F = eigen(SymTridiagonal(zeros(p), β))
    x = collect(F.values)
    w = 2 .* (F.vectors[1, :]).^2
    return x, w
end

# Legendre polynomials P_0 .. P_pmax at the nodes x (columns of the result)
function _legendre_all(x::AbstractVector, pmax::Int)
    P = zeros(length(x), pmax + 1)
    P[:, 1] .= 1.0
    if pmax >= 1
        P[:, 2] .= x
    end
    for n in 1:(pmax - 1)
        P[:, n + 2] .= ((2n + 1) .* x .* P[:, n + 1] .- n .* P[:, n]) ./ (n + 1)
    end
    return P
end

"""
    spectral_rule(p)

Return the quadrature and interpolation data for a `p`-stage Gauss-Legendre
panel:

    (; x, w, V, S, S_leg)

with `V[i,m] = P_{m-1}(x_i)`, `S[i,m] = ∫_{-1}^{x_i} P_{m-1}(x) dx`, and
`S_leg = V \\ S` (the exact spectral integration matrix in the Legendre mode
basis).

The panel width `h` enters the step separately; these matrices are
dimensionless (on `[-1, 1]`).
"""
function spectral_rule(p::Int)
    x, w = gauss_legendre(p)
    P = _legendre_all(x, p)          # columns P_0 .. P_p
    V = P[:, 1:p]                    # V[i,m] = P_{m-1}(x_i)
    S = zeros(p, p)
    for i in 1:p
        S[i, 1] = x[i] + 1           # ∫ P_0 = x + 1
        for m in 2:p
            n = m - 1                # P_n, n >= 1
            S[i, m] = (P[i, n + 2] - P[i, n]) / (2n + 1)
        end
    end
    S_leg = V \ S
    return (; x, w, V, S, S_leg)
end

# ===========================================================================
# Combined MPO:  A ⊗ I + B ⊗ H  on [stage, physical sites...]
# ===========================================================================

"""
    combined_mpo(H, t, A, B)

Build the MPO `A ⊗ I + B ⊗ H` on the extended chain
`[stage, physical sites of H]`, where `t` is the stage site index of
dimension `p` and `A`, `B` are `p × p` coefficient matrices.

The MPO bond after the stage has two channels (identity and `H`); after
physical site `j` it has `D_j + 1` channels, where `D_j = dim(linkind(H, j))`
is the local bond dimension of `H`.  The tensors are built with ITensor element
assignment; no library function was available for this Kronecker-sum MPO.
"""
function combined_mpo(H::MPO, t::Index, A::AbstractMatrix, B::AbstractMatrix)
    L = length(H)
    p = size(A, 1)
    (size(A, 2) == p && size(B) == (p, p)) ||
        throw(DimensionMismatch("A and B must be p×p with p = dim(t) = $(dim(t))"))
    (dim(t) == p) || throw(DimensionMismatch("dim(t) must equal size(A,1)"))

    tp = t'
    s = [siteind(H, j, plev = 0) for j in 1:L]
    sp = [siteind(H, j, plev = 1) for j in 1:L]
    aH = [linkind(H, j) for j in 1:(L - 1)]
    b0 = Index(2, "Link,stage")                       # I / H channels
    b = [Index(dim(aH[j]) + 1, "Link,spec,l=$j") for j in 1:(L - 1)]

    # stage tensor: A on the identity channel, B on the H channel
    M0 = ITensor(0.0, tp, t, b0)
    for i in 1:p, j in 1:p
        M0[tp => i, t => j, b0 => 1] = A[i, j]
        M0[tp => i, t => j, b0 => 2] = B[i, j]
    end

    # first physical site: identity channel -> I, H channel -> H[1]
    d1 = dim(s[1])
    D1 = dim(aH[1])
    M1 = ITensor(0.0, b0, b[1], sp[1], s[1])
    for i in 1:d1
        M1[b0 => 1, b[1] => 1, sp[1] => i, s[1] => i] = 1.0
    end
    for a in 1:D1, i in 1:d1, j in 1:d1
        M1[b0 => 2, b[1] => 1 + a, sp[1] => i, s[1] => j] =
            H[1][aH[1] => a, sp[1] => i, s[1] => j]
    end

    # bulk physical sites
    Ms = ITensor[]
    for n in 2:(L - 1)
        dn = dim(s[n])
        Dl = dim(aH[n - 1])
        Dr = dim(aH[n])
        Mn = ITensor(0.0, b[n - 1], b[n], sp[n], s[n])
        for i in 1:dn
            Mn[b[n - 1] => 1, b[n] => 1, sp[n] => i, s[n] => i] = 1.0
        end
        for a in 1:Dl, a2 in 1:Dr, i in 1:dn, j in 1:dn
            Mn[b[n - 1] => 1 + a, b[n] => 1 + a2, sp[n] => i, s[n] => j] =
                H[n][aH[n - 1] => a, aH[n] => a2, sp[n] => i, s[n] => j]
        end
        push!(Ms, Mn)
    end

    # last physical site: both channels close
    dL = dim(s[L])
    DL = dim(aH[L - 1])
    ML = ITensor(0.0, b[L - 1], sp[L], s[L])
    for i in 1:dL
        ML[b[L - 1] => 1, sp[L] => i, s[L] => i] = 1.0
    end
    for a in 1:DL, i in 1:dL, j in 1:dL
        ML[b[L - 1] => 1 + a, sp[L] => i, s[L] => j] =
            H[L][aH[L - 1] => a, sp[L] => i, s[L] => j]
    end

    tensors = ITensor[M0, M1]
    append!(tensors, Ms)
    push!(tensors, ML)
    return MPO(tensors)
end

# ===========================================================================
# Stage MPS and coefficient extraction
# ===========================================================================

# MPS on [stage, physical...] with stage vector `v` and physical state ψ
function _stage_mps(t::Index, ψ::MPS, v::AbstractVector)
    l0 = Index(1, "Link,l=0")
    r1 = ITensor(0.0, t, l0)
    for m in 1:dim(t)
        r1[t => m, l0 => 1] = v[m]
    end
    ψ1 = ψ[1] * onehot(l0 => 1)
    tensors = ITensor[r1, ψ1]
    for j in 2:length(ψ)
        push!(tensors, ψ[j])
    end
    return MPS(tensors)
end

# physical MPS corresponding to stage index m (stage tensor must be the
# orthogonality center)
function _coefficient(Ψ::MPS, t::Index, m::Int)
    orthogonalize!(Ψ, 1)
    T = Ψ[1] * onehot(t => m)   # leaves the stage-physical link
    first = T * Ψ[2]            # contract the link, leaves s1, l1
    tensors = ITensor[first]
    for j in 3:length(Ψ)
        push!(tensors, Ψ[j])
    end
    return MPS(tensors)
end

# ===========================================================================
# The spectral step
# ===========================================================================

"""
    spectral_step(H, ψ, h; p=4, shift=0.0, maxdim=200, cutoff=1e-10,
                  nsweeps=4, krylovdim=20, gmres_maxiter=1,
                  normalize_state=false, outputlevel=0)

Advance the MPS `ψ` over one panel `[a, a+h]` by `p`-stage Gauss-Legendre
collocation of

    d|ψ>/dτ = -(H - shift I)|ψ> ,

using the Legendre-basis preconditioned stage system

    ((I_p - (h/2)s S_leg) ⊗ I + (h/2) S_leg ⊗ H) c = e_1 ⊗ |ψ_a> ,
    |ψ_b> = |ψ_a> + h s |c_0> - h H |c_0> ,

where `S_leg = V^{-1} S` and `e_1 = [1, 0, ..., 0]^T`.  Formulating both the
bra and ket stage indices in the Legendre mode basis ensures that two-site
DMRG bond truncation on the `(Stage, Site 1)` bond retains the dominant
low-degree Legendre modes rather than mixing nodal rows with modal columns,
and seeding `ITensorMPS.linsolve` with the first-order Legendre-Euler guess
prevents rank-1 stagnation on initial product states for any `p` (including
`p = 6, 8`).

`p = 1` reduces to the implicit midpoint/trapezoid step.

Returns `(; state, c0, info)` with `info = (; p, nsweeps, maxlinkdim)`.

Restrictions: dense site indices only (the stage index is a dense `Index(p)`;
QN-conserving physical indices are not supported in this formulation), and
`length(H) >= 2`.
"""
function spectral_step(
        H::MPO, ψ::MPS, h::Real;
        p::Int = 4,
        shift::Real = 0.0,
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        nsweeps::Int = 4,
        krylovdim::Int = 20,
        gmres_maxiter::Int = 1,
        normalize_state::Bool = false,
        outputlevel::Int = 0
    )
    length(H) >= 2 || error("spectral_step requires at least 2 sites")
    hasqns(H) && error(
        "spectral_step currently supports dense site indices only; " *
        "the extra stage index is dense.  Use trapezoid_step for QN runs."
    )

    rule = spectral_rule(p)
    c = h / 2
    A = Matrix{Float64}(I, p, p) - c * shift * rule.S_leg
    B = c * rule.S_leg

    t = Index(p, "Stage")
    M = combined_mpo(H, t, A, B)
    e1 = zeros(p)
    e1[1] = 1.0
    rhs = _stage_mps(t, ψ, e1)

    init = if p == 1
        copy(rhs)
    else
        Hψ = apply(H, ψ; alg = "densitymatrix", maxdim, cutoff)
        v_ψ = zeros(p)
        v_ψ[1] = 1.0 + c * shift
        v_ψ[2] = c * shift
        v_H = zeros(p)
        v_H[1] = -c
        v_H[2] = -c
        +(
            _stage_mps(t, ψ, v_ψ),
            _stage_mps(t, Hψ, v_H);
            alg = "densitymatrix",
            maxdim,
            cutoff,
        )
    end

    if outputlevel >= 1
        @printf(
            "spectral panel: p=%d, h=%.6g, shift=%.6g, maxdim=%d, cutoff=%.1e\n",
            p, h, shift, maxdim, cutoff
        )
    end

    Ψ = ITensorMPS.linsolve(
        M, rhs, init, 0.0, 1.0;
        nsweeps,
        maxdim,
        cutoff,
        updater_kwargs = (;
            krylovdim,
            maxiter = gmres_maxiter,
            tol = 1e-12,
            verbosity = 0,
        )
    )

    c0 = _coefficient(Ψ, t, 1)
    Hc0 = apply(H, c0; alg = "densitymatrix", maxdim, cutoff)
    ψb = if shift == 0
        +(ψ, (-h) * Hc0; alg = "densitymatrix", maxdim, cutoff)
    else
        +(ψ, (h * shift) * c0, (-h) * Hc0; alg = "densitymatrix", maxdim, cutoff)
    end

    if normalize_state
        normalize!(ψb)
    end

    if outputlevel >= 1
        @printf("  -> maxlinkdim = %d\n", maxlinkdim(ψb))
    end

    return (; state = ψb, c0, info = (; p, nsweeps, maxlinkdim = maxlinkdim(ψb)))
end

end # module Spectral
