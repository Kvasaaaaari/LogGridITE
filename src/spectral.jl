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
# Both dense and QN-conserving site indices are supported: when `hasqns(H)` is
# true, the stage index `t` and the identity channel on the stage/extended MPO
# links carry zero quantum charge (`QN()`), preserving exact Abelian block-sparse
# structure throughout `ITensorMPS.linsolve` and `apply`.
# ---------------------------------------------------------------------------
module Spectral

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf
using ..SolverDiagnostics: LocalSolveLog, instrumented_linsolve, summarize_local_solves

export spectral_rule, gauss_legendre, gauss_radau_iia, spectral_step,
       eval_stage_mps, stage_mode_norms, stage_rel_residual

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

"""
    gauss_radau_iia(p)

Return the `p` right Gauss-Radau nodes `x` (with `x[p] == 1.0`, the roots of
`P_p(x) - P_{p-1}(x) = 0`) and quadrature weights `w` on `[-1, 1]`.

Modified Golub-Welsch: setting the last diagonal entry of the symmetric
tridiagonal Legendre Jacobi matrix from `0` to `p / (2p - 1)` pins the largest
eigenvalue to `+1`.  In the Legendre modal basis this modifies `S_leg` by the
exact rank-1 corner term `S_leg_radau = S_leg_gl + (1 / (2p - 1)) * e_p e_p'`,
yielding the stiffly accurate, L-stable, order-`(2p - 1)` Radau IIA scheme.
"""
function gauss_radau_iia(p::Int)
    p >= 1 || throw(ArgumentError("p must be positive"))
    p == 1 && return [1.0], [2.0]
    d = zeros(p)
    d[p] = p / (2p - 1)
    β = [k / sqrt(4k^2 - 1) for k in 1:(p - 1)]
    F = eigen(SymTridiagonal(d, β))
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
    spectral_rule(p; collocation = :gauss_legendre)

Return the quadrature and interpolation data for a `p`-stage spectral
collocation panel:

    (; x, w, V, S, S_leg)

with `V[i,m] = P_{m-1}(x_i)`, `S[i,m] = ∫_{-1}^{x_i} P_{m-1}(x) dx`, and
`S_leg = V \\ S` (the exact spectral integration matrix in the Legendre mode
basis).

Supported `collocation` nodes on `[-1, 1]`:
- `:gauss_legendre` (default): `p`-stage Gauss-Legendre IRK (order `2p`,
  A-stable diagonal Padé `[p/p]`).
- `:radau_iia`: `p`-stage Radau IIA IRK (`x[p] == +1`, order `2p - 1`,
  stiffly accurate L-stable subdiagonal Padé `[p-1/p]`).

The panel width `h` enters the step separately; these matrices are
dimensionless (on `[-1, 1]`).
"""
function spectral_rule(p::Int; collocation::Symbol = :gauss_legendre)
    x, w = if collocation === :gauss_legendre
        gauss_legendre(p)
    elseif collocation === :radau_iia
        gauss_radau_iia(p)
    else
        throw(ArgumentError("unknown collocation = $collocation (use :gauss_legendre or :radau_iia)"))
    end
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
    hasqns(H) == hasqns(t) ||
        throw(ArgumentError("H and stage index t must have matching QN symmetry"))

    use_qns = hasqns(H)
    t_in = dag(t)
    tp = prime(t)
    s = [siteind(H, j; plev = 0) for j in 1:L]
    sp = [siteind(H, j; plev = 1) for j in 1:L]
    aH_r = [commonind(H[j], H[j + 1]) for j in 1:(L - 1)]
    aH_l = [commonind(H[j + 1], H[j]) for j in 1:(L - 1)]

    b0 = use_qns ? Index([QN() => 2], "Link,stage"; dir = ITensors.Out) : Index(2, "Link,stage")
    b0_in = dag(b0)
    b = if use_qns
        [Index(vcat([QN() => 1], space(aH_r[j])), "Link,spec,l=$j"; dir = dir(aH_r[j])) for j in 1:(L - 1)]
    else
        [Index(dim(aH_r[j]) + 1, "Link,spec,l=$j") for j in 1:(L - 1)]
    end
    b_in = [dag(b[j]) for j in 1:(L - 1)]

    make_tensor(inds...) = use_qns ? ITensor(QN(), inds...) : ITensor(0.0, inds...)

    # stage tensor: A on the identity channel, B on the H channel
    M0 = make_tensor(tp, t_in, b0)
    for i in 1:p, j in 1:p
        iszero(A[i, j]) || (M0[tp => i, t_in => j, b0 => 1] = A[i, j])
        iszero(B[i, j]) || (M0[tp => i, t_in => j, b0 => 2] = B[i, j])
    end

    # first physical site: identity channel -> I, H channel -> H[1]
    d1 = dim(s[1])
    D1 = dim(aH_r[1])
    M1 = make_tensor(b0_in, b[1], sp[1], s[1])
    for i in 1:d1
        M1[b0_in => 1, b[1] => 1, sp[1] => i, s[1] => i] = 1.0
    end
    for a in 1:D1, i in 1:d1, j in 1:d1
        val = H[1][aH_r[1] => a, sp[1] => i, s[1] => j]
        iszero(val) || (M1[b0_in => 2, b[1] => 1 + a, sp[1] => i, s[1] => j] = val)
    end

    # bulk physical sites
    Ms = ITensor[]
    for n in 2:(L - 1)
        dn = dim(s[n])
        Dl = dim(aH_l[n - 1])
        Dr = dim(aH_r[n])
        Mn = make_tensor(b_in[n - 1], b[n], sp[n], s[n])
        for i in 1:dn
            Mn[b_in[n - 1] => 1, b[n] => 1, sp[n] => i, s[n] => i] = 1.0
        end
        for a in 1:Dl, a2 in 1:Dr, i in 1:dn, j in 1:dn
            val = H[n][aH_l[n - 1] => a, aH_r[n] => a2, sp[n] => i, s[n] => j]
            iszero(val) || (Mn[b_in[n - 1] => 1 + a, b[n] => 1 + a2, sp[n] => i, s[n] => j] = val)
        end
        push!(Ms, Mn)
    end

    # last physical site: both channels close
    dL = dim(s[L])
    DL = dim(aH_l[L - 1])
    ML = make_tensor(b_in[L - 1], sp[L], s[L])
    for i in 1:dL
        ML[b_in[L - 1] => 1, sp[L] => i, s[L] => i] = 1.0
    end
    for a in 1:DL, i in 1:dL, j in 1:dL
        val = H[L][aH_l[L - 1] => a, sp[L] => i, s[L] => j]
        iszero(val) || (ML[b_in[L - 1] => 1 + a, sp[L] => i, s[L] => j] = val)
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
    use_qns = hasqns(ψ)
    hasqns(t) == use_qns ||
        throw(ArgumentError("ψ and stage index t must have matching QN symmetry"))
    l0 = use_qns ? Index([QN() => 1], "Link,l=0"; dir = ITensors.In) : Index(1, "Link,l=0")
    r1 = use_qns ? ITensor(QN(), t, l0) : ITensor(0.0, t, l0)
    for m in 1:dim(t)
        iszero(v[m]) || (r1[t => m, l0 => 1] = v[m])
    end
    ψ1 = ψ[1] * onehot(dag(l0) => 1)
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
    T = Ψ[1] * onehot(dag(t) => m)   # leaves the stage-physical link
    first = T * Ψ[2]                 # contract the link, leaves s1, l1
    tensors = ITensor[first]
    for j in 3:length(Ψ)
        push!(tensors, Ψ[j])
    end
    return MPS(tensors)
end

"""
    eval_stage_mps(Ψ, t, xs; maxdim=nothing, cutoff=0.0)
    eval_stage_mps(Ψ, t, x::Real; maxdim=nothing, cutoff=0.0)

Evaluate the Legendre-basis stage MPS `Ψ` at normalized panel coordinate(s)
`x ∈ [-1, 1]` via `∑_{m=0}^{p-1} P_m(x) |c_m⟩`, optionally compressing each
extracted physical MPS with `(maxdim, cutoff)`.  Contracts `Ψ[1]` with the
stage weight vector once after `orthogonalize!(Ψ, 1)` (only `LinearAlgebra`
recurrence + ITensor tensor contraction; no library equivalent exists).
"""
function eval_stage_mps(
        Ψ::MPS, t::Index, xs::AbstractVector{<:Real};
        maxdim::Union{Nothing, Int} = nothing, cutoff::Real = 0.0
    )
    p = dim(t)
    orthogonalize!(Ψ, 1)
    Pmat = _legendre_all(Float64.(xs), p - 1)
    use_qns = hasqns(Ψ)
    td = dag(t)
    tail = ITensor[Ψ[j] for j in 3:length(Ψ)]
    out = Vector{MPS}(undef, length(xs))
    for i in eachindex(xs)
        w_t = use_qns ? ITensor(QN(), td) : ITensor(0.0, td)
        for m in 1:p
            val = Pmat[i, m]
            iszero(val) || (w_t[td => m] = val)
        end
        first = (Ψ[1] * w_t) * Ψ[2]
        tensors = Vector{ITensor}(undef, length(Ψ) - 1)
        tensors[1] = first
        for j in eachindex(tail)
            tensors[j + 1] = tail[j]
        end
        ψx = MPS(tensors)
        if !isnothing(maxdim)
            truncate!(ψx; maxdim, cutoff)
        end
        out[i] = ψx
    end
    return out
end

function eval_stage_mps(
        Ψ::MPS, t::Index, x::Real;
        maxdim::Union{Nothing, Int} = nothing, cutoff::Real = 0.0
    )
    return first(eval_stage_mps(Ψ, t, Float64[Float64(x)]; maxdim, cutoff))
end

"""
    stage_mode_norms(Ψ, t)

Return the Euclidean norms `[‖|c_0⟩‖, …, ‖|c_{p-1}⟩‖]` of the Legendre modes
in stage MPS `Ψ`.  Since sites `2..L+1` are right-isometric after
`orthogonalize!(Ψ, 1)`, each norm equals `norm(Ψ[1] * onehot(dag(t) => m))`
exactly in `O(p * χ)` flops without building `p` full MPS copies.
"""
function stage_mode_norms(Ψ::MPS, t::Index)
    orthogonalize!(Ψ, 1)
    td = dag(t)
    return Float64[norm(Ψ[1] * onehot(td => m)) for m in 1:dim(t)]
end

"""
    stage_rel_residual(M, Ψ, rhs)

Compute the relative linear-solve residual `‖M|Ψ⟩ - |rhs⟩‖ / ‖|rhs⟩‖` in
`O(L χ^3 D^2)` using `ITensorMPS.inner(M, Ψ, M, Ψ)` (no MPO-MPS `apply`
truncation).  Because `(‖MΨ‖^2 - 2 Re⟨rhs|M|Ψ⟩ + ‖rhs‖^2)` subtracts two large
near-equal norms, cancellation floors accuracy near `sqrt(eps(Float64)) ≈ 1e-8`.
"""
function stage_rel_residual(M::MPO, Ψ::MPS, rhs::MPS)
    a = real(inner(M, Ψ, M, Ψ))
    b = real(inner(rhs', M, Ψ))
    c = real(inner(rhs, rhs))
    c > 0.0 || return NaN
    return sqrt(max(0.0, a - 2.0 * b + c) / c)
end

# physical MPS at the right panel endpoint x = +1 evaluated directly from the
# Legendre expansion sum_{m=0}^{p-1} P_m(+1) |c_m> = sum_{m=0}^{p-1} |c_m>
# without applying H or multiplying by h (avoids O(h Λ) amplification of MPS
# bond-truncation errors on maxdim-saturated panels)
function _modal_endpoint(Ψ::MPS, t::Index; maxdim::Int, cutoff::Real)
    orthogonalize!(Ψ, 1)
    ones_t = hasqns(Ψ) ? ITensor(QN(), dag(t)) : ITensor(0.0, dag(t))
    for m in 1:dim(t)
        ones_t[dag(t) => m] = 1.0
    end
    T = Ψ[1] * ones_t
    first = T * Ψ[2]
    tensors = ITensor[first]
    for j in 3:length(Ψ)
        push!(tensors, Ψ[j])
    end
    ψb = MPS(tensors)
    truncate!(ψb; maxdim, cutoff)
    return ψb
end

# Hairer-Wanner (Vol. II, Eq. IV.8.2b) stiffness-free order-2p endpoint weights
# in the Legendre mode basis:
#   2 e_1^T S_leg^{-1} c = 2 * sum_{mu ≡ p-1 (mod 2)} |c_mu>,
# giving |psi_b> = (-1)^p |psi_a> + 2 * sum_{mu ≡ p-1 (mod 2)} |c_mu>,
# which is algebraically identical to |psi_a> - h H_s |c_0> (order 2p Padé [p/p])
# without applying H or multiplying truncation errors by h.
function _hw_weights(p::Int)
    return Float64[((m - 1) % 2) == ((p - 1) % 2) ? 2.0 : 0.0 for m in 1:p]
end

function _hw_combine(ψ::MPS, delta_ψ::MPS, p::Int; maxdim::Int, cutoff::Real)
    sgn = iseven(p) ? 1.0 : -1.0
    if norm(delta_ψ) <= 1e-15 * norm(ψ)
        return truncate!(sgn * copy(ψ); maxdim, cutoff)
    end
    return +(sgn * ψ, delta_ψ; alg = "densitymatrix", maxdim, cutoff)
end

function _hw_endpoint(Ψ::MPS, ψ::MPS, t::Index, p::Int; maxdim::Int, cutoff::Real)
    orthogonalize!(Ψ, 1)
    td = dag(t)
    alpha = hasqns(Ψ) ? ITensor(QN(), td) : ITensor(0.0, td)
    w = _hw_weights(p)
    for m in 1:p
        iszero(w[m]) || (alpha[td => m] = w[m])
    end
    first = (Ψ[1] * alpha) * Ψ[2]
    tensors = ITensor[first]
    for j in 3:length(Ψ)
        push!(tensors, Ψ[j])
    end
    delta_ψ = MPS(tensors)
    return _hw_combine(ψ, delta_ψ, p; maxdim, cutoff)
end

function _sum_weighted_mps(
        terms::Vector{MPS}, coeffs::AbstractVector{<:Real};
        maxdim::Int, cutoff::Real
    )
    scaled = MPS[c * m for (c, m) in zip(coeffs, terms) if abs(c) > 1e-15]
    isempty(scaled) && return 0.0 * terms[1]
    length(scaled) == 1 && return truncate!(copy(scaled[1]); maxdim, cutoff)
    return +(scaled...; alg = "densitymatrix", maxdim, cutoff)
end

function _quadrature_endpoint(
        H::MPO, ψ::MPS, c0::MPS, h::Real, shift::Real;
        maxdim::Int, cutoff::Real
    )
    Hc0 = apply(H, c0; alg = "densitymatrix", maxdim, cutoff)
    if shift == 0
        return +(ψ, (-h) * Hc0; alg = "densitymatrix", maxdim, cutoff)
    else
        return +(ψ, (h * shift) * c0, (-h) * Hc0; alg = "densitymatrix", maxdim, cutoff)
    end
end

# Effective initial-guess policy (`:auto`, `:euler`, `:rhs`, `:damped`) and
# damped Euler step width `c_eff`.
function _resolve_init_mode(
        init_guess::Symbol, p::Int, c::Real, stiff_scale::Real, χ_in::Int
    )
    init_guess in (:auto, :euler, :rhs, :damped) ||
        error("unknown init_guess = $init_guess (use :auto, :euler, :rhs, or :damped)")
    p == 1 && return :rhs, 0.0
    stiff = c * stiff_scale > 1.0
    eff = if init_guess === :auto
        stiff ? (χ_in == 1 ? :damped : :rhs) : :euler
    elseif init_guess === :rhs && χ_in == 1
        :damped
    else
        init_guess
    end
    c_eff = eff === :damped ? c / (1.0 + c * stiff_scale) : Float64(c)
    return eff, c_eff
end

# Endpoint selection policy (`:quadrature`, `:modal`, `:auto`):
# - `p < 2` never uses `:modal` (`R_1^modal(z) = (1 + z/2)^{-1}` is inconsistent).
# - For `p >= 6`, modal evaluation already preserves low error once stiff
#   (`c * stiff_scale > 1.0`) while eliminating `chi_stage = maxdim` saturation.
# - For `2 <= p <= 5`, order-2p quadrature remains far more accurate on un-saturated
#   panels (e.g. τ <= 2 at L=100), switching to `:modal` only once stage bond
#   dimension hits `maxdim` or extreme stiff scaling `c * stiff_scale > 100.0`.
function _use_modal_endpoint(
        endpoint::Symbol, p::Int, chi_stage::Int, maxdim::Int, c::Real, stiff_scale::Real
    )
    p < 2 && return false
    endpoint === :modal && return true
    endpoint === :quadrature && return false
    return (p >= 6 && c * stiff_scale > 1.0) ||
           chi_stage >= maxdim ||
           c * stiff_scale > 100.0
end

# Unified endpoint dispatch supporting `:quadrature`, `:modal`, `:hw`, `:auto`,
# and `:hw_auto` (which stays exact order-2p `:hw` without applying H and only
# switches to L-damped `:modal` when `chi_stage >= maxdim` or `c * stiff_scale > 100`).
function _resolve_endpoint_kind(
        endpoint::Symbol, p::Int, chi_stage::Int, maxdim::Int, c::Real, stiff_scale::Real
    )
    endpoint === :quadrature && return :quadrature
    endpoint === :modal && return (p >= 2 ? :modal : :quadrature)
    endpoint === :hw && return :hw
    endpoint === :auto && return (_use_modal_endpoint(:auto, p, chi_stage, maxdim, c, stiff_scale) ? :modal : :quadrature)
    endpoint === :hw_auto && return ((p >= 2 && (chi_stage >= maxdim || c * stiff_scale > 100.0)) ? :modal : :hw)
    error("unknown endpoint = $endpoint (use :quadrature, :modal, :hw, :auto, or :hw_auto)")
end

# Build initial guess for stage block (I_b - c*shift*T_blk)⊗I + c*T_blk⊗H
function _build_block_init(
        tb::Index, rhs_b::MPS, ψ::MPS, Hψ::Union{Nothing, MPS},
        g_vec::AbstractVector, tg::AbstractVector,
        eff_init::Symbol, c_eff::Real, shift::Real;
        maxdim::Int, cutoff::Real, has_offdiag::Bool = false
    )
    eff_init === :rhs && return copy(rhs_b)
    if !has_offdiag
        v_ψ = g_vec .+ (c_eff * shift) .* tg
        v_H = (-c_eff) .* tg
        return +(
            _stage_mps(tb, ψ, v_ψ),
            _stage_mps(tb, Hψ, v_H);
            alg = "densitymatrix", maxdim, cutoff,
        )
    else
        return +(
            rhs_b,
            _stage_mps(tb, ψ, (c_eff * shift) .* tg),
            _stage_mps(tb, Hψ, (-c_eff) .* tg);
            alg = "densitymatrix", maxdim, cutoff,
        )
    end
end

# Solve `(0 + 1*M) Ψ = rhs` with two-site sweeps (optional coarse sweep-1
# tolerance) followed by optional trailing one-site polish sweeps.
function _solve_stage_system(
        M::MPO, rhs::MPS, init::MPS;
        nsweeps::Int,
        nsweeps_1site::Int,
        maxdim::Int,
        cutoff::Real,
        krylovdim::Int,
        gmres_maxiter::Int,
        gmres_tol::Real,
        tol_sweep1::Union{Nothing, Real},
        outputlevel::Int = 0,
        log::Union{Nothing, LocalSolveLog} = nothing
    )
    first_call = true
    function run_linsolve(cur, nsw, ns, tl)
        continue_system = !first_call
        first_call = false
        updater_kwargs = (;
            krylovdim,
            maxiter = gmres_maxiter,
            tol = tl,
            verbosity = 0,
        )
        if isnothing(log)
            return ITensorMPS.linsolve(
                M, rhs, cur, 0.0, 1.0;
                nsweeps = nsw, nsite = ns, maxdim, cutoff, updater_kwargs, outputlevel
            )
        end
        x, _ = instrumented_linsolve(
            log, M, rhs, cur, 0.0, 1.0;
            nsweeps = nsw, nsite = ns, maxdim, cutoff, updater_kwargs, outputlevel, continue_system
        )
        return x
    end
    if isnothing(tol_sweep1) && nsweeps_1site == 0
        return run_linsolve(init, nsweeps, 2, gmres_tol)
    end
    Ψ = copy(init)
    if nsweeps >= 1
        tol1 = isnothing(tol_sweep1) ? gmres_tol : tol_sweep1
        Ψ = run_linsolve(Ψ, 1, 2, tol1)
    end
    if nsweeps > 1
        Ψ = run_linsolve(Ψ, nsweeps - 1, 2, gmres_tol)
    end
    if nsweeps_1site > 0
        Ψ = run_linsolve(Ψ, nsweeps_1site, 1, gmres_tol)
    end
    return Ψ
end

# ===========================================================================
# The spectral step
# ===========================================================================

"""
    spectral_step(H, ψ, h; p=4, shift=0.0, maxdim=200, cutoff=1e-10,
                  nsweeps=4, nsweeps_1site=0, krylovdim=20, gmres_maxiter=1,
                  gmres_tol=1e-12, tol_sweep1=nothing,
                  init_guess=:auto, endpoint=:quadrature, solver=:coupled,
                  spectral_width=nothing, normalize_state=false,
                  return_stage=false, diagnostics=false, outputlevel=0)

Advance the MPS `ψ` over one positive panel `[a, a+h]` (`h > 0`, `p >= 1`) by
`p`-stage Gauss-Legendre collocation of

    d|ψ>/dτ = -(H - shift I)|ψ> ,

using the Legendre-basis preconditioned stage system

    ((I_p - (h/2)s S_leg) ⊗ I + (h/2) S_leg ⊗ H) c = e_1 ⊗ |ψ_a> ,

where `S_leg = V^{-1} S` and `e_1 = [1, 0, ..., 0]^T`.  Optional keyword
controls:

- `gmres_tol`, `tol_sweep1`, `nsweeps_1site`: local KrylovKit GMRES tolerance
  (default `1e-12`), optional looser tolerance on sweep 1 (`tol_sweep1`), and
  optional trailing 1-site (`nsite = 1`) polish sweeps after the `nsweeps`
  2-site sweeps.
- `spectral_width`: optional positive spectral-width scale `Λ` used by `:auto`
  stiffness heuristics (`c * stiff_scale`), defaulting to `abs(shift)`.  Pass
  `spectral_width = Λ` when using a pre-shifted MPO `H_s` (`shift = 0.0`) so
  `:auto` initial guess and endpoint selection keep working.
- `init_guess` (`:auto`, `:euler`, `:rhs`, `:damped`): `:auto` uses first-order
  Legendre-Euler when `(h/2)*stiff_scale <= 1`, switches to `:rhs` (`e_1 ⊗ |ψ_a>`)
  on evolved stiff states (`maxlinkdim(ψ) > 1`), and uses `:damped`
  (`c_eff = c / (1 + c*stiff_scale)`) on stiff rank-1 states (`maxlinkdim(ψ) == 1`).
- `collocation` (`:gauss_legendre`, `:radau_iia`): collocation node family
  (default `:gauss_legendre`).  `:radau_iia` pins the final node at `x_p = +1`
  (stiffly accurate, L-stable, classical order `2p - 1`), so `:modal`
  (`sum_m |c_m>`) is algebraically identical to the quadrature endpoint without
  applying `H` or requiring heuristic switching.
- `endpoint`: defaults to `:quadrature` for `:gauss_legendre` and `:modal` for
  `:radau_iia`.
  For `:gauss_legendre`, accepts `:quadrature`, `:modal`, `:hw`, `:auto`, or
  `:hw_auto`:
  `:quadrature` evaluates `|ψ_a> + h*shift*|c_0> - h*H|c_0>`;
  `:modal` sums the solved Legendre coefficients at `x = +1` (`sum_m |c_m>`)
  without applying `H` or scaling by `h` (requires `p >= 2`; reduces classical
  order to `p - 1` and adds L-damping);
  `:hw` applies the Hairer-Wanner identity `2 e_1^T S_leg^{-1} c` to evaluate
  the exact order-`2p` Padé `[p/p]` endpoint
  `(-1)^p |ψ_a> + 2 * sum_{m ≡ p-1 (mod 2)} |c_m>` without applying `H` or
  multiplying truncation errors by `h`;
  `:auto` selects `:modal` (when `p >= 2`) if `(p >= 6 && (h/2)*stiff_scale > 1)`,
  `chi_stage >= maxdim`, or `(h/2)*stiff_scale > 100`, keeping `:quadrature`
  on un-truncated low-`p` panels;
  `:hw_auto` uses `:hw` by default and switches to L-damped `:modal` only when
  `p >= 2` and `(chi_stage >= maxdim || (h/2)*stiff_scale > 100)`.
  For `:radau_iia`, accepts `:modal` (exact stiffly accurate default, valid for
  all `p >= 1`) or `:quadrature`.
- `solver` (`:coupled`, `:schur`): `:coupled` solves the full `p × p` stage
  system in one `linsolve`; `:schur` applies the orthogonal Real Schur
  decomposition `S_leg = Z T Z'` and back-substitutes the `1×1` / `2×2` real
  diagonal blocks sequentially so each `linsolve` carries at most two modes.
- `return_stage`: when `true`, includes an extra `stage` field in the returned
  NamedTuple (in `:coupled` mode: `(; Ψ, t, M, rhs, raw_norm_ratio)`; in
  `:schur` mode: `(; raw_norm_ratio)`) for post-solve diagnostics and
  intra-panel polynomial evaluation.  Defaults to `false` (returning the
  standard 3-field NamedTuple `(; state, c0, info)`).

`p = 1` reduces to the implicit midpoint/trapezoid step under `:gauss_legendre`
(requiring `:quadrature`, `:hw`, `:auto`, or `:hw_auto` endpoint) and to
Backward Euler `(I + h H_s)^{-1}` under `:radau_iia` (`:modal` or `:quadrature`).

Returns `(; state, c0, info)` (plus `stage` when `return_stage = true`) with
`info = (; p, collocation, nsweeps, nsweeps_1site, maxlinkdim, stage_rank, state_maxlinkdim, endpoint)`,
where `maxlinkdim` is the stage-MPS bond dimension inside `linsolve`,
`stage_rank` is the `(Stage, Site 1)` bond rank (`nothing` in `:schur` mode),
and `state_maxlinkdim` is the bond dimension of the endpoint physical MPS `state`.

With `diagnostics = true` the numerics are unchanged and `info` gains a field
`diag` with the per-local-solve record `log` of every `linsolve` call of the
panel (`SolverDiagnostics.LocalSolveLog`), its `summary`, the walltimes
`t_setup` (rule, stage MPO, right-hand side, initial guess including
`apply(H, ψ)`), `t_linsolve` and `t_endpoint`, and the global relative
residual `global_rel_residual = ‖M Ψ - rhs‖ / ‖rhs‖` of the stage system
(`stage_rel_residual`; the maximum over blocks for `solver = :schur`),
computed in `t_residual` seconds.

Supports both dense and QN-conserving site indices (when `hasqns(H)` is true,
uses a zero-charge stage index `Index([QN() => p], "Stage")`), with
`length(H) >= 2`.
"""
function spectral_step(
        H::MPO, ψ::MPS, h::Real;
        p::Int = 4,
        collocation::Symbol = :gauss_legendre,
        shift::Real = 0.0,
        maxdim::Int = 200,
        cutoff::Real = 1e-10,
        nsweeps::Int = 4,
        nsweeps_1site::Int = 0,
        krylovdim::Int = 20,
        gmres_maxiter::Int = 1,
        gmres_tol::Real = 1e-12,
        tol_sweep1::Union{Nothing, Real} = nothing,
        init_guess::Symbol = :auto,
        endpoint::Union{Nothing, Symbol} = nothing,
        solver::Symbol = :coupled,
        spectral_width::Union{Nothing, Real} = nothing,
        normalize_state::Bool = false,
        check_hpd_shift::Bool = false,
        return_stage::Bool = false,
        diagnostics::Bool = false,
        outputlevel::Int = 0
    )
    (isfinite(h) && h > 0) || throw(ArgumentError("h must be finite and positive"))
    isfinite(shift) || throw(ArgumentError("shift must be finite"))
    p >= 1 || throw(ArgumentError("p must be >= 1"))
    collocation in (:gauss_legendre, :radau_iia) ||
        throw(ArgumentError("unknown collocation = $collocation (use :gauss_legendre or :radau_iia)"))
    length(H) >= 2 || throw(ArgumentError("spectral_step requires at least 2 sites"))
    length(H) == length(ψ) ||
        throw(ArgumentError("H and ψ must have the same length (got $(length(H)) vs $(length(ψ)))"))
    hasqns(H) == hasqns(ψ) ||
        throw(ArgumentError("H and ψ must both conserve QNs or both be dense"))
    maxdim >= 1 || throw(ArgumentError("maxdim must be >= 1"))
    (isfinite(cutoff) && cutoff >= 0) || throw(ArgumentError("cutoff must be finite and >= 0"))
    nsweeps >= 1 || throw(ArgumentError("nsweeps must be >= 1"))
    nsweeps_1site >= 0 || throw(ArgumentError("nsweeps_1site must be >= 0"))
    krylovdim >= 1 || throw(ArgumentError("krylovdim must be >= 1"))
    gmres_maxiter >= 1 || throw(ArgumentError("gmres_maxiter must be >= 1"))
    (isfinite(gmres_tol) && gmres_tol > 0) || throw(ArgumentError("gmres_tol must be finite and positive"))
    (isnothing(spectral_width) || (isfinite(spectral_width) && spectral_width >= 0)) ||
        throw(ArgumentError("spectral_width must be finite and >= 0"))

    ep_arg = isnothing(endpoint) ? (collocation === :radau_iia ? :modal : :quadrature) : endpoint
    if collocation === :radau_iia
        ep_arg in (:modal, :quadrature) || throw(
            ArgumentError(
                "unsupported endpoint = $ep_arg for collocation = :radau_iia " *
                "(Radau IIA is stiffly accurate; use :modal [default] or :quadrature)"
            )
        )
    else
        ep_arg in (:quadrature, :modal, :hw, :auto, :hw_auto) ||
            throw(ArgumentError("unknown endpoint = $ep_arg (use :quadrature, :modal, :hw, :auto, or :hw_auto)"))
        if ep_arg === :modal && p < 2
            throw(ArgumentError("endpoint = :modal requires p >= 2 for :gauss_legendre (for p = 1 it advances by h/2)"))
        end
    end
    solver in (:coupled, :schur) ||
        throw(ArgumentError("unknown solver = $solver (use :coupled or :schur)"))

    t_setup0 = time_ns()
    rule = spectral_rule(p; collocation)
    c = h / 2
    if check_hpd_shift && shift > 0
        max_re_mu = maximum(real.(eigvals(rule.S_leg)))
        if c * shift * max_re_mu >= 1.0
            throw(
                ArgumentError(
                    "pole/coercivity guard triggered for positive-semidefinite MPO: " *
                    "(h/2)*shift*max(Re(eig(S_leg))) = $(c * shift * max_re_mu) >= 1 " *
                    "(h=$h, shift=$shift, p=$p, collocation=$collocation)"
                )
            )
        end
    end
    stiff_scale = isnothing(spectral_width) ? abs(shift) : Float64(spectral_width)
    eff_init, c_eff = _resolve_init_mode(init_guess, p, c, stiff_scale, maxlinkdim(ψ))
    Hψ = eff_init === :rhs ? nothing : apply(H, ψ; alg = "densitymatrix", maxdim, cutoff)
    use_qns = hasqns(H)

    if outputlevel >= 1
        @printf(
            "spectral panel: collocation=%s, p=%d, h=%.6g, shift=%.6g, stiff_scale=%.6g, maxdim=%d, cutoff=%.1e, init=%s, solver=%s\n",
            collocation, p, h, shift, stiff_scale, maxdim, cutoff, eff_init, solver
        )
    end

    local ψb::MPS
    local c0::MPS
    local eff_endpoint::Symbol
    local stage_out = nothing
    chi_stage = 0
    stage_rank::Union{Nothing, Int} = nothing
    log = diagnostics ? LocalSolveLog(; krylovdim, maxiter = gmres_maxiter) : nothing
    t_setup = 0.0
    t_linsolve = 0.0
    t_residual = 0.0
    global_rel_residual = NaN

    if solver === :coupled
        A = Matrix{Float64}(I, p, p) - c * shift * rule.S_leg
        B = c * rule.S_leg
        t = use_qns ? Index([QN() => p], "Stage"; dir = ITensors.Out) : Index(p, "Stage")
        M = combined_mpo(H, t, A, B)
        e1 = zeros(p)
        e1[1] = 1.0
        rhs = _stage_mps(t, ψ, e1)
        tg = rule.S_leg[:, 1]
        init = _build_block_init(
            t, rhs, ψ, Hψ, e1, tg, eff_init, c_eff, shift;
            maxdim, cutoff, has_offdiag = false
        )
        t_lin0 = time_ns()
        t_setup = (t_lin0 - t_setup0) / 1e9

        Ψ = _solve_stage_system(
            M, rhs, init;
            nsweeps, nsweeps_1site, maxdim, cutoff,
            krylovdim, gmres_maxiter, gmres_tol, tol_sweep1, outputlevel, log
        )
        t_ep0 = time_ns()
        t_linsolve = (t_ep0 - t_lin0) / 1e9
        if diagnostics
            global_rel_residual = stage_rel_residual(M, Ψ, rhs)
            t_residual = (time_ns() - t_ep0) / 1e9
            t_ep0 = time_ns()
        end
        chi_stage = maxlinkdim(Ψ)
        stage_rank = linkdim(Ψ, 1)
        c0 = _coefficient(Ψ, t, 1)
        eff_endpoint = collocation === :radau_iia ? ep_arg :
                       _resolve_endpoint_kind(ep_arg, p, chi_stage, maxdim, c, stiff_scale)
        ψb = if eff_endpoint === :modal
            _modal_endpoint(Ψ, t; maxdim, cutoff)
        elseif eff_endpoint === :hw
            _hw_endpoint(Ψ, ψ, t, p; maxdim, cutoff)
        else
            _quadrature_endpoint(H, ψ, c0, h, shift; maxdim, cutoff)
        end
        if return_stage
            raw_norm_ratio = norm(ψb) / max(norm(ψ), 1e-300)
            stage_out = (; Ψ, t, M, rhs, raw_norm_ratio)
        end
    else
        Sch = schur(rule.S_leg)
        Z, T = Sch.Z, Sch.T
        g = Z' * vcat([1.0], zeros(p - 1))
        y_blocks = Vector{MPS}(undef, p)
        Hy_blocks = Vector{Union{Nothing, MPS}}(nothing, p)

        idx = p
        while idx >= 1
            bsz = (idx >= 2 && abs(T[idx, idx - 1]) > 1e-14) ? 2 : 1
            rng = (idx - bsz + 1):idx
            T_blk = T[rng, rng]
            A_b = Matrix{Float64}(I, bsz, bsz) - (c * shift) .* T_blk
            B_b = c .* T_blk
            tb = use_qns ? Index([QN() => bsz], "StageB"; dir = ITensors.Out) : Index(bsz, "StageB")
            Mb = combined_mpo(H, tb, A_b, B_b)
            rhs_b = _stage_mps(tb, ψ, g[rng])

            has_offdiag = false
            for k in (idx + 1):p
                t_vec = @view T[rng, k]
                if norm(t_vec) > 1e-15
                    has_offdiag = true
                    Hyk = isnothing(Hy_blocks[k]) ?
                          (Hy_blocks[k] = apply(H, y_blocks[k]; alg = "densitymatrix", maxdim, cutoff)) :
                          Hy_blocks[k]
                    rhs_b = +(
                        rhs_b,
                        _stage_mps(tb, y_blocks[k], (c * shift) .* t_vec),
                        _stage_mps(tb, Hyk, (-c) .* t_vec);
                        alg = "densitymatrix", maxdim, cutoff,
                    )
                end
            end

            tg = T_blk * g[rng]
            init_b = _build_block_init(
                tb, rhs_b, ψ, Hψ, g[rng], tg, eff_init, c_eff, shift;
                maxdim, cutoff, has_offdiag
            )
            t_lin0 = time_ns()
            t_setup += (t_lin0 - t_setup0) / 1e9
            Ψb = _solve_stage_system(
                Mb, rhs_b, init_b;
                nsweeps, nsweeps_1site, maxdim, cutoff,
                krylovdim, gmres_maxiter, gmres_tol, tol_sweep1, outputlevel, log
            )
            t_setup0 = time_ns()
            t_linsolve += (t_setup0 - t_lin0) / 1e9
            if diagnostics
                t_r0 = time_ns()
                res_b = stage_rel_residual(Mb, Ψb, rhs_b)
                global_rel_residual = isnan(global_rel_residual) ? res_b : max(global_rel_residual, res_b)
                t_setup0 = time_ns()
                t_residual += (t_setup0 - t_r0) / 1e9
            end
            chi_stage = max(chi_stage, maxlinkdim(Ψb))
            for (loc_i, glob_i) in enumerate(rng)
                y_blocks[glob_i] = _coefficient(Ψb, tb, loc_i)
            end
            idx -= bsz
        end
        t_ep0 = time_ns()

        c0 = _sum_weighted_mps(y_blocks, @view(Z[1, :]); maxdim, cutoff)
        eff_endpoint = collocation === :radau_iia ? ep_arg :
                       _resolve_endpoint_kind(ep_arg, p, chi_stage, maxdim, c, stiff_scale)
        if eff_endpoint === :modal
            w_out = Z' * ones(p)
            ψb = _sum_weighted_mps(y_blocks, w_out; maxdim, cutoff)
        elseif eff_endpoint === :hw
            w_hw = Z' * _hw_weights(p)
            delta_ψ = _sum_weighted_mps(y_blocks, w_hw; maxdim, cutoff)
            ψb = _hw_combine(ψ, delta_ψ, p; maxdim, cutoff)
        else
            ψb = _quadrature_endpoint(H, ψ, c0, h, shift; maxdim, cutoff)
        end
        if return_stage
            raw_norm_ratio = norm(ψb) / max(norm(ψ), 1e-300)
            stage_out = (; raw_norm_ratio)
        end
    end

    if normalize_state
        normalize!(ψb)
    end
    t_endpoint = (time_ns() - t_ep0) / 1e9

    if outputlevel >= 1
        @printf("  -> maxlinkdim = %d (stage = %d, endpoint = %s)\n", maxlinkdim(ψb), chi_stage, eff_endpoint)
    end

    info = (;
        p, collocation, nsweeps, nsweeps_1site,
        maxlinkdim = chi_stage, stage_rank,
        state_maxlinkdim = maxlinkdim(ψb),
        endpoint = eff_endpoint,
        shift = Float64(shift)
    )
    if diagnostics
        diag = (;
            log, summary = summarize_local_solves(log), t_setup, t_linsolve, t_endpoint,
            global_rel_residual, t_residual,
        )
        info = merge(info, (; diag))
    end
    return return_stage ? (; state = ψb, c0, info, stage = stage_out) : (; state = ψb, c0, info)
end

end # module Spectral
