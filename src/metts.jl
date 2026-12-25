# ---------------------------------------------------------------------------
# Solver-agnostic, model-agnostic Minimally Entangled Typical Thermal States
# (METTS) engine on logarithmic imaginary-time grids.
#
# Architectural features:
#   - Solver-agnostic propagation: drives `Trapezoid.trapezoid_step` (with
#     safe residual shift capping on dense trajectories and exact sector shift
#     on QN-protected Z-steps) OR `Spectral.spectral_step` (`:radau_iia` /
#     `:gauss_legendre` panel solvers).
#   - Hybrid QN-Z / Real-Dense-X evolution: Z-basis product states lift into
#     a QN-conserving MPO (`H_qn`) for exact Abelian QN sector conservation and
#     block-sparse contractions; rotated-basis product states evolve in real
#     `Float64` dense arithmetic to traverse all grand-canonical sectors
#     (including even and odd total fermion parity).
#   - Library-first Born collapse via `ITensorMPS.sample!(rng, ψ)` (O(L χ^2 d))
#     with real orthogonal gates (Hadamard or Mezzadri QR O(d)) preventing
#     ComplexF64 promotion on real Hamiltonians.
#   - Lock-free append-only CSV logging + atomic `.jls` state/RNG checkpointing
#     for resumable SLURM job arrays.
#
# References:
#   - S. R. White, Phys. Rev. Lett. 102, 190601 (2009)
#   - E. M. Stoudenmire & S. R. White, New J. Phys. 12, 055026 (2010)
#   - J. P. Zima et al., arXiv:2606.02930 (2026), Appendix D
# ---------------------------------------------------------------------------
module METTS

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf
using Random
using Serialization

using ..Grids
using ..Trapezoid
using ..Spectral
using ..MCMCStats

export TrapezoidPropagator,
       SpectralPropagator,
       AlternatingXZBasis,
       WindowedXZBasis,
       RandomOrthogonalBasis,
       METTSProblem,
       METTSSampleRecord,
       real_hadamard_matrix,
       real_random_orthogonal_matrix,
       product_mps_from_sample,
       strip_qns_to_sites,
       collapse_metts!,
       evolve_metts,
       seed_initial_state,
       run_metts_chain

# ===========================================================================
# Propagator & collapse-basis configurations
# ===========================================================================

abstract type _AbstractPropagator end
abstract type _AbstractCollapseBasis end

"""
    TrapezoidPropagator(; tau1=0.01, n=4, min_last_ratio=0.0, maxdim=200,
                        maxdim_qn=nothing, cutoff=1e-10, nsweeps=1, krylovdim=10,
                        gmres_maxiter=1, gmres_tol=1e-6, dynamic_shift=true,
                        safe_shift_eta=0.6, init_guess=:auto, alg="densitymatrix",
                        qn_shift_rule=:unclamped)

Configuration for implicit trapezoid METTS propagation on the doubling
logarithmic grid `Grids.panel_grid_by_tau1(β/2; tau1, n, min_last_ratio)`.

`maxdim` caps dense trajectories; `maxdim_qn` caps QN-conserving (Z-basis)
trajectories and defaults to `maxdim` when `nothing`.  The cap applies to the
whole step (right-hand side `apply`/`+` and `linsolve`).

When `dynamic_shift = true`:
- On **dense** trajectories (`hasqns(ψ) == false`), the residual energy shift
  relative to the pre-shifted `H_E0` is clamped to `min(E_rel, safe_shift_eta / c)`
  and passed with `check_hpd_shift = true` so `(1 - c * δs)I + c H_E0` stays
  strictly HPD and pole-free.
- On **QN-conserving** Z-basis trajectories (`hasqns(ψ) == true`), the state
  cannot leak to lower `(N, Sz)` sectors, so `δs = max(0.0, ⟨ψ|H_E0|ψ⟩)` tracks
  the sector floor without letting high-energy modes overtake `E_min(sector)`
  under trapezoid's non-L-stable `|R(∞)| = 1` tail. A post-step dual guard
  bisects any substep exhibiting either energy non-monotonicity
  (`E_after > E_before + 1e-3`) or per-substep pole-proximity exceedance
  (`c * max(0, δs - E_after) > safe_shift_eta`), failing loudly at depth 2 if
  an energy overshoot or `>= 1.0` crossing persists. Because
  `E_after >= E_fin >= E_min(sector)`, `c * max(0, δs - E_after)` is a **lower
  bound** on true pole proximity `c * (δs - E_min(sector))` — a cheap early
  bisection trigger, not a proof of pole safety. Hot-seed `step = 1`
  trajectories may still log retrospective `max_qn_shift_ratio > 1` inside
  burn-in; stationary pole safety is audited post-burn-in by the `aggregate`
  gate (`max_qn_shift_ratio <= safe_shift_eta` for all `step > burn_in`).

`qn_shift_rule = :clamped` replaces the QN rule by the dense one,
`δs = clamp(E_before, 0, safe_shift_eta / c)` with `check_hpd_shift = true`
(diagnostic arm of the β = 128 Z↔X offset probe; the dual guard still runs).
"""
Base.@kwdef struct TrapezoidPropagator <: _AbstractPropagator
    tau1::Float64 = 0.01
    n::Int = 4
    min_last_ratio::Float64 = 0.0
    maxdim::Int = 200
    maxdim_qn::Union{Nothing, Int} = nothing
    cutoff::Float64 = 1e-10
    nsweeps::Int = 1
    krylovdim::Int = 10
    gmres_maxiter::Int = 1
    gmres_tol::Float64 = 1e-6
    dynamic_shift::Bool = true
    safe_shift_eta::Float64 = 0.6
    init_guess::Symbol = :auto
    alg::String = "densitymatrix"
    qn_shift_rule::Symbol = :unclamped
end

"""
    SpectralPropagator(; tau1=0.01, min_last_ratio=0.0, p=3,
                       collocation=:radau_iia, endpoint=nothing, maxdim=200,
                       maxdim_qn=nothing, cutoff=1e-10, nsweeps=2, nsweeps_1site=0, krylovdim=10,
                       gmres_maxiter=1, gmres_tol=1e-6, tol_sweep1=nothing,
                       dynamic_shift=false, qn_dynamic_shift=true,
                       qn_substeps=2, safe_shift_eta=0.6,
                       init_guess=:auto, solver=:coupled)

Configuration for high-order implicit collocation METTS propagation
(`Spectral.spectral_step`, default L-stable `p = 3` Radau IIA) across the
panel widths `Grids.panel_widths_by_tau1(β/2; tau1, min_last_ratio)`.
`maxdim_qn` caps QN-conserving trajectories (default `nothing` = `maxdim`).
The discarded weight of the stage solves is not recorded (`truncerr_sum` and
`truncerr_max` of `evolve_metts` are `NaN`).

Shift & stability behavior:
- On **dense** trajectories (`hasqns(ψ) == false`), the global ground state
  `E0 = 0` is active, so `dynamic_shift = false` (static pre-shifted `H_E0`)
  avoids shift poles and keeps L-stable `R(z) -> 0` damping.
- On **QN-conserving** Z-basis trajectories (`hasqns(ψ) == true`), excited
  `(N, Sz)` sectors have `E_min(sector) - E0 = ΔE > 0`. Because Radau IIA's
  rational stability function decays algebraically (`R(z) ~ p / z`, and for
  `p = 3` rebounds between `z ≈ 4.8` and `z ≈ 17.7`), leaving `shift = 0` on
  wide panels (`h * ΔE >> 1`) stalls intra-sector cooling. Therefore
  `qn_dynamic_shift = true` (default) tracks the sector Rayleigh quotient
  `δs = max(0.0, E_before)` together with `qn_substeps = 2` and a post-step
  dual guard (energy monotonicity + per-substep pole-proximity lower bound
  `c_eff * max(0, δs - E_after) > safe_shift_eta`) as a cheap early bisection
  trigger against coercivity overshoots and denominator-pole straddling during
  rapid cooling (because `E_after >= E_fin >= E_min(sector)`, passing the
  per-substep guard is not a proof of pole safety; stationary runs audit
  retrospective `max_qn_shift_ratio <= safe_shift_eta` post-burn-in).
"""
Base.@kwdef struct SpectralPropagator <: _AbstractPropagator
    tau1::Float64 = 0.01
    min_last_ratio::Float64 = 0.0
    p::Int = 3
    collocation::Symbol = :radau_iia
    endpoint::Union{Nothing, Symbol} = nothing
    maxdim::Int = 200
    maxdim_qn::Union{Nothing, Int} = nothing
    cutoff::Float64 = 1e-10
    nsweeps::Int = 2
    nsweeps_1site::Int = 0
    krylovdim::Int = 10
    gmres_maxiter::Int = 1
    gmres_tol::Float64 = 1e-6
    tol_sweep1::Union{Nothing, Float64} = nothing
    dynamic_shift::Bool = false
    qn_dynamic_shift::Bool = true
    qn_substeps::Int = 2
    safe_shift_eta::Float64 = 0.6
    init_guess::Symbol = :auto
    solver::Symbol = :coupled
end

"""
    AlternatingXZBasis(; rotate_sites = nothing)

Standard real-orthogonal METTS collapse schedule alternating strictly with
Z-seeded chains (`Z -> evolve -> X -> evolve -> Z -> ...`):
- **odd steps**: real symmetric Hadamard X-basis (`H_2` for `d = 2`,
  `H_2 ⊗ H_2` for `d = 4`) on `rotate_sites` (default: all sites `1:L`),
  keeping the MPS strictly `Float64` while traversing all particle-number,
  spin, and fermion-parity sectors.
- **even steps**: computational Z-basis (`is_z_basis = true`, eligible for
  QN-conserving evolution on the next step).
"""
struct AlternatingXZBasis <: _AbstractCollapseBasis
    rotate_sites::Union{Nothing, Vector{Int}}
    AlternatingXZBasis(; rotate_sites::Union{Nothing, AbstractVector{Int}} = nothing) =
        new(isnothing(rotate_sites) ? nothing : collect(Int, rotate_sites))
end

"""
    WindowedXZBasis(core_sites::AbstractVector{Int}; outer_rot_prob::Real = 0.25)

Site-selective real-orthogonal collapse schedule for multi-scale bath models
such as the Anderson impurity model (matching Z-seeded chain parity):
- **odd steps**: rotates every site in `core_sites` (e.g., impurity and
  near-Fermi bath modes) with a real Hadamard gate, and independently rotates
  each remaining outer bath site with probability `outer_rot_prob ∈ [0, 1]`.
- **even steps**: computational Z-basis (`is_z_basis = true`, QN-eligible).

Because the basis choice depends only on the PRNG and not on `|ψ⟩`, the
resolution of identity `∑_i |i⟩⟨i| = I` and grand-canonical detailed balance
hold exactly while reducing unnecessary deep-bath re-excitation.
"""
struct WindowedXZBasis <: _AbstractCollapseBasis
    core_sites::Vector{Int}
    outer_rot_prob::Float64
    function WindowedXZBasis(core_sites::AbstractVector{Int}; outer_rot_prob::Real = 0.25)
        (isfinite(outer_rot_prob) && 0.0 <= outer_rot_prob <= 1.0) ||
            throw(ArgumentError("outer_rot_prob must lie in [0, 1]"))
        return new(sort(unique(Int.(core_sites))), Float64(outer_rot_prob))
    end
end

"""
    RandomOrthogonalBasis(; alternate_z::Bool = true)

Real Haar-random `O(d)` local collapse basis (Mezzadri QR construction, real
`Float64` arithmetic). When `alternate_z = true`, odd steps collapse in
independent random `O(d)` local bases and even steps collapse into the
computational Z-basis (enabling QN-protected evolution on alternating steps of
Z-seeded chains).
"""
struct RandomOrthogonalBasis <: _AbstractCollapseBasis
    alternate_z::Bool
    RandomOrthogonalBasis(; alternate_z::Bool = true) = new(alternate_z)
end

function _diag_op_values(opname::AbstractString, s::Index)
    O = op(opname, s)
    return real.(diag(Array(O, inds(O)...)))
end

function _local_basis_signature(s::Index)
    if hastags(s, "Electron")
        return (:Electron, (_diag_op_values("Nup", s), _diag_op_values("Ndn", s)))
    elseif hastags(s, "Fermion")
        return (:Fermion, (_diag_op_values("N", s),))
    elseif hastags(s, "S=1/2") || hastags(s, "SpinHalf") || hastags(s, "S=1")
        return (:Spin, (_diag_op_values("Sz", s),))
    elseif hastags(s, "Qubit")
        return (:Qubit, (_diag_op_values("Proj1", s),))
    elseif hastags(s, "Boson")
        return (:Boson, (_diag_op_values("N", s),))
    else
        return (:Generic, ())
    end
end

function _assert_matching_site_bases(
        sites_dense::AbstractVector{<:Index},
        sites_qn::AbstractVector{<:Index}
    )
    length(sites_qn) == length(sites_dense) ||
        throw(ArgumentError("sites_qn and sites_dense length mismatch"))
    for j in eachindex(sites_dense)
        sd = sites_dense[j]
        sq = sites_qn[j]
        dim(sq) == dim(sd) ||
            throw(ArgumentError("site $j dimension mismatch: dense=$(dim(sd)) vs qn=$(dim(sq))"))
        kd, vd = _local_basis_signature(sd)
        kq, vq = _local_basis_signature(sq)
        kd === kq ||
            throw(ArgumentError("site $j type mismatch: dense=$kd vs qn=$kq"))
        for (ad, aq) in zip(vd, vq)
            maximum(abs.(ad .- aq)) < 1e-12 ||
                throw(ArgumentError("site $j local basis ordering mismatch between sites_dense and sites_qn ($kd): dense=$ad vs qn=$aq"))
        end
    end
    return nothing
end

function _assert_valid_sample(samp::AbstractVector{<:Integer}, sites::AbstractVector{<:Index})
    length(samp) == length(sites) ||
        throw(DimensionMismatch("sample length $(length(samp)) != length(sites) $(length(sites))"))
    for j in eachindex(samp)
        d = dim(sites[j])
        (1 <= samp[j] <= d) ||
            throw(BoundsError("sample[$j] = $(samp[j]) out of local basis range 1:$d"))
    end
    return nothing
end

"""
    METTSProblem(; H_dense, sites_dense, H_qn=nothing, sites_qn=nothing,
                 E0=0.0, spectral_width, measure_fn)

Model-agnostic container bundling the Hamiltonian MPO(s) and observable callback
for [`run_metts_chain`](@ref).

`H_dense` (and optional `H_qn`) must be **pre-shifted** by the global ground
state energy `E0` (`H_E0 = H - E0 * I`). When `H_qn` and `sites_qn` are
supplied, Z-basis collapsed product states execute in QN-conserving mode
(`conserve_qns = true`), preserving the Abelian sector at large `β`, while
rotated-basis states execute in `Float64` dense mode on `H_dense`. The
constructor asserts identical site dimensions and local basis order between
`sites_dense` and `sites_qn`.

`measure_fn(ψ::MPS)` returns either a `Real` scalar or a `NamedTuple` of
real-valued observables (the first field is used as the primary observable in
summary statistics).
"""
struct METTSProblem
    H_dense::MPO
    sites_dense::Vector{<:Index}
    H_qn::Union{Nothing, MPO}
    sites_qn::Union{Nothing, Vector{<:Index}}
    E0::Float64
    spectral_width::Float64
    measure_fn::Function

    function METTSProblem(;
            H_dense::MPO,
            sites_dense::AbstractVector{<:Index},
            H_qn::Union{Nothing, MPO} = nothing,
            sites_qn::Union{Nothing, AbstractVector{<:Index}} = nothing,
            E0::Real = 0.0,
            spectral_width::Real,
            measure_fn::Function
        )
        !hasqns(H_dense) || throw(ArgumentError("H_dense must be dense (hasqns == false)"))
        length(H_dense) == length(sites_dense) ||
            throw(ArgumentError("H_dense and sites_dense length mismatch"))
        if !isnothing(H_qn) || !isnothing(sites_qn)
            (!isnothing(H_qn) && !isnothing(sites_qn)) ||
                throw(ArgumentError("H_qn and sites_qn must both be provided or both be nothing"))
            hasqns(H_qn) || throw(ArgumentError("H_qn must conserve QNs (hasqns == true)"))
            length(H_qn) == length(H_dense) ||
                throw(ArgumentError("H_qn and H_dense length mismatch"))
            _assert_matching_site_bases(sites_dense, sites_qn)
        end
        isfinite(E0) || throw(ArgumentError("E0 must be finite"))
        (isfinite(spectral_width) && spectral_width > 0) ||
            throw(ArgumentError("spectral_width must be finite and positive"))
        return new(
            H_dense,
            collect(sites_dense),
            H_qn,
            isnothing(sites_qn) ? nothing : collect(sites_qn),
            Float64(E0),
            Float64(spectral_width),
            measure_fn,
        )
    end
end

"""
    METTSSampleRecord

Per-step diagnostic record produced by [`run_metts_chain`](@ref), storing the
chain step index, scalar primary observable, optional extra observables,
energy `E_rel = ⟨ψ|H_E0|ψ⟩`, peak state/stage bond dimension, evolution wall
time, collapse wall time, QN-mode flag, QN dynamic-shift diagnostics
(`qn_bisections`, `max_qn_shift_ratio = max c_eff*(s - E_fin)`, a lower bound
on the pole proximity `c_eff*(s - E_min(sector))` since `E_fin >= E_min(sector)`),
and the `linsolve` discarded weight of the evolution (`truncerr_sum`,
`truncerr_max` over bonds × sweeps × accepted substeps; `NaN` when not recorded).
"""
struct METTSSampleRecord
    step::Int
    observable::Float64
    energy_rel::Float64
    peak_chi_state::Int
    peak_chi_stage::Int
    used_qn::Bool
    evolve_s::Float64
    collapse_s::Float64
    extra::NamedTuple
    qn_bisections::Int
    max_qn_shift_ratio::Float64
    truncerr_sum::Float64
    truncerr_max::Float64
end

METTSSampleRecord(
    step::Int,
    observable::Float64,
    energy_rel::Float64,
    peak_chi_state::Int,
    peak_chi_stage::Int,
    used_qn::Bool,
    evolve_s::Float64,
    collapse_s::Float64,
    extra::NamedTuple,
    qn_bisections::Int,
    max_qn_shift_ratio::Float64,
) = METTSSampleRecord(step, observable, energy_rel, peak_chi_state, peak_chi_stage, used_qn, evolve_s, collapse_s, extra, qn_bisections, max_qn_shift_ratio, NaN, NaN)

METTSSampleRecord(
    step::Int,
    observable::Float64,
    energy_rel::Float64,
    peak_chi_state::Int,
    peak_chi_stage::Int,
    used_qn::Bool,
    evolve_s::Float64,
    collapse_s::Float64,
    extra::NamedTuple,
) = METTSSampleRecord(step, observable, energy_rel, peak_chi_state, peak_chi_stage, used_qn, evolve_s, collapse_s, extra, 0, 0.0, NaN, NaN)

# ===========================================================================
# Real orthogonal local basis gates & state utilities
# ===========================================================================

"""
    real_hadamard_matrix(d::Int) -> Matrix{Float64}

Return a real symmetric orthogonal Walsh–Hadamard matrix of dimension `d`
(`d = 2` for `S=1/2`/`Fermion`, `d = 4` for `Electron`, or any power of 2).
Satisfies `U' == U` and `U * U == I`.
"""
function real_hadamard_matrix(d::Int)
    d >= 1 && (d & (d - 1) == 0) ||
        throw(ArgumentError("real_hadamard_matrix requires d to be a power of 2 (got $d)"))
    H = ones(Float64, 1, 1)
    while size(H, 1) < d
        H = vcat(hcat(H, H), hcat(H, -H)) ./ sqrt(2.0)
    end
    return H
end

"""
    real_random_orthogonal_matrix(rng::AbstractRNG, d::Int) -> Matrix{Float64}

Draw a Haar-distributed real orthogonal `d × d` matrix `Q ∈ O(d)` via Mezzadri
(2007) QR factorization with sign-normalized `R` diagonal.
"""
function real_random_orthogonal_matrix(rng::AbstractRNG, d::Int)
    d >= 1 || throw(ArgumentError("dimension d must be >= 1"))
    A = randn(rng, d, d)
    F = qr(A)
    Q = Matrix(F.Q)
    rdiag = diag(F.R)
    signs = [r >= 0.0 ? 1.0 : -1.0 for r in rdiag]
    return Q * Diagonal(signs)
end

function _gate_itensor(U::AbstractMatrix{Float64}, s::Index)
    d = dim(s)
    size(U) == (d, d) || throw(ArgumentError("gate size $(size(U)) does not match site dim $d"))
    # ITensor convention: gate acts on `s` -> `s'`, so T[s' => a, s => b] = U[a, b]
    return ITensor(Matrix{Float64}(U), s', dag(s))
end

"""
    product_mps_from_sample(sites::AbstractVector{<:Index}, samp::AbstractVector{Int}) -> MPS

Construct a normalized `χ = 1` computational-basis product MPS on `sites`
(dense or QN-conserving, including custom-QN sites) from 1-based local state
indices `samp[j] ∈ 1:dim(sites[j])`.
"""
function product_mps_from_sample(sites::AbstractVector{<:Index}, samp::AbstractVector{Int})
    L = length(sites)
    length(samp) == L || throw(ArgumentError("sample length $(length(samp)) != length(sites) $L"))
    for j in 1:L
        1 <= samp[j] <= dim(sites[j]) ||
            throw(ArgumentError("samp[$j]=$(samp[j]) out of bounds 1:$(dim(sites[j]))"))
    end
    return MPS(sites, samp)
end

"""
    strip_qns_to_sites(ψ::MPS, target_sites::AbstractVector{<:Index}) -> MPS

Convert a QN-conserving (or dense) MPS `ψ` into an exact dense MPS living on
`target_sites` without truncation.
"""
function _replace_siteinds!(ψ::MPS, target_sites::AbstractVector{<:Index})
    cur_sites = siteinds(ψ)
    for j in eachindex(target_sites)
        if cur_sites[j] != target_sites[j]
            ψ[j] = replaceind(ψ[j], cur_sites[j] => target_sites[j])
        end
    end
    return ψ
end

function strip_qns_to_sites(ψ::MPS, target_sites::AbstractVector{<:Index})
    L = length(ψ)
    length(target_sites) == L ||
        throw(ArgumentError("MPS length $L != length(target_sites) $(length(target_sites))"))
    ψ_d = hasqns(ψ) ? MPS([ITensors.removeqns(ψ[j]) for j in 1:L]) : copy(ψ)
    return _replace_siteinds!(ψ_d, target_sites)
end

function _rotation_plan(
        rng::AbstractRNG,
        basis::_AbstractCollapseBasis,
        step::Int,
        sites_dense::AbstractVector{<:Index}
    )
    L = length(sites_dense)
    if basis isa AlternatingXZBasis
        if iseven(step)
            return (; is_z_basis = true, fwd_gates = ITensor[], inv_gates = ITensor[])
        end
        rot_sites = isnothing(basis.rotate_sites) ? collect(1:L) : basis.rotate_sites
        fwd = ITensor[]
        inv = ITensor[]
        for j in rot_sites
            U = real_hadamard_matrix(dim(sites_dense[j]))
            push!(fwd, _gate_itensor(U, sites_dense[j]))
            push!(inv, _gate_itensor(Matrix(U'), sites_dense[j]))
        end
        return (; is_z_basis = isempty(fwd), fwd_gates = fwd, inv_gates = inv)
    elseif basis isa WindowedXZBasis
        if iseven(step)
            return (; is_z_basis = true, fwd_gates = ITensor[], inv_gates = ITensor[])
        end
        core_set = Set(basis.core_sites)
        fwd = ITensor[]
        inv = ITensor[]
        for j in 1:L
            if (j in core_set) || (basis.outer_rot_prob > 0.0 && rand(rng) < basis.outer_rot_prob)
                U = real_hadamard_matrix(dim(sites_dense[j]))
                push!(fwd, _gate_itensor(U, sites_dense[j]))
                push!(inv, _gate_itensor(Matrix(U'), sites_dense[j]))
            end
        end
        return (; is_z_basis = isempty(fwd), fwd_gates = fwd, inv_gates = inv)
    elseif basis isa RandomOrthogonalBasis
        if basis.alternate_z && iseven(step)
            return (; is_z_basis = true, fwd_gates = ITensor[], inv_gates = ITensor[])
        end
        fwd = Vector{ITensor}(undef, L)
        inv = Vector{ITensor}(undef, L)
        for j in 1:L
            Q = real_random_orthogonal_matrix(rng, dim(sites_dense[j]))
            fwd[j] = _gate_itensor(Q, sites_dense[j])
            inv[j] = _gate_itensor(Matrix(Q'), sites_dense[j])
        end
        return (; is_z_basis = false, fwd_gates = fwd, inv_gates = inv)
    else
        throw(ArgumentError("unsupported collapse basis type $(typeof(basis))"))
    end
end

"""
    collapse_metts!(rng::AbstractRNG, ψ::MPS, prob::METTSProblem, basis, step::Int)

Perform exact `O(L χ^2 d)` sequential Born collapse of the normalized METTS
`|ψ⟩` into the next `χ = 1` product state according to `basis` and `step`,
using `ITensorMPS.sample!(rng, ψ_rot)`.

Returns `(; state, is_z_basis, sample)` where:
- If `is_z_basis == true` and `prob.sites_qn !== nothing`, `state` is built
  directly on `prob.sites_qn` (ready for QN-conserving evolution).
- Otherwise `state` is a real `Float64` dense `χ = 1` product MPS on
  `prob.sites_dense`.
"""
function collapse_metts!(
        rng::AbstractRNG,
        ψ::MPS,
        prob::METTSProblem,
        basis::_AbstractCollapseBasis,
        step::Int
    )
    plan = _rotation_plan(rng, basis, step, prob.sites_dense)

    if plan.is_z_basis
        # Pure Z-basis collapse samples directly on ψ (QN or dense) without stripping.
        ψ_work = copy(ψ)
        normalize!(ψ_work)
        orthogonalize!(ψ_work, 1)
        samp = ITensorMPS.sample!(rng, ψ_work)
        sites_out = isnothing(prob.sites_qn) ? prob.sites_dense : prob.sites_qn
        _assert_valid_sample(samp, sites_out)
        ϕ = product_mps_from_sample(sites_out, samp)
        return (; state = ϕ, is_z_basis = true, sample = samp)
    else
        ψ_d = strip_qns_to_sites(ψ, prob.sites_dense)
        ψ_rot = isempty(plan.fwd_gates) ? ψ_d : apply(plan.fwd_gates, ψ_d)
        normalize!(ψ_rot)
        orthogonalize!(ψ_rot, 1)
        samp = ITensorMPS.sample!(rng, ψ_rot)
        _assert_valid_sample(samp, prob.sites_dense)
        ϕ_comp = product_mps_from_sample(prob.sites_dense, samp)
        ϕ = isempty(plan.inv_gates) ? ϕ_comp : apply(plan.inv_gates, ϕ_comp)
        normalize!(ϕ)
        return (; state = ϕ, is_z_basis = false, sample = samp)
    end
end

# ===========================================================================
# Solver-agnostic imaginary-time propagation
# ===========================================================================

const _MAX_QN_BISECT_DEPTH = 2
const _MAX_QN_BISECTIONS_PER_STEP = 32
const _QN_ENERGY_MONOTONICITY_TOL = 1e-3
const _PanelRecord = NamedTuple{
    (:panel_idx, :tau_end, :dt, :wall_s, :chi_end),
    Tuple{Int, Float64, Float64, Float64, Int},
}
const _ChainPanelRecord = NamedTuple{
    (:step, :used_qn, :panel_idx, :tau_end, :dt, :wall_s, :chi_end),
    Tuple{Int, Bool, Int, Float64, Float64, Float64, Int},
}

# Bond-dimension cap of the active trajectory: `maxdim_qn` on QN-conserving
# (Z-basis) states when set, `maxdim` otherwise.
_maxdim_for(prop::_AbstractPropagator, use_qn::Bool) =
    (use_qn && !isnothing(prop.maxdim_qn)) ? prop.maxdim_qn : prop.maxdim

function _check_maxdims(prop::_AbstractPropagator)
    prop.maxdim >= 1 || throw(ArgumentError("maxdim must be >= 1 (got $(prop.maxdim))"))
    (isnothing(prop.maxdim_qn) || prop.maxdim_qn >= 1) ||
        throw(ArgumentError("maxdim_qn must be nothing or >= 1 (got $(prop.maxdim_qn))"))
    return nothing
end

"""
    evolve_metts(prob::METTSProblem, ϕ::MPS, β::Real, prop; record_panels::Bool = false)

Evolve a normalized product state `|ϕ⟩` by imaginary time `τ_max = β / 2` using
propagator `prop` (`TrapezoidPropagator` or `SpectralPropagator`).

Dispatches to `prob.H_qn` when `hasqns(ϕ)` and `prob.H_dense` otherwise.
When `record_panels = true`, records per-panel `(panel_idx, tau_end, dt, wall_s, chi_end)`
entries in `panel_records` (empty when `false`).
The bond-dimension cap is `prop.maxdim_qn` (if set) on QN states and
`prop.maxdim` otherwise.
Returns `(; state, energy_rel, peak_chi_state, peak_chi_stage, used_qn,
qn_bisections, max_qn_shift_ratio, truncerr_sum, truncerr_max, panel_records)`.
`truncerr_sum` / `truncerr_max` are the sum / maximum of the per-bond relative
discarded weight of the `linsolve` sweeps over all accepted substeps
(trapezoid only; substeps rejected by the QN bisection guard and the
right-hand-side `apply`/`+` truncations are not included; `NaN` for
`SpectralPropagator`).
"""
function _trapezoid_substep(
        H::MPO,
        ψ::MPS,
        dt::Float64,
        prop::TrapezoidPropagator,
        prob::METTSProblem,
        use_qn::Bool,
        depth::Int,
        bisect_budget::Base.RefValue{Int},
        shift_samples::Vector{Tuple{Float64, Float64}}
    )
    c = dt / 2.0
    δs = 0.0
    check_hpd = false
    E_before = NaN
    if prop.dynamic_shift
        E_before = real(inner(ψ', H, ψ))
        if use_qn
            # Within a QN-protected sector (N, Sz), E_min(sector) >= E0 is the true
            # floor of the active block. Setting δs = max(0, E_before) keeps
            # |R(E_min)| >= 1 > |R(high λ)| (preventing trapezoid's non-L-stable
            # |R(∞)| = 1 tail from amplifying excited modes), while the post-step
            # dual guard below catches both energy overshoots and downward
            # denominator-pole straddling (R-21).
            if prop.qn_shift_rule === :clamped
                # Diagnostic arm only: the dense rule on a QN trajectory.
                δs = clamp(E_before, 0.0, prop.safe_shift_eta / c)
                check_hpd = true
            else
                δs = max(0.0, E_before)
                check_hpd = false
            end
        else
            # In the full dense Hilbert space, E0 = 0 is live; cap c*δs <= safe_shift_eta < 1
            # to prevent pole crossings (1 - c*δs <= 0) on wide panels.
            δs = clamp(E_before, 0.0, prop.safe_shift_eta / c)
            check_hpd = true
        end
    end
    res = trapezoid_step(
        H, ψ, dt;
        shift = δs,
        maxdim = _maxdim_for(prop, use_qn),
        cutoff = prop.cutoff,
        nsweeps = prop.nsweeps,
        krylovdim = prop.krylovdim,
        gmres_maxiter = prop.gmres_maxiter,
        gmres_tol = prop.gmres_tol,
        alg = prop.alg,
        init_guess = prop.init_guess,
        spectral_width = prob.spectral_width,
        normalize_state = true,
        check_hpd_shift = check_hpd,
    )
    # Post-step dual QN pole guard (adds one ⟨H⟩ evaluation per QN substep):
    # 1. Energy monotonicity: exact ITE cannot raise energy (ΔE > 1e-3 signals overshoot).
    # 2. Pole proximity lower bound: since E_after >= E_fin >= E_min(sector),
    #    c*(δs - E_after) lower-bounds true pole proximity c*(δs - E_min(sector)).
    #    Exceeding safe_shift_eta triggers early bisection (cheap guard, not a proof
    #    of pole safety; stationary pole safety is audited post-burn-in in aggregate).
    if use_qn && prop.dynamic_shift
        E_after = real(inner(res.state', H, res.state))
        shift_ratio = c * max(0.0, δs - E_after)
        overshoot = E_after > E_before + _QN_ENERGY_MONOTONICITY_TOL
        pole_prox = shift_ratio > prop.safe_shift_eta
        pole_cross = shift_ratio >= 1.0
        if overshoot || pole_prox
            if depth < _MAX_QN_BISECT_DEPTH
                bisect_budget[] > 0 || error(
                    "QN trapezoid dynamic-shift bisection budget exceeded (>$_MAX_QN_BISECTIONS_PER_STEP per step): " *
                    "dt=$dt, E_before=$E_before, E_after=$E_after, shift=$δs, shift_ratio=$shift_ratio"
                )
                bisect_budget[] -= 1
                s1 = _trapezoid_substep(H, ψ, dt / 2.0, prop, prob, use_qn, depth + 1, bisect_budget, shift_samples)
                s2 = _trapezoid_substep(H, s1.state, dt / 2.0, prop, prob, use_qn, depth + 1, bisect_budget, shift_samples)
                return (;
                    state = s2.state,
                    peak_chi = max(s1.peak_chi, s2.peak_chi),
                    n_bisections = 1 + s1.n_bisections + s2.n_bisections,
                    truncerr_sum = s1.truncerr_sum + s2.truncerr_sum,
                    truncerr_max = max(s1.truncerr_max, s2.truncerr_max),
                )
            elseif overshoot || pole_cross
                error(
                    "QN trapezoid dynamic-shift pole guard failed at bisection depth $depth: " *
                    "E_before=$E_before, E_after=$E_after (ΔE=$(E_after - E_before)), " *
                    "shift=$δs, shift_ratio=$shift_ratio, dt=$dt"
                )
            end
        end
        push!(shift_samples, (c, δs))
    end
    return (;
        state = res.state,
        peak_chi = res.info.state_maxlinkdim,
        n_bisections = 0,
        truncerr_sum = res.info.truncerr_sum,
        truncerr_max = res.info.truncerr_max,
    )
end

function evolve_metts(
        prob::METTSProblem,
        ϕ::MPS,
        β::Real,
        prop::TrapezoidPropagator;
        record_panels::Bool = false
    )
    (isfinite(β) && β > 0) || throw(ArgumentError("β must be finite and positive"))
    (isfinite(prop.safe_shift_eta) && 0.0 < prop.safe_shift_eta < 1.0) ||
        throw(ArgumentError("safe_shift_eta must lie in (0, 1) (got $(prop.safe_shift_eta))"))
    prop.qn_shift_rule in (:unclamped, :clamped) ||
        throw(ArgumentError("qn_shift_rule must be :unclamped or :clamped (got $(prop.qn_shift_rule))"))
    _check_maxdims(prop)
    use_qn = hasqns(ϕ)
    H = use_qn ? prob.H_qn : prob.H_dense
    !isnothing(H) || throw(ArgumentError("QN state passed to evolve_metts without prob.H_qn"))

    grid = panel_grid_by_tau1(β / 2.0; tau1 = prop.tau1, n = prop.n, min_last_ratio = prop.min_last_ratio)
    ψ = copy(ϕ)
    normalize!(ψ)
    peak_chi = maxlinkdim(ψ)
    bisect_budget = Ref(_MAX_QN_BISECTIONS_PER_STEP)
    shift_samples = Tuple{Float64, Float64}[]
    panel_records = _PanelRecord[]
    qn_bisections = 0
    truncerr_sum = 0.0
    truncerr_max = 0.0

    for (panel_idx, rng_p) in enumerate(grid.panel_ranges)
        t_p0 = record_panels ? time() : 0.0
        dt_p = grid.dts[first(rng_p)]
        for k in rng_p
            sub = _trapezoid_substep(H, ψ, grid.dts[k], prop, prob, use_qn, 0, bisect_budget, shift_samples)
            ψ = sub.state
            peak_chi = max(peak_chi, sub.peak_chi)
            qn_bisections += sub.n_bisections
            truncerr_sum += sub.truncerr_sum
            truncerr_max = max(truncerr_max, sub.truncerr_max)
        end
        if record_panels
            push!(
                panel_records,
                (;
                    panel_idx,
                    tau_end = grid.edges[panel_idx + 1],
                    dt = dt_p,
                    wall_s = time() - t_p0,
                    chi_end = maxlinkdim(ψ),
                ),
            )
        end
    end
    E_fin = real(inner(ψ', H, ψ))
    max_qn_shift_ratio = isempty(shift_samples) ? 0.0 :
        maximum(ce * max(0.0, s - E_fin) for (ce, s) in shift_samples)
    return (;
        state = ψ,
        energy_rel = E_fin,
        peak_chi_state = peak_chi,
        peak_chi_stage = peak_chi,
        used_qn = use_qn,
        qn_bisections,
        max_qn_shift_ratio,
        truncerr_sum,
        truncerr_max,
        panel_records,
    )
end

function _spectral_substep(
        H::MPO,
        ψ::MPS,
        h::Float64,
        prop::SpectralPropagator,
        prob::METTSProblem,
        use_qn::Bool,
        use_dyn::Bool,
        max_re_mu::Float64,
        depth::Int,
        bisect_budget::Base.RefValue{Int},
        shift_samples::Vector{Tuple{Float64, Float64}}
    )
    c = h / 2.0
    c_eff = c * max_re_mu
    δs = 0.0
    check_hpd = false
    E_before = NaN
    if use_dyn
        E_before = real(inner(ψ', H, ψ))
        if use_qn
            δs = max(0.0, E_before)
            check_hpd = false
        else
            δs = clamp(E_before, 0.0, prop.safe_shift_eta / c_eff)
            check_hpd = true
        end
    end
    res = spectral_step(
        H, ψ, h;
        p = prop.p,
        collocation = prop.collocation,
        endpoint = prop.endpoint,
        shift = δs,
        maxdim = _maxdim_for(prop, use_qn),
        cutoff = prop.cutoff,
        nsweeps = prop.nsweeps,
        nsweeps_1site = prop.nsweeps_1site,
        krylovdim = prop.krylovdim,
        gmres_maxiter = prop.gmres_maxiter,
        gmres_tol = prop.gmres_tol,
        tol_sweep1 = prop.tol_sweep1,
        init_guess = prop.init_guess,
        spectral_width = prob.spectral_width,
        solver = prop.solver,
        normalize_state = true,
        check_hpd_shift = check_hpd,
    )
    if use_qn && use_dyn
        E_after = real(inner(res.state', H, res.state))
        shift_ratio = c_eff * max(0.0, δs - E_after)
        overshoot = E_after > E_before + _QN_ENERGY_MONOTONICITY_TOL
        pole_prox = shift_ratio > prop.safe_shift_eta
        pole_cross = shift_ratio >= 1.0
        if overshoot || pole_prox
            if depth < _MAX_QN_BISECT_DEPTH
                bisect_budget[] > 0 || error(
                    "QN spectral dynamic-shift bisection budget exceeded (>$_MAX_QN_BISECTIONS_PER_STEP per step): " *
                    "h=$h, E_before=$E_before, E_after=$E_after, shift=$δs, shift_ratio=$shift_ratio"
                )
                bisect_budget[] -= 1
                s1 = _spectral_substep(H, ψ, h / 2.0, prop, prob, use_qn, use_dyn, max_re_mu, depth + 1, bisect_budget, shift_samples)
                s2 = _spectral_substep(H, s1.state, h / 2.0, prop, prob, use_qn, use_dyn, max_re_mu, depth + 1, bisect_budget, shift_samples)
                return (;
                    state = s2.state,
                    peak_chi_state = max(s1.peak_chi_state, s2.peak_chi_state),
                    peak_chi_stage = max(s1.peak_chi_stage, s2.peak_chi_stage),
                    n_bisections = 1 + s1.n_bisections + s2.n_bisections,
                )
            elseif overshoot || pole_cross
                error(
                    "QN spectral dynamic-shift pole guard failed at bisection depth $depth: " *
                    "E_before=$E_before, E_after=$E_after (ΔE=$(E_after - E_before)), " *
                    "shift=$δs, shift_ratio=$shift_ratio, h=$h"
                )
            end
        end
        push!(shift_samples, (c_eff, δs))
    end
    return (;
        state = res.state,
        peak_chi_state = res.info.state_maxlinkdim,
        peak_chi_stage = res.info.maxlinkdim,
        n_bisections = 0,
    )
end

function evolve_metts(
        prob::METTSProblem,
        ϕ::MPS,
        β::Real,
        prop::SpectralPropagator;
        record_panels::Bool = false
    )
    (isfinite(β) && β > 0) || throw(ArgumentError("β must be finite and positive"))
    prop.qn_substeps >= 1 || throw(ArgumentError("qn_substeps must be >= 1"))
    _check_maxdims(prop)
    (isfinite(prop.safe_shift_eta) && 0.0 < prop.safe_shift_eta < 1.0) ||
        throw(ArgumentError("safe_shift_eta must lie in (0, 1) (got $(prop.safe_shift_eta))"))
    use_qn = hasqns(ϕ)
    H = use_qn ? prob.H_qn : prob.H_dense
    !isnothing(H) || throw(ArgumentError("QN state passed to evolve_metts without prob.H_qn"))

    edges = panel_edges_by_tau1(β / 2.0; tau1 = prop.tau1, min_last_ratio = prop.min_last_ratio)
    widths = diff(edges)
    rule = spectral_rule(prop.p; collocation = prop.collocation)
    max_re_mu = maximum(real.(eigvals(rule.S_leg)))
    use_dyn = use_qn ? (prop.dynamic_shift || prop.qn_dynamic_shift) : prop.dynamic_shift
    n_sub = (use_qn && use_dyn) ? prop.qn_substeps : 1

    ψ = copy(ϕ)
    normalize!(ψ)
    peak_chi_state = maxlinkdim(ψ)
    peak_chi_stage = peak_chi_state
    bisect_budget = Ref(_MAX_QN_BISECTIONS_PER_STEP)
    shift_samples = Tuple{Float64, Float64}[]
    panel_records = _PanelRecord[]
    qn_bisections = 0

    for (panel_idx, h_panel) in enumerate(widths)
        t_p0 = record_panels ? time() : 0.0
        h_sub = h_panel / n_sub
        for _ in 1:n_sub
            sub = _spectral_substep(H, ψ, h_sub, prop, prob, use_qn, use_dyn, max_re_mu, 0, bisect_budget, shift_samples)
            ψ = sub.state
            peak_chi_state = max(peak_chi_state, sub.peak_chi_state)
            peak_chi_stage = max(peak_chi_stage, sub.peak_chi_stage)
            qn_bisections += sub.n_bisections
        end
        if record_panels
            push!(
                panel_records,
                (;
                    panel_idx,
                    tau_end = edges[panel_idx + 1],
                    dt = h_sub,
                    wall_s = time() - t_p0,
                    chi_end = maxlinkdim(ψ),
                ),
            )
        end
    end
    E_fin = real(inner(ψ', H, ψ))
    max_qn_shift_ratio = isempty(shift_samples) ? 0.0 :
        maximum(ce * max(0.0, s - E_fin) for (ce, s) in shift_samples)
    return (;
        state = ψ,
        energy_rel = E_fin,
        peak_chi_state,
        peak_chi_stage,
        used_qn = use_qn,
        qn_bisections,
        max_qn_shift_ratio,
        truncerr_sum = NaN,
        truncerr_max = NaN,
        panel_records,
    )
end

# ===========================================================================
# Initial state seeding & resumable Markov chain driver
# ===========================================================================

"""
    seed_initial_state(rng::AbstractRNG, prob::METTSProblem; mode=:hot_random, ψ_gs=nothing)

Generate an initial `χ = 1` product state for a METTS Markov chain:
- `:cold_dmrg`: Born-sample a Z-basis product state from `ψ_gs` (reduces
  low-temperature burn-in; Zima et al. Appendix D).
- `:hot_random`: sample a uniformly random computational Z-basis product state
  (spanned across all particle-number and fermion-parity sectors; essential for
  overdispersed split-`R̂` ergodicity diagnostics).
- `:hot_x_random`: sample a uniformly random real-Hadamard X-basis product
  state on `prob.sites_dense`.

Returns `(; state, is_z_basis)`.
"""
function seed_initial_state(
        rng::AbstractRNG,
        prob::METTSProblem;
        mode::Symbol = :hot_random,
        ψ_gs::Union{Nothing, MPS} = nothing
    )
    sites_z = isnothing(prob.sites_qn) ? prob.sites_dense : prob.sites_qn
    L = length(sites_z)
    if mode === :cold_dmrg
        !isnothing(ψ_gs) || throw(ArgumentError("mode = :cold_dmrg requires ψ_gs"))
        ψ_work = copy(ψ_gs)
        normalize!(ψ_work)
        orthogonalize!(ψ_work, 1)
        samp = ITensorMPS.sample!(rng, ψ_work)
        _assert_valid_sample(samp, sites_z)
        return (; state = product_mps_from_sample(sites_z, samp), is_z_basis = true)
    elseif mode === :hot_random
        samp = [rand(rng, 1:dim(sites_z[j])) for j in 1:L]
        return (; state = product_mps_from_sample(sites_z, samp), is_z_basis = true)
    elseif mode === :hot_x_random
        samp = [rand(rng, 1:dim(prob.sites_dense[j])) for j in 1:L]
        ϕ = product_mps_from_sample(prob.sites_dense, samp)
        gates = [_gate_itensor(real_hadamard_matrix(dim(prob.sites_dense[j])), prob.sites_dense[j]) for j in 1:L]
        ϕ = apply(gates, ϕ)
        normalize!(ϕ)
        return (; state = ϕ, is_z_basis = false)
    else
        throw(ArgumentError("unknown seed mode = $mode (use :cold_dmrg, :hot_random, or :hot_x_random)"))
    end
end

function _normalize_measurement(m)
    if m isa Real
        return Float64(m), (;)
    elseif m isa NamedTuple
        length(m) >= 1 || throw(ArgumentError("measure_fn returned an empty NamedTuple"))
        first_val = Float64(first(m))
        return first_val, m
    else
        throw(ArgumentError("measure_fn must return a Real or NamedTuple (got $(typeof(m)))"))
    end
end

function _atomic_save_checkpoint(path::AbstractString, payload)
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp.$(getpid())"
    open(tmp, "w") do io
        serialize(io, payload)
    end
    mv(tmp, path; force = true)
    return nothing
end

const _METTS_CSV_HEADER = "step,observable,energy_rel,peak_chi_state,peak_chi_stage,used_qn,evolve_s,collapse_s,qn_bisections,max_qn_shift_ratio,truncerr_sum,truncerr_max"

function _append_csv_row(io::IO, rec::METTSSampleRecord)
    @printf(
        io,
        "%d,%.15e,%.15e,%d,%d,%d,%.6f,%.6f,%d,%.6e,%.6e,%.6e\n",
        rec.step,
        rec.observable,
        rec.energy_rel,
        rec.peak_chi_state,
        rec.peak_chi_stage,
        rec.used_qn ? 1 : 0,
        rec.evolve_s,
        rec.collapse_s,
        rec.qn_bisections,
        rec.max_qn_shift_ratio,
        rec.truncerr_sum,
        rec.truncerr_max,
    )
    return nothing
end

function _read_csv_records(path::AbstractString)
    records = METTSSampleRecord[]
    had_bad_lines = false
    isfile(path) || return (; records, had_bad_lines)
    for (lineno, line) in enumerate(eachline(path))
        s = strip(line)
        (isempty(s) || startswith(s, "#") || (lineno == 1 && startswith(s, "step,"))) && continue
        parts = split(s, ',')
        if length(parts) < 8
            had_bad_lines = true
            continue
        end
        step_v = tryparse(Int, parts[1])
        obs_v = tryparse(Float64, parts[2])
        erel_v = tryparse(Float64, parts[3])
        chi_st = tryparse(Int, parts[4])
        chi_sg = tryparse(Int, parts[5])
        qn_i = tryparse(Int, parts[6])
        ev_s = tryparse(Float64, parts[7])
        col_s = tryparse(Float64, parts[8])
        if any(isnothing, (step_v, obs_v, erel_v, chi_st, chi_sg, qn_i, ev_s, col_s))
            had_bad_lines = true
            continue
        end
        bis_v = 0
        srat_v = 0.0
        if length(parts) >= 10
            pb = tryparse(Int, parts[9])
            pr = tryparse(Float64, parts[10])
            if isnothing(pb) || isnothing(pr)
                had_bad_lines = true
                continue
            end
            bis_v = pb
            srat_v = pr
        end
        tsum_v = NaN
        tmax_v = NaN
        if length(parts) == 11  # row cut between the two discarded-weight columns
            had_bad_lines = true
            continue
        elseif length(parts) >= 12
            ts = tryparse(Float64, parts[11])
            tm = tryparse(Float64, parts[12])
            if isnothing(ts) || isnothing(tm)
                had_bad_lines = true
                continue
            end
            tsum_v = ts
            tmax_v = tm
        end
        push!(
            records,
            METTSSampleRecord(
                step_v,
                obs_v,
                erel_v,
                chi_st,
                chi_sg,
                qn_i != 0,
                ev_s,
                col_s,
                (;),
                bis_v,
                srat_v,
                tsum_v,
                tmax_v,
            ),
        )
    end
    return (; records, had_bad_lines)
end

"""
    run_metts_chain(prob::METTSProblem, β::Real, prop, basis;
                    n_steps::Int,
                    rng::AbstractRNG = Xoshiro(1234),
                    init_state::Union{Nothing, MPS} = nothing,
                    seed_mode::Symbol = :hot_random,
                    ψ_gs::Union{Nothing, MPS} = nothing,
                    csv_path::Union{Nothing, AbstractString} = nothing,
                    checkpoint_path::Union{Nothing, AbstractString} = nothing,
                    checkpoint_every::Int = 25,
                    flush_every::Int = 1,
                    walltime_limit_s::Union{Nothing, Real} = nothing,
                    walltime_margin_s::Real = 0.0,
                    walltime_step_multiplier::Real = 2.0,
                    record_panels::Bool = false,
                    verbose::Bool = false)

Execute (or resume from a saved checkpoint) a single METTS Markov chain of
`n_steps` total steps (burn-in + production) at inverse temperature `β`.

If `checkpoint_path` already exists on disk, the chain restores `(step, ϕ, rng)`
and existing CSV rows (if `csv_path` exists) and resumes from `step + 1` up to
`n_steps`. When `walltime_limit_s` is set, the loop exits cleanly after saving
a checkpoint once elapsed wall time reaches
`walltime_limit_s - eff_margin`, where `eff_margin = 0` if
`walltime_margin_s == 0` and otherwise
`max(walltime_margin_s, walltime_step_multiplier * max_step_s)`.

Returns `(; records, observables, completed, steps_done, next_state,
max_step_s, eff_walltime_margin_s, panel_records)`.
"""
function run_metts_chain(
        prob::METTSProblem,
        β::Real,
        prop::_AbstractPropagator,
        basis::_AbstractCollapseBasis;
        n_steps::Int,
        rng::AbstractRNG = Xoshiro(1234),
        init_state::Union{Nothing, MPS} = nothing,
        seed_mode::Symbol = :hot_random,
        ψ_gs::Union{Nothing, MPS} = nothing,
        csv_path::Union{Nothing, AbstractString} = nothing,
        checkpoint_path::Union{Nothing, AbstractString} = nothing,
        checkpoint_every::Int = 25,
        flush_every::Int = 1,
        walltime_limit_s::Union{Nothing, Real} = nothing,
        walltime_margin_s::Real = 0.0,
        walltime_step_multiplier::Real = 2.0,
        record_panels::Bool = false,
        verbose::Bool = false
    )
    n_steps >= 1 || throw(ArgumentError("n_steps must be >= 1"))
    checkpoint_every >= 1 || throw(ArgumentError("checkpoint_every must be >= 1"))
    flush_every >= 1 || throw(ArgumentError("flush_every must be >= 1"))
    (isfinite(walltime_margin_s) && walltime_margin_s >= 0) ||
        throw(ArgumentError("walltime_margin_s must be finite and >= 0"))
    (isfinite(walltime_step_multiplier) && walltime_step_multiplier >= 0) ||
        throw(ArgumentError("walltime_step_multiplier must be finite and >= 0"))

    t_wall_start = time()
    records = METTSSampleRecord[]
    panel_records = _ChainPanelRecord[]
    start_step = 1
    local ϕ::MPS

    if !isnothing(checkpoint_path) && isfile(checkpoint_path)
        ckpt = open(deserialize, checkpoint_path)
        start_step = Int(ckpt.next_step)
        rng = ckpt.rng
        # Rebind saved MPS onto live `prob` site indices (exact same dims/QNs)
        saved_state = ckpt.next_state
        if ckpt.is_z_basis && !isnothing(prob.sites_qn)
            # Reconstruct exact QN product state from saved sample if available
            if haskey(ckpt, :next_sample) && !isnothing(ckpt.next_sample)
                ϕ = product_mps_from_sample(prob.sites_qn, ckpt.next_sample)
            else
                ϕ = copy(saved_state)
                _replace_siteinds!(ϕ, prob.sites_qn)
            end
        else
            ϕ = strip_qns_to_sites(saved_state, prob.sites_dense)
        end
        if !isnothing(csv_path) && isfile(csv_path)
            parsed = _read_csv_records(csv_path)
            all_recs = parsed.records
            records = filter(r -> r.step < start_step, all_recs)
            # Atomically rewrite CSV cleanly if crash left trailing/corrupt rows past the checkpoint
            if parsed.had_bad_lines || length(records) != length(all_recs)
                tmp_csv = csv_path * ".tmp.$(getpid())"
                open(tmp_csv, "w") do io
                    println(io, _METTS_CSV_HEADER)
                    for r in records
                        _append_csv_row(io, r)
                    end
                end
                mv(tmp_csv, csv_path; force = true)
            end
        end
    else
        if !isnothing(init_state)
            ϕ = copy(init_state)
        else
            ϕ = seed_initial_state(rng, prob; mode = seed_mode, ψ_gs).state
        end
        if !isnothing(csv_path)
            mkpath(dirname(abspath(csv_path)))
            open(csv_path, "w") do io
                println(io, _METTS_CSV_HEADER)
            end
        end
    end

    csv_io = isnothing(csv_path) ? nothing : open(csv_path, "a")
    steps_done = start_step - 1
    completed = (start_step > n_steps)
    last_is_z = hasqns(ϕ)
    last_sample = nothing
    max_step_s = isempty(records) ? 0.0 : maximum(r.evolve_s + r.collapse_s for r in records)
    eff_margin = walltime_margin_s > 0 ? max(Float64(walltime_margin_s), Float64(walltime_step_multiplier) * max_step_s) : 0.0

    try
        for step in start_step:n_steps
            t0 = time()
            ev = evolve_metts(prob, ϕ, β, prop; record_panels)
            t_ev = time() - t0
            if record_panels
                for pr in ev.panel_records
                    push!(
                        panel_records,
                        (;
                            step,
                            used_qn = ev.used_qn,
                            pr.panel_idx,
                            pr.tau_end,
                            pr.dt,
                            pr.wall_s,
                            pr.chi_end,
                        ),
                    )
                end
            end

            obs_val, extra = _normalize_measurement(prob.measure_fn(ev.state))

            t1 = time()
            col = collapse_metts!(rng, ev.state, prob, basis, step)
            t_col = time() - t1

            ϕ = col.state
            last_is_z = col.is_z_basis
            last_sample = col.sample
            max_step_s = max(max_step_s, t_ev + t_col)
            eff_margin = walltime_margin_s > 0 ? max(Float64(walltime_margin_s), Float64(walltime_step_multiplier) * max_step_s) : 0.0

            rec = METTSSampleRecord(
                step,
                obs_val,
                ev.energy_rel,
                ev.peak_chi_state,
                ev.peak_chi_stage,
                ev.used_qn,
                t_ev,
                t_col,
                extra,
                ev.qn_bisections,
                ev.max_qn_shift_ratio,
                ev.truncerr_sum,
                ev.truncerr_max,
            )
            push!(records, rec)
            steps_done = step

            if !isnothing(csv_io)
                _append_csv_row(csv_io, rec)
                if step % flush_every == 0 || step == n_steps
                    flush(csv_io)
                end
            end

            if verbose
                @printf(
                    "METTS step %d/%d: obs=%.8e, E_rel=%.6e, chi=%d/%d, qn=%s, qn_bis=%d, qn_srat=%.3f, t=%.2fs\n",
                    step, n_steps, obs_val, ev.energy_rel,
                    ev.peak_chi_state, ev.peak_chi_stage, string(ev.used_qn),
                    ev.qn_bisections, ev.max_qn_shift_ratio, t_ev + t_col
                )
            end

            need_ckpt = !isnothing(checkpoint_path) && (step % checkpoint_every == 0 || step == n_steps)
            near_limit = !isnothing(walltime_limit_s) && (time() - t_wall_start >= Float64(walltime_limit_s) - eff_margin)

            if need_ckpt || (near_limit && !isnothing(checkpoint_path))
                !isnothing(csv_io) && flush(csv_io)
                _atomic_save_checkpoint(
                    checkpoint_path,
                    (;
                        next_step = step + 1,
                        next_state = ϕ,
                        is_z_basis = last_is_z,
                        next_sample = last_sample,
                        rng = copy(rng),
                    ),
                )
            end

            if near_limit && step < n_steps
                completed = false
                break
            end
        end
        completed = (steps_done >= n_steps)
    finally
        !isnothing(csv_io) && close(csv_io)
    end

    observables = [r.observable for r in records]
    return (;
        records,
        observables,
        completed,
        steps_done,
        next_state = ϕ,
        max_step_s,
        eff_walltime_margin_s = eff_margin,
        panel_records,
    )
end

end # module METTS
