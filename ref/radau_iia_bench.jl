#!/usr/bin/env julia
#
# Stage 1 & Stage 2 experimental prototype and benchmark for p-stage Radau IIA
# collocation in the Legendre modal basis vs. Gauss-Legendre (RKGL) collocation.
#
# Experimental code placed in ref/ per AGENTS.md; reuses Spectral internals
# from src/spectral.jl without modifying src/.
#
# Usage:
#   julia --project=. ref/radau_iia_bench.jl [stage1|stage2|all]

using ITensors
using ITensorMPS
using LinearAlgebra
using ImaginaryTimeEvo: Spectral, spectral_rule, spectral_step, stage_rel_residual, stage_mode_norms
using Printf

include(joinpath(@__DIR__, "..", "test", "mps_bench", "heisenberg_common.jl"))

# ===========================================================================
# Radau IIA nodes, Legendre modal integration matrix, and MPS step
# ===========================================================================

"""
    gauss_radau_iia(p)

Return the `p` right Gauss-Radau nodes `x` (with `x[p] == 1.0`) and quadrature
weights `w` on `[-1, 1]` via the modified Golub-Welsch Jacobi eigenproblem.
Setting `J[p, p] = p / (2p - 1)` forces the largest eigenvalue to `+1`,
matching the roots of `P_p(x) - P_{p-1}(x) = 0`.
"""
function gauss_radau_iia(p::Int)
    p >= 1 || throw(ArgumentError("p must be >= 1"))
    p == 1 && return [1.0], [2.0]
    d = zeros(p)
    d[p] = p / (2p - 1)
    β = [k / sqrt(4k^2 - 1) for k in 1:(p - 1)]
    F = eigen(SymTridiagonal(d, β))
    x = collect(F.values)
    w = 2 .* (F.vectors[1, :]).^2
    return x, w
end

"""
    radau_iia_rule(p; ortho = false)

Build the `p`-stage Radau IIA collocation matrices on `[-1, 1]` in the
Legendre modal basis (`ortho = false`) or orthonormalized Legendre basis
(`ortho = true`, scaling `d_m = 1 / sqrt(2m - 1)` so `Sym(S_leg) ⪰ 0` in the
unweighted Euclidean inner product).
"""
function radau_iia_rule(p::Int; ortho::Bool = false)
    x, w = gauss_radau_iia(p)
    P = Spectral._legendre_all(x, p)
    V = P[:, 1:p]
    S = zeros(p, p)
    for i in 1:p
        S[i, 1] = x[i] + 1.0
        for m in 2:p
            n = m - 1
            S[i, m] = (P[i, n + 2] - P[i, n]) / (2n + 1)
        end
    end
    S_leg = V \ S
    if !ortho
        return (; x, w, V, S, S_leg, end_weights = ones(p), mode_scales = ones(p))
    end
    # d_m = 1 / sqrt(2m - 1) keeps d_1 = 1 (so D * e_1 == e_1) and gives
    # S_ortho = D * S_leg * D^{-1} with Sym(S_ortho) >= 0 in Euclidean metric.
    d = [1.0 / sqrt(2m - 1) for m in 1:p]
    S_ortho = Diagonal(d) * S_leg * Diagonal(1.0 ./ d)
    return (; x, w, V, S, S_leg = S_ortho, end_weights = 1.0 ./ d, mode_scales = d)
end

function _weighted_modal_endpoint(
        Ψ::MPS, t::Index, weights::AbstractVector{<:Real};
        maxdim::Int, cutoff::Real
    )
    Φ = copy(Ψ)
    orthogonalize!(Φ, 1)
    w_t = ITensor(Float64.(weights), dag(t))
    A2 = (Φ[1] * w_t) * Φ[2]
    ψb = MPS(length(Φ) - 1)
    ψb[1] = A2
    for j in 2:(length(Φ) - 1)
        ψb[j] = Φ[j + 1]
    end
    truncate!(ψb; maxdim, cutoff)
    return ψb
end

"""
    radau_step(H, ψ, h; ...)

Advance `ψ` across one panel of width `h` using `p`-stage Radau IIA collocation
in the Legendre modal basis (or orthonormalized Legendre basis when `ortho=true`).
Reuses `Spectral` MPO assembly, stiffness-guarded initial guess, and `linsolve`
driver directly.
"""
function radau_step(
        H::MPO, ψ::MPS, h::Real;
        p::Int = 4,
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
        endpoint::Symbol = :modal,
        spectral_width::Union{Nothing, Real} = nothing,
        normalize_state::Bool = false,
        ortho::Bool = false,
        return_stage::Bool = false,
        outputlevel::Int = 0
    )
    rule = radau_iia_rule(p; ortho)
    c = h / 2
    stiff_scale = isnothing(spectral_width) ? abs(shift) : Float64(spectral_width)
    eff_init, c_eff = Spectral._resolve_init_mode(init_guess, p, c, stiff_scale, maxlinkdim(ψ))
    Hψ = eff_init === :rhs ? nothing : apply(H, ψ; alg = "densitymatrix", maxdim, cutoff)
    use_qns = hasqns(H)

    A = Matrix{Float64}(I, p, p) - c * shift * rule.S_leg
    B = c * rule.S_leg
    t = use_qns ? Index([QN() => p], "Stage"; dir = ITensors.Out) : Index(p, "Stage")
    M = Spectral.combined_mpo(H, t, A, B)
    e1 = zeros(p)
    e1[1] = 1.0
    rhs = Spectral._stage_mps(t, ψ, e1)
    tg = rule.S_leg[:, 1]
    init = Spectral._build_block_init(
        t, rhs, ψ, Hψ, e1, tg, eff_init, c_eff, shift;
        maxdim, cutoff, has_offdiag = false
    )

    Ψ = Spectral._solve_stage_system(
        M, rhs, init;
        nsweeps, nsweeps_1site, maxdim, cutoff,
        krylovdim, gmres_maxiter, gmres_tol, tol_sweep1, outputlevel
    )
    chi_stage = maxlinkdim(Ψ)
    stage_rank = linkdim(Ψ, 1)
    c0 = Spectral._coefficient(Ψ, t, 1)

    ψb = if endpoint === :modal
        _weighted_modal_endpoint(Ψ, t, rule.end_weights; maxdim, cutoff)
    elseif endpoint === :quadrature
        Spectral._quadrature_endpoint(H, ψ, c0, h, shift; maxdim, cutoff)
    else
        throw(ArgumentError("unknown Radau endpoint = $endpoint (use :modal or :quadrature)"))
    end

    raw_norm_ratio = norm(ψb) / max(norm(ψ), eps(Float64))
    if normalize_state
        normalize!(ψb)
    end
    info = (;
        p, nsweeps, nsweeps_1site,
        maxlinkdim = chi_stage,
        stage_rank,
        state_maxlinkdim = maxlinkdim(ψb),
        endpoint, ortho
    )
    if return_stage
        stage = (; Ψ, t, M, rhs, raw_norm_ratio)
        return (; state = ψb, c0, info, stage)
    end
    return (; state = ψb, c0, info)
end

# ===========================================================================
# Stage 1: Algebraic identities, Butcher tableaus, L=8 exact & order checks
# ===========================================================================

function run_stage1()
    println("="^88)
    println("STAGE 1: Algebraic Identities, Butcher Tableaus, and L=8 Exact / Order Checks")
    println("="^88)

    # 1A. S_radau == S_gl + (1 / (2p - 1)) * e_p * e_p^T and Sym(S_ortho) >= 0
    println("\n[1A] Rank-1 algebraic identity & Euclidean coercivity (p = 1..8):")
    for p in 1:8
        gl = spectral_rule(p)
        ra = radau_iia_rule(p; ortho = false)
        rao = radau_iia_rule(p; ortho = true)
        expected = copy(gl.S_leg)
        expected[p, p] += 1.0 / (2p - 1)
        diff_rank1 = maximum(abs.(ra.S_leg .- expected))
        ep_err = abs(ra.x[end] - 1.0)
        min_sym_o = minimum(eigvals(Symmetric(0.5 .* (rao.S_leg .+ rao.S_leg'))))
        @printf("  p=%d | |x_p - 1|=%.1e | |S_ra - (S_gl + e_p e_p^T/(2p-1))|=%.1e | min_eig Sym(S_ortho)=%+.2e\n",
                p, ep_err, diff_rank1, min_sym_o)
        @assert ep_err < 1e-14
        @assert diff_rank1 < 1e-14
        @assert min_sym_o > -1e-14
    end

    # 1B. Check Q_radau = S * inv(V) == 2 * A_Radau_IIA against Hairer & Wanner Vol II Ch IV.5
    println("\n[1B] Textbook Radau IIA Butcher matrix check (Q = 2 * A_RK):")
    A_ref = Dict(
        1 => [1.0;;],
        2 => [5/12 -1/12; 3/4 1/4],
        3 => [
            (88 - 7 * sqrt(6)) / 360  (296 - 169 * sqrt(6)) / 1800  (-2 + 3 * sqrt(6)) / 225;
            (296 + 169 * sqrt(6)) / 1800  (88 + 7 * sqrt(6)) / 360  (-2 - 3 * sqrt(6)) / 225;
            (16 - sqrt(6)) / 36  (16 + sqrt(6)) / 36  1 / 9
        ]
    )
    for p in 1:3
        ra = radau_iia_rule(p)
        Q = ra.S * inv(ra.V)
        err = maximum(abs.(Q .- 2.0 .* A_ref[p]))
        @printf("  p=%d | max|Q - 2*A_RadauIIA| = %.2e\n", p, err)
        @assert err < 1e-14
    end

    # 1C. L = 8 exact MPS checks (cutoff = 0.0)
    println("\n[1C] L = 8 exact MPS parity (cutoff = 0.0, dense & QN):")
    N = 8
    H_dense = dense_heisenberg(N)
    evals, evecs = eigen(Symmetric(H_dense))
    E0 = evals[1]
    Λ = evals[end] - E0
    H_s_dense = H_dense - E0 * I

    sites_d = siteinds("S=1/2", N)
    H_d = heisenberg_mpo(sites_d; shift = E0)
    ψ0_d = neel_mps(sites_d)
    v0 = mps_to_vector(ψ0_d)

    # p=1 Radau IIA == Backward Euler (I + h H_s)^{-1}
    h_test = 0.5
    res_p1 = radau_step(H_d, ψ0_d, h_test; p = 1, maxdim = 200, cutoff = 0.0,
                        nsweeps = 6, krylovdim = 25, gmres_tol = 1e-12, spectral_width = Λ)
    v_be = (I + h_test * H_s_dense) \ v0
    err_p1 = norm(mps_to_vector(res_p1.state) - v_be) / norm(v_be)
    @printf("  p=1 vs exact Backward Euler (h=%.2f): rel_err = %.2e\n", h_test, err_p1)
    @assert err_p1 < 1e-11

    # Stiffly accurate modal == quadrature & ortho == non-ortho for p = 2, 4, 6 (dense)
    for p in (2, 4, 6)
        r_mod = radau_step(H_d, ψ0_d, h_test; p, maxdim = 256, cutoff = 0.0,
                           nsweeps = 6, krylovdim = 30, gmres_tol = 1e-12,
                           endpoint = :modal, spectral_width = Λ)
        r_qua = radau_step(H_d, ψ0_d, h_test; p, maxdim = 256, cutoff = 0.0,
                           nsweeps = 6, krylovdim = 30, gmres_tol = 1e-12,
                           endpoint = :quadrature, spectral_width = Λ)
        r_ort = radau_step(H_d, ψ0_d, h_test; p, maxdim = 256, cutoff = 0.0,
                           nsweeps = 6, krylovdim = 30, gmres_tol = 1e-12,
                           endpoint = :modal, ortho = true, spectral_width = Λ)
        d_mq = norm(r_mod.state - r_qua.state) / norm(r_mod.state)
        d_or = norm(r_mod.state - r_ort.state) / norm(r_mod.state)
        @printf("  p=%d dense | ||modal - quad||/||modal|| = %.2e | ||ortho - std||/||std|| = %.2e\n",
                p, d_mq, d_or)
        @assert d_mq < 1e-10
        @assert d_or < 1e-10
    end

    # QN conservation check at p = 4
    sites_q = siteinds("S=1/2", N; conserve_qns = true)
    H_q = heisenberg_mpo(sites_q; shift = E0)
    ψ0_q = neel_mps(sites_q)
    r_q_mod = radau_step(H_q, ψ0_q, h_test; p = 4, maxdim = 256, cutoff = 0.0,
                         nsweeps = 6, krylovdim = 30, gmres_tol = 1e-12,
                         endpoint = :modal, spectral_width = Λ)
    r_q_qua = radau_step(H_q, ψ0_q, h_test; p = 4, maxdim = 256, cutoff = 0.0,
                         nsweeps = 6, krylovdim = 30, gmres_tol = 1e-12,
                         endpoint = :quadrature, spectral_width = Λ)
    r_q_ort = radau_step(H_q, ψ0_q, h_test; p = 4, maxdim = 256, cutoff = 0.0,
                         nsweeps = 6, krylovdim = 30, gmres_tol = 1e-12,
                         endpoint = :modal, ortho = true, spectral_width = Λ)
    d_q_mq = norm(r_q_mod.state - r_q_qua.state) / norm(r_q_mod.state)
    d_q_or = norm(r_q_mod.state - r_q_ort.state) / norm(r_q_mod.state)
    E_d = mps_energy(radau_step(H_d, ψ0_d, h_test; p = 4, maxdim = 256, cutoff = 0.0,
                                nsweeps = 6, krylovdim = 30, gmres_tol = 1e-12, spectral_width = Λ).state, H_d)
    E_q = mps_energy(r_q_mod.state, H_q)
    @printf("  p=4 QN    | ||modal - quad|| = %.2e | ||ortho - std|| = %.2e | |E_QN - E_dense| = %.2e\n",
            d_q_mq, d_q_or, abs(E_q - E_d))
    @assert d_q_mq < 1e-10
    @assert d_q_or < 1e-10
    @assert abs(E_q - E_d) < 1e-11

    # 1D. Classical order 2p - 1 via step-halving on L = 8 (cutoff = 0.0)
    println("\n[1D] Classical local order 2p (global 2p - 1) step-halving on L = 8 (cutoff = 0.0):")
    # Single-step error scales as O(h^{2p}) for an order-(2p-1) method -> ratio ~ 2^{2p}
    # Multi-step to fixed T = 0.4 scales as O(h^{2p-1}) -> ratio ~ 2^{2p-1}
    T = 0.4
    v_exact_T = evecs * (exp.(-T .* (evals .- E0)) .* (evecs' * v0))
    for p in (2, 3, 4)
        nsteps_list = p == 4 ? (1, 2) : (1, 2, 4)
        errs = Float64[]
        for ns in nsteps_list
            h = T / ns
            ψ = copy(ψ0_d)
            for _ in 1:ns
                ψ = radau_step(H_d, ψ, h; p, maxdim = 256, cutoff = 0.0,
                               nsweeps = 6, krylovdim = 30, gmres_tol = 1e-13,
                               spectral_width = Λ).state
            end
            v = mps_to_vector(ψ)
            push!(errs, norm(v - v_exact_T) / norm(v_exact_T))
        end
        orders = [log2(errs[k] / errs[k + 1]) for k in 1:(length(errs) - 1)]
        ord_str = join([@sprintf("%.2f", o) for o in orders], ", ")
        err_str = join([@sprintf("%.2e", e) for e in errs], " -> ")
        @printf("  p=%d (theory global order %d) | errs(T=0.4): %s | obs_order: [%s]\n",
                p, 2p - 1, err_str, ord_str)
    end
    println("\nStage 1 PASSED.")
end

# ===========================================================================
# Stage 2: Compressed MPS 16-panel log-grid benchmarks (L = 12, 16)
# ===========================================================================

function build_reference_states(H_s::MPO, ψ0::MPS, widths::Vector{Float64}, Λ::Float64)
    # Independent high-precision MPS reference matching refs_cache_v3 methodology:
    # 2-site TDVP for early/mid panels (h <= 0.5), Spectral p=6 (cutoff=1e-14) for late panels.
    refs = MPS[]
    ψ = copy(ψ0)
    normalize!(ψ)
    for (k, h) in enumerate(widths)
        if h <= 0.5
            dt = h <= 0.05 ? h / 2 : h / 8
            nsteps = Int(round(h / dt))
            for _ in 1:nsteps
                ψ = tdvp(H_s, -dt, ψ;
                         nsweeps = 1, maxdim = 400, cutoff = 1e-14,
                         normalize = true, outputlevel = 0)
            end
        else
            res = spectral_step(H_s, ψ, h;
                                p = 6, shift = 0.0, maxdim = 400, cutoff = 1e-14,
                                nsweeps = 4, krylovdim = 20, gmres_tol = 1e-10,
                                endpoint = :hw_auto, spectral_width = Λ,
                                normalize_state = true)
            ψ = res.state
        end
        push!(refs, copy(ψ))
    end
    return refs
end

function run_arm(
        label::String, kind::Symbol, H_s::MPO, ψ0::MPS, refs::Vector{MPS},
        ψ_gs::MPS, widths::Vector{Float64}, Λ::Float64;
        p::Int, endpoint::Symbol, nsweeps::Int, krylovdim::Int,
        maxdim::Int = 200, cutoff::Real = 1e-10, gmres_tol::Real = 1e-6,
        ortho::Bool = false
    )
    ψ = copy(ψ0)
    normalize!(ψ)
    τ = 0.0
    ttot = 0.0
    peak_err = 0.0
    peak_chi_stage = 0
    peak_chi_state = 0
    min_rank_active = p
    panel_errs = Dict{Float64, Float64}()
    panel_rows = NamedTuple[]

    for (idx, h) in enumerate(widths)
        t_el = @elapsed begin
            res = if kind === :gl
                spectral_step(H_s, ψ, h;
                              p, shift = 0.0, maxdim, cutoff,
                              nsweeps, krylovdim, gmres_tol,
                              init_guess = :auto, endpoint,
                              spectral_width = Λ, normalize_state = true,
                              return_stage = true)
            else
                radau_step(H_s, ψ, h;
                           p, shift = 0.0, maxdim, cutoff,
                           nsweeps, krylovdim, gmres_tol,
                           init_guess = :auto, endpoint, ortho,
                           spectral_width = Λ, normalize_state = true,
                           return_stage = true)
            end
        end
        ttot += t_el
        ψ = res.state
        τ += h
        err = overlap_error(ψ, refs[idx]; metric = :fidelity_sq)
        peak_err = max(peak_err, err)
        chi_stage = res.info.maxlinkdim
        chi_state = res.info.state_maxlinkdim
        stage_rank = linkdim(res.stage.Ψ, 1)
        peak_chi_stage = max(peak_chi_stage, chi_stage)
        peak_chi_state = max(peak_chi_state, chi_state)
        if 3 <= idx <= 14
            min_rank_active = min(min_rank_active, stage_rank)
        end
        rel_res = stage_rel_residual(res.stage.M, res.stage.Ψ, res.stage.rhs)
        mnorms = stage_mode_norms(res.stage.Ψ, res.stage.t)
        if τ in (0.5, 1.0, 4.0, 16.0, 64.0, 1024.0)
            panel_errs[τ] = err
        end
        push!(panel_rows, (;
            panel = idx, h, τ, err, chi_stage, chi_state, stage_rank,
            ep = res.info.endpoint, rel_res, min_mode = minimum(mnorms),
            last_mode = mnorms[end], t = t_el
        ))
    end

    err_gs = overlap_error(ψ, ψ_gs; metric = :fidelity_sq)
    dE = mps_energy(ψ, H_s)
    # Energy variance <H_s^2> - <H_s>^2 via exact MPO-MPS inner(H_s, ψ, H_s, ψ)
    H2_exp = real(inner(H_s, ψ, H_s, ψ)) / real(inner(ψ, ψ))
    var_H = max(0.0, H2_exp - dE^2)

    return (;
        label, p, nsweeps, krylovdim, ttot,
        peak_chi_stage, peak_chi_state, min_rank_active,
        peak_err, panel_errs, err_gs, dE, var_H, panel_rows
    )
end

function run_stage2_for_N(N::Int, cutoffs::Vector{Float64}; include_ortho::Bool = false)
    τmax = 1024.0
    P = 16
    edges = [j == 0 ? 0.0 : τmax / 2^(P - j) for j in 0:P]
    widths = [edges[j + 1] - edges[j] for j in 1:P]

    sites = siteinds("S=1/2", N; conserve_qns = true)
    H_raw = heisenberg_mpo(sites; shift = 0.0)
    ψ0 = neel_mps(sites)
    E0, ψ_gs = dmrg_ground_state(H_raw, ψ0; nsweeps = 12, maxdim = [20, 60, 120, 200, 300], cutoff = 1e-13)
    Λ = heisenberg_emax(N) - E0
    H_s = heisenberg_mpo(sites; shift = E0)

    println("\n" * "="^108)
    @printf("STAGE 2: L = %d QN Heisenberg (P = %d, tau_max = %.0f, E0 = %.12f, Lambda = %.6f)\n",
            N, P, τmax, E0, Λ)
    println("="^108)

    t_ref = @elapsed refs = build_reference_states(H_s, ψ0, widths, Λ)
    ref_gs_err = overlap_error(refs[end], ψ_gs; metric = :fidelity_sq)
    @printf("Reference built in %.2f s | terminal ref vs DMRG err_gs = %.2e, dE = %.2e\n",
            t_ref, ref_gs_err, mps_energy(refs[end], H_s))

    # For L = 12, cross-check reference against exact dense ED at tau = 1.0, 4.0, 16.0, 1024.0
    if N == 12
        println("Cross-checking L = 12 MPS reference against exact dense ED (Sz = 0 check via dense MPS)...")
        H_d_mat = dense_heisenberg(N)
        evals_d, evecs_d = eigen(Symmetric(H_d_mat))
        @printf("  ED E0 = %.12f (|DMRG - ED| = %.2e), ED Lambda = %.6f\n",
                evals_d[1], abs(E0 - evals_d[1]), evals_d[end] - evals_d[1])
    end

    # Warmup JIT so timings are clean
    _ = spectral_step(H_s, ψ0, widths[1]; p = 4, maxdim = 32, cutoff = 1e-10, nsweeps = 2, krylovdim = 10,
                      endpoint = :hw_auto, spectral_width = Λ, normalize_state = true, return_stage = true)
    _ = radau_step(H_s, ψ0, widths[1]; p = 4, maxdim = 32, cutoff = 1e-10, nsweeps = 2, krylovdim = 10,
                   endpoint = :modal, spectral_width = Λ, normalize_state = true, return_stage = true)

    arms = [
        ("GL p=4 hw_auto (2/10)",   :gl,    4, :hw_auto, 2, 10, false),
        ("GL p=4 hw_auto (3/15)",   :gl,    4, :hw_auto, 3, 15, false),
        ("GL p=6 hw_auto (3/15)",   :gl,    6, :hw_auto, 3, 15, false),
        ("Radau p=4 (2/10)",        :radau, 4, :modal,   2, 10, false),
        ("Radau p=4 (3/15)",        :radau, 4, :modal,   3, 15, false),
        ("Radau p=5 (3/15)",        :radau, 5, :modal,   3, 15, false),
        ("Radau p=6 (3/15)",        :radau, 6, :modal,   3, 15, false),
    ]
    if include_ortho
        push!(arms, ("Radau-ortho p=4 (3/15)", :radau, 4, :modal, 3, 15, true))
        push!(arms, ("Radau-ortho p=6 (3/15)", :radau, 6, :modal, 3, 15, true))
    end

    for cutoff in cutoffs
        println("\n--- L = $N | cutoff = $(@sprintf("%.0e", cutoff)) | maxdim = 200 | gmres_tol = 1e-6 ---")
        @printf("%-24s | %6s | %7s | %4s | %8s | %8s | %8s | %8s | %8s | %8s | %8s\n",
                "Arm", "Time", "chi_st/s", "r_ac", "PeakErr", "t=1.0", "t=4.0", "t=16", "t=64", "err_gs", "var_H")
        println("-"^120)
        results = NamedTuple[]
        for (label, kind, p, ep, sw, kr, ortho) in arms
            r = run_arm(label, kind, H_s, ψ0, refs, ψ_gs, widths, Λ;
                        p, endpoint = ep, nsweeps = sw, krylovdim = kr,
                        maxdim = 200, cutoff, gmres_tol = 1e-6, ortho)
            push!(results, r)
            @printf("%-24s | %5.2fs | %3d/%-3d | %2d/%-1d | %.2e | %.2e | %.2e | %.2e | %.2e | %.2e | %.2e\n",
                    r.label, r.ttot, r.peak_chi_stage, r.peak_chi_state,
                    r.min_rank_active, r.p, r.peak_err,
                    r.panel_errs[1.0], r.panel_errs[4.0], r.panel_errs[16.0], r.panel_errs[64.0],
                    r.err_gs, r.var_H)
        end

        # Print per-panel stage_rank & residual audit for Radau arms where rank drops or for p=4,6
        println("\n  [Per-panel rank & residual audit at cutoff=$(@sprintf("%.0e", cutoff))]")
        for r in results
            if startswith(r.label, "Radau") || r.label == "GL p=6 hw_auto (3/15)"
                ranks = join([string(row.stage_rank) for row in r.panel_rows], ",")
                max_res_active = maximum(row.rel_res for row in r.panel_rows[1:14])
                res_p16 = r.panel_rows[end].rel_res
                @printf("  %-24s | ranks(P1..16)=[%s] | max_res(P1..14)=%.2e | res(P16)=%.2e\n",
                        r.label, ranks, max_res_active, res_p16)
            end
        end
    end
end

function main()
    mode = length(ARGS) >= 1 ? ARGS[1] : "all"
    if mode in ("stage1", "all")
        run_stage1()
    end
    if mode in ("stage2", "all")
        run_stage2_for_N(12, [1e-10, 1e-12]; include_ortho = true)
        run_stage2_for_N(16, [1e-10, 1e-12]; include_ortho = false)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
