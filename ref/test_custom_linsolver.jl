#!/usr/bin/env julia
#
# Comprehensive Heisenberg-model verification of `ref/custom_linsolver.jl`
# against `ITensorMPS.linsolve` and `src/trapezoid.jl` (plus dense ED).
#
# Checks
#   1. Single trapezoid step, L = 10, Δτ = 0.1, dense      : custom vs prod vs dense
#   2. Single trapezoid step, L = 8,  Δτ = 0.1, QN         : custom vs prod
#   3. Stiff trapezoid steps, L = 12 (Δτ ∈ {0.1, 2, 16, 128}, dense & QN,
#      unshifted H with shift = E0 and pre-shifted H_s with spectral_width = Λ)
#   4. Panel-grid evolution (L = 10, τmax = 10, P = 4, n = 4) from both Néel
#      and SU(2)-singlet dimer product states (dense & QN) vs exact ED
#   5. Solver schedules & edge cases (nsweeps=2 saturated maxdim=16, vector
#      maxdim/cutoff schedules, nsite=1 polish, small/large RHS norms,
#      loose tol, multi-cycle maxiter=2)
#   6. Complex linear systems (complex (a0, a1) on real & complex b, dense & QN)
#   7. Spectral Gauss-Legendre stage MPO (L = 10, p = 4, h = 16, non-Hermitian
#      (L+1)-site MPO with "Stage" index, dense & QN, 2-site + 1-site polish)
#   8. gmres_solve unit checks (real/complex dense systems, zero RHS with
#      nonzero x0, happy breakdown & early-exit matvec counts)
#
# Usage:
#   julia --project=. ref/test_custom_linsolver.jl

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "custom_linsolver.jl"))
include(joinpath(@__DIR__, "..", "src", "trapezoid.jl"))
include(joinpath(@__DIR__, "..", "src", "spectral.jl"))
include(joinpath(@__DIR__, "..", "test", "mps_bench", "heisenberg_common.jl"))

using .CustomLinsolver
const Prod = Trapezoid
const Spec = Spectral

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

rel_diff(a::MPS, b::MPS) = norm(a - b) / max(norm(b), 1e-30)

function state_distance(a::MPS, b::MPS)
    na, nb = norm(a), norm(b)
    return norm(a / na - b / nb)
end

# SU(2)-singlet dimer product state (S_tot = 0, S^z = 0) on an even chain:
#   ∏_{k=1}^{L/2} (|↑↓⟩ - |↓↑⟩) / √2
# Built via exact two-site singlet projectors applied to the Néel state so
# the same helper works for both dense and QN-conserving site indices.
function dimer_mps(sites)
    L = length(sites)
    iseven(L) || throw(ArgumentError("dimer_mps requires even L"))
    gates = ITensor[]
    for k in 1:2:(L - 1)
        s1, s2 = sites[k], sites[k + 1]
        P_sing = 0.25 * op("Id", s1) * op("Id", s2) -
                 op("Sz", s1) * op("Sz", s2) -
                 0.5 * op("S+", s1) * op("S-", s2) -
                 0.5 * op("S-", s1) * op("S+", s2)
        push!(gates, sqrt(2.0) * P_sing)
    end
    ψ = apply(gates, neel_mps(sites); cutoff = 1e-15)
    normalize!(ψ)
    return ψ
end

function lib_linsolve(
        H, b, x0, a0, a1;
        nsweeps = 1, nsite = 2, maxdim = 64, mindim = 1, cutoff = 1e-10,
        krylovdim = 10, gmres_maxiter = 1, gmres_tol = 1e-12
    )
    return ITensorMPS.linsolve(
        H, b, copy(x0), a0, a1;
        nsweeps, nsite, maxdim, mindim, cutoff,
        updater_kwargs = (;
            krylovdim,
            maxiter = gmres_maxiter,
            tol = gmres_tol,
            verbosity = 0,
        )
    )
end

function dense_evolve_exact(Hd, v0, τ)
    F = eigen(Symmetric(Hd))
    v = F.vectors * (exp.(-τ .* F.values) .* (F.vectors' * v0))
    return v / norm(v)
end

# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

function main()
    println("="^86)
    println("CustomLinsolver vs ITensorMPS.linsolve & Trapezoid — Heisenberg Parity Suite")
    println("="^86)
    println("ITensors     = ", pkgversion(ITensors))
    println("ITensorMPS   = ", pkgversion(ITensorMPS))
    println("Julia        = ", VERSION)
    println()

    # ------------------------------------------------------------------
    # 1. Single trapezoid step, L = 10, dense (custom vs prod vs dense ED)
    # ------------------------------------------------------------------
    println("-"^86)
    println("1. Single trapezoid step, L = 10, Δτ = 0.1, dense")
    println("-"^86)
    L10 = 10
    Δτ = 0.1
    maxdim, cutoff, nsweeps, krylovdim = 64, 1e-10, 1, 10
    s10 = siteinds("S=1/2", L10)
    H10 = heisenberg_mpo(s10)
    ψ10 = neel_mps(s10)
    Hd10 = dense_heisenberg(L10)
    E0_10 = minimum(eigvals(Symmetric(Hd10)))
    c = Δτ / 2
    b10 = Prod.trapezoid_rhs(H10, ψ10, Δτ; shift = E0_10, maxdim, cutoff)
    xdense = ((1 - c * E0_10) * I + c * Hd10) \ Vector{Float64}(real.(mps_to_vector(b10)))
    xdense ./= norm(xdense)

    rc1 = CustomLinsolver.trapezoid_step(H10, ψ10, Δτ; shift = E0_10, maxdim, cutoff, nsweeps, krylovdim)
    rp1 = Prod.trapezoid_step(H10, ψ10, Δτ; shift = E0_10, maxdim, cutoff, nsweeps, krylovdim)
    for (name, res) in (("custom  ", rc1), ("linsolve", rp1))
        v = real.(mps_to_vector(res.state))
        v ./= norm(v)
        @printf(
            "  %s : dist vs dense = %.3e, E = %.12f, chi = %d\n",
            name, norm(v - xdense), mps_energy(res.state, H10), maxlinkdim(res.state)
        )
    end
    rd1 = rel_diff(rc1.state, rp1.state)
    ov1 = overlap_error(rc1.state, rp1.state)
    @printf("  custom vs prod: rel_diff = %.3e, overlap_err = %.3e\n\n", rd1, ov1)
    @assert rd1 < 1e-12 "Test 1 rel_diff too large: $rd1"

    # ------------------------------------------------------------------
    # 2. Single trapezoid step, L = 8, QN-conserving
    # ------------------------------------------------------------------
    println("-"^86)
    println("2. Single trapezoid step, L = 8, Δτ = 0.1, QN-conserving")
    println("-"^86)
    sq8 = siteinds("S=1/2", 8; conserve_qns = true)
    Hq8 = heisenberg_mpo(sq8)
    ψq8 = neel_mps(sq8)
    E0_8 = minimum(eigvals(Symmetric(dense_heisenberg(8))))
    rc2 = CustomLinsolver.trapezoid_step(Hq8, ψq8, 0.1; shift = E0_8, maxdim, cutoff, nsweeps, krylovdim)
    rp2 = Prod.trapezoid_step(Hq8, ψq8, 0.1; shift = E0_8, maxdim, cutoff, nsweeps, krylovdim)
    rd2 = rel_diff(rc2.state, rp2.state)
    @printf(
        "  custom vs prod: rel_diff = %.3e, overlap_err = %.3e, chi = %d / %d\n\n",
        rd2, overlap_error(rc2.state, rp2.state), maxlinkdim(rc2.state), maxlinkdim(rp2.state)
    )
    @assert rd2 < 1e-12 "Test 2 rel_diff too large: $rd2"

    # ------------------------------------------------------------------
    # 3. Stiff trapezoid steps, L = 12 (dense & QN; unshifted vs pre-shifted H_s)
    # ------------------------------------------------------------------
    println("-"^86)
    println("3. Stiff trapezoid steps, L = 12, Δτ ∈ {0.1, 2, 16, 128} (dense & QN; H & H_s)")
    println("-"^86)
    L12 = 12
    s12 = siteinds("S=1/2", L12)
    sq12 = siteinds("S=1/2", L12; conserve_qns = true)
    H12 = heisenberg_mpo(s12)
    Hq12 = heisenberg_mpo(sq12)
    E0_12, _ = dmrg_ground_state(H12, neel_mps(s12); nsweeps = 6, maxdim = [20, 40, 80], cutoff = 1e-12)
    Hs12 = heisenberg_mpo(s12; shift = E0_12)
    Hsq12 = heisenberg_mpo(sq12; shift = E0_12)
    Λ12 = heisenberg_emax(L12) - E0_12

    ψ12 = neel_mps(s12)
    ψq12 = neel_mps(sq12)
    for dτ in fill(0.25, 4)
        ψ12 = Prod.trapezoid_step(Hs12, ψ12, dτ; shift = 0.0, maxdim = 64, cutoff = 1e-10).state
        ψq12 = Prod.trapezoid_step(Hsq12, ψq12, dτ; shift = 0.0, maxdim = 64, cutoff = 1e-10).state
    end

    for (mode, H_m, ψ_m, sh, sw) in (
            ("dense unshifted", H12, ψ12, E0_12, nothing),
            ("dense pre-shift", Hs12, ψ12, 0.0, Λ12),
            ("QN    unshifted", Hq12, ψq12, E0_12, nothing),
            ("QN    pre-shift", Hsq12, ψq12, 0.0, Λ12),
        )
        for dτ in (0.1, 2.0, 16.0, 128.0)
            rc = CustomLinsolver.trapezoid_step(
                H_m, ψ_m, dτ; shift = sh, spectral_width = sw, maxdim = 32, cutoff = 1e-10, nsweeps = 1
            )
            rp = Prod.trapezoid_step(
                H_m, ψ_m, dτ; shift = sh, spectral_width = sw, maxdim = 32, cutoff = 1e-10, nsweeps = 1
            )
            rd = rel_diff(rc.state, rp.state)
            @printf("  %-15s Δτ=%5.1f: trap rel_diff = %.3e, norm_dist = %.3e\n", mode, dτ, rd, state_distance(rc.state, rp.state))
            @assert rd < 1e-10 "Test 3 ($mode, Δτ=$dτ) rel_diff = $rd"
            @assert state_distance(rc.state, rp.state) < 1e-11 "Test 3 ($mode, Δτ=$dτ) norm_dist too large"
        end
    end
    println()

    # ------------------------------------------------------------------
    # 4. Panel-grid evolution (L = 10, τmax = 10, P = 4, n = 4):
    #    Néel and SU(2)-singlet dimer product states (dense & QN) vs ED
    # ------------------------------------------------------------------
    println("-"^86)
    println("4. Panel-grid evolution, L = 10, τmax = 10, P = 4, n = 4 (Néel & Dimer)")
    println("-"^86)
    sq10 = siteinds("S=1/2", L10; conserve_qns = true)
    Hs10 = heisenberg_mpo(s10; shift = E0_10)
    Hsq10 = heisenberg_mpo(sq10; shift = E0_10)
    Λ10 = heisenberg_emax(L10) - E0_10
    dτs = panel_grid(10.0, 4, 4)

    for (init_name, sym_label, Hm, ψinit, cut, rd_tol) in (
            ("Neel ", "dense", Hs10,  neel_mps(s10),   1e-10, 1e-10),
            ("Neel ", "QN   ", Hsq10, neel_mps(sq10),  1e-10, 1e-10),
            ("Dimer", "QN   ", Hsq10, dimer_mps(sq10), 1e-10, 1e-10),
            # On dense sites (without SU(2) blocks), cutoff=1e-10 cuts inside
            # degenerate spin multiplets (~sqrt(cutoff) = 1e-5); cutoff=1e-14
            # avoids multiplet slicing and restores round-off parity.
            ("Dimer", "dense (1e-10)", Hs10, dimer_mps(s10), 1e-10, 5e-5),
            ("Dimer", "dense (1e-14)", Hs10, dimer_mps(s10), 1e-14, 1e-10),
        )
        is_dense = startswith(sym_label, "dense")
        v_exact = is_dense ? dense_evolve_exact(Hd10, real.(mps_to_vector(ψinit)), 10.0) : Float64[]
        ψc = copy(ψinit)
        ψp = copy(ψinit)
        for dτ in dτs
            ψc = CustomLinsolver.trapezoid_step(
                Hm, ψc, dτ; shift = 0.0, spectral_width = Λ10,
                maxdim = 64, cutoff = cut, normalize_state = true
            ).state
            ψp = Prod.trapezoid_step(
                Hm, ψp, dτ; shift = 0.0, spectral_width = Λ10,
                maxdim = 64, cutoff = cut, normalize_state = true
            ).state
        end
        rd = rel_diff(ψc, ψp)
        Ec = mps_energy(ψc, Hm) + E0_10
        Ep = mps_energy(ψp, Hm) + E0_10
        err_str = is_dense ?
            @sprintf("ov_err_vs_ED = %.3e", overlap_error(real.(mps_to_vector(ψc)), v_exact)) :
            "ov_err_vs_ED = (QN check)"
        @printf("  %s (%-13s): custom vs prod rel_diff = %.3e, |ΔE| = %.2e, E = %.10f, %s\n",
                init_name, sym_label, rd, abs(Ec - Ep), Ec, err_str)
        @assert rd < rd_tol "Test 4 ($init_name, $sym_label) rel_diff = $rd"
        @assert abs(Ec - Ep) < 1e-10 "Test 4 ($init_name, $sym_label) energy diff = $(abs(Ec - Ep))"
        if is_dense
            ov_ed = overlap_error(real.(mps_to_vector(ψc)), v_exact)
            @assert ov_ed < 5e-3 "Test 4 ED overlap error too large: $ov_ed"
        end
    end
    println()

    # ------------------------------------------------------------------
    # 5. Solver schedules & edge cases (L = 12 Heisenberg)
    # ------------------------------------------------------------------
    println("-"^86)
    println("5. Solver schedules & edge cases, L = 12")
    println("-"^86)
    a0, a1 = 1.0 - 8.0 * E0_12, 8.0
    cases = [
        ("nsweeps=2, maxdim=16 (sat.)",  H12,  ψ12,        ψ12,        2, 2, 16,       1e-10,           10, 1, 1e-12),
        ("schedule maxdim=[16,32]",      H12,  ψ12,        ψ12,        2, 2, [16, 32], [1e-8, 1e-10],   10, 1, 1e-12),
        ("QN schedule [16,32]",          Hq12, ψq12,       ψq12,       2, 2, [16, 32], [1e-8, 1e-10],   10, 1, 1e-12),
        ("nsite=1 polish (nsweeps=2)",   H12,  ψ12,        ψ12,        2, 1, 32,       1e-10,           10, 1, 1e-12),
        ("QN nsite=1 (nsweeps=2)",       Hq12, ψq12,       ψq12,       2, 1, 32,       1e-10,           10, 1, 1e-12),
        ("small ||b||=1e-6, tol=1e-8",   H12,  1e-6 * ψ12, 1e-6 * ψ12, 1, 2, 32,       1e-10,           10, 1, 1e-8),
        ("large ||b||=1e6,  tol=1e-8",   H12,  1e6 * ψ12,  1e6 * ψ12,  1, 2, 32,       1e-10,           10, 1, 1e-8),
        ("loose tol=1e-3 (tol_sweep1)",  H12,  ψ12,        ψ12,        1, 2, 32,       1e-10,           10, 1, 1e-3),
        ("multi-cycle maxiter=2, k=5",   H12,  ψ12,        ψ12,        1, 2, 32,       1e-10,            5, 2, 1e-12),
    ]
    for (label, Hm, bm, x0m, ns, nst, md, cut, kd, mi, tol) in cases
        xit = lib_linsolve(Hm, bm, x0m, a0, a1; nsweeps = ns, nsite = nst, maxdim = md, cutoff = cut,
                           krylovdim = kd, gmres_maxiter = mi, gmres_tol = tol)
        xcu, info = CustomLinsolver.linsolve_mps(
            Hm, bm, x0m, a0, a1; nsweeps = ns, nsite = nst, maxdim = md, cutoff = cut,
            krylovdim = kd, gmres_maxiter = mi, gmres_tol = tol
        )
        rd = rel_diff(xcu, xit)
        @assert isortho(xcu) && orthocenter(xcu) == 1 "Orthocenter not restored to 1"
        @assert tags(linkind(xcu, 1)) == tags(linkind(xit, 1)) "Link tags diverged"
        @printf("  %-28s: rel_diff = %.3e, norm_dist = %.3e, chi = %d/%d\n",
                label, rd, state_distance(xcu, xit), maxlinkdim(xcu), maxlinkdim(xit))
        rd_tol = tol <= 1e-12 ? 1e-11 : 1e-9
        @assert rd < rd_tol "Test 5 ($label) rel_diff = $rd"
    end
    println()

    # ------------------------------------------------------------------
    # 6. Complex linear systems (complex (a0, a1) on real & complex b)
    # ------------------------------------------------------------------
    println("-"^86)
    println("6. Complex linear systems, L = 12 (dense & QN; real & complex RHS)")
    println("-"^86)
    ca0, ca1 = 1.0 + 0.5im, 0.5 - 0.2im
    for (label, Hm, bm) in (
            ("dense real b",     H12,  ψ12),
            ("dense complex b",  H12,  (1.0 - 0.3im) * ψ12),
            ("QN real b",        Hq12, ψq12),
            ("QN complex b",     Hq12, (1.0 - 0.3im) * ψq12),
        )
        xit = lib_linsolve(Hm, bm, bm, ca0, ca1; nsweeps = 1, maxdim = 32, cutoff = 1e-10)
        xcu, _ = CustomLinsolver.linsolve_mps(Hm, bm, bm, ca0, ca1; nsweeps = 1, maxdim = 32, cutoff = 1e-10)
        rd = rel_diff(xcu, xit)
        @printf("  %-18s: rel_diff = %.3e, norm_dist = %.3e\n", label, rd, state_distance(xcu, xit))
        @assert rd < 1e-12 "Test 6 ($label) rel_diff = $rd"
    end
    println()

    # ------------------------------------------------------------------
    # 7. Spectral Gauss-Legendre stage MPO (L = 10, p = 4, h = 16, dense & QN)
    # ------------------------------------------------------------------
    println("-"^86)
    println("7. Spectral stage MPO (non-Hermitian, L+1 sites, p = 4, h = 16)")
    println("-"^86)
    for use_qns in (false, true)
        H_loc = use_qns ? Hsq10 : Hs10
        ψ_loc = use_qns ? neel_mps(sq10) : neel_mps(s10)
        for dτ in fill(0.25, 4)
            ψ_loc = Prod.trapezoid_step(H_loc, ψ_loc, dτ; shift = 0.0, maxdim = 64, cutoff = 1e-10).state
        end
        p = 4
        h = 16.0
        rule = Spec.spectral_rule(p)
        t = use_qns ? Index([QN() => p], "Stage"; dir = ITensors.Out) : Index(p, "Stage")
        A_st = Matrix{Float64}(I, p, p)
        B_st = (h / 2) * rule.S_leg
        M_spec = Spec.combined_mpo(H_loc, t, A_st, B_st)
        e1 = zeros(Float64, p); e1[1] = 1.0
        rhs_spec = Spec._stage_mps(t, ψ_loc, e1)

        # 2-site sweeps + 1-site polish (mirroring src/spectral.jl:_solve_stage_system)
        xit = lib_linsolve(M_spec, rhs_spec, rhs_spec, 0.0, 1.0; nsweeps = 2, nsite = 2, maxdim = 32, cutoff = 1e-10, krylovdim = 20)
        xit = lib_linsolve(M_spec, rhs_spec, xit,      0.0, 1.0; nsweeps = 1, nsite = 1, maxdim = 32, cutoff = 1e-10, krylovdim = 20)

        xcu, _ = CustomLinsolver.linsolve_mps(M_spec, rhs_spec, rhs_spec, 0.0, 1.0; nsweeps = 2, nsite = 2, maxdim = 32, cutoff = 1e-10, krylovdim = 20)
        xcu, _ = CustomLinsolver.linsolve_mps(M_spec, rhs_spec, xcu,      0.0, 1.0; nsweeps = 1, nsite = 1, maxdim = 32, cutoff = 1e-10, krylovdim = 20)

        rd = rel_diff(xcu, xit)
        @assert tags(linkind(xcu, 1)) == tags(linkind(xit, 1)) "Stage link tags diverged"
        @printf(
            "  spectral (use_qns=%-5s): rel_diff = %.3e, norm_dist = %.3e, chi = %d/%d, link1 = %s\n",
            string(use_qns), rd, state_distance(xcu, xit), maxlinkdim(xcu), maxlinkdim(xit),
            string(tags(linkind(xcu, 1)))
        )
        @assert rd < 1e-10 "Test 7 (use_qns=$use_qns) rel_diff = $rd"
    end
    println()

    # ------------------------------------------------------------------
    # 8. gmres_solve unit checks (real, complex, zero-RHS, happy breakdown)
    # ------------------------------------------------------------------
    println("-"^86)
    println("8. gmres_solve unit checks")
    println("-"^86)
    s2 = siteinds("S=1/2", 2)
    V = random_itensor(s2[1], s2[2]) * random_itensor(s2[1]', s2[2]')
    basis = [onehot(s2[1] => a) * onehot(s2[2] => b) for a in 1:2 for b in 1:2]

    # 8a. Real operator & RHS
    rhs_r = random_itensor(s2[1], s2[2])
    A_r = Θ -> Θ + 0.5 * mapprime(V * Θ, 1 => 0)
    Amat_r = [scalar(A_r(e) * f) for f in basis, e in basis]
    bvec_r = [scalar(rhs_r * f) for f in basis]
    xref_r = Amat_r \ bvec_r
    xg_r, gi_r = CustomLinsolver.gmres_solve(A_r, rhs_r; krylovdim = 10, maxiter = 1)
    err_r = norm([scalar(xg_r * f) for f in basis] - xref_r)
    @printf("  real 2-site   : res = %.2e, converged = %s, matvecs = %d, err = %.2e\n",
            gi_r.residual, gi_r.converged, gi_r.nmatvec, err_r)
    @assert gi_r.converged && err_r < 1e-13

    # 8b. Complex operator on real RHS (dynamic promotion)
    A_c = Θ -> (1.0 + 0.4im) * Θ + (0.5 - 0.2im) * mapprime(V * Θ, 1 => 0)
    Amat_c = [scalar(A_c(e) * f) for f in basis, e in basis]
    xref_c = Amat_c \ complex.(bvec_r)
    xg_c, gi_c = CustomLinsolver.gmres_solve(A_c, rhs_r; krylovdim = 10, maxiter = 1)
    err_c = norm([scalar(xg_c * f) for f in basis] - xref_c)
    @printf("  complex 2-site: res = %.2e, converged = %s, matvecs = %d, err = %.2e\n",
            gi_c.residual, gi_c.converged, gi_c.nmatvec, err_c)
    @assert gi_c.converged && err_c < 1e-13

    # 8c. Zero RHS with nonzero initial guess x0 (must solve A(x) = 0 -> x = 0)
    zero_rhs = ITensor(0.0, inds(rhs_r))
    xg_z, gi_z = CustomLinsolver.gmres_solve(A_r, zero_rhs; x0 = rhs_r, krylovdim = 10, maxiter = 1)
    @printf("  zero-RHS/x0!=0: abs_res = %.2e, converged = %s, ||x|| = %.2e\n",
            gi_z.abs_residual, gi_z.converged, norm(xg_z))
    @assert gi_z.converged && norm(xg_z) < 1e-12

    # 8d. Happy breakdown / early exit on diagonal operator (1 matvec + optional residual check)
    A_id = Θ -> 2.0 * Θ
    xg_d, gi_d = CustomLinsolver.gmres_solve(A_id, rhs_r; krylovdim = 10, maxiter = 1, recompute_residual = false)
    @printf("  early-exit 2*I: res = %.2e, converged = %s, matvecs = %d, ||x - b/2|| = %.2e\n",
            gi_d.residual, gi_d.converged, gi_d.nmatvec, norm(xg_d - 0.5 * rhs_r))
    @assert gi_d.converged && gi_d.nmatvec == 1 && norm(xg_d - 0.5 * rhs_r) < 1e-14

    println()
    println("ALL 8 HEISENBERG PARITY & UNIT TEST GROUPS PASSED.")
end

main()
