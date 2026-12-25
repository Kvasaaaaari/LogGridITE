#!/usr/bin/env julia
#
# Late-panel inner-solver probe for Anderson METTS (pre-M7 cost audit, item 2).
#
# Question: on the N_B = 29, β = 128 Dense-X trapezoid trajectories, do the late
# panels (Δτ up to 5.76, c Λ ≫ 1) saturate the production local GMRES budget
# (`krylovdim = 10`, `gmres_maxiter = 1`, `nsweeps = 1`) without notice, and does
# that saturation explain the 2.69× β = 32 → 128 Dense-X step slowdown
# (docs/metts_runs.md §2)?
#
# Method: take the post-collapse X state that `probe_x_maxdim` would use for this
# task (checkpoint + QN-Z parent step at `cfg.maxdim`, same helpers), then replay
# the production Dense-X trapezoid evolution substep by substep, calling
# `trapezoid_step(...; diagnostics = true)` with exactly the arguments of
# `_trapezoid_substep` on the dense path (dense: no QN post-step guard).
# `diagnostics = true` leaves the numerics bitwise unchanged (test/runtests.jl,
# "Solver diagnostics (R-26)"), so the krylovdim = cfg.krylovdim, nsweeps =
# cfg.nsweeps arm is the production trajectory.  Extra arms (ITE_PROBE_KDS,
# ITE_PROBE_NSWEEPS) rerun the same X state with larger budgets.
#
# Output (in <outdir>):
#   solver_diag_<prefix>_substeps.csv : one row per substep and arm
#   solver_diag_<prefix>_runs.csv     : one row per arm (wall, energy, D, infidelity
#                                       vs the largest-budget arm)
#
# Cluster only (N_B = 29, maxdim = 200 is beyond the local L <= 16 rule):
#   OUT="$SCRATCH/imaginary_time_evo/runs/anderson-metts-two-branch-fermion-trapezoid-nb29-u8-b128-solver-diag" \
#   ITE_STAGE=probe_solver_diag ITE_U=8 ITE_BETA=128 ITE_MAXDIM=200 ITE_REUSE_DMRG_CACHE=1 \
#   ITE_DMRG_CACHE_PATH=".../dmrg_cache_two_branch_fermion_NB29_U8.jls" \
#   ITE_PROBE_CKPT_DIR=".../checkpoints" ITE_PROBE_KDS=10,20,40 ITE_PROBE_NSWEEPS=1,2 \
#   [ITE_PROBE_MAXITERS=1,2] \
#   sbatch --partition=cluster --array=1-2 --cpus-per-task=1 --mem=8G --time=06:00:00 \
#   --job-name=aim-sdiag-U8-b128 hpc/anderson_metts.sbatch
#
# A local smoke run (small bath, no checkpoint) is possible with
#   ITE_NB=3 ITE_BETA=8 ITE_PROBE_FRESH_X=1 julia --project=. ref/probe_solver_diag.jl <outdir>

using ImaginaryTimeEvo
using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf, @sprintf
using Random
using Serialization

include(joinpath(@__DIR__, "..", "scripts", "run_anderson_metts.jl"))

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(parse(Int, get(ENV, "ITE_BLAS_THREADS", "1")))
    ITensors.NDTensors.Strided.disable_threads()
    ITensors.disable_threaded_blocksparse()
end

_parse_int_list(s) = [parse(Int, strip(x)) for x in split(s, ',') if !isempty(strip(x))]

function _load_bundle(cfg, bath)
    cache_path = _resolve_dmrg_cache_path(cfg, bath.N_B)
    if isfile(cache_path)
        cache = open(deserialize, cache_path)
        cache.geometry === cfg.geometry || error("DMRG cache geometry mismatch")
        cache.N_B == bath.N_B || error("DMRG cache N_B mismatch")
        isapprox(cache.U, cfg.U; atol = 1e-12) || error("DMRG cache U mismatch")
        return build_anderson_metts_problem(bath.eps, bath.V, cfg.U;
            geometry = cfg.geometry, hybrid_qn = cfg.hybrid_qn, E0 = cache.E0, ψ_gs = cache.ψ_gs)
    end
    cfg.reuse_dmrg_cache && error("ITE_REUSE_DMRG_CACHE=1 but DMRG cache not found: $cache_path")
    return build_anderson_metts_problem(bath.eps, bath.V, cfg.U;
        geometry = cfg.geometry, hybrid_qn = cfg.hybrid_qn, dmrg_nsweeps = cfg.dmrg_nsweeps,
        dmrg_maxdim = [20, 60, 120, 200, cfg.maxdim], dmrg_cutoff = cfg.dmrg_cutoff,
        compute_variance = false, outputlevel = 0)
end

# Fresh X state for local smoke runs only: Z-basis product state, one QN-Z
# evolution, then an X collapse (no checkpoint provenance).
function _fresh_x_state(bundle, cfg)
    rng = MersenneTwister(cfg.base_seed + cfg.chain_id)
    sites_z = isnothing(bundle.prob.sites_qn) ? bundle.prob.sites_dense : bundle.prob.sites_qn
    L = length(sites_z)
    ϕ_z = product_mps_from_sample(sites_z, [isodd(j) ? 1 : 2 for j in 1:L])
    ev = evolve_metts(bundle.prob, ϕ_z, cfg.β, _make_propagator(cfg))
    col = collapse_metts!(rng, ev.state, bundle.prob, AlternatingXZBasis(), 1)
    return (; ϕ_x = col.state, provenance = "fresh_local_smoke", seed_label = "fresh")
end

"""
Replay the dense-path trapezoid METTS evolution of `ϕ` over `β/2` with
`trapezoid_step(...; diagnostics = true)`, mirroring `_trapezoid_substep`
(use_qn = false: δs = clamp(E_before, 0, η/c), check_hpd_shift = true).
"""
function replay_dense_trapezoid(prob, ϕ, β, prop; io = nothing, arm = "")
    hasqns(ϕ) && error("replay_dense_trapezoid expects a dense (X-basis) state")
    H = prob.H_dense
    grid = panel_grid_by_tau1(β / 2.0; tau1 = prop.tau1, n = prop.n, min_last_ratio = prop.min_last_ratio)
    ψ = copy(ϕ)
    normalize!(ψ)
    Λ = prob.spectral_width
    wall = 0.0
    tot = (; nmatvec = Ref(0), numops = Ref(0), nloc = Ref(0), nceil = Ref(0.0), mK_max = Ref(0))
    gres_max = 0.0
    for (panel_idx, rng_p) in enumerate(grid.panel_ranges)
        for (sub, k) in enumerate(rng_p)
            dt = grid.dts[k]
            c = dt / 2.0
            δs = 0.0
            check_hpd = false
            if prop.dynamic_shift
                E_before = real(inner(ψ', H, ψ))
                δs = clamp(E_before, 0.0, prop.safe_shift_eta / c)
                check_hpd = true
            end
            t0 = time_ns()
            res = trapezoid_step(
                H, ψ, dt;
                shift = δs, maxdim = prop.maxdim, cutoff = prop.cutoff, nsweeps = prop.nsweeps,
                krylovdim = prop.krylovdim, gmres_maxiter = prop.gmres_maxiter,
                gmres_tol = prop.gmres_tol, alg = prop.alg, init_guess = prop.init_guess,
                spectral_width = Λ, normalize_state = true, check_hpd_shift = check_hpd,
                diagnostics = true,
            )
            d = res.info.diag
            w = (time_ns() - t0) / 1e9 - d.t_residual
            wall += w
            ψ = res.state
            S = d.summary
            tot.nmatvec[] += S.nmatvec
            tot.numops[] += S.numops
            tot.nloc[] += S.n_local
            tot.nceil[] += S.frac_at_ceiling * S.n_local
            tot.mK_max[] = max(tot.mK_max[], S.mK_max)
            gres_max = max(gres_max, d.global_rel_residual)
            if !isnothing(io)
                @printf(io, "%s,%d,%d,%.10e,%.6e,%.6e,%.6e,%d,%d,%d,%.4f,%.4f,%.4f,%.3e,%.3e,%.3e,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
                    arm, panel_idx, sub, grid.edges[panel_idx] + sub * dt, dt, c * Λ, δs,
                    S.n_local, S.nmatvec, S.mK_max, S.mK_mean, S.frac_at_ceiling,
                    S.final_sweep_frac_at_ceiling, S.max_rel_local_res,
                    S.final_sweep_max_rel_local_res, d.global_rel_residual, maxlinkdim(ψ),
                    w, d.t_rhs, S.t_env, S.t_matvec, S.t_gmres_other, S.t_factor, S.numops)
                flush(io)
            end
        end
    end
    return (; state = ψ, wall, nmatvec = tot.nmatvec[], numops = tot.numops[], n_local = tot.nloc[],
        frac_ceiling = tot.nloc[] > 0 ? tot.nceil[] / tot.nloc[] : 0.0,
        mK_max = tot.mK_max[], gres_max, E = real(inner(ψ', H, ψ)))
end

function main_probe()
    cfg = _parse_config(ARGS)
    cfg.stepper === :trapezoid || error("probe_solver_diag supports ITE_STEPPER=trapezoid only")
    kds = _parse_int_list(get(ENV, "ITE_PROBE_KDS", "10,20,40"))
    nsws = _parse_int_list(get(ENV, "ITE_PROBE_NSWEEPS", string(cfg.nsweeps)))
    mis = _parse_int_list(get(ENV, "ITE_PROBE_MAXITERS", "1"))
    fresh = lowercase(strip(get(ENV, "ITE_PROBE_FRESH_X", "0"))) in ("1", "true", "yes")
    mkpath(cfg.outdir)
    bath = _load_bath_from_cfg(cfg)
    bundle = _load_bundle(cfg, bath)
    init = fresh ? _fresh_x_state(bundle, cfg) : _prepare_post_x_state(bundle, cfg, cfg.chain_id)
    ϕ_x = init.ϕ_x
    prop0 = _make_propagator(cfg)
    @printf("probe_solver_diag | task=%d N_B=%d U=%.4g β=%.4g n=%d maxdim=%d cutoff=%.1e kd=%d maxiter=%d nsweeps=%d tol=%.1e | Λ=%.6f | provenance=%s | init_chi=%d | kds=%s maxiters=%s nsweeps=%s\n",
        cfg.chain_id, bath.N_B, cfg.U, cfg.β, cfg.n_sub, cfg.maxdim, cfg.cutoff, prop0.krylovdim,
        prop0.gmres_maxiter, prop0.nsweeps, prop0.gmres_tol, bundle.prob.spectral_width,
        init.provenance, maxlinkdim(ϕ_x), join(kds, ","), join(mis, ","), join(nsws, ","))

    # JIT warm-up on a short horizon (excluded from recorded walltimes)
    t_jit = @elapsed replay_dense_trapezoid(bundle.prob, ϕ_x, min(cfg.β, 0.5), prop0)
    GC.gc()
    @printf("JIT warm-up %.2f s (excluded)\n", t_jit)

    prefix = @sprintf("U%s_b%s_task%d", _fmt_slug(cfg.U), _fmt_slug(cfg.β), cfg.chain_id)
    sub_csv = joinpath(cfg.outdir, "solver_diag_$(prefix)_substeps.csv")
    run_csv = joinpath(cfg.outdir, "solver_diag_$(prefix)_runs.csv")
    io = open(sub_csv, "w")
    println(io, "arm,panel,substep,tau,dt,c_Lambda,shift,n_local,nmatvec,mK_max,mK_mean,frac_ceiling,final_sweep_frac_ceiling,max_rel_local_res,final_sweep_max_rel_local_res,global_rel_residual,chi,wall_s,t_rhs,t_env,t_matvec,t_gmres_other,t_factor,numops")
    # nmatvec: operator calls made; numops: KrylovKit's count (no restarts, no scalar-type
    # probe call; src/solver_diagnostics.jl)
    # first arm = production budget; the rest = ITE_PROBE_KDS x ITE_PROBE_MAXITERS x ITE_PROBE_NSWEEPS
    arms = [(prop0.krylovdim, prop0.gmres_maxiter, prop0.nsweeps)]
    for kd in kds, mi in mis, ns in nsws
        (kd, mi, ns) in arms || push!(arms, (kd, mi, ns))
    end
    results = []
    for (kd, mi, ns) in arms
        base = (; (f => getfield(prop0, f) for f in fieldnames(TrapezoidPropagator))...)
        prop = TrapezoidPropagator(; merge(base, (; krylovdim = kd, gmres_maxiter = mi, nsweeps = ns))...)
        arm = "kd$(kd)_mi$(mi)_ns$(ns)"
        r = replay_dense_trapezoid(bundle.prob, ϕ_x, cfg.β, prop; io, arm)
        D = measure_double_occupancy(r.state, bundle.meta)
        push!(results, (; arm, kd, mi, ns, r, D))
        @printf("%-10s wall=%.1f s nmatvec=%d n_local=%d frac_ceiling=%.3f mK_max=%d gres_max=%.2e E_rel=%.10e D=%.10e chi=%d\n",
            arm, r.wall, r.nmatvec, r.n_local, r.frac_ceiling, r.mK_max, r.gres_max, r.E,
            D, maxlinkdim(r.state))
        flush(stdout)
        GC.gc()
    end
    close(io)
    # reference arm = largest local budget (kd * maxiter, then kd, then nsweeps)
    ref = results[argmax([(x.kd * x.mi, x.kd, x.ns) for x in results])]
    open(run_csv, "w") do rio
        println(rio, "arm,krylovdim,gmres_maxiter,nsweeps,wall_s,nmatvec,n_local,frac_ceiling,mK_max,max_global_res,E_rel,double_occ,chi_end,infidelity_vs_ref,ref_arm,provenance,peak_rss_mib,numops")
        for x in results
            inf = _state_infidelity(x.r.state, ref.r.state)
            @printf(rio, "%s,%d,%d,%d,%.4f,%d,%d,%.6f,%d,%.3e,%.12e,%.12e,%d,%.6e,%s,%s,%.1f,%d\n",
                x.arm, x.kd, x.mi, x.ns, x.r.wall, x.r.nmatvec, x.r.n_local, x.r.frac_ceiling,
                x.r.mK_max, x.r.gres_max, x.r.E, x.D, maxlinkdim(x.r.state), inf, ref.arm,
                init.provenance, _peak_rss_mib(), x.r.numops)
        end
    end
    println("Saved $sub_csv")
    println("Saved $run_csv")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_probe()
end
