#!/usr/bin/env julia
#
# Production & reference-benchmark driver for the single-impurity Anderson
# model with METTS on logarithmic imaginary-time grids (Zima et al.,
# arXiv:2606.02930, Fig. 3 & Appendix D).
#
# Supports three cluster stages via `ITE_STAGE`:
#   1. `prep`:      Compute & atomically cache DMRG ground state (E0, D0, σ_H^2,
#                   ψ_gs) once, run a timing/RSS probe (TTFX-stripped), and
#                   optionally benchmark Two-Branch Fermion vs Combined Electron
#                   and Trapezoid vs Radau IIA on a matched trajectory.
#   2. `metts`:     Run (or resume) one independent single-core Markov chain
#                   identified by `SLURM_ARRAY_TASK_ID` / `ITE_CHAIN_ID`, with
#                   append-only per-chain CSV logging and atomic `.jls`
#                   mid-chain checkpointing.
#   3. `aggregate`: Pool all chain CSVs in `OUT`, compute inter-chain SE,
#                   Madras-Sokal τ_int, Gelman split-R̂, 1 - D(T)/D(0), peak-χ
#                   saturation rate, and single-METTS timing statistics.
#
# Usage:
#   ITE_STAGE=prep      julia --project=. test/fig/run_anderson_metts.jl [outdir]
#   ITE_STAGE=metts     julia --project=. test/fig/run_anderson_metts.jl [outdir]
#   ITE_STAGE=aggregate julia --project=. test/fig/run_anderson_metts.jl [outdir]

using ITensors
using ITensorMPS
using LinearAlgebra
using Printf: @printf, @sprintf
using Random
using Serialization
using Statistics

# Enforce strict single-core thread isolation for 1-core-per-chain throughput
BLAS.set_num_threads(parse(Int, get(ENV, "ITE_BLAS_THREADS", "1")))
ITensors.NDTensors.Strided.disable_threads()
ITensors.disable_threaded_blocksparse()

include(joinpath(@__DIR__, "..", "..", "src", "grids.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "trapezoid.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "spectral.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "mcmc_stats.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "metts.jl"))
include(joinpath(@__DIR__, "..", "mps_bench", "anderson_common.jl"))

using .Grids
using .Trapezoid
using .Spectral
using .MCMCStats
using .METTS

function _env_float(key::String, default::Float64)
    val = strip(get(ENV, key, ""))
    return isempty(val) ? default : parse(Float64, val)
end

function _env_int(key::String, default::Int)
    val = strip(get(ENV, key, ""))
    return isempty(val) ? default : parse(Int, val)
end

function _env_bool(key::String, default::Bool)
    val = lowercase(strip(get(ENV, key, "")))
    isempty(val) && return default
    return val in ("1", "true", "yes", "on")
end

function _parse_config(args)
    outdir = length(args) >= 1 ? args[1] : get(ENV, "OUT", "test/fig/data/anderson_metts")
    stage = Symbol(lowercase(strip(get(ENV, "ITE_STAGE", "prep"))))
    geometry = Symbol(lowercase(strip(get(ENV, "ITE_GEOMETRY", "two_branch_fermion"))))
    stepper = Symbol(lowercase(strip(get(ENV, "ITE_STEPPER", "trapezoid"))))
    basis_kind = Symbol(lowercase(strip(get(ENV, "ITE_BASIS", "alternating_xz"))))
    seed_mode = Symbol(lowercase(strip(get(ENV, "ITE_SEED_MODE", "mixed"))))

    U = _env_float("ITE_U", 8.0)
    β = _env_float("ITE_BETA", 32.0)
    tau1 = _env_float("ITE_TAU1", 0.01)
    n_sub = _env_int("ITE_N", 4)
    p_stage = _env_int("ITE_SPECTRAL_P", 3)
    maxdim = _env_int("ITE_MAXDIM", 200)
    cutoff = _env_float("ITE_CUTOFF", 1e-11)
    nsweeps = _env_int("ITE_NSWEEPS", stepper === :trapezoid ? 1 : 2)
    krylovdim = _env_int("ITE_KRYLOVDIM", 10)
    gmres_tol = _env_float("ITE_GMRES_TOL", 1e-6)
    hybrid_qn = _env_bool("ITE_HYBRID_QN", true)
    dynamic_shift = _env_bool("ITE_DYNAMIC_SHIFT", stepper === :trapezoid)
    qn_dynamic_shift = _env_bool("ITE_QN_DYNAMIC_SHIFT", true)
    qn_substeps = _env_int("ITE_QN_SUBSTEPS", 2)
    safe_eta = _env_float("ITE_SAFE_SHIFT_ETA", 0.6)
    window_e = _env_float("ITE_CORE_WINDOW", 0.1)
    outer_rot_p = _env_float("ITE_OUTER_ROT_PROB", 0.25)

    bath_path = strip(get(ENV, "ITE_BATH_PATH", ""))
    bath_nb = _env_int("ITE_NB", 29)

    n_steps = _env_int("ITE_STEPS_PER_CHAIN", 200)
    burn_in = _env_int("ITE_BURN_IN", 15)
    base_seed = _env_int("ITE_BASE_SEED", 20260601)
    chain_id = _env_int("ITE_CHAIN_ID", _env_int("SLURM_ARRAY_TASK_ID", 1))
    ckpt_every = _env_int("ITE_CHECKPOINT_EVERY", 20)
    flush_every = _env_int("ITE_FLUSH_EVERY", 1)

    probe_steps = _env_int("ITE_PREP_PROBE_STEPS", 5)
    prep_compare = _env_bool("ITE_PREP_COMPARE", false)
    compare_beta = _env_float("ITE_COMPARE_BETA", β)

    # Optional walltime soft ceiling (seconds); auto-computed from SLURM_JOB_END_TIME if available
    wall_limit_env = strip(get(ENV, "ITE_WALLTIME_LIMIT_S", ""))
    wall_margin = _env_float("ITE_WALLTIME_MARGIN_S", 600.0)
    walltime_limit_s = if !isempty(wall_limit_env)
        parse(Float64, wall_limit_env)
    elseif haskey(ENV, "SLURM_JOB_END_TIME")
        rem = parse(Float64, ENV["SLURM_JOB_END_TIME"]) - time() - wall_margin
        rem > 60.0 ? rem : nothing
    else
        nothing
    end

    return (;
        outdir, stage, geometry, stepper, basis_kind, seed_mode,
        U, β, tau1, n_sub, p_stage, maxdim, cutoff, nsweeps, krylovdim,
        gmres_tol, hybrid_qn, dynamic_shift, qn_dynamic_shift, qn_substeps,
        safe_eta, window_e, outer_rot_p,
        bath_path, bath_nb, n_steps, burn_in, base_seed, chain_id,
        ckpt_every, flush_every, probe_steps, prep_compare, compare_beta,
        walltime_limit_s,
    )
end

function _load_bath_from_cfg(cfg)
    if !isempty(cfg.bath_path)
        return load_anderson_bath(cfg.bath_path)
    elseif cfg.bath_nb == 29
        return load_anderson_bath()
    else
        return small_anderson_bath(cfg.bath_nb)
    end
end

function _make_propagator(cfg)
    if cfg.stepper === :trapezoid
        return TrapezoidPropagator(
            tau1 = cfg.tau1,
            n = cfg.n_sub,
            maxdim = cfg.maxdim,
            cutoff = cfg.cutoff,
            nsweeps = cfg.nsweeps,
            krylovdim = cfg.krylovdim,
            gmres_tol = cfg.gmres_tol,
            dynamic_shift = cfg.dynamic_shift,
            safe_shift_eta = cfg.safe_eta,
        )
    elseif cfg.stepper === :radau_iia || cfg.stepper === :gauss_legendre
        return SpectralPropagator(
            tau1 = cfg.tau1,
            p = cfg.p_stage,
            collocation = cfg.stepper,
            endpoint = cfg.stepper === :radau_iia ? :modal : :hw_auto,
            maxdim = cfg.maxdim,
            cutoff = cfg.cutoff,
            nsweeps = cfg.nsweeps,
            krylovdim = cfg.krylovdim,
            gmres_tol = cfg.gmres_tol,
            dynamic_shift = cfg.dynamic_shift,
            qn_dynamic_shift = cfg.qn_dynamic_shift,
            qn_substeps = cfg.qn_substeps,
            safe_shift_eta = cfg.safe_eta,
        )
    else
        throw(ArgumentError("unknown ITE_STEPPER = $(cfg.stepper) (use trapezoid, radau_iia, or gauss_legendre)"))
    end
end

function _make_basis(cfg, eps, meta)
    if cfg.basis_kind === :alternating_xz
        return AlternatingXZBasis()
    elseif cfg.basis_kind === :windowed_xz
        core = anderson_core_sites(eps, meta; energy_window = cfg.window_e)
        return WindowedXZBasis(core; outer_rot_prob = cfg.outer_rot_p)
    elseif cfg.basis_kind === :random_ortho
        return RandomOrthogonalBasis(; alternate_z = true)
    else
        throw(ArgumentError("unknown ITE_BASIS = $(cfg.basis_kind) (use alternating_xz, windowed_xz, or random_ortho)"))
    end
end

function _dmrg_cache_path(outdir::AbstractString, geometry::Symbol, U::Float64, N_B::Int)
    u_tag = replace(@sprintf("%.4g", U), "." => "p")
    return joinpath(outdir, "dmrg_cache_$(geometry)_NB$(N_B)_U$(u_tag).jls")
end

function _atomic_serialize(path::AbstractString, data)
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp.$(getpid())"
    open(tmp, "w") do io
        serialize(io, data)
    end
    mv(tmp, path; force = true)
    return nothing
end

function _peak_rss_mib()
    # Portable Linux/macOS RSS check (best-effort)
    try
        if isfile("/proc/self/status")
            for line in eachline("/proc/self/status")
                if startswith(line, "VmHWM:")
                    kb = parse(Float64, split(line)[2])
                    return kb / 1024.0
                end
            end
        end
    catch
    end
    return NaN
end

function run_stage_prep(cfg)
    mkpath(cfg.outdir)
    bath = _load_bath_from_cfg(cfg)
    cache_path = _dmrg_cache_path(cfg.outdir, cfg.geometry, cfg.U, bath.N_B)
    println("================================================================================")
    @printf(
        "STAGE prep | geometry=%s | N_B=%d | U=%.4g | β=%.4g | stepper=%s | maxdim=%d | cutoff=%.1e\n",
        string(cfg.geometry), bath.N_B, cfg.U, cfg.β, string(cfg.stepper), cfg.maxdim, cfg.cutoff
    )
    println("================================================================================")

    t_dmrg = @elapsed bundle = build_anderson_metts_problem(
        bath.eps, bath.V, cfg.U;
        geometry = cfg.geometry,
        hybrid_qn = cfg.hybrid_qn,
        dmrg_nsweeps = _env_int("ITE_DMRG_NSWEEPS", 14),
        dmrg_maxdim = [20, 60, 120, 200, max(200, cfg.maxdim)],
        dmrg_cutoff = _env_float("ITE_DMRG_CUTOFF", 1e-12),
        compute_variance = true,
        outputlevel = 1,
    )
    @printf(
        "DMRG complete in %.2fs: E0 = %.12f, D(0) = %.10e, var(H) = %.3e, chi_gs = %d, Lambda_bound = %.4f\n",
        t_dmrg, bundle.E0, bundle.D0, bundle.variance, maxlinkdim(bundle.ψ_gs), bundle.Lambda
    )
    _atomic_serialize(
        cache_path,
        (;
            E0 = bundle.E0,
            D0 = bundle.D0,
            variance = bundle.variance,
            Lambda = bundle.Lambda,
            chi_gs = maxlinkdim(bundle.ψ_gs),
            geometry = cfg.geometry,
            U = cfg.U,
            N_B = bath.N_B,
            eps = bath.eps,
            V = bath.V,
            ψ_gs = bundle.ψ_gs,
            t_dmrg,
        ),
    )
    println("Saved atomic DMRG cache: $cache_path")

    if cfg.probe_steps > 0
        prop = _make_propagator(cfg)
        basis = _make_basis(cfg, bath.eps, bundle.meta)
        rng = Xoshiro(cfg.base_seed)
        println("\n--- Running $(cfg.probe_steps)-step timing & RSS probe (β = $(cfg.β)) ---")
        res = run_metts_chain(
            bundle.prob, cfg.β, prop, basis;
            n_steps = cfg.probe_steps,
            rng,
            seed_mode = :cold_dmrg,
            ψ_gs = bundle.ψ_gs,
            verbose = true,
        )
        step_times = [r.evolve_s + r.collapse_s for r in res.records]
        # Strip first 2 steps (QN-Z and dense-X JIT TTFX) when enough probe steps exist
        n_warm = length(step_times) >= 4 ? 2 : (length(step_times) >= 2 ? 1 : 0)
        steady = step_times[(n_warm + 1):end]
        t_ttfx = n_warm > 0 ? sum(step_times[1:n_warm]) : step_times[1]
        t_min, t_med, t_max = minimum(steady), median(steady), maximum(steady)
        peak_state = maximum(r.peak_chi_state for r in res.records)
        peak_stage = maximum(r.peak_chi_stage for r in res.records)
        est_wall = 1.4 * (cfg.n_steps * t_med + t_ttfx)
        rss = _peak_rss_mib()
        @printf(
            "Probe summary: t_warmup(%d steps incl TTFX)=%.2fs | steady min/med/max = %.2f / %.2f / %.2f s | peak_chi=%d/%d | PeakRSS=%.1f MiB\n",
            max(1, n_warm), t_ttfx, t_min, t_med, t_max, peak_state, peak_stage, rss
        )
        @printf(
            "Recommended --time for %d steps/chain (1.4x margin): %.1f min (%.2f h)\n",
            cfg.n_steps, est_wall / 60.0, est_wall / 3600.0
        )
    end

    if cfg.prep_compare
        println("\n--- Running single-trajectory geometry & stepper comparison (β = $(cfg.compare_beta)) ---")
        cmp_csv = joinpath(cfg.outdir, @sprintf("compare_geometry_stepper_U%.4g_b%.4g.csv", cfg.U, cfg.compare_beta))
        rows = NamedTuple[]
        for geom in (:two_branch_fermion, :electron)
            b_cmp = geom === cfg.geometry ? bundle : build_anderson_metts_problem(
                bath.eps, bath.V, cfg.U;
                geometry = geom,
                hybrid_qn = true,
                dmrg_nsweeps = 12,
                dmrg_maxdim = [20, 60, 120, 200],
                dmrg_cutoff = 1e-12,
                compute_variance = false,
            )
            ϕ_cold = seed_initial_state(Xoshiro(cfg.base_seed + 1), b_cmp.prob; mode = :cold_dmrg, ψ_gs = b_cmp.ψ_gs).state
            ϕ_x = seed_initial_state(Xoshiro(cfg.base_seed + 2), b_cmp.prob; mode = :hot_x_random).state
            arms = [
                ("trapezoid_n4_sw1", TrapezoidPropagator(tau1 = cfg.tau1, n = 4, maxdim = cfg.maxdim, cutoff = cfg.cutoff, nsweeps = 1, krylovdim = cfg.krylovdim, gmres_tol = cfg.gmres_tol)),
                ("radau_p3_sw2", SpectralPropagator(tau1 = cfg.tau1, p = 3, collocation = :radau_iia, endpoint = :modal, maxdim = cfg.maxdim, cutoff = cfg.cutoff, nsweeps = 2, krylovdim = cfg.krylovdim, gmres_tol = cfg.gmres_tol, qn_dynamic_shift = cfg.qn_dynamic_shift, qn_substeps = cfg.qn_substeps)),
            ]
            β_warm = min(cfg.compare_beta, 0.5)
            for (aname, prop_a) in arms
                for (iname, ϕ_init) in [("qn_z_cold", ϕ_cold), ("dense_x_hot", ϕ_x)]
                    # Strip JIT TTFX with a short matched warmup before timing
                    ev_warm = evolve_metts(b_cmp.prob, ϕ_init, β_warm, prop_a)
                    measure_double_occupancy(ev_warm.state, b_cmp.meta)
                    t_ev = @elapsed ev = evolve_metts(b_cmp.prob, ϕ_init, cfg.compare_beta, prop_a)
                    D_val = measure_double_occupancy(ev.state, b_cmp.meta)
                    @printf(
                        "  %-18s | %-16s | %-11s | t=%7.2fs | chi=%3d/%3d | E_rel=%.4e | D=%.6e\n",
                        string(geom), aname, iname, t_ev, ev.peak_chi_state, ev.peak_chi_stage, ev.energy_rel, D_val
                    )
                    push!(rows, (; geom, arm = aname, init = iname, time_s = t_ev, chi_state = ev.peak_chi_state, chi_stage = ev.peak_chi_stage, E_rel = ev.energy_rel, D = D_val, D0 = b_cmp.D0))
                end
            end
        end
        open(cmp_csv, "w") do io
            println(io, "geometry,stepper,init_type,time_s,peak_chi_state,peak_chi_stage,energy_rel,D,D0")
            for r in rows
                @printf(io, "%s,%s,%s,%.6f,%d,%d,%.12e,%.12e,%.12e\n", r.geom, r.arm, r.init, r.time_s, r.chi_state, r.chi_stage, r.E_rel, r.D, r.D0)
            end
        end
        println("Saved comparison CSV: $cmp_csv")
    end
    return nothing
end

function run_stage_metts(cfg)
    mkpath(joinpath(cfg.outdir, "chains"))
    mkpath(joinpath(cfg.outdir, "checkpoints"))
    bath = _load_bath_from_cfg(cfg)
    cache_path = _dmrg_cache_path(cfg.outdir, cfg.geometry, cfg.U, bath.N_B)
    isfile(cache_path) || error("DMRG cache not found ($cache_path); run ITE_STAGE=prep first.")
    cache = open(deserialize, cache_path)

    bundle = build_anderson_metts_problem(
        bath.eps, bath.V, cfg.U;
        geometry = cfg.geometry,
        hybrid_qn = cfg.hybrid_qn,
        E0 = cache.E0,
        ψ_gs = cache.ψ_gs,
    )
    prop = _make_propagator(cfg)
    basis = _make_basis(cfg, bath.eps, bundle.meta)

    cid = cfg.chain_id
    rng = Xoshiro(cfg.base_seed + 10007 * cid)
    eff_seed_mode = if cfg.seed_mode === :mixed
        isodd(cid) ? :cold_dmrg : :hot_random
    else
        cfg.seed_mode
    end

    csv_path = joinpath(cfg.outdir, "chains", @sprintf("chain_%04d.csv", cid))
    ckpt_path = joinpath(cfg.outdir, "checkpoints", @sprintf("chain_%04d.jls", cid))

    @printf(
        "STAGE metts | chain=%d | geometry=%s | U=%.4g | β=%.4g | stepper=%s | seed=%s | n_steps=%d | wall_limit=%s\n",
        cid, string(cfg.geometry), cfg.U, cfg.β, string(cfg.stepper), string(eff_seed_mode),
        cfg.n_steps, isnothing(cfg.walltime_limit_s) ? "none" : @sprintf("%.0fs", cfg.walltime_limit_s)
    )
    res = run_metts_chain(
        bundle.prob, cfg.β, prop, basis;
        n_steps = cfg.n_steps,
        rng,
        seed_mode = eff_seed_mode,
        ψ_gs = cache.ψ_gs,
        csv_path,
        checkpoint_path = ckpt_path,
        checkpoint_every = cfg.ckpt_every,
        flush_every = cfg.flush_every,
        walltime_limit_s = cfg.walltime_limit_s,
        verbose = _env_bool("ITE_VERBOSE", false),
    )
    @printf(
        "Chain %d exited: completed=%s, steps_done=%d/%d, PeakRSS=%.1f MiB\n",
        cid, string(res.completed), res.steps_done, cfg.n_steps, _peak_rss_mib()
    )
    return nothing
end

function run_stage_aggregate(cfg)
    bath = _load_bath_from_cfg(cfg)
    cache_path = _dmrg_cache_path(cfg.outdir, cfg.geometry, cfg.U, bath.N_B)
    D0 = NaN
    E0 = NaN
    if isfile(cache_path)
        cache = open(deserialize, cache_path)
        D0 = cache.D0
        E0 = cache.E0
    end

    chains_dir = joinpath(cfg.outdir, "chains")
    isdir(chains_dir) || error("chains directory not found: $chains_dir")
    files = sort(filter(f -> endswith(f, ".csv"), readdir(chains_dir; join = true)))
    !isempty(files) || error("no chain CSV files found in $chains_dir")

    obs_chains = Vector{Vector{Float64}}()
    steady_times = Float64[]
    all_chis = Int[]
    n_incomplete = 0

    for f in files
        obs = Float64[]
        times = Float64[]
        for (lineno, line) in enumerate(eachline(f))
            s = strip(line)
            (isempty(s) || startswith(s, "#") || (lineno == 1 && startswith(s, "step,"))) && continue
            parts = split(s, ',')
            length(parts) >= 8 || continue
            obs_v = tryparse(Float64, parts[2])
            chi_v = tryparse(Int, parts[4])
            ev_v = tryparse(Float64, parts[7])
            col_v = tryparse(Float64, parts[8])
            any(isnothing, (obs_v, chi_v, ev_v, col_v)) && continue
            push!(obs, obs_v)
            push!(all_chis, chi_v)
            push!(times, ev_v + col_v)
        end
        length(obs) < cfg.n_steps && (n_incomplete += 1)
        length(obs) > cfg.burn_in + 1 || continue
        push!(obs_chains, obs)
        # Drop steps 1-2 (QN-Z and dense-X TTFX) when aggregating steady per-METTS walltime
        if length(times) >= 3
            append!(steady_times, @view(times[3:end]))
        elseif length(times) >= 2
            append!(steady_times, @view(times[2:end]))
        end
    end

    agg = aggregate_chains(obs_chains; burn_in = cfg.burn_in)
    sat_rate = isempty(all_chis) ? NaN : count(>=(cfg.maxdim), all_chis) / length(all_chis)
    t_med = isempty(steady_times) ? NaN : median(steady_times)
    t_mean = isempty(steady_times) ? NaN : mean(steady_times)
    rel_drop = isfinite(D0) && D0 > 0 ? 1.0 - agg.mean / D0 : NaN
    rel_drop_ci95 = isfinite(D0) && D0 > 0 ? agg.ci95 / D0 : NaN

    @printf(
        "STAGE aggregate | chains=%d (incomplete=%d) | samples=%d (burn_in=%d) | D(T)=%.8e ± %.3e (95%% CI)\n",
        agg.n_chains, n_incomplete, agg.n_samples_total, cfg.burn_in, agg.mean, agg.ci95
    )
    @printf(
        "  D(0)=%.8e | 1 - D(T)/D(0)=%.6e ± %.3e | τ_int(mean/max)=%.2f/%.2f | N_eff=%.1f | split-R̂=%.4f\n",
        D0, rel_drop, rel_drop_ci95, agg.tau_int_mean, agg.tau_int_max, agg.n_eff_total, agg.rhat
    )
    @printf(
        "  steady METTS time med/mean=%.2f/%.2f s | peak_chi_max=%d | maxdim(%d) saturation=%.2f%%\n",
        t_med, t_mean, isempty(all_chis) ? 0 : maximum(all_chis), cfg.maxdim, 100.0 * sat_rate
    )

    summary_path = joinpath(cfg.outdir, "metts_summary.csv")
    open(summary_path, "w") do io
        println(io, "geometry,stepper,N_B,U,beta,maxdim,cutoff,n_chains,n_incomplete,burn_in,n_samples,E0,D0,D_mean,D_se,D_ci95,D_se_interchain,D_se_pooled,one_minus_D_over_D0,one_minus_D_ci95,tau_int_mean,tau_int_max,n_eff_total,split_rhat,time_med_s,time_mean_s,maxdim_sat_rate")
        @printf(
            io,
            "%s,%s,%d,%.6g,%.6g,%d,%.3e,%d,%d,%d,%d,%.12f,%.12e,%.12e,%.6e,%.6e,%.6e,%.6e,%.12e,%.6e,%.4f,%.4f,%.2f,%.5f,%.4f,%.4f,%.6f\n",
            string(cfg.geometry), string(cfg.stepper), bath.N_B, cfg.U, cfg.β,
            cfg.maxdim, cfg.cutoff, agg.n_chains, n_incomplete, cfg.burn_in,
            agg.n_samples_total, E0, D0, agg.mean, agg.se, agg.ci95,
            agg.se_interchain, agg.se_pooled, rel_drop, rel_drop_ci95,
            agg.tau_int_mean, agg.tau_int_max, agg.n_eff_total, agg.rhat,
            t_med, t_mean, sat_rate
        )
    end
    println("Wrote summary CSV: $summary_path")
    return nothing
end

function main()
    cfg = _parse_config(ARGS)
    if cfg.stage === :prep
        run_stage_prep(cfg)
    elseif cfg.stage === :metts
        run_stage_metts(cfg)
    elseif cfg.stage === :aggregate
        run_stage_aggregate(cfg)
    else
        error("unknown ITE_STAGE = $(cfg.stage) (use prep, metts, or aggregate)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
