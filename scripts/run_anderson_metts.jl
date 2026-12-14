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
#   ITE_STAGE=prep      julia --project=. scripts/run_anderson_metts.jl [outdir]
#   ITE_STAGE=metts     julia --project=. scripts/run_anderson_metts.jl [outdir]
#   ITE_STAGE=aggregate julia --project=. scripts/run_anderson_metts.jl [outdir]

using ImaginaryTimeEvo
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

include(joinpath(@__DIR__, "..", "test", "mps_bench", "anderson_common.jl"))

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
    outdir = length(args) >= 1 ? args[1] : get(ENV, "OUT", "outputs/anderson_metts")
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

    probe_steps = _env_int("ITE_PREP_PROBE_STEPS", 6)
    reuse_dmrg_cache = _env_bool("ITE_REUSE_DMRG_CACHE", false)
    prep_hot_check = _env_int("ITE_PREP_HOT_CHECK", 0)
    prep_compare = _env_bool("ITE_PREP_COMPARE", false)
    compare_beta = _env_float("ITE_COMPARE_BETA", β)
    dmrg_nsweeps = _env_int("ITE_DMRG_NSWEEPS", 24)
    dmrg_cutoff = _env_float("ITE_DMRG_CUTOFF", 1e-12)
    maxdim_probe_raw = strip(get(ENV, "ITE_PREP_MAXDIM_PROBE", ""))
    maxdim_probe = if isempty(maxdim_probe_raw) || lowercase(maxdim_probe_raw) in ("0", "false", "no", "off")
        Int[]
    elseif lowercase(maxdim_probe_raw) in ("1", "true", "yes", "on")
        sort(unique([maxdim, max(300, maxdim), max(400, maxdim)]))
    else
        [parse(Int, strip(x)) for x in split(maxdim_probe_raw, ',') if !isempty(strip(x))]
    end
    maxdim_mode = Symbol(lowercase(strip(get(ENV, "ITE_PREP_MAXDIM_MODE", "hot_x"))))
    maxdim_ntraj = _env_int("ITE_PREP_MAXDIM_NTRAJ", 1)
    maxdim_warmup = _env_int("ITE_PREP_MAXDIM_WARMUP", 3)
    nsweeps_check_raw = strip(get(ENV, "ITE_PREP_MAXDIM_NSWEEPS_CHECK", ""))
    maxdim_nsweeps_check = if isempty(nsweeps_check_raw) || lowercase(nsweeps_check_raw) in ("0", "false", "no", "off")
        Int[]
    else
        [parse(Int, strip(x)) for x in split(nsweeps_check_raw, ',') if !isempty(strip(x))]
    end
    is_array_task = haskey(ENV, "SLURM_ARRAY_TASK_ID") || haskey(ENV, "ITE_CHAIN_ID")

    # Optional walltime ceiling (seconds); when driven by SLURM_JOB_END_TIME,
    # store the absolute epoch end time and compute remaining budget inside
    # run_stage_metts right before run_metts_chain so bundle/cache load time is
    # accounted for (R-14).
    wall_limit_env = strip(get(ENV, "ITE_WALLTIME_LIMIT_S", ""))
    wall_margin = _env_float("ITE_WALLTIME_MARGIN_S", 600.0)
    walltime_missing_slurm_end = false
    slurm_end_epoch = nothing
    if !isempty(wall_limit_env)
        walltime_limit_s = parse(Float64, wall_limit_env)
        walltime_margin_s = 0.0
    elseif haskey(ENV, "SLURM_JOB_END_TIME")
        slurm_end_epoch = parse(Float64, ENV["SLURM_JOB_END_TIME"])
        walltime_limit_s = nothing
        walltime_margin_s = wall_margin
    else
        walltime_limit_s = nothing
        walltime_margin_s = 0.0
        walltime_missing_slurm_end = haskey(ENV, "SLURM_JOB_ID")
    end

    return (;
        outdir, stage, geometry, stepper, basis_kind, seed_mode,
        U, β, tau1, n_sub, p_stage, maxdim, cutoff, nsweeps, krylovdim,
        gmres_tol, hybrid_qn, dynamic_shift, qn_dynamic_shift, qn_substeps,
        safe_eta, window_e, outer_rot_p,
        bath_path, bath_nb, n_steps, burn_in, base_seed, chain_id,
        ckpt_every, flush_every, probe_steps, reuse_dmrg_cache, prep_hot_check,
        prep_compare, compare_beta, dmrg_nsweeps, dmrg_cutoff, maxdim_probe,
        maxdim_mode, maxdim_ntraj, maxdim_warmup, maxdim_nsweeps_check, is_array_task,
        walltime_limit_s, walltime_margin_s, slurm_end_epoch, walltime_missing_slurm_end,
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

    if cfg.reuse_dmrg_cache
        isfile(cache_path) || error("ITE_REUSE_DMRG_CACHE=1 requested, but DMRG cache not found: $cache_path")
        cache = open(deserialize, cache_path)
        cache.geometry === cfg.geometry || error("DMRG cache geometry mismatch: $(cache.geometry) vs $(cfg.geometry)")
        cache.N_B == bath.N_B || error("DMRG cache N_B mismatch: $(cache.N_B) vs $(bath.N_B)")
        isapprox(cache.U, cfg.U; atol = 1e-12) || error("DMRG cache U mismatch: $(cache.U) vs $(cfg.U)")
        t_dmrg = @elapsed bundle = build_anderson_metts_problem(
            bath.eps, bath.V, cfg.U;
            geometry = cfg.geometry,
            hybrid_qn = cfg.hybrid_qn,
            E0 = cache.E0,
            ψ_gs = cache.ψ_gs,
        )
        @printf(
            "Reused DMRG cache (%s) in %.2fs: E0 = %.12f, D(0) = %.10e, chi_gs = %d, Lambda_bound = %.4f\n",
            cache_path, t_dmrg, bundle.E0, bundle.D0, maxlinkdim(bundle.ψ_gs), bundle.Lambda
        )
    else
        t_dmrg = @elapsed bundle = build_anderson_metts_problem(
            bath.eps, bath.V, cfg.U;
            geometry = cfg.geometry,
            hybrid_qn = cfg.hybrid_qn,
            dmrg_nsweeps = cfg.dmrg_nsweeps,
            dmrg_maxdim = [20, 60, 120, 200, max(200, cfg.maxdim)],
            dmrg_cutoff = cfg.dmrg_cutoff,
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
    end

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
        # Strip first 2 steps (QN-Z and dense-X JIT TTFX) when enough probe steps exist.
        n_warm = length(step_times) >= 4 ? 2 : (length(step_times) >= 2 ? 1 : 0)
        steady_recs = res.records[(n_warm + 1):end]
        steady = step_times[(n_warm + 1):end]
        steady_z = [r.evolve_s + r.collapse_s for r in steady_recs if r.used_qn]
        steady_x = [r.evolve_s + r.collapse_s for r in steady_recs if !r.used_qn]
        # Under hybrid alternating Z/X evolution, step times are strongly bimodal;
        # use the balanced (mean_Z + mean_X)/2 step average rather than an odd-length median.
        t_step_est = if !isempty(steady_z) && !isempty(steady_x)
            0.5 * (mean(steady_z) + mean(steady_x))
        else
            mean(steady)
        end
        t_ttfx = n_warm > 0 ? sum(step_times[1:n_warm]) : step_times[1]
        t_min, t_med, t_max = minimum(steady), median(steady), maximum(steady)
        peak_state = maximum(r.peak_chi_state for r in res.records)
        peak_stage = maximum(r.peak_chi_stage for r in res.records)
        max_srat = maximum(r.max_qn_shift_ratio for r in res.records)
        tot_bis = sum(r.qn_bisections for r in res.records)
        est_wall = 1.4 * (cfg.n_steps * t_step_est + t_ttfx)
        rss = _peak_rss_mib()
        @printf(
            "Probe summary: t_warmup(%d steps incl TTFX)=%.2fs | steady min/med/max = %.2f / %.2f / %.2f s | balanced_step_mean=%.2fs (Z=%.2fs, X=%.2fs) | peak_chi=%d/%d | qn_bis=%d max_srat=%.3f | PeakRSS=%.1f MiB\n",
            max(1, n_warm), t_ttfx, t_min, t_med, t_max, t_step_est,
            isempty(steady_z) ? NaN : mean(steady_z),
            isempty(steady_x) ? NaN : mean(steady_x),
            peak_state, peak_stage, tot_bis, max_srat, rss
        )
        @printf(
            "Recommended --time for %d steps/chain (1.4x margin, same CPU arch): %.1f min (%.2f h)\n",
            cfg.n_steps, est_wall / 60.0, est_wall / 3600.0
        )
    end

    if cfg.prep_hot_check > 0
        println("\n--- Running $(cfg.prep_hot_check)-trajectory hot_random QN-Z step-1 pole-guard check (β = $(cfg.β)) ---")
        prop_hot = _make_propagator(cfg)
        hot_csv = joinpath(cfg.outdir, @sprintf("probe_hot_qn_U%.4g_b%.4g.csv", cfg.U, cfg.β))
        hot_rows = NamedTuple[]
        for k in 1:cfg.prep_hot_check
            # Match even-chain seed schedule from run_stage_metts (cid = 2k)
            rng_h = Xoshiro(cfg.base_seed + 10007 * (2 * k))
            ϕ_h = seed_initial_state(rng_h, bundle.prob; mode = :hot_random).state
            E_init = real(inner(ϕ_h', bundle.prob.H_qn, ϕ_h))
            t_h = @elapsed ev_h = evolve_metts(bundle.prob, ϕ_h, cfg.β, prop_hot)
            D_h = measure_double_occupancy(ev_h.state, bundle.meta)
            @printf(
                "  hot_qn #%2d (cid=%2d) | E_init=%7.3f | E_fin=%.4e | D=%.8e | chi=%3d | bis=%2d | srat=%.4f | t=%6.2fs\n",
                k, 2 * k, E_init, ev_h.energy_rel, D_h, ev_h.peak_chi_state,
                ev_h.qn_bisections, ev_h.max_qn_shift_ratio, t_h
            )
            push!(hot_rows, (;
                traj_id = k, chain_id = 2 * k, E_init, E_fin = ev_h.energy_rel, D = D_h,
                chi_state = ev_h.peak_chi_state, chi_stage = ev_h.peak_chi_stage,
                qn_bis = ev_h.qn_bisections, max_srat = ev_h.max_qn_shift_ratio, time_s = t_h,
            ))
        end
        open(hot_csv, "w") do io
            println(io, "traj_id,chain_id,E_init,energy_rel,D,peak_chi_state,peak_chi_stage,qn_bisections,max_qn_shift_ratio,time_s")
            for r in hot_rows
                @printf(io, "%d,%d,%.12e,%.12e,%.12e,%d,%d,%d,%.6e,%.6f\n",
                    r.traj_id, r.chain_id, r.E_init, r.E_fin, r.D, r.chi_state, r.chi_stage, r.qn_bis, r.max_srat, r.time_s)
            end
        end
        println("Saved hot QN check CSV: $hot_csv")
    end

    if !isempty(cfg.maxdim_probe)
        if cfg.maxdim_mode === :hot_x
            println("\n--- Running single-trajectory maxdim & basis sensitivity probe (β = $(cfg.compare_beta)) ---")
            probe_csv = joinpath(cfg.outdir, @sprintf("probe_maxdim_U%.4g_b%.4g.csv", cfg.U, cfg.compare_beta))
            ϕ_x = seed_initial_state(Xoshiro(cfg.base_seed + 2), bundle.prob; mode = :hot_x_random).state
            # Also build one windowed_xz collapsed state from ψ_gs to test outer-bath entanglement reduction
            core = anderson_core_sites(bath.eps, bundle.meta; energy_window = cfg.window_e)
            basis_win = WindowedXZBasis(core; outer_rot_prob = cfg.outer_rot_p)
            ϕ_win = collapse_metts!(Xoshiro(cfg.base_seed + 3), bundle.ψ_gs, bundle.prob, basis_win, 1).state
            β_warm = min(cfg.compare_beta, 0.5)
            probe_rows = NamedTuple[]
            for md in cfg.maxdim_probe
                cfg_md = merge(cfg, (; maxdim = md))
                prop_md = _make_propagator(cfg_md)
                ev_w = evolve_metts(bundle.prob, ϕ_x, β_warm, prop_md)
                measure_double_occupancy(ev_w.state, bundle.meta)
                t_ev = @elapsed ev = evolve_metts(bundle.prob, ϕ_x, cfg.compare_beta, prop_md)
                D_val = measure_double_occupancy(ev.state, bundle.meta)
                @printf(
                    "  maxdim=%4d | dense_x_hot  | t=%7.2fs | chi=%3d/%3d | E_rel=%.4e | D=%.8e\n",
                    md, t_ev, ev.peak_chi_state, ev.peak_chi_stage, ev.energy_rel, D_val
                )
                push!(probe_rows, (; maxdim = md, init = "dense_x_hot", time_s = t_ev, chi_state = ev.peak_chi_state, chi_stage = ev.peak_chi_stage, E_rel = ev.energy_rel, D = D_val, D0 = bundle.D0))
            end
            # WindowedXZBasis check at base cfg.maxdim
            prop_base = _make_propagator(cfg)
            ev_w2 = evolve_metts(bundle.prob, ϕ_win, β_warm, prop_base)
            measure_double_occupancy(ev_w2.state, bundle.meta)
            t_win = @elapsed ev_win = evolve_metts(bundle.prob, ϕ_win, cfg.compare_beta, prop_base)
            D_win = measure_double_occupancy(ev_win.state, bundle.meta)
            @printf(
                "  maxdim=%4d | windowed_xz  | t=%7.2fs | chi=%3d/%3d | E_rel=%.4e | D=%.8e\n",
                cfg.maxdim, t_win, ev_win.peak_chi_state, ev_win.peak_chi_stage, ev_win.energy_rel, D_win
            )
            push!(probe_rows, (; maxdim = cfg.maxdim, init = "windowed_xz", time_s = t_win, chi_state = ev_win.peak_chi_state, chi_stage = ev_win.peak_chi_stage, E_rel = ev_win.energy_rel, D = D_win, D0 = bundle.D0))
            open(probe_csv, "w") do io
                println(io, "maxdim,init_type,time_s,peak_chi_state,peak_chi_stage,energy_rel,D,D0")
                for r in probe_rows
                    @printf(io, "%d,%s,%.6f,%d,%d,%.12e,%.12e,%.12e\n", r.maxdim, r.init, r.time_s, r.chi_state, r.chi_stage, r.E_rel, r.D, r.D0)
                end
            end
            println("Saved maxdim probe CSV: $probe_csv")
        elseif cfg.maxdim_mode === :post_x
            (cfg.maxdim_warmup >= 1 && isodd(cfg.maxdim_warmup)) ||
                throw(ArgumentError("ITE_PREP_MAXDIM_WARMUP must be a positive odd integer (got $(cfg.maxdim_warmup))"))
            cfg.maxdim_ntraj >= 1 ||
                throw(ArgumentError("ITE_PREP_MAXDIM_NTRAJ must be >= 1 (got $(cfg.maxdim_ntraj))"))

            traj_ids = collect(cfg.chain_id:(cfg.chain_id + cfg.maxdim_ntraj - 1))
            probe_csv = if cfg.is_array_task && cfg.maxdim_ntraj == 1
                joinpath(cfg.outdir, @sprintf("probe_maxdim_U%.4g_b%.4g_traj%04d.csv", cfg.U, cfg.compare_beta, cfg.chain_id))
            else
                joinpath(cfg.outdir, @sprintf("probe_maxdim_U%.4g_b%.4g_postx.csv", cfg.U, cfg.compare_beta))
            end

            # Build (maxdim, nsweeps) arm schedule: all maxdim values at cfg.nsweeps,
            # plus optional extra nsweeps values at base cfg.maxdim.
            arms = Tuple{Int, Int}[]
            for md in cfg.maxdim_probe
                push!(arms, (md, cfg.nsweeps))
            end
            for sw in cfg.maxdim_nsweeps_check
                (cfg.maxdim, sw) in arms || push!(arms, (cfg.maxdim, sw))
            end
            parent_md = max(cfg.maxdim, maximum(cfg.maxdim_probe))
            prop_warm = _make_propagator(cfg)
            prop_parent = _make_propagator(merge(cfg, (; maxdim = parent_md)))
            basis_alt = AlternatingXZBasis()
            β_warm = min(cfg.compare_beta, 0.5)

            println("\n--- Running post-collapse X-state maxdim/nsweeps probe (β = $(cfg.compare_beta), trajs = $(traj_ids), warmup = $(cfg.maxdim_warmup), arms = $(arms)) ---")
            probe_rows = NamedTuple[]
            warmed_arms = Set{Tuple{Int, Int}}()

            for k in traj_ids
                rng_k = Xoshiro(cfg.base_seed + 7919 * k)
                ϕ = seed_initial_state(rng_k, bundle.prob; mode = :cold_dmrg, ψ_gs = bundle.ψ_gs).state
                # Thermalize for warmup-1 alternating steps, then evolve final QN-Z parent at parent_md
                for st in 1:(cfg.maxdim_warmup - 1)
                    ev_w = evolve_metts(bundle.prob, ϕ, cfg.compare_beta, prop_warm)
                    ϕ = collapse_metts!(rng_k, ev_w.state, bundle.prob, basis_alt, st).state
                end
                t_z = @elapsed ev_z = evolve_metts(bundle.prob, ϕ, cfg.compare_beta, prop_parent)
                D_z = measure_double_occupancy(ev_z.state, bundle.meta)
                col_x = collapse_metts!(rng_k, ev_z.state, bundle.prob, basis_alt, cfg.maxdim_warmup)
                !col_x.is_z_basis || error("post_x probe expected X-basis collapse at odd step $(cfg.maxdim_warmup)")
                ϕ_x = col_x.state

                @printf(
                    "  traj=%3d | qn_z_parent      | md=%4d sw=%d | t=%7.2fs | chi=%3d/%3d | E_rel=%.4e | D=%.8e | bis=%d srat=%.3f\n",
                    k, parent_md, cfg.nsweeps, t_z, ev_z.peak_chi_state, ev_z.peak_chi_stage,
                    ev_z.energy_rel, D_z, ev_z.qn_bisections, ev_z.max_qn_shift_ratio
                )
                push!(probe_rows, (;
                    traj_id = k, arm = "qn_z_parent", maxdim = parent_md, nsweeps = cfg.nsweeps,
                    init = "qn_z_parent", time_s = t_z, chi_state = ev_z.peak_chi_state,
                    chi_stage = ev_z.peak_chi_stage, E_rel = ev_z.energy_rel, D = D_z,
                    D0 = bundle.D0, qn_bis = ev_z.qn_bisections, max_srat = ev_z.max_qn_shift_ratio,
                ))

                for (md, sw) in arms
                    prop_a = _make_propagator(merge(cfg, (; maxdim = md, nsweeps = sw)))
                    if !((md, sw) in warmed_arms)
                        ev_jit = evolve_metts(bundle.prob, ϕ_x, β_warm, prop_a)
                        measure_double_occupancy(ev_jit.state, bundle.meta)
                        push!(warmed_arms, (md, sw))
                    end
                    t_ev = @elapsed ev = evolve_metts(bundle.prob, ϕ_x, cfg.compare_beta, prop_a)
                    D_val = measure_double_occupancy(ev.state, bundle.meta)
                    arm_name = @sprintf("post_x_md%d_sw%d", md, sw)
                    @printf(
                        "  traj=%3d | %-16s | md=%4d sw=%d | t=%7.2fs | chi=%3d/%3d | E_rel=%.4e | D=%.8e\n",
                        k, arm_name, md, sw, t_ev, ev.peak_chi_state, ev.peak_chi_stage, ev.energy_rel, D_val
                    )
                    push!(probe_rows, (;
                        traj_id = k, arm = arm_name, maxdim = md, nsweeps = sw,
                        init = "post_x", time_s = t_ev, chi_state = ev.peak_chi_state,
                        chi_stage = ev.peak_chi_stage, E_rel = ev.energy_rel, D = D_val,
                        D0 = bundle.D0, qn_bis = ev.qn_bisections, max_srat = ev.max_qn_shift_ratio,
                    ))
                end
            end

            open(probe_csv, "w") do io
                println(io, "traj_id,arm,maxdim,nsweeps,init_type,time_s,peak_chi_state,peak_chi_stage,energy_rel,D,D0,qn_bisections,max_qn_shift_ratio")
                for r in probe_rows
                    @printf(io, "%d,%s,%d,%d,%s,%.6f,%d,%d,%.12e,%.12e,%.12e,%d,%.6e\n",
                        r.traj_id, r.arm, r.maxdim, r.nsweeps, r.init, r.time_s, r.chi_state, r.chi_stage,
                        r.E_rel, r.D, r.D0, r.qn_bis, r.max_srat)
                end
            end
            @printf("Saved post_x maxdim probe CSV: %s (PeakRSS=%.1f MiB)\n", probe_csv, _peak_rss_mib())
        else
            throw(ArgumentError("unknown ITE_PREP_MAXDIM_MODE = $(cfg.maxdim_mode) (use hot_x or post_x)"))
        end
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

    if cfg.walltime_missing_slurm_end
        println("WARNING: SLURM_JOB_ID is set but SLURM_JOB_END_TIME is absent; no automatic walltime guard is active (set ITE_WALLTIME_LIMIT_S explicitly).")
    end
    eff_wall_limit = if !isnothing(cfg.walltime_limit_s)
        cfg.walltime_limit_s
    elseif !isnothing(cfg.slurm_end_epoch)
        rem_total = cfg.slurm_end_epoch - time()
        rem_total > 60.0 ? rem_total : nothing
    else
        nothing
    end
    @printf(
        "STAGE metts | chain=%d | geometry=%s | U=%.4g | β=%.4g | stepper=%s | seed=%s | n_steps=%d | wall_limit=%s (min_margin=%.0fs)\n",
        cid, string(cfg.geometry), cfg.U, cfg.β, string(cfg.stepper), string(eff_seed_mode),
        cfg.n_steps, isnothing(eff_wall_limit) ? "none" : @sprintf("%.0fs", eff_wall_limit),
        cfg.walltime_margin_s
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
        walltime_limit_s = eff_wall_limit,
        walltime_margin_s = cfg.walltime_margin_s,
        verbose = _env_bool("ITE_VERBOSE", false),
    )
    tot_bis = sum(r.qn_bisections for r in res.records; init = 0)
    max_srat = isempty(res.records) ? 0.0 : maximum(r.max_qn_shift_ratio for r in res.records)
    @printf(
        "Chain %d exited: completed=%s, steps_done=%d/%d, max_step=%.1fs, eff_margin=%.0fs, qn_bis=%d, max_qn_srat=%.3f, PeakRSS=%.1f MiB\n",
        cid, string(res.completed), res.steps_done, cfg.n_steps,
        res.max_step_s, res.eff_walltime_margin_s, tot_bis, max_srat, _peak_rss_mib()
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
    total_qn_bis = 0
    max_qn_srat = 0.0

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
            if length(parts) >= 10
                pb = tryparse(Int, parts[9])
                pr = tryparse(Float64, parts[10])
                !isnothing(pb) && (total_qn_bis += pb)
                !isnothing(pr) && (max_qn_srat = max(max_qn_srat, pr))
            end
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
        "  steady METTS time med/mean=%.2f/%.2f s | peak_chi_max=%d | maxdim(%d) saturation=%.2f%% | qn_bis=%d max_qn_srat=%.3f\n",
        t_med, t_mean, isempty(all_chis) ? 0 : maximum(all_chis), cfg.maxdim, 100.0 * sat_rate,
        total_qn_bis, max_qn_srat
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
