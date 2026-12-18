#!/usr/bin/env julia
#
# Paper-scale Fig. 1 and Fig. 2 benchmark driver for the 1D spin-1/2
# antiferromagnetic Heisenberg chain (OBC, J = 1), reproducing:
#
#   J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, and J. Kaye,
#   "Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
#    Logarithmic Grids", arXiv:2606.02930 (Fig. 1 and Fig. 2).
#
# Key architectural properties (scaling to N = 100, τ_max = 1024, P = 16):
#   1. Zero O(2^N) state-vector or sparse-matrix operations:
#      - Ground-state energy E0 is obtained via two-site DMRG (`ITensorMPS.dmrg`).
#      - Exact maximum energy is E_max = (N - 1)/4 (ferromagnetic state), giving
#        spectral width Λ = E_max - E0 and Heun stability limit Δτ_crit = 2 / Λ.
#      - Overlap errors are evaluated directly on the MPS manifold via
#        `inner(ψ, ψ_ref)` in O(N χ^3 d) time.
#   2. High-precision MPS reference trajectory |ψ_ref(τ)⟩ (`cutoff_ref = 1e-12`,
#      `maxdim_ref = 300`, `refs_cache_v3_n<n_ref>.jls`) on the finest logarithmic
#      sub-grid (n_ref = 16) merged with optional uniform-TDVP checkpoints:
#      - `:hybrid` (default): high-precision pre-shifted 2-site TDVP
#        (`ITensorMPS.tdvp` on `H_s`, substep <= 0.025 for `dτ <= 0.05` and
#        <= 0.1 for `0.05 < dτ <= 0.5`) + pre-shifted `p = 6` Gauss-Legendre
#        spectral collocation (`cutoff = 1e-12`, `maxdim = 300`, `gmres_tol = 1e-9`)
#        on larger intervals (`dτ > 0.5`).
#      - `:tdvp`: pure fine-step 2-site TDVP (`ITensorMPS.tdvp` with step <= 0.025)
#        for direct TDVP reference comparison at small/moderate τ_max.
#      - `:spectral`: pure sub-panel spectral (`p = 6`, n_ref = 16) reference.
#   3. In-process `ITensorMPS.tdvp` (sharing the exact same `sites` indices),
#      eliminating the obsolete `ITensorTDVP.jl` subprocess.
#
# Usage:
#   julia --project=. scripts/compare_heisenberg.jl [N] [tau_max] [P] [outdir] [ref_mode]
#
# Paper parameters (Fig. 1 & Fig. 2):
#   julia --project=. scripts/compare_heisenberg.jl 100 1024 16 test/fig/data_L100
#
# Workstation validation parameters (default):
#   julia --project=. scripts/compare_heisenberg.jl 16 20 8 test/fig/data

using ImaginaryTimeEvo
using ITensors, ITensorMPS
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "..", "test", "mps_bench", "heisenberg_common.jl"))

const TAU_KEY_DIGITS = 10
tau_key(τ::Real) = round(Float64(τ); digits = TAU_KEY_DIGITS)

const SOLVER_DIAG_HEADER = "panel,substep,tau,dt,dt_Lambda,n_local,nmatvec,mK_max,mK_mean,frac_ceiling,final_sweep_frac_ceiling,max_rel_local_res,final_sweep_max_rel_local_res,global_rel_residual,chi,chi_stage,wall_s,t_rhs_or_setup,t_env,t_matvec,t_gmres_other,t_factor,t_residual,numops"

"""
    solver_diag_row(j, k, τ, dt, Λ, d, χ, χ_stage, te)

One `ITE_SOLVER_DIAG=1` CSV row from the `info.diag` field of
`trapezoid_step` / `spectral_step` (`SolverDiagnostics`); `te` is the step
walltime without the global-residual evaluation.  `nmatvec` counts the operator
calls made, `numops` KrylovKit's count (which omits restarts and the scalar-type probe
call; see `src/solver_diagnostics.jl`).
"""
function solver_diag_row(j, k, τ, dt, Λ, d, χ, χ_stage, te)
    S = d.summary
    t_pre = hasproperty(d, :t_rhs) ? d.t_rhs : d.t_setup
    return @sprintf("%d,%d,%.10e,%.10e,%.6e,%d,%d,%d,%.4f,%.6f,%.6f,%.3e,%.3e,%.3e,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d",
        j, k, τ, dt, dt * Λ, S.n_local, S.nmatvec, S.mK_max, S.mK_mean, S.frac_at_ceiling,
        S.final_sweep_frac_at_ceiling, S.max_rel_local_res, S.final_sweep_max_rel_local_res,
        d.global_rel_residual, χ, χ_stage, te, t_pre, S.t_env, S.t_matvec, S.t_gmres_other,
        S.t_factor, d.t_residual, S.numops)
end

function write_solver_diag_csv(path::AbstractString, lines::Vector{String})
    open(path, "w") do io
        println(io, SOLVER_DIAG_HEADER)
        foreach(l -> println(io, l), lines)
    end
    return path
end

"""
    advance_ref_interval(H_s, ψ, dτ; Λ, ref_mode, maxdim_ref, cutoff_ref, tdvp_substep, tdvp_max_dt, tdvp_switch)

Advance the reference MPS `ψ` across a single checkpoint interval `dτ > 0`
using the pre-shifted Hamiltonian `H_s = H - E0*I` and high-precision
truncation (`maxdim_ref`, `cutoff_ref`).  In `:hybrid` mode, intervals with
`dτ <= tdvp_switch` (`0.5`, covering `τ <= 16` at `n_ref = 16`) use 2-site
`ITensorMPS.tdvp` with substep `<= 0.1` (`<= 0.025` for `dτ <= 0.05`), providing
an independent reference method across the early-to-mid transient regime before
switching to `p = 6` spectral collocation for the stiff late-time panels.
"""
function advance_ref_interval(
        H_s::MPO, ψ::MPS, dτ::Float64;
        Λ::Float64,
        ref_mode::Symbol = :hybrid,
        maxdim_ref::Int = 300,
        cutoff_ref::Float64 = 1e-12,
        tdvp_substep::Float64 = 0.025,
        tdvp_max_dt::Float64 = 0.1,
        tdvp_switch::Float64 = 0.5
    )
    use_tdvp = (ref_mode === :tdvp) || (ref_mode === :hybrid && dτ <= tdvp_switch)
    if use_tdvp
        step_cap = dτ <= 0.05 ? tdvp_substep : tdvp_max_dt
        nsub = max(1, ceil(Int, dτ / step_cap))
        dt = dτ / nsub
        ψ_cur = ψ
        for _ in 1:nsub
            ψ_cur = tdvp(
                H_s, -dt, ψ_cur;
                nsteps = 1,
                maxdim = maxdim_ref,
                cutoff = cutoff_ref,
                normalize = true,
                updater_kwargs = (; krylovdim = 30, maxiter = 100, tol = 1e-13, verbosity = 0),
            )
        end
        return ψ_cur
    elseif ref_mode === :hybrid || ref_mode === :spectral
        res = Spectral.spectral_step(
            H_s, ψ, dτ;
            p = 6,
            shift = 0.0,
            spectral_width = Λ,
            maxdim = maxdim_ref,
            cutoff = cutoff_ref,
            nsweeps = 4,
            krylovdim = 20,
            gmres_tol = 1e-9,
            init_guess = :auto,
            endpoint = :auto,
            solver = :coupled,
            normalize_state = true,
        )
        return res.state
    else
        throw(ArgumentError("unknown ref_mode = $ref_mode (use :hybrid, :tdvp, or :spectral)"))
    end
end

"""
    build_reference_checkpoints(edges, Δτ_tdvp; n_ref=16, n_tdvp_samples=50)

Construct the sorted list of imaginary-time checkpoints `τ` at which `|ψ_ref(τ)⟩`
is stored:
  1. All endpoints of the finest `n_ref = 16` logarithmic sub-grid (which
     contains every evaluation point of `n ∈ {1, 2, 4, 8, 16}` as an exact subset).
  2. Log-spaced multiples of `Δτ_tdvp` so that uniform-step TDVP has exact
     reference states across the entire `[Δτ_tdvp, τmax]` range.
"""
function build_reference_checkpoints(
        edges::Vector{Float64}, Δτ_tdvp::Float64;
        n_ref::Int = 16,
        n_tdvp_samples::Int = 50,
        include_tdvp_checkpoints::Bool = true,
        τmax_tdvp::Real = 200.0
    )
    τmax = edges[end]
    τ_tdvp_lim = min(Float64(τmax), Float64(τmax_tdvp))
    pts = Float64[]
    for j in 1:(length(edges) - 1)
        a, b = edges[j], edges[j + 1]
        h = b - a
        for k in 1:n_ref
            push!(pts, tau_key(a + k * (h / n_ref)))
        end
    end

    nsteps_tdvp = round(Int, τ_tdvp_lim / Δτ_tdvp)
    if include_tdvp_checkpoints && nsteps_tdvp >= 1
        # Include early steps and log-spaced multiples of Δτ_tdvp
        step_indices = unique(vcat(
            collect(1:min(10, nsteps_tdvp)),
            round.(Int, exp.(range(log(1.0), log(Float64(nsteps_tdvp)), length = n_tdvp_samples))),
            [nsteps_tdvp]
        ))
        for m in step_indices
            τm = tau_key(m * Δτ_tdvp)
            if τm <= tau_key(τmax)
                push!(pts, τm)
            end
        end
    end

    sort!(pts)
    unique!(pts)
    return pts
end

function main()
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 16
    τmax = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 20.0
    P = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 8
    outdir = length(ARGS) >= 4 ? ARGS[4] : joinpath(@__DIR__, "data")
    ref_mode_str = length(ARGS) >= 5 ? ARGS[5] : get(ENV, "ITE_REF_MODE", "hybrid")
    ref_mode = Symbol(lowercase(ref_mode_str))
    metric = Symbol(lowercase(get(ENV, "ITE_OVERLAP_METRIC", "paper")))
    run_figs = lowercase(get(ENV, "ITE_FIGS", "both"))
    mkpath(outdir)

    maxdim = parse(Int, get(ENV, "ITE_MAXDIM", "200"))
    cutoff = parse(Float64, get(ENV, "ITE_CUTOFF", "1e-10"))
    maxdim_ref = parse(Int, get(ENV, "ITE_MAXDIM_REF", "300"))
    cutoff_ref = parse(Float64, get(ENV, "ITE_CUTOFF_REF", "1e-12"))
    build_ref_only = get(ENV, "ITE_BUILD_REF_ONLY", "0") in ("1", "true", "yes")
    Δτ_tdvp = parse(Float64, get(ENV, "ITE_DT_TDVP", "0.1"))
    τmax_tdvp = min(τmax, parse(Float64, get(ENV, "ITE_TAU_MAX_TDVP", "200.0")))
    tdvp_max_steps = parse(Int, get(ENV, "ITE_TDVP_MAX_STEPS", "20000"))
    tdvp_log_stop_err = parse(Float64, get(ENV, "ITE_TDVP_LOG_STOP_ERR", "0.2"))
    run_tdvp = get(ENV, "ITE_RUN_TDVP", "1") != "0"

    conserve_qns = get(ENV, "ITE_CONSERVE_QNS", "1") in ("1", "true", "yes")
    use_threaded_bs = get(ENV, "ITE_THREADED_BLOCKSPARSE", "0") in ("1", "true", "yes")
    blas_threads = parse(Int, get(ENV, "ITE_BLAS_THREADS", "1"))
    BLAS.set_num_threads(blas_threads)
    NDTensors.Strided.disable_threads()
    if conserve_qns && use_threaded_bs && Threads.nthreads() > 1
        ITensors.enable_threaded_blocksparse()
    else
        ITensors.disable_threaded_blocksparse()
    end

    trap_nsweeps = parse(Int, get(ENV, "ITE_TRAPEZOID_NSWEEPS", "2"))
    trap_krylovdim = parse(Int, get(ENV, "ITE_TRAPEZOID_KRYLOVDIM", "10"))
    trap_tol = parse(Float64, get(ENV, "ITE_TRAPEZOID_TOL", "1e-12"))
    trap_init_guess = Symbol(lowercase(get(ENV, "ITE_TRAPEZOID_INIT", "auto")))
    trap_shifted_mpo = get(ENV, "ITE_TRAPEZOID_SHIFTED_MPO", "1") in ("1", "true", "yes")
    trap_tag = strip(get(ENV, "ITE_TRAPEZOID_TAG", ""))
    trap_csv_name(nper::Int) = isempty(trap_tag) ?
        "compare_trapezoid_n$(nper).csv" :
        "compare_trapezoid_$(trap_tag)_n$(nper).csv"
    spec_nsweeps = parse(Int, get(ENV, "ITE_SPECTRAL_NSWEEPS", "3"))
    spec_nsweeps_1site = parse(Int, get(ENV, "ITE_SPECTRAL_NSWEEPS_1SITE", "0"))
    spec_krylovdim = parse(Int, get(ENV, "ITE_SPECTRAL_KRYLOVDIM", "15"))
    spec_tol = parse(Float64, get(ENV, "ITE_SPECTRAL_TOL", "1e-12"))
    spec_tol1_str = strip(get(ENV, "ITE_SPECTRAL_TOL_SWEEP1", ""))
    spec_tol_sweep1 = isempty(spec_tol1_str) ? nothing : parse(Float64, spec_tol1_str)
    spec_init_guess = Symbol(lowercase(get(ENV, "ITE_SPECTRAL_INIT", "auto")))
    spec_collocation = Symbol(lowercase(get(ENV, "ITE_SPECTRAL_COLLOCATION", "gauss_legendre")))
    default_spec_ep = spec_collocation === :radau_iia ? "modal" : "auto"
    spec_endpoint = Symbol(lowercase(get(ENV, "ITE_SPECTRAL_ENDPOINT", default_spec_ep)))
    spec_solver = Symbol(lowercase(get(ENV, "ITE_SPECTRAL_SOLVER", "coupled")))
    spec_shifted_mpo = get(ENV, "ITE_SPECTRAL_SHIFTED_MPO", "1") in ("1", "true", "yes")
    spec_tag = strip(get(ENV, "ITE_SPECTRAL_TAG", ""))
    spec_interior_n = parse(Int, get(ENV, "ITE_SPECTRAL_INTERIOR", "0"))
    spec_diag = get(ENV, "ITE_SPECTRAL_DIAG", "0") in ("1", "true", "yes")
    # Opt-in inner-solver diagnostics (SolverDiagnostics): per-step m_K, ceiling
    # fraction, local/global residuals and walltime split written to
    # `*_solverdiag.csv`; the global residual's cost is excluded from `t`.
    solver_diag = get(ENV, "ITE_SOLVER_DIAG", "0") in ("1", "true", "yes")
    spec_csv_name(p::Int) = isempty(spec_tag) ?
        "compare_spectral_p$(p).csv" :
        "compare_spectral_$(spec_tag)_p$(p).csv"
    spec_interior_csv_name(p::Int) = isempty(spec_tag) ?
        "compare_spectral_interior_p$(p).csv" :
        "compare_spectral_$(spec_tag)_interior_p$(p).csv"
    spec_diag_csv_name(p::Int) = isempty(spec_tag) ?
        "compare_spectral_diag_p$(p).csv" :
        "compare_spectral_$(spec_tag)_diag_p$(p).csv"
    fig2_shifted_mpo = get(ENV, "ITE_FIG2_SHIFTED_MPO", "1") in ("1", "true", "yes")

    edges = [j == 0 ? 0.0 : τmax / 2.0^(P - j) for j in 0:P]
    widths = diff(edges)

    println("="^84)
    println("Heisenberg Imaginary-Time Evolution Benchmark (Fig. 1 & Fig. 2)")
    println("="^84)
    println("N                    = $N (OBC, spin-1/2 AFM Heisenberg, J = 1)")
    println("conserve_qns         = $conserve_qns")
    println("τmax / P panels      = $τmax / $P")
    println("panel endpoints      = ", round.(edges, digits = 5))
    println("maxdim / cutoff      = $maxdim / $cutoff")
    println("trapezoid config     = sweeps=$trap_nsweeps, krylov=$trap_krylovdim, tol=$trap_tol, init=$trap_init_guess, shifted_mpo=$trap_shifted_mpo, normalize=true",
            isempty(trap_tag) ? "" : ", tag=$trap_tag")
    println("spectral config      = sweeps=$spec_nsweeps+$spec_nsweeps_1site(1s), krylov=$spec_krylovdim, tol=$spec_tol",
            isnothing(spec_tol_sweep1) ? "" : " (sw1=$spec_tol_sweep1)",
            ", collocation=$spec_collocation, init=$spec_init_guess, endpoint=$spec_endpoint, solver=$spec_solver, shifted_mpo=$spec_shifted_mpo",
            isempty(spec_tag) ? "" : ", tag=$spec_tag",
            (spec_interior_n > 0 || spec_diag) ? ", interior=$spec_interior_n, diag=$spec_diag" : "")
    println("fig2 config          = shifted_mpo=$fig2_shifted_mpo, tdvp_log_stop_err=$tdvp_log_stop_err")
    println("solver diagnostics   = $solver_diag (ITE_SOLVER_DIAG)")
    println("ref_mode             = $ref_mode (maxdim_ref = $maxdim_ref, cutoff_ref = $cutoff_ref, build_ref_only = $build_ref_only)")
    println("overlap metric       = $metric (",
            metric === :paper ? "sqrt(1 - |<ψ|ψ_ref>|)" : "sqrt(1 - |<ψ|ψ_ref>|^2)", ")")
    println("ITensors / ITensorMPS= ", pkgversion(ITensors), " / ", pkgversion(ITensorMPS))
    println("Julia / Threads/BLAS = ", VERSION, " / ", Threads.nthreads(), " / ", BLAS.get_num_threads(),
            " (threaded_blocksparse=", ITensors.using_threaded_blocksparse(), ")")
    println()

    sites = siteinds("S=1/2", N; conserve_qns = conserve_qns)
    H = heisenberg_mpo(sites)
    ψ0 = neel_mps(sites)

    # ------------------------------------------------------------------
    # 1. Ground-state energy E0 via DMRG & spectral width Λ = E_max - E0
    # ------------------------------------------------------------------
    t_dmrg = @elapsed begin
        E0, ψ_gs = dmrg_ground_state(
            H, ψ0;
            nsweeps = 12,
            maxdim = [20, 60, 120, 200, maxdim_ref],
            cutoff = cutoff_ref,
        )
    end
    Emax = heisenberg_emax(N)
    Λ = Emax - E0
    Δτ_crit = 2.0 / Λ
    @printf("DMRG E0              = %.12f (χ_gs = %d, %.2fs)\n", E0, maxlinkdim(ψ_gs), t_dmrg)
    @printf("Exact E_max          = %.12f\n", Emax)
    @printf("Spectral width Λ     = %.12f -> Heun Δτ_crit = 2/Λ = %.8f\n", Λ, Δτ_crit)
    H_s = heisenberg_mpo(sites; shift = E0)
    @printf("shifted MPO H_s      : maxlinkdim = %d, <ψ_gs|H_s|ψ_gs> = %.2e\n\n",
            maxlinkdim(H_s), mps_energy(ψ_gs, H_s))

    # Write metadata for plotting scripts (including Fig. 2 stability thresholds)
    # Use atomic write via PID-tagged temporary file so concurrent jobs sharing outdir do not collide
    meta_tmp = joinpath(outdir, "compare_meta.tmp.$(getpid()).csv")
    meta_dst = joinpath(outdir, "compare_meta.csv")
    open(meta_tmp, "w") do io
        println(io, "N,tau_max,P,E0,Emax,Lambda,dtau_crit,cutoff,maxdim,ref_mode,metric")
        @printf(io, "%d,%.10e,%d,%.12f,%.12f,%.12f,%.10e,%.2e,%d,%s,%s\n",
                N, τmax, P, E0, Emax, Λ, Δτ_crit, cutoff, maxdim, ref_mode, metric)
    end
    mv(meta_tmp, meta_dst; force = true)

    # ------------------------------------------------------------------
    # 2. Benchmark Arm Selection and Skip Logic
    # ------------------------------------------------------------------
    skip_existing = get(ENV, "ITE_SKIP_EXISTING", "0") in ("1", "true", "yes")

    parse_int_list(s::AbstractString) = [
        parse(Int, strip(x)) for x in split(s, ",")
        if !isempty(strip(x)) && parse(Int, strip(x)) > 0
    ]

    function csv_is_complete(path::AbstractString; min_rows::Int = 1)
        isfile(path) || return false
        try
            lines = readlines(path)
            return count(l -> !isempty(strip(l)), lines) > min_rows
        catch
            return false
        end
    end

    trap_ns = parse_int_list(get(ENV, "ITE_TRAPEZOID_NS", "4,8,16"))
    spec_ps = parse_int_list(get(ENV, "ITE_SPECTRAL_PS", "4,6"))
    heun_ns = parse_int_list(get(ENV, "ITE_HEUN_NS", "2,4,8,16"))
    tdvp_log_ns = parse_int_list(get(ENV, "ITE_TDVP_LOG_NS", "2,4,8,16"))

    need_trap = Int[]
    need_spec = Int[]
    need_tdvp = false
    need_heun = Int[]
    need_tdvp_log = Int[]

    if run_figs in ("both", "1", "fig1")
        for nper in trap_ns
            p = joinpath(outdir, trap_csv_name(nper))
            if !(skip_existing && csv_is_complete(p; min_rows = P))
                push!(need_trap, nper)
            else
                nlines = count(!isempty, readlines(p)) - 1
                println("[SKIP] Trapezoid n=$nper: $p already exists ($nlines rows).")
            end
        end
        for p in spec_ps
            cp = joinpath(outdir, spec_csv_name(p))
            if !(skip_existing && csv_is_complete(cp; min_rows = P))
                push!(need_spec, p)
            else
                nlines = count(!isempty, readlines(cp)) - 1
                println("[SKIP] Spectral p=$p: $cp already exists ($nlines rows).")
            end
        end
        if run_tdvp
            cp = joinpath(outdir, "compare_tdvp.csv")
            if !(skip_existing && csv_is_complete(cp; min_rows = 10))
                need_tdvp = true
            else
                println("[SKIP] Uniform TDVP: $cp already exists.")
            end
        end
    end

    if run_figs in ("both", "2", "fig2")
        for nper in heun_ns
            p = joinpath(outdir, "compare_heun_n$(nper).csv")
            if !(skip_existing && csv_is_complete(p; min_rows = 2))
                push!(need_heun, nper)
            else
                println("[SKIP] Explicit Heun n=$nper: $p already exists.")
            end
        end
        for nper in tdvp_log_ns
            p = joinpath(outdir, "compare_tdvp_log_n$(nper).csv")
            if !(skip_existing && csv_is_complete(p; min_rows = 2))
                push!(need_tdvp_log, nper)
            else
                println("[SKIP] Log-TDVP n=$nper: $p already exists.")
            end
        end
    end

    any_needed = build_ref_only || !isempty(need_trap) || !isempty(need_spec) || need_tdvp || !isempty(need_heun) || !isempty(need_tdvp_log)

    if !any_needed
        println("\nAll requested benchmark curves are complete in $outdir. Skipping evolution.")
    else
        # ------------------------------------------------------------------
        # 3. JIT warmup (untimed)
        # ------------------------------------------------------------------
        Trapezoid.trapezoid_step(
            H_s, ψ0, 0.05;
            shift = 0.0, maxdim = 32, cutoff = 1e-8,
            nsweeps = trap_nsweeps, krylovdim = trap_krylovdim,
            gmres_tol = trap_tol, init_guess = trap_init_guess,
            spectral_width = Λ,
            normalize_state = true
        )
        Spectral.spectral_step(H_s, ψ0, 0.05; p = 2, collocation = spec_collocation,
                               shift = 0.0, spectral_width = Λ,
                               maxdim = 32, cutoff = 1e-8, nsweeps = 2,
                               nsweeps_1site = spec_nsweeps_1site,
                               krylovdim = 10, gmres_tol = spec_tol,
                               tol_sweep1 = spec_tol_sweep1,
                               init_guess = spec_init_guess,
                               endpoint = spec_endpoint,
                               solver = spec_solver)
        Heun.heun_step(H_s, ψ0, 0.01; shift = 0.0, maxdim = 32, cutoff = 1e-8)
        tdvp(H_s, -0.05, ψ0; nsteps = 1, maxdim = 32, cutoff = 1e-8, normalize = true)
        println("(JIT warmup complete)\n")
        flush(stdout)

        # ------------------------------------------------------------------
        # 4. High-precision MPS Reference Trajectory |ψ_ref(τ)⟩
        # ------------------------------------------------------------------
        all_active_ns = vcat(need_trap, need_heun, need_tdvp_log)
        default_n_ref = isempty(all_active_ns) ? 4 : max(4, maximum(all_active_ns))
        n_ref = parse(Int, get(ENV, "ITE_N_REF", string(default_n_ref)))

        refs = Dict{Float64, MPS}()
        cache_to_load = ""
        if !build_ref_only || skip_existing
            for cand_n in (16, 8, 4)
                cand_path = joinpath(outdir, "refs_cache_v3_n$(cand_n).jls")
                if cand_n >= n_ref && isfile(cand_path)
                    cache_to_load = cand_path
                    break
                end
            end
        end

        if !isempty(cache_to_load)
            println("-"^84)
            println("Loading MPS reference trajectory from cache: $cache_to_load")
            println("-"^84)
            try
                raw_refs = open(deserialize, cache_to_load)
                if !isempty(raw_refs) && hasqns(first(values(raw_refs))) != conserve_qns
                    @warn "Cached reference ($cache_to_load) QN setting ($(hasqns(first(values(raw_refs))))) mismatches conserve_qns=$conserve_qns; recomputing."
                else
                    for (k, ψ_r) in raw_refs
                        refs[k] = replace_siteinds(ψ_r, sites)
                    end
                    println("Loaded $(length(refs)) reference checkpoints from cache (siteinds aligned).\n")
                end
            catch e
                @warn "Failed to deserialize reference cache ($cache_to_load); will recompute." exception = e
                refs = Dict{Float64, MPS}()
            end
        end

        if isempty(refs)
            println("-"^84)
            println("Building MPS reference trajectory |ψ_ref(τ)⟩ (n_ref = $n_ref, mode = $ref_mode, H_s)")
            println("-"^84)
            checkpoints = build_reference_checkpoints(
                edges, Δτ_tdvp;
                n_ref = n_ref,
                include_tdvp_checkpoints = need_tdvp,
                τmax_tdvp = τmax_tdvp
            )
            ψ_ref = copy(ψ0)
            τ_prev = 0.0
            t_ref_tot = 0.0
            for (idx, τ_next) in enumerate(checkpoints)
                dτ = τ_next - τ_prev
                te = @elapsed begin
                    ψ_ref = advance_ref_interval(
                        H_s, ψ_ref, dτ;
                        Λ, ref_mode, maxdim_ref, cutoff_ref
                    )
                end
                t_ref_tot += te
                refs[tau_key(τ_next)] = ψ_ref
                τ_prev = τ_next
                if idx == 1 || idx == length(checkpoints) || idx % 16 == 0
                    @printf("  ref checkpoint %3d/%3d: τ=%9.4f dτ=%8.4f χ_ref=%3d E=%.10f t=%.2fs\n",
                            idx, length(checkpoints), τ_next, dτ, maxlinkdim(ψ_ref),
                            mps_energy(ψ_ref, H), t_ref_tot)
                    flush(stdout)
                end
            end
            println()

            cache_save_path = joinpath(outdir, "refs_cache_v3_n$(n_ref).jls")
            cache_tmp_path = joinpath(outdir, "refs_cache_v3_n$(n_ref).tmp.$(getpid()).jls")
            try
                open(io -> serialize(io, refs), cache_tmp_path, "w")
                mv(cache_tmp_path, cache_save_path; force = true)
                println("Saved $(length(refs)) reference checkpoints to cache: $cache_save_path\n")
            catch e
                @warn "Failed to save reference cache" exception = e
                isfile(cache_tmp_path) && rm(cache_tmp_path; force = true)
            end
        end

        if haskey(refs, tau_key(τmax))
            ψ_ref_end = refs[tau_key(τmax)]
            err_ref_gs = overlap_error(ψ_ref_end, ψ_gs; metric)
            ΔE_ref_gs = mps_energy(ψ_ref_end, H) - E0
            @printf("Reference end check (τ=%.4f vs DMRG ψ_gs): χ_ref=%d, ΔE=%.2e, err_gs=%.2e\n\n",
                    τmax, maxlinkdim(ψ_ref_end), ΔE_ref_gs, err_ref_gs)
            flush(stdout)
        end

        # ==================================================================
        # FIG. 1 BENCHMARKS: Trapezoid, Spectral, Uniform TDVP
        # ==================================================================
        if run_figs in ("both", "1", "fig1")
            # 1A. Trapezoid rule
            for nper in need_trap
                println("-"^84)
                println("Fig. 1 — Implicit Trapezoid, n = $nper substeps per panel (shifted_mpo=$trap_shifted_mpo, init=$trap_init_guess, sw=$trap_nsweeps, kr=$trap_krylovdim, tol=$trap_tol)")
                println("-"^84)
                H_trap = trap_shifted_mpo ? H_s : H
                shift_trap = trap_shifted_mpo ? 0.0 : E0
                ψ = copy(ψ0)
                τ = 0.0
                ttot = 0.0
                rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
                diag_lines = String[]
                for (j, h) in enumerate(widths), k in 1:nper
                    dt = h / nper
                    local res_t
                    te = @elapsed begin
                        res_t = Trapezoid.trapezoid_step(
                            H_trap, ψ, dt;
                            shift = shift_trap,
                            maxdim, cutoff,
                            nsweeps = trap_nsweeps,
                            krylovdim = trap_krylovdim,
                            gmres_tol = trap_tol,
                            init_guess = trap_init_guess,
                            spectral_width = Λ,
                            normalize_state = true,
                            diagnostics = solver_diag
                        )
                        ψ = res_t.state
                    end
                    τ += dt
                    if solver_diag
                        te -= res_t.info.diag.t_residual
                        push!(diag_lines, solver_diag_row(j, k, τ, dt, Λ, res_t.info.diag,
                            maxlinkdim(ψ), maxlinkdim(ψ), te))
                    end
                    ttot += te
                    tk = tau_key(τ)
                    err = haskey(refs, tk) ? overlap_error(ψ, refs[tk]; metric) : NaN
                    E_cur = mps_energy(ψ, H)
                    push!(rows, (τ, ttot, maxlinkdim(ψ), E_cur, err))
                    if k == nper
                        @printf("  panel %2d (step %3d) τ=%9.4f t=%8.2fs χ=%3d E=%.10f err=%.2e\n",
                                j, length(rows), τ, ttot, maxlinkdim(ψ), E_cur, err)
                        flush(stdout)
                    end
                end
                @printf("  [Trapezoid n=%d vs DMRG ψ_gs at τ=%.4f: err_gs=%.2e, ΔE=%.2e]\n",
                        nper, τ, overlap_error(ψ, ψ_gs; metric), mps_energy(ψ, H) - E0)
                flush(stdout)
                write_compare_csv(joinpath(outdir, trap_csv_name(nper)), rows)
                solver_diag && write_solver_diag_csv(
                    joinpath(outdir, replace(trap_csv_name(nper), ".csv" => "_solverdiag.csv")), diag_lines)
                if nper == 4 && isempty(trap_tag)
                    write_compare_csv(joinpath(outdir, "compare_trapezoid.csv"), rows)
                end
            end

            # 1B. Spectral (Gauss-Legendre collocation) with p = 4, 6 (1 solve / panel)
            for p in need_spec
                println("-"^84)
                println("Fig. 1 — Spectral Collocation, p = $p (collocation=$spec_collocation, solver=$spec_solver, init=$spec_init_guess, endpoint=$spec_endpoint, shifted_mpo=$spec_shifted_mpo)")
                println("-"^84)
                H_spec = spec_shifted_mpo ? H_s : H
                shift_spec = spec_shifted_mpo ? 0.0 : E0
                want_stage = (spec_solver === :coupled) && (spec_interior_n > 0 || spec_diag)
                ψ = copy(ψ0)
                τ = 0.0
                ttot = 0.0
                rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
                interior_rows = Tuple{Int, Int, Float64, Float64, Float64, Int}[]
                diag_rows = Tuple{Int, Float64, Float64, Int, Int, String, Float64, Float64, Vector{Float64}}[]
                solver_lines = String[]
                for (j, h) in enumerate(widths)
                    local res
                    te = @elapsed begin
                        res = Spectral.spectral_step(
                            H_spec, ψ, h;
                            p, collocation = spec_collocation,
                            shift = shift_spec, maxdim, cutoff,
                            nsweeps = spec_nsweeps,
                            nsweeps_1site = spec_nsweeps_1site,
                            krylovdim = spec_krylovdim,
                            gmres_tol = spec_tol,
                            tol_sweep1 = spec_tol_sweep1,
                            init_guess = spec_init_guess,
                            endpoint = spec_endpoint,
                            solver = spec_solver,
                            spectral_width = Λ,
                            normalize_state = true,
                            return_stage = want_stage,
                            diagnostics = solver_diag
                        )
                        ψ = res.state
                    end
                    τ_prev = τ
                    τ += h
                    if solver_diag
                        te -= res.info.diag.t_residual
                        push!(solver_lines, solver_diag_row(j, 1, τ, h, Λ, res.info.diag,
                            res.info.state_maxlinkdim, res.info.maxlinkdim, te))
                    end
                    ttot += te
                    χ_stage = res.info.maxlinkdim
                    χ_state = res.info.state_maxlinkdim
                    ψ_r = refs[tau_key(τ)]
                    err = overlap_error(ψ, ψ_r; metric)
                    E_cur = mps_energy(ψ, H)
                    push!(rows, (τ, ttot, χ_stage, E_cur, err))
                    @printf("  panel %2d h=%8.4f τ=%9.4f t=%8.2fs χ_stage=%3d (χ_state=%3d) E=%.10f err=%.2e\n",
                            j, h, τ, ttot, χ_stage, χ_state, E_cur, err)
                    if want_stage && spec_interior_n > 0
                        xs = Float64[-1.0 + 2.0 * k / spec_interior_n for k in 1:spec_interior_n]
                        poly_states = Spectral.eval_stage_mps(res.stage.Ψ, res.stage.t, xs; maxdim, cutoff)
                        for (k, x_k, ψ_poly) in zip(1:spec_interior_n, xs, poly_states)
                            nrm = norm(ψ_poly)
                            if isfinite(nrm) && nrm > 0
                                ψ_poly /= nrm
                            end
                            τ_sub = τ_prev + (h / spec_interior_n) * k
                            tk = tau_key(τ_sub)
                            err_poly = haskey(refs, tk) ? overlap_error(ψ_poly, refs[tk]; metric) : NaN
                            push!(interior_rows, (j, k, x_k, τ_sub, err_poly, maxlinkdim(ψ_poly)))
                        end
                    end
                    if want_stage && spec_diag
                        mnorms = Spectral.stage_mode_norms(res.stage.Ψ, res.stage.t)
                        rres = Spectral.stage_rel_residual(res.stage.M, res.stage.Ψ, res.stage.rhs)
                        ep_str = String(res.info.endpoint)
                        push!(diag_rows, (j, h, τ, χ_stage, χ_state, ep_str, rres, res.stage.raw_norm_ratio, mnorms))
                        modes_str = join([@sprintf("%.2e", v) for v in mnorms], ",")
                        @printf("    [diag ep=%s stage_rank=%d res=%.2e norm_ratio=%.4f modes=[%s]]\n",
                                ep_str, res.info.stage_rank, rres, res.stage.raw_norm_ratio, modes_str)
                    end
                    flush(stdout)
                end
                @printf("  [Spectral p=%d vs DMRG ψ_gs at τ=%.4f: err_gs=%.2e, ΔE=%.2e]\n",
                        p, τ, overlap_error(ψ, ψ_gs; metric), mps_energy(ψ, H) - E0)
                flush(stdout)
                write_compare_csv(joinpath(outdir, spec_csv_name(p)), rows)
                solver_diag && write_solver_diag_csv(
                    joinpath(outdir, replace(spec_csv_name(p), ".csv" => "_solverdiag.csv")), solver_lines)
                if !isempty(interior_rows)
                    open(joinpath(outdir, spec_interior_csv_name(p)), "w") do io
                        println(io, "panel,substep,x,tau,err_poly,chi_poly")
                        for (pan, sub, x_k, τ_sub, ep, cp) in interior_rows
                            @printf(io, "%d,%d,%.10e,%.10e,%.10e,%d\n", pan, sub, x_k, τ_sub, ep, cp)
                        end
                    end
                end
                if !isempty(diag_rows)
                    open(joinpath(outdir, spec_diag_csv_name(p)), "w") do io
                        println(io, "panel,h,tau,chi_stage,chi_state,endpoint,rel_residual,raw_norm_ratio,mode_norms")
                        for (pan, h_p, τ_p, cs, cst, ep_s, rr, nr, mn) in diag_rows
                            mn_s = join([@sprintf("%.3e", v) for v in mn], ";")
                            @printf(io, "%d,%.10e,%.10e,%d,%d,%s,%.10e,%.10e,%s\n",
                                    pan, h_p, τ_p, cs, cst, ep_s, rr, nr, mn_s)
                        end
                    end
                end
            end

            # 1C. Uniform-step 2-site TDVP (Δτ = 0.1) in-process via ITensorMPS.tdvp
            if need_tdvp
                println("-"^84)
                println("Fig. 1 — Uniform 2-site TDVP (Δτ = $Δτ_tdvp, in-process ITensorMPS.tdvp)")
                println("-"^84)
                nsteps_tdvp = min(round(Int, τmax_tdvp / Δτ_tdvp), tdvp_max_steps)
                ψ = copy(ψ0)
                τ = 0.0
                ttot = 0.0
                rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
                for step in 1:nsteps_tdvp
                    te = @elapsed begin
                        ψ = tdvp(
                            H, -Δτ_tdvp, ψ;
                            nsteps = 1,
                            maxdim,
                            cutoff,
                            normalize = true,
                            updater_kwargs = (; krylovdim = 20, maxiter = 50, tol = 1e-11, verbosity = 0),
                        )
                    end
                    τ = tau_key(step * Δτ_tdvp)
                    ttot += te
                    if haskey(refs, τ)
                        err = overlap_error(ψ, refs[τ]; metric)
                        E_cur = mps_energy(ψ, H)
                        push!(rows, (τ, ttot, maxlinkdim(ψ), E_cur, err))
                        if length(rows) <= 5 || length(rows) % 10 == 0 || step == nsteps_tdvp
                            @printf("  step %5d/%5d τ=%9.4f t=%8.2fs χ=%3d E=%.10f err=%.2e\n",
                                    step, nsteps_tdvp, τ, ttot, maxlinkdim(ψ), E_cur, err)
                            flush(stdout)
                        end
                    end
                end
                write_compare_csv(joinpath(outdir, "compare_tdvp.csv"), rows)
            end
        end

        # ==================================================================
        # FIG. 2 BENCHMARKS: Explicit Heun & Log-Grid TDVP (n = 2, 4, 8, 16)
        # ==================================================================
        if run_figs in ("both", "2", "fig2")
            H_f2 = fig2_shifted_mpo ? H_s : H
            shift_f2 = fig2_shifted_mpo ? 0.0 : E0

            # 2A. Explicit Heun on the logarithmic panel grid
            heun_crit_rows = Tuple{Int, Float64, Float64}[]
            for nper in need_heun
                println("-"^84)
                println("Fig. 2 (Top) — Explicit Heun on log grid, n = $nper steps per panel (shifted_mpo=$fig2_shifted_mpo)")
                println("-"^84)
                ψ = copy(ψ0)
                τ = 0.0
                ttot = 0.0
                τ_crit_first = NaN
                rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
                blown_up = false
                for (j, h) in enumerate(widths)
                    dt = h / nper
                    if isnan(τ_crit_first) && dt > Δτ_crit
                        τ_crit_first = τ + dt
                        @printf("  [stability threshold crossed at panel %d: dt=%.5f > Δτ_crit=%.5f (τ≈%.4f)]\n",
                                j, dt, Δτ_crit, τ_crit_first)
                    end
                    for k in 1:nper
                        te = @elapsed begin
                            ψ = Heun.heun_step(
                                H_f2, ψ, dt;
                                shift = shift_f2, maxdim, cutoff, normalize_state = false
                            ).state
                        end
                        τ += dt
                        ttot += te
                        nrm = norm(ψ)
                        if !isfinite(nrm) || nrm <= 0.0 || nrm > 1e12
                            @printf("  [Heun n=%d blew up at τ=%.4f (||ψ|| = %.2e); stopping curve]\n",
                                    nper, τ, nrm)
                            blown_up = true
                            break
                        end
                        ψ_r = refs[tau_key(τ)]
                        err = overlap_error(ψ, ψ_r; metric)
                        E_cur = mps_energy(ψ, H)
                        push!(rows, (τ, ttot, maxlinkdim(ψ), E_cur, err))
                        if k == nper || err > 0.5
                            @printf("  panel %2d (step %3d) τ=%9.4f dt=%7.4f t=%7.2fs χ=%3d err=%.2e\n",
                                    j, length(rows), τ, dt, ttot, maxlinkdim(ψ), err)
                            flush(stdout)
                        end
                        if err > 0.9999 && dt > 2.0 * Δτ_crit
                            blown_up = true
                            break
                        end
                    end
                    blown_up && break
                end
                push!(heun_crit_rows, (nper, Δτ_crit, τ_crit_first))
                write_compare_csv(joinpath(outdir, "compare_heun_n$(nper).csv"), rows)
            end

            if !isempty(heun_crit_rows)
                open(joinpath(outdir, "compare_heun_thresholds.csv"), "w") do io
                    println(io, "n,dtau_crit,tau_crit")
                    for (nper, dtc, tc) in heun_crit_rows
                        @printf(io, "%d,%.10e,%.10e\n", nper, dtc, tc)
                    end
                end
            end

            # 2B. Logarithmic-grid 2-site TDVP
            for nper in need_tdvp_log
                println("-"^84)
                println("Fig. 2 (Bottom) — Logarithmic-grid 2-site TDVP, n = $nper steps per panel (shifted_mpo=$fig2_shifted_mpo)")
                println("-"^84)
                ψ = copy(ψ0)
                τ = 0.0
                ttot = 0.0
                rows = Tuple{Float64, Float64, Int, Float64, Float64}[]
                failed = false
                for (j, h) in enumerate(widths)
                    dt = h / nper
                    for k in 1:nper
                        try
                            te = @elapsed begin
                                ψ = tdvp(
                                    H_f2, -dt, ψ;
                                    nsteps = 1,
                                    maxdim,
                                    cutoff,
                                    normalize = true,
                                    updater_kwargs = (; krylovdim = 30, maxiter = 100, tol = 1e-12, verbosity = 0),
                                )
                            end
                            τ += dt
                            ttot += te
                        catch e
                            @warn "Log-grid TDVP (n=$nper) failed at τ=$(τ + dt), dt=$dt" exception = e
                            failed = true
                            break
                        end
                        ψ_r = refs[tau_key(τ)]
                        err = overlap_error(ψ, ψ_r; metric)
                        E_cur = mps_energy(ψ, H)
                        push!(rows, (τ, ttot, maxlinkdim(ψ), E_cur, err))
                        hit_thresh = isfinite(tdvp_log_stop_err) && tdvp_log_stop_err > 0 &&
                                     isfinite(err) && err > tdvp_log_stop_err
                        if k == nper || hit_thresh
                            @printf("  panel %2d (step %3d) τ=%9.4f dt=%7.4f t=%7.2fs χ=%3d err=%.2e\n",
                                    j, length(rows), τ, dt, ttot, maxlinkdim(ψ), err)
                            flush(stdout)
                        end
                        if hit_thresh
                            @printf("  [Log-grid TDVP n=%d exceeded error threshold %.2e at τ=%.4f (dt=%.4f, err=%.2e); stopping curve]\n",
                                    nper, tdvp_log_stop_err, τ, dt, err)
                            flush(stdout)
                            failed = true
                            break
                        end
                    end
                    failed && break
                end
                write_compare_csv(joinpath(outdir, "compare_tdvp_log_n$(nper).csv"), rows)
            end
        end
    end

    # ------------------------------------------------------------------
    # 4. Plot Fig. 1 and Fig. 2
    # ------------------------------------------------------------------
    println("-"^84)
    println("Generating plots")
    println("-"^84)
    py = joinpath(@__DIR__, "..", ".venv", "bin", "python")
    plot_script = joinpath(@__DIR__, "plot_compare.py")
    if isfile(py)
        run(`$py $plot_script $outdir $N $τmax`)
    else
        @warn "Python venv not found at $py; run scripts/plot_compare.py manually."
    end

    println("\ndone. Data and figures written to $outdir")
end

main()
