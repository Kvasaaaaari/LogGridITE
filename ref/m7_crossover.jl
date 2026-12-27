#!/usr/bin/env julia
#
# M7 pre-gate probe (COLLAB.md §7): equal-accuracy cost of log-grid steppers
#
#   trap     implicit trapezoid           src/trapezoid.jl  (2-site linsolve, GMRES)
#   spec4/6  coupled Gauss-Legendre p=4/6 src/spectral.jl   (stage MPS, 2x2s+1x1s)
#   trap_sw4 trap with nsweeps = 4       (e5 tier: global-residual floor check)
#   trap_sw1 trap with nsweeps = 1       (the METTS production setting; pilot only)
#   spec6_sw4 spec6 with 4 two-site + 1 one-site sweeps (same)
#   tdvp2    2-site TDVP                  ITensorMPS.tdvp   (symmetric sweep, Lanczos exp)
#   tdvp1    1-site TDVP + global Krylov  ITensorMPS.tdvp + ITensorMPS.expand (no truncation)
#   tdvp1t   tdvp1 + truncate!(maxdim, cutoff) after every step
#   bug      rank-adaptive BUG + expand   ref/bug_mps.jl  (global Krylov expansion every step)
#   bug1x    rank-adaptive BUG, expand only while maxlinkdim(ψ) == 1 (product start)
#   pbug     parallel BUG + expand        ref/bug_mps.jl  (serial; `<pbug variant>_mt` threaded)
#   pbug1x   parallel BUG, expand only while maxlinkdim(ψ) == 1
#   <m>F     any of tdvp1/tdvp1t/bug/pbug/bug1x/pbug1x with the uncapped expansion
#            (Krylov reference vectors at maxdim = MAXDIM instead of maxlinkdim(ψ) + 1)
#   <m>_mt   pbug, pbugF, pbug1x, pbug1xF with the L local evolutions on
#            Threads.nthreads() threads (PBUG multi-core column; set JULIA_NUM_THREADS)
#
# on the logarithmic panel grid of Zima et al. (panel_edges(τmax, P), n uniform
# substeps per panel), for
#
#   heis16   L = 16 spin-1/2 Heisenberg (d = 2, U(1) Sz), Néel start
#   hub8     L = 8 Fermi-Hubbard t = 1, U = 4, half filling (d = 4, U(1)xU(1)), Néel start
#
# Every run is checked against an exact reference: the full 4^8 = 2^16 = 65536
# state vector evolved with KrylovKit.exponentiate (tol 1e-14) using the same
# MPO tensors (fermion signs included).  The error metric is the repository's
# overlap error sqrt(1 - |<ψ|ψ_ex>|^2) (heisenberg_common.jl), maximised over
# the panel edges; each run also logs ΔE/|E0|, σ_H^2, χ, total operator
# applications, m_K statistics, the Krylov-ceiling fraction and (trap/spec)
# the global linear residual.
#
# Modes (run from the repository root, JULIA_NUM_THREADS=1, BLAS 1 thread):
#   julia --project=. ref/m7_crossover.jl pilot  <model> <horizon> <outdir>   [M7_PILOT_METHODS=trap,spec6]
#   julia --project=. ref/m7_crossover.jl scan   <model> <horizon> <tier> <outdir> <method>...
#   julia --project=. ref/m7_crossover.jl time   <model> <horizon> <tier> <outdir> <method> <n> <reps>
#   julia --project=. ref/m7_crossover.jl batch  <jobfile>
#
#   horizon: short (τmax = 1, P = 5) or long (τmax = 64, P = 10)
#   tier:    e3 (target 1e-3, cutoff 1e-10) or e5 (target 1e-5, cutoff 1e-13)
#   env:     M7_NMIN / M7_NMAX bound the scanned substep counts; M7_CUTOFF overrides
#            the tier cutoff; M7_CACHE is the reference-vector cache directory;
#            M7_PILOT_NS (default 1,4) lists the pilot substep counts
#
# batch: one process runs the pilot/scan lines of <jobfile> in order,
#   "[KEY=VAL ...] pilot|scan <args as above>", '#' comments allowed; KEY=VAL is set
#   for that job only (JULIA_NUM_THREADS / OPENBLAS_NUM_THREADS / MKL_NUM_THREADS are
#   fixed at process start, so a line setting them is skipped and marked failed).  Each job's output is appended to <outdir>/log.txt.  A job is
#   claimed by creating <jobfile>.claims/<line> (atomic mkdir), so several processes
#   on the same <jobfile> share the list as a work queue in file order; <line>/done
#   marks a finished job, <line>/failed one that threw (the batch goes on).  A process
#   that is killed leaves its job claimed without done: remove that claim to rerun it.
#   Start batch processes through scripts/jrun (.claude/hooks/jrun_guard.py).
#
# time: rows go to <outdir>/time_runs.csv.part and are renamed to time_runs.csv after
#   the last rep (ref/m7_crossover_time.sh treats a time_runs.csv as complete).
#
# Run CSV columns after `commit` (since R-34/R-35): `numops` (KrylovKit's count; `nmatvec`
# is the operator calls actually made, see src/solver_diagnostics.jl) and `cutoff` (the
# truncation cutoff used, M7_CUTOFF or the tier default).  Older files end at `commit`,
# and their `nmatvec` is KrylovKit's numops.
#
# peak_rss_mib is Sys.maxrss() when the row is written: the peak of the whole process
# so far, so in batch mode it includes earlier jobs of the same process.
# commit is the repository commit the process ran (12 hex digits; "+dirty<k>" when
# `git status --porcelain` listed k entries; from ./COMMIT in a `git archive` tree,
# as on Colab).  Rows written before this column existed have none: they ran
# from an uncommitted working tree.  Every pilot/scan/time process also appends one
# provenance line (platform, host, cpu, commit, dirty, julia, threads, heap hint,
# depot, JRUN_SLOTS, pid, argv) to <outdir>/manifest-m7.txt.
#
# Not production code (AGENTS.md: experimental code lives in ref/).
using ImaginaryTimeEvo
using ITensors, ITensorMPS
using KrylovKit: KrylovKit
using LinearAlgebra
using Printf
using Serialization
using Statistics

include(joinpath(@__DIR__, "..", "test", "mps_bench", "heisenberg_common.jl"))
include(joinpath(@__DIR__, "bug_mps.jl"))
using .BUGMPS

BLAS.set_num_threads(1)
ITensors.disable_threaded_blocksparse()

const MAXDIM = parse(Int, get(ENV, "M7_MAXDIM", "512"))   # 512 never binds for the M7 models (full rank <= 256 x p)

# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
function hubbard_opsum(L; t = 1.0, U = 4.0, shift = 0.0)
    os = OpSum()
    for j in 1:(L - 1), σ in ("up", "dn")
        os += -t, "Cdag$σ", j, "C$σ", j + 1
        os += -t, "Cdag$σ", j + 1, "C$σ", j
    end
    for j in 1:L
        os += U, "Nupdn", j
    end
    if shift != 0.0
        for j in 1:L
            os += -shift / L, "Id", j
        end
    end
    return os
end

function build_model(model::String)
    if model == "heis16"
        L = 16
        sites = siteinds("S=1/2", L; conserve_qns = true)
        H = heisenberg_mpo(sites)
        ψ0 = neel_mps(sites)
        E0, _ = dmrg(H, random_mps(sites, [isodd(j) ? "Up" : "Dn" for j in 1:L]; linkdims = 16);
            nsweeps = 12, maxdim = [32, 64, 128, 256], cutoff = 1e-14, outputlevel = 0)
        Emax = heisenberg_emax(L)
        H_s = heisenberg_mpo(sites; shift = E0)
        return (; model, L, d = 2, sites, H, H_s, ψ0, E0, Emax)
    elseif model == "hub8"
        L = 8
        sites = siteinds("Electron", L; conserve_qns = true)
        H = MPO(hubbard_opsum(L), sites)
        st = [isodd(j) ? "Up" : "Dn" for j in 1:L]
        ψ0 = MPS(sites, st)
        E0, _ = dmrg(H, random_mps(sites, st; linkdims = 16);
            nsweeps = 14, maxdim = [32, 64, 128, 256], cutoff = 1e-14, outputlevel = 0)
        mH = MPO(-hubbard_opsum(L), sites)
        # E_max in the half-filled Sz = 0 sector reached by the dynamics
        Emneg, _ = dmrg(mH, random_mps(sites, st; linkdims = 16);
            nsweeps = 14, maxdim = [32, 64, 128, 256], cutoff = 1e-14, outputlevel = 0)
        Emax = -Emneg
        H_s = MPO(hubbard_opsum(L; shift = E0), sites)
        return (; model, L, d = 4, sites, H, H_s, ψ0, E0, Emax)
    end
    throw(ArgumentError("unknown model $model"))
end

horizon_grid(h::String) = h == "short" ? (1.0, 5) : h == "long" ? (64.0, 10) :
    throw(ArgumentError("unknown horizon $h"))
# M7_CUTOFF overrides the tier cutoff (floor checks only; the tier target is unchanged)
function tier_cutoff(t::String)
    eps, cut = t == "e3" ? (1e-3, 1e-10) : t == "e5" ? (1e-5, 1e-13) :
        throw(ArgumentError("unknown tier $t"))
    return eps, haskey(ENV, "M7_CUTOFF") ? parse(Float64, ENV["M7_CUTOFF"]) : cut
end

# ---------------------------------------------------------------------------
# exact reference on the full Hilbert space
# ---------------------------------------------------------------------------
function full_vector(ψ::MPS, sites)
    T = ψ[1]
    for j in 2:length(ψ)
        T *= ψ[j]
    end
    return vec(Array(dense(T), removeqns.(sites)...))
end

function mpo_action(H::MPO, sites)
    Hd = [dense(H[j]) for j in eachindex(H)]
    sd = [removeqns(s) for s in sites]
    return function (v::AbstractVector)
        y = itensor(copy(v), sd...)
        for j in eachindex(Hd)
            y *= Hd[j]
        end
        return vec(Array(noprime(y), sd...))
    end
end

function reference(m, τmax, P; cache_dir)
    path = joinpath(cache_dir, "ref_$(m.model)_tau$(τmax)_P$(P).jls")
    isfile(path) && return deserialize(path)
    edges = panel_edges(τmax, P)
    A = mpo_action(m.H_s, m.sites)
    v = full_vector(m.ψ0, m.sites)
    v ./= norm(v)
    refs = [copy(v)]
    for k in 2:length(edges)
        v, info = KrylovKit.exponentiate(A, -(edges[k] - edges[k - 1]), v;
            ishermitian = true, tol = 1e-14, krylovdim = 40, maxiter = 1000)
        info.converged >= 1 || @warn "reference exponentiate not converged" k
        v ./= norm(v)
        push!(refs, copy(v))
    end
    mkpath(cache_dir)
    # atomic: parallel batch processes may build the same reference
    tmp = "$(path).tmp.$(getpid())"
    serialize(tmp, refs)
    mv(tmp, path; force = true)
    return refs
end

# ---------------------------------------------------------------------------
# steppers: each returns (state, stats) with stats a NamedTuple
# ---------------------------------------------------------------------------
const TDVP_KW = (; krylovdim = 30, tol = 1e-12, ishermitian = true)
const EXP_KW = (; krylovdim = 30, tol = 1e-12)

# Global Krylov subspace expansion (Yang & White 2020).  Default: the
# ITensorMPS cap on the Krylov reference vectors, maxdim = maxlinkdim(ψ) + 1,
# so the expanded bond is at most ~3χ.  `full = true` (methods ending in F):
# no cap (maxdim = MAXDIM); the expanded bond then reaches ~6χ or the full
# rank.  The first scan of this harness used the uncapped form for bug/pbug/
# tdvp1; those outputs are kept under outputs/m7_crossover/scan/*_oldexpand.
function _expand(H_s, ψ, cutoff; full::Bool = false)
    return expand(ψ, H_s; alg = "global_krylov", krylovdim = 2,
        apply_kwargs = (; maxdim = full ? MAXDIM : maxlinkdim(ψ) + 1, cutoff))
end

function step!(method::AbstractString, m, ψ, dt, Λ, cutoff; kd = nothing)
    threaded = occursin("_mt", method)          # pbugF_mt or the older pbug_mtF
    threaded && (method = replace(method, "_mt" => ""))
    full = endswith(method, "F")
    full && (method = chop(method))
    threaded && !(method in ("pbug", "pbug1x")) && throw(ArgumentError("_mt is for PBUG variants only"))
    if method in ("trap", "trap_sw4", "trap_sw1")
        nsw = method == "trap" ? 2 : method == "trap_sw4" ? 4 : 1
        r = trapezoid_step(m.H_s, ψ, dt; maxdim = MAXDIM, cutoff, nsweeps = nsw,
            krylovdim = something(kd, 10),
            gmres_tol = 1e-12, spectral_width = Λ, normalize_state = true, diagnostics = true)
        d = r.info.diag
        return r.state, (; S = d.summary, global_res = d.global_rel_residual,
            t_excl = d.t_residual, chi_aux = maxlinkdim(r.state))
    elseif method in ("spec4", "spec6", "spec6_sw4")
        p = method == "spec4" ? 4 : 6
        r = spectral_step(m.H_s, ψ, dt; p, maxdim = MAXDIM, cutoff,
            nsweeps = method == "spec6_sw4" ? 4 : 2, nsweeps_1site = 1,
            tol_sweep1 = 1e-4, gmres_tol = 1e-9, krylovdim = something(kd, 20), spectral_width = Λ,
            endpoint = :hw_auto, normalize_state = true, diagnostics = true)
        d = r.info.diag
        return r.state, (; S = d.summary, global_res = d.global_rel_residual,
            t_excl = d.t_residual, chi_aux = r.info.maxlinkdim)
    elseif method in ("tdvp2", "tdvp1", "tdvp1t")
        nsite = method == "tdvp2" ? 2 : 1
        t0 = time_ns()
        ψe = nsite == 1 ? _expand(m.H_s, ψ, cutoff; full) : ψ
        t_expand = (time_ns() - t0) / 1e9
        lg = LocalSolveLog(; krylovdim = 30, maxiter = 1)
        ψn = tdvp(m.H_s, -dt, ψe; nsteps = 1, nsite, maxdim = MAXDIM, cutoff, normalize = true,
            updater = instrumented_exponentiate_updater(lg), (observer!) = timing_observer(lg),
            updater_kwargs = TDVP_KW)
        if method == "tdvp1t"
            truncate!(ψn; maxdim = MAXDIM, cutoff)
            normalize!(ψn)
        end
        return ψn, (; S = summarize_local_solves(lg), global_res = NaN, t_excl = 0.0,
            chi_aux = maxlinkdim(ψe), t_expand)
    elseif method in ("bug", "pbug", "bug1x", "pbug1x")
        t0 = time_ns()
        once = endswith(method, "1x")
        ψe = (!once || maxlinkdim(ψ) == 1) ? _expand(m.H_s, ψ, cutoff; full) : ψ
        t_expand = (time_ns() - t0) / 1e9
        r = if method in ("bug", "bug1x")
            rank_adaptive_bug_step(m.H_s, ψe, dt; maxdim = MAXDIM, cutoff, EXP_KW...)
        else
            parallel_bug_step(m.H_s, ψe, dt; maxdim = MAXDIM, cutoff, threaded, EXP_KW...)
        end
        return r.state, (; S = summarize_local_solves(r.log), global_res = NaN, t_excl = 0.0,
            chi_aux = r.info.chi_aug, t_expand)
    end
    throw(ArgumentError("unknown method $method"))
end

# ---------------------------------------------------------------------------
# one trajectory on the log grid
# ---------------------------------------------------------------------------
function variance(H_s, ψ)
    nn = real(inner(ψ, ψ))
    e = real(inner(ψ', H_s, ψ)) / nn
    return real(inner(H_s, ψ, H_s, ψ)) / nn - e^2
end

# `panels`: the panels to run, in order (default all; the timing warm-up runs a subset).
function run_trajectory(method, m, refs, τmax, P, n, cutoff; perstep_io = nothing, label = "", kd = nothing,
        panels = 1:P)
    edges = panel_edges(τmax, P)
    Λ = m.Emax - m.E0
    ψ = copy(m.ψ0)
    wall = 0.0
    nmatvec = 0
    numops = 0
    mK_max = 0
    mK_sum = 0.0
    nloc = 0
    n_ceiling = 0.0
    fin_res_max = 0.0
    gres_max = 0.0
    chi_max = 1
    chi_aux_max = 1
    t_split = zeros(4)          # env, matvec, gmres_other, factor
    t_expand = 0.0
    errs = Float64[]
    rows = NamedTuple[]
    failed = ""
    for k in panels
        dt = (edges[k + 1] - edges[k]) / n
        for s in 1:n
            t0 = time_ns()
            local st
            try
                ψ, st = step!(method, m, ψ, dt, Λ, cutoff; kd)
            catch err
                failed = sprint(showerror, err)[1:min(end, 120)]
                break
            end
            w = (time_ns() - t0) / 1e9 - st.t_excl
            wall += w
            S = st.S
            nmatvec += S.nmatvec
            numops += S.numops
            mK_max = max(mK_max, S.mK_max)
            mK_sum += S.mK_mean * S.n_local
            nloc += S.n_local
            n_ceiling += S.frac_at_ceiling * S.n_local
            fin_res_max = max(fin_res_max, S.final_sweep_max_rel_local_res)
            isnan(st.global_res) || (gres_max = max(gres_max, st.global_res))
            chi_max = max(chi_max, maxlinkdim(ψ))
            chi_aux_max = max(chi_aux_max, st.chi_aux)
            t_split .+= (S.t_env, S.t_matvec, S.t_gmres_other, S.t_factor)
            haskey(st, :t_expand) && (t_expand += st.t_expand)
            if !isnothing(perstep_io)
                @printf(perstep_io, "%s,%s,%d,%d,%.10e,%.6e,%.6e,%d,%d,%.4f,%.4f,%.3e,%.3e,%d,%d,%.6e,%.6e,%.6e,%.6e,%.6e\n",
                    label, method, k, s, edges[k] + s * dt, dt, dt * Λ, S.n_local, S.mK_max, S.mK_mean,
                    S.frac_at_ceiling, S.final_sweep_max_rel_local_res, st.global_res,
                    maxlinkdim(ψ), st.chi_aux, w, S.t_env, S.t_matvec, S.t_gmres_other, S.t_factor)
                flush(perstep_io)
            end
            if !all(isfinite, (norm(ψ),))
                failed = "nonfinite"
                break
            end
        end
        isempty(failed) || break
        v = full_vector(ψ, m.sites)
        push!(errs, overlap_error(v, refs[k + 1]))
    end
    E = isempty(failed) ? real(inner(ψ', m.H, ψ)) / real(inner(ψ, ψ)) : NaN
    var = isempty(failed) ? variance(m.H_s, ψ) : NaN
    Eex = let v = refs[end]
        A = mpo_action(m.H_s, m.sites)
        real(dot(v, A(v))) + m.E0
    end
    return (;
        wall, nmatvec, numops, mK_max, mK_mean = nloc > 0 ? mK_sum / nloc : 0.0,
        frac_ceiling = nloc > 0 ? n_ceiling / nloc : 0.0, fin_res_max, gres_max,
        max_err = isempty(errs) ? NaN : (isempty(failed) ? maximum(errs) : Inf),
        final_err = isempty(errs) ? NaN : errs[end],
        E_relerr = abs(E - Eex) / abs(m.E0), var, chi_max, chi_aux_max,
        dtΛ_max = (edges[end] - edges[end - 1]) / n * Λ, t_split, t_expand, failed,
    )
end

const RUN_HEADER = "model,horizon,tier,method,n,rep,wall_s,nmatvec,mK_max,mK_mean,frac_ceiling,final_sweep_max_rel_local_res,max_global_res,max_err,final_err,E_relerr,var_H,chi_max,chi_aux_max,dtLambda_max,t_env,t_matvec,t_gmres_other,t_factor,t_expand,peak_rss_mib,failed,commit,numops,cutoff"

function provenance()
    root = dirname(@__DIR__)
    archived = joinpath(root, "COMMIT")
    isfile(archived) && return (commit = strip(read(archived, String)), dirty = 0)
    try
        commit = readchomp(`git -C $root rev-parse HEAD`)
        dirty = count(!isempty, split(readchomp(`git -C $root status --porcelain`), '\n'))
        return (commit = commit, dirty = dirty)
    catch
        return (commit = "unknown", dirty = -1)
    end
end
const PROV = provenance()
const COMMIT_TAG = first(PROV.commit, 12) * (PROV.dirty == 0 ? "" : "+dirty$(PROV.dirty)")

function platform()
    haskey(ENV, "M7_PLATFORM") && return ENV["M7_PLATFORM"]
    haskey(ENV, "SLURM_JOB_ID") && return "kng"
    isfile(joinpath(dirname(@__DIR__), "COMMIT")) && return "colab-highmem"
    return Sys.isapple() ? "mac" : "unknown"
end

function write_manifest(outdir, args; name = "manifest-m7.txt", extra = String[])
    open(joinpath(outdir, name), "a") do io
        hint = Base.JLOptions().heap_size_hint
        println(io, join([
            "start=$(Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))", "platform=$(platform())",
            "host=$(gethostname())", "cpu=$(replace(Sys.cpu_info()[1].model, ' ' => '_'))",
            "job=$(get(ENV, "SLURM_JOB_ID", "-"))", "commit=$(PROV.commit)", "dirty=$(PROV.dirty)",
            "julia=$(VERSION)", "threads=$(Threads.nthreads())", "blas=$(BLAS.get_num_threads())",
            "heap_size_hint=$(hint == 0 ? "none" : string(hint))",
            "depot=$(first(DEPOT_PATH))", "jrun_slots=$(get(ENV, "JRUN_SLOTS", "-"))",
            "M7_CUTOFF=$(get(ENV, "M7_CUTOFF", "-"))", "M7_NMIN=$(get(ENV, "M7_NMIN", "-"))",
            "M7_NMAX=$(get(ENV, "M7_NMAX", "-"))",
            "pid=$(getpid())", extra..., "argv=$(join(args, ' '))"], " "))
    end
end

function write_run(io, model, horizon, tier, method, n, rep, r; rss = NaN, cutoff)
    @printf(io, "%s,%s,%s,%s,%d,%d,%.6f,%d,%d,%.4f,%.6f,%.3e,%.3e,%.6e,%.6e,%.6e,%.6e,%d,%d,%.4e,%.6f,%.6f,%.6f,%.6f,%.6f,%.1f,%s,%s,%d,%.0e\n",
        model, horizon, tier, method, n, rep, r.wall, r.nmatvec, r.mK_max, r.mK_mean, r.frac_ceiling,
        r.fin_res_max, r.gres_max, r.max_err, r.final_err, r.E_relerr, r.var, r.chi_max, r.chi_aux_max,
        r.dtΛ_max, r.t_split..., r.t_expand, rss, replace(r.failed, "," => ";"), COMMIT_TAG,
        r.numops, cutoff)
    flush(io)
end

# Append to `path`, writing `header` to a new file.  An existing file must carry the
# same header: rows of a changed layout are never appended under an old header
# (before R-34/R-35 the run CSVs ended at `commit`, and `nmatvec` was KrylovKit's
# numops; see src/solver_diagnostics.jl).
function open_csv(path, header)
    if isfile(path) && filesize(path) > 0
        old = readline(path)
        old == header || error("$path has a different header; move it away or use a new outdir:\n  $old")
        return open(path, "a")
    end
    io = open(path, "w")
    println(io, header)
    return io
end

# ---------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------
const NS = (1, 2, 4, 8, 16, 32, 64)

peak_rss_mib() = Sys.maxrss() / 2^20

function main(args)
    args[1] == "batch" && return run_batch(args[2])
    return run_job(args)
end

function run_batch(jobfile)
    claims = jobfile * ".claims"
    mkpath(claims)
    jobs = [(i, strip(l)) for (i, l) in enumerate(eachline(jobfile))]
    filter!(j -> !isempty(j[2]) && !startswith(j[2], '#'), jobs)
    @printf("batch %s: %d jobs, pid %d\n", jobfile, length(jobs), getpid())
    for (i, line) in jobs
        claim = joinpath(claims, string(i))
        try
            mkdir(claim)
        catch err
            err isa Base.IOError && continue      # claimed by another process
            rethrow()
        end
        words = split(line)
        k = findfirst(w -> !occursin('=', w), words)
        k === nothing && error("line $i of $jobfile has no mode: $line")
        envs = [(kv = split(w, '='; limit = 2); String(kv[1]) => String(kv[2])) for w in words[1:(k - 1)]]
        args = String.(words[k:end])
        # thread counts are fixed at process start: a JULIA_NUM_THREADS=k line in a batch
        # would silently run on Threads.nthreads() threads
        fixed = [kv for kv in envs if kv[1] in ("JULIA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]
        if !isempty(fixed)
            @printf("[%s] SKIP %d: %s cannot change a running process (threads=%d, blas=%d); run that line as its own process\n",
                Libc.strftime("%H:%M:%S", time()), i, join(("$k=$v" for (k, v) in fixed), " "),
                Threads.nthreads(), BLAS.get_num_threads())
            flush(stdout)
            touch(joinpath(claim, "failed"))
            continue
        end
        outdir = args[1] == "pilot" ? args[4] : args[1] == "scan" ? args[5] :
            error("batch runs pilot and scan lines only: $line")
        mkpath(outdir)
        t0 = time()
        @printf("[%s] start %d: %s\n", Libc.strftime("%H:%M:%S", t0), i, line)
        flush(stdout)
        ok = true
        open(joinpath(outdir, "log.txt"), "a") do log
            redirect_stdio(; stdout = log, stderr = log) do
                println("# batch $(basename(jobfile)) line $i (pid $(getpid())): $line")
                try
                    withenv(envs...) do
                        run_job(args)
                    end
                catch err
                    ok = false
                    showerror(stdout, err, catch_backtrace())
                    println()
                end
            end
        end
        GC.gc()
        touch(joinpath(claim, ok ? "done" : "failed"))
        @printf("[%s] %s %d after %.0f s, process peak RSS %.0f MiB\n",
            Libc.strftime("%H:%M:%S", time()), ok ? "done" : "FAILED", i, time() - t0, peak_rss_mib())
        flush(stdout)
    end
    return nothing
end

function run_job(args)
    mode = args[1]
    model, horizon = args[2], args[3]
    m = build_model(model)
    τmax, P = horizon_grid(horizon)
    Λ = m.Emax - m.E0
    @printf("model=%s L=%d d=%d E0=%.12f Emax=%.12f Λ=%.6f horizon=%s τmax=%g P=%d threads=%d\n",
        model, m.L, m.d, m.E0, m.Emax, Λ, horizon, τmax, P, Threads.nthreads())
    if mode == "pilot"
        outdir = args[4]
        mkpath(outdir)
        write_manifest(outdir, args)
        refs = reference(m, τmax, P; cache_dir = get(ENV, "M7_CACHE", joinpath(outdir, "cache")))
        io = open_csv(joinpath(outdir, "pilot_perstep.csv"),
            "label,method,panel,substep,tau,dt,dtLambda,n_local,mK_max,mK_mean,frac_ceiling,final_sweep_max_rel_local_res,global_rel_residual,chi,chi_aux,wall_s,t_env,t_matvec,t_gmres_other,t_factor")
        run_io = open_csv(joinpath(outdir, "pilot_runs.csv"), RUN_HEADER)
        pilot_ns = parse.(Int, split(get(ENV, "M7_PILOT_NS", "1,4"), ","))
        for n in pilot_ns, (kd, label) in ((10, "kd10"), (20, "kd20"), (40, "kd40")), tier in ("e3",)
            _, cutoff = tier_cutoff(tier)
            for method in split(get(ENV, "M7_PILOT_METHODS", "trap,spec6"), ",")
                lab = "$(model)_$(horizon)_n$(n)_$(label)"
                r = run_trajectory(method, m, refs, τmax, P, n, cutoff; perstep_io = io, label = lab, kd)
                write_run(run_io, model, horizon, tier, "$(method)_$(label)", n, 0, r; rss = peak_rss_mib(), cutoff)
                @printf("%-14s n=%d max_err=%.3e frac_ceiling=%.3f mK_max=%d gres_max=%.2e nmatvec=%d wall=%.2f\n",
                    "$(method)_$(label)", n, r.max_err, r.frac_ceiling, r.mK_max, r.gres_max, r.nmatvec, r.wall)
            end
        end
        close(io)
        close(run_io)
    elseif mode == "scan"
        tier, outdir = args[4], args[5]
        methods = args[6:end]
        eps_target, cutoff = tier_cutoff(tier)
        mkpath(outdir)
        write_manifest(outdir, args)
        refs = reference(m, τmax, P; cache_dir = get(ENV, "M7_CACHE", joinpath(outdir, "cache")))
        io = open_csv(joinpath(outdir, "scan_runs.csv"), RUN_HEADER)
        nmax = parse(Int, get(ENV, "M7_NMAX", "64"))
        nmin = parse(Int, get(ENV, "M7_NMIN", "1"))
        @printf("scan: eps=%.0e cutoff=%.0e n in [%d, %d]\n", eps_target, cutoff, nmin, nmax)
        # resume: (method, n) points already in scan_runs.csv are not rerun
        prev = Dict{Tuple{String, Int}, Float64}()
        for line in Iterators.drop(eachline(joinpath(outdir, "scan_runs.csv")), 1)
            f = split(line, ',')
            length(f) >= 14 && (prev[(String(f[4]), parse(Int, f[5]))] = parse(Float64, f[14]))
        end
        for method in methods
            for n in NS
                n < nmin && continue
                n > nmax && break
                if haskey(prev, (method, n))
                    @printf("%-7s n=%2d already in scan_runs.csv (max_err=%.3e), skipped\n", method, n, prev[(method, n)])
                    prev[(method, n)] <= eps_target ? break : continue
                end
                r = run_trajectory(method, m, refs, τmax, P, n, cutoff)
                write_run(io, model, horizon, tier, method, n, 0, r; rss = peak_rss_mib(), cutoff)
                @printf("%-7s n=%2d max_err=%.3e final_err=%.3e var=%.2e chi=%d aux=%d nmatvec=%d wall=%.2f %s\n",
                    method, n, r.max_err, r.final_err, r.var, r.chi_max, r.chi_aux_max, r.nmatvec, r.wall, r.failed)
                flush(stdout)
                r.max_err <= eps_target && break
            end
        end
        close(io)
    elseif mode == "time"
        tier, outdir, method = args[4], args[5], args[6]
        mkpath(outdir)
        write_manifest(outdir, args)
        n, reps = parse(Int, args[7]), parse(Int, args[8])
        _, cutoff = tier_cutoff(tier)
        refs = reference(m, τmax, P; cache_dir = get(ENV, "M7_CACHE", joinpath(outdir, "cache")))
        # warm-up (JIT / TTFX excluded): panels 1, 2 and P at n = 1.  Panels 1-2 start
        # from the product state (spectral :euler / :damped initial guess, :hw endpoint);
        # panel P then has the largest step from an entangled state, which compiles the
        # stiff paths (:rhs initial guess, `_modal_endpoint` at c*Λ > 100).
        t0 = time_ns()
        run_trajectory(method, m, refs, τmax, P, 1, cutoff; panels = (1, 2, P))
        @printf("warm-up (TTFX + n=1 panels 1, 2, %d): %.2f s\n", P, (time_ns() - t0) / 1e9)
        # rows go to time_runs.csv.part, renamed to time_runs.csv after the last rep, so an
        # interrupted job (e.g. a SLURM timeout) never leaves a time_runs.csv with fewer reps
        part = joinpath(outdir, "time_runs.csv.part")
        io = open(part, "w")
        println(io, RUN_HEADER)
        for rep in 1:reps
            GC.gc()
            r = run_trajectory(method, m, refs, τmax, P, n, cutoff)
            rss = peak_rss_mib()
            write_run(io, model, horizon, tier, method, n, rep, r; rss, cutoff)
            @printf("%-7s n=%d rep=%d wall=%.3f max_err=%.3e rss=%.0f MiB\n", method, n, rep, r.wall, r.max_err, rss)
            flush(stdout)
        end
        close(io)
        mv(part, joinpath(outdir, "time_runs.csv"); force = true)
    else
        throw(ArgumentError("unknown mode $mode"))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
