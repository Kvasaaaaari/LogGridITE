#!/usr/bin/env julia
#
# BUG-FIG1 (agent-bridge thread t-25ce2802): rank-adaptive BUG on the Fig. 1 task of
# Zima et al., i.e. the setting of scripts/compare_heisenberg.jl (Heisenberg chain, Néel
# start, pre-shifted H_s, U(1) QN, maxdim = 200, cutoff = 1e-10, dyadic panels with n
# uniform substeps) with the stepper of ref/bug_mps.jl.
#
#   julia --project=. ref/bug_fig1.jl <arm> <n> <N> <tau_max> <P> <refs.jls> <outdir>
#
#   <arm>   bugF  global Krylov expansion before every step, reference vectors H|ψ> and
#                 H²|ψ> up to bond M7_MAXDIM (default 512)
#           bug   the same with the ITensorMPS default cap maxlinkdim(ψ) + 1, which
#                 stalls at 3-5e-3 on 16 sites (reports/m7-cost-audit-2026-12-17.md §6.2)
#   <refs.jls>  reference cache with a state at every step end; the run aborts before the
#               first step if one is missing.  For L = 100: refs_cache_v4_n16.jls (REF-V4).
#               The word none runs without a reference (err and dE_rel are NaN, no stop
#               rule): for cost pilots only
#
# Expansion and step are those of ref/m7_crossover.jl; only the bond cap of the state
# (ITE_MAXDIM) is separate from that of the expansion.  E0 comes from the same DMRG call
# as in scripts/compare_heisenberg.jl, so H_s is the operator of the archived arms.
#
# Environment (names and defaults of scripts/compare_heisenberg.jl): ITE_MAXDIM = 200,
# ITE_CUTOFF = 1e-10, ITE_MAXDIM_REF = 300 and ITE_CUTOFF_REF = 1e-12 (DMRG only),
# ITE_OVERLAP_METRIC = paper, ITE_TDVP_LOG_STOP_ERR = 0.2 (stop the arm above this error).
#
# Output in <outdir>:
#   bug_fig1_<arm>_n<n>.csv   one row per step (BUG_FIG1_HEADER), flushed.  err is the overlap
#       error, dE_rel = (E - E_ref) / |E0| at the same tau; trunc_sum / trunc_max the
#       discarded weight of the truncation sweep over all bonds / at the worst bond;
#       chi_exp the bond after the expansion, chi_aug before the truncation;
#       frac_restart the fraction of local exponentials that needed more than one Krylov
#       space (m_K >= krylovdim), frac_unconverged those that also ran out of restarts;
#       wall_s the step without the error and energy evaluation; maxrss_mib the peak of
#       the process so far
#   ckpt_<arm>_n<n>.jls       state after the last step; a rerun of the same command and
#       commit continues from it (for a job that hit its time limit)
#   compare_meta.csv, manifest-bug.txt (one line per process)

using ImaginaryTimeEvo
using ITensors, ITensorMPS
using LinearAlgebra
using Printf
using Serialization

include(joinpath(@__DIR__, "m7_crossover.jl"))   # _expand, EXP_KW, MAXDIM, provenance, BUGMPS, heisenberg_common.jl

NDTensors.Strided.disable_threads()

const BUG_FIG1_HEADER = "panel,substep,tau,dt,dt_Lambda,err,dE_rel,E,chi,chi_exp,chi_aug,trunc_sum,trunc_max," *
    "n_local,nmatvec,mK_max,mK_mean,frac_restart,frac_unconverged,wall_s,t_expand,t_evolve,t_basis,t_env,t_trunc,maxrss_mib"

tau_key(τ::Real) = round(Float64(τ); digits = 10)     # keys of the cache (scripts/compare_heisenberg.jl)

function bug_fig1_step(arm, H_s, ψ, dt; maxdim, cutoff)
    arm in ("bug", "bugF") || throw(ArgumentError("unknown arm $arm (use bugF or bug)"))
    t_expand = @elapsed ψe = _expand(H_s, ψ, cutoff; full = arm == "bugF")
    r = rank_adaptive_bug_step(H_s, ψe, dt; maxdim, cutoff, EXP_KW...)
    return r.state, (; chi_exp = maxlinkdim(ψe), t_expand, r.log, r.info...)
end

function fig1_model(N; maxdim_ref = 300, cutoff_ref = 1e-12)
    sites = siteinds("S=1/2", N; conserve_qns = true)
    H = heisenberg_mpo(sites)
    ψ0 = neel_mps(sites)
    E0, _ = dmrg_ground_state(H, ψ0; nsweeps = 12, maxdim = [20, 60, 120, 200, maxdim_ref], cutoff = cutoff_ref)
    Emax = heisenberg_emax(N)
    return (; N, sites, H, H_s = heisenberg_mpo(sites; shift = E0), ψ0, E0, Emax, Λ = Emax - E0)
end

# (panel, substep, tau, dt) of every step
fig1_steps(τmax, P, n) = [
    (; panel = j, substep = k, tau = a + k * (b - a) / n, dt = (b - a) / n)
    for (j, (a, b)) in enumerate(zip(panel_edges(τmax, P)[1:(end - 1)], panel_edges(τmax, P)[2:end])) for k in 1:n
]

function load_refs(path, sites, steps)
    raw = open(deserialize, path)
    absent = [s.tau for s in steps if !haskey(raw, tau_key(s.tau))]
    isempty(absent) || error("$path has no reference at tau = $(join(absent, ", "))")
    return Dict(tau_key(s.tau) => replace_siteinds(raw[tau_key(s.tau)], sites) for s in steps)
end

# atomic, so that a job killed while writing leaves the previous checkpoint
function save_ckpt(path, ck)
    tmp = "$path.tmp.$(getpid())"
    serialize(tmp, ck)
    mv(tmp, path; force = true)
end

"""
    run_bug_fig1(m, refs, arm, n; τmax, P, outdir, ...) -> "complete" | "stopped"

One arm; `refs = nothing` skips the errors and the stop rule.  `max_steps` ends the run
early with status "paused" (tests).
"""
function run_bug_fig1(m, refs, arm, n; τmax, P, outdir, maxdim = 200, cutoff = 1e-10,
        metric = :paper, stop_err = 0.2, max_steps = typemax(Int))
    steps = fig1_steps(τmax, P, n)
    csv = joinpath(outdir, "bug_fig1_$(arm)_n$(n).csv")
    ckpt = joinpath(outdir, "ckpt_$(arm)_n$(n).jls")
    config = (; arm, n, m.N, τmax, P, maxdim, cutoff, expand_maxdim = MAXDIM, commit = COMMIT_TAG)
    done, ψ, status = 0, copy(m.ψ0), "complete"
    if isfile(ckpt)
        ck = deserialize(ckpt)
        ck.config == config || error("$ckpt belongs to another run; use a new directory:\n  $(ck.config)\n  $config")
        done, ψ, status = ck.done, replace_siteinds(ck.ψ, m.sites), ck.status
        lines = readlines(csv)[1:(done + 1)]           # a row without its checkpoint is redone
        write(csv, join(lines, '\n') * "\n")
        println("continuing $arm n = $n after step $done of $(length(steps)) (status $status)")
        status == "stopped" && return status
    elseif isfile(csv)
        error("$csv exists without a checkpoint; use a new directory")
    end
    io = open_csv(csv, BUG_FIG1_HEADER)
    for i in (done + 1):length(steps)
        i - done > max_steps && (status = "paused"; break)
        (; panel, substep, tau, dt) = steps[i]
        wall = @elapsed (ψ, st) = bug_fig1_step(arm, m.H_s, ψ, dt; maxdim, cutoff)
        E = mps_energy(ψ, m.H)
        err = dE = NaN
        if !isnothing(refs)
            ψ_ref = refs[tau_key(tau)]
            err = overlap_error(ψ, ψ_ref; metric)
            dE = (E - mps_energy(ψ_ref, m.H)) / abs(m.E0)
        end
        S = summarize_local_solves(st.log)
        restart = count(>=(EXP_KW.krylovdim), st.log.m_K) / S.n_local
        rss = peak_rss_mib()
        @printf(io, "%d,%d,%.10e,%.10e,%.6e,%.6e,%.6e,%.12f,%d,%d,%d,%.6e,%.6e,%d,%d,%d,%.4f,%.6f,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f\n",
            panel, substep, tau, dt, dt * m.Λ, err, dE, E, st.chi, st.chi_exp, st.chi_aug, st.trunc_sum, st.trunc_max,
            S.n_local, S.nmatvec, S.mK_max, S.mK_mean, restart, S.frac_unconverged,
            wall, st.t_expand, st.t_evolve, st.t_basis, st.t_env, st.t_trunc, rss)
        flush(io)
        # written as !(err <= x) so that a NaN stops the arm too
        status = !isnothing(refs) && !(err <= stop_err) ? "stopped" : "complete"
        save_ckpt(ckpt, (; config, done = i, ψ, status))
        if substep == n || status == "stopped"
            @printf("  %-4s n=%d panel %2d step %3d tau=%9.4f err=%.3e dE=%.1e chi=%d/%d/%d mK_max=%d trunc=%.1e wall=%.1fs rss=%.0fMiB\n",
                arm, n, panel, i, tau, err, dE, st.chi, st.chi_exp, st.chi_aug, S.mK_max, st.trunc_sum, wall, rss)
            flush(stdout)
        end
        status == "stopped" && break
    end
    close(io)
    println("$arm n = $n: $status")
    return status
end

function bug_fig1_main(args)
    length(args) == 7 || error("usage: bug_fig1.jl <arm> <n> <N> <tau_max> <P> <refs.jls> <outdir>")
    arm, refs_path, outdir = args[1], args[6], args[7]
    n, N, P = parse.(Int, args[[2, 3, 5]])
    τmax = parse(Float64, args[4])
    arm in ("bug", "bugF") || error("unknown arm $arm (use bugF or bug)")
    env(name, default) = parse(typeof(default), get(ENV, name, string(default)))
    maxdim, cutoff = env("ITE_MAXDIM", 200), env("ITE_CUTOFF", 1e-10)
    metric = Symbol(lowercase(get(ENV, "ITE_OVERLAP_METRIC", "paper")))
    mkpath(outdir)
    write_manifest(outdir, args; name = "manifest-bug.txt", extra = [
        "refs=$(refs_path == "none" ? "none" : realpath(refs_path))", "refs_bytes=$(filesize(refs_path))",
        "maxdim=$maxdim", "cutoff=$cutoff", "expand_maxdim=$MAXDIM"])
    m = fig1_model(N; maxdim_ref = env("ITE_MAXDIM_REF", 300), cutoff_ref = env("ITE_CUTOFF_REF", 1e-12))
    @printf("%s n=%d N=%d tau_max=%g P=%d maxdim=%d cutoff=%.0e expand_maxdim=%d E0=%.12f Lambda=%.6f commit=%s\n",
        arm, n, N, τmax, P, maxdim, cutoff, MAXDIM, m.E0, m.Λ, COMMIT_TAG)
    refs = refs_path == "none" ? nothing : load_refs(refs_path, m.sites, fig1_steps(τmax, P, n))
    meta = joinpath(outdir, "compare_meta.csv")
    tmp = "$meta.tmp.$(getpid())"                      # several arms share outdir
    open(tmp, "w") do io
        println(io, "N,tau_max,P,E0,Emax,Lambda,dtau_crit,cutoff,maxdim,ref_mode,metric")
        @printf(io, "%d,%.10e,%d,%.12f,%.12f,%.12f,%.10e,%.2e,%d,%s,%s\n",
            N, τmax, P, m.E0, m.Emax, m.Λ, 2 / m.Λ, cutoff, maxdim, "cache", metric)
    end
    mv(tmp, meta; force = true)
    # untimed warm-up (compilation): two steps from the product state
    ψw = m.ψ0
    for _ in 1:2
        ψw, _ = bug_fig1_step(arm, m.H_s, ψw, 0.05; maxdim = 32, cutoff = 1e-8)
    end
    run_bug_fig1(m, refs, arm, n; τmax, P, outdir, maxdim, cutoff, metric,
        stop_err = env("ITE_TDVP_LOG_STOP_ERR", 0.2))
end

if abspath(PROGRAM_FILE) == @__FILE__
    bug_fig1_main(ARGS)
end
