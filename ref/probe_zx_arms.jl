#!/usr/bin/env julia
#
# METTS-B: single-step Z/X arm probe for the β = 128 paired Z↔X offset
# (docs/metts_runs.md §2: ΔD(Z - X) = -1.6458e-5, t = -2.83).
#
# Question: does one of four knobs move D of a single METTS step at the
# 1e-5 level?  QN-Z truncation (`maxdim_qn`), the trapezoid substep count
# (`n`), the QN shift rule (unclamped `δs = max(0, E_before)` vs the dense
# `clamp(E_before, 0, η/c)`), on Z; and `n` on X.  (X-side `maxdim` and
# `nsweeps` are already excluded by §7.4 Probe A.)
#
# States (one pair per task, from production checkpoint `chain_%04d.jls`,
# `step > 10`, in ITE_PROBE_CKPT_DIR):
#   - the checkpoint's product state, in its own basis (`direct_z` / `direct_x`);
#   - the other basis: the production arm of the first basis, collapsed with a
#     copy of the checkpoint RNG at step `next_step` (`z_prod_to_x` /
#     `x_prod_to_z`).
# Both are exactly the states the production chain evolves at steps
# `next_step` and `next_step + 1`, so the `*_prod` arms reproduce the
# production code path (test/runtests.jl, "METTS-B").
#
# Arms (same product state per basis, all at the production cfg otherwise):
#   Z: z_prod (cfg.maxdim_qn, cfg.n_sub, unclamped shift), z_mdqn<ALT>
#      (maxdim_qn = ITE_PROBE_MAXDIM_QN_ALT), z_n<N_ALT> (n = ITE_PROBE_N_ALT),
#      z_clamped (dense shift rule), z_ref (maxdim_qn = ALT and n = N_ALT);
#   X: x_prod (cfg.maxdim, cfg.n_sub), x_n<N_ALT> (also the X reference).
# Per arm: D, E_rel, peak/final χ, linsolve discarded weight (METTS-A),
# walltime (JIT excluded), PeakRSS, paired dD/dE and infidelity vs the
# basis's production arm, and infidelity vs the basis's reference arm.
# A failing non-production arm (e.g. a pole-guard error) is recorded with
# `status = error` and the task continues; the CSV is rewritten after every arm.
#
# Output (in <outdir>): probe_zx_arms_U<U>_b<β>_task<k>.csv
#
# Cluster (N_B = 29): see `hpc/anderson_metts.sbatch` header (stage
# `probe_zx_arms`).  Local smoke run: test/runtests.jl, "METTS-B".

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

const _ZX_CSV_HEADER = "task_id,basis,arm,maxdim,maxdim_qn,n_sub,qn_shift_rule,status,wall_s,peak_chi,final_chi,D,E_rel,truncerr_sum,truncerr_max,qn_bisections,max_qn_shift_ratio,max_rss_mib,dD_vs_prod,dE_vs_prod,infidelity_vs_prod,infidelity_vs_ref,ref_arm,init_provenance"

"""
    parse_zx_config(args)

`_parse_config(args)` plus the probe options `probe_bases` (`ITE_PROBE_BASES`,
default `z,x`) and `probe_maxdim_qn_alt` (`ITE_PROBE_MAXDIM_QN_ALT`, default 400).
"""
function parse_zx_config(args)
    cfg = _parse_config(args)
    raw = get(ENV, "ITE_PROBE_BASES", "z,x")
    bases = [Symbol(lowercase(strip(b))) for b in split(raw, ',') if !isempty(strip(b))]
    return merge(cfg, (; probe_bases = bases, probe_bases_raw = raw, probe_maxdim_qn_alt = _env_int("ITE_PROBE_MAXDIM_QN_ALT", 400)))
end

function _zx_options(cfg)
    bases = cfg.probe_bases
    (!isempty(bases) && all(in((:z, :x)), bases)) ||
        throw(ArgumentError("ITE_PROBE_BASES must be a comma list of z and/or x (got $(repr(cfg.probe_bases_raw)))"))
    md_qn_alt = cfg.probe_maxdim_qn_alt
    md_qn_alt > cfg.maxdim_qn ||
        throw(ArgumentError("ITE_PROBE_MAXDIM_QN_ALT=$md_qn_alt must exceed maxdim_qn=$(cfg.maxdim_qn)"))
    (cfg.probe_n_alt > 0 && cfg.probe_n_alt != cfg.n_sub) ||
        throw(ArgumentError("ITE_PROBE_N_ALT=$(cfg.probe_n_alt) must be > 0 and differ from ITE_N=$(cfg.n_sub)"))
    cfg.stepper === :trapezoid || throw(ArgumentError("probe_zx_arms supports ITE_STEPPER=trapezoid only"))
    cfg.hybrid_qn || throw(ArgumentError("probe_zx_arms needs ITE_HYBRID_QN=1 (QN-Z arms)"))
    return (; bases = unique(bases), md_qn_alt)
end

function _zx_arms(cfg, opt)
    na = cfg.probe_n_alt
    alt = opt.md_qn_alt
    z = [
        ("z_prod", cfg),
        ("z_ref", merge(cfg, (; maxdim_qn = alt, n_sub = na))),
        ("z_mdqn$(alt)", merge(cfg, (; maxdim_qn = alt))),
        ("z_n$(na)", merge(cfg, (; n_sub = na))),
        ("z_clamped", merge(cfg, (; qn_shift_rule = :clamped))),
    ]
    x = [
        ("x_prod", cfg),
        ("x_n$(na)", merge(cfg, (; n_sub = na))),
    ]
    return (; z, x, z_ref = "z_ref", x_ref = "x_n$(na)")
end

function _zx_bundle(cfg, bath)
    cache_path = _resolve_dmrg_cache_path(cfg, bath.N_B)
    isfile(cache_path) || error("probe_zx_arms needs the DMRG cache (ITE_DMRG_CACHE_PATH or <outdir> default); not found: $cache_path")
    cache = open(deserialize, cache_path)
    cache.geometry === cfg.geometry || error("DMRG cache geometry mismatch: $(cache.geometry) vs $(cfg.geometry)")
    cache.N_B == bath.N_B || error("DMRG cache N_B mismatch: $(cache.N_B) vs $(bath.N_B)")
    isapprox(cache.U, cfg.U; atol = 1e-12) || error("DMRG cache U mismatch: $(cache.U) vs $(cfg.U)")
    return build_anderson_metts_problem(
        bath.eps, bath.V, cfg.U;
        geometry = cfg.geometry, hybrid_qn = cfg.hybrid_qn, E0 = cache.E0, ψ_gs = cache.ψ_gs,
    )
end

# The checkpoint's next product state, rebound to the live site indices exactly
# as `run_metts_chain` does on resume.
function _zx_checkpoint(bundle, cfg, task_id::Int)
    (!isempty(cfg.probe_ckpt_dir) && isdir(cfg.probe_ckpt_dir)) ||
        error("probe_zx_arms requires ITE_PROBE_CKPT_DIR pointing to an existing checkpoint directory (got $(repr(cfg.probe_ckpt_dir)))")
    file = joinpath(cfg.probe_ckpt_dir, @sprintf("chain_%04d.jls", task_id))
    isfile(file) || error("probe_zx_arms missing checkpoint for task $task_id: $file")
    ckpt = open(deserialize, file)
    step = Int(ckpt.next_step) - 1
    step > 10 || error("probe_zx_arms requires checkpoint step > 10 (got step=$step in $file)")
    haskey(ckpt, :rng) || error("checkpoint $file has no serialized :rng")
    prob = bundle.prob
    ϕ = if ckpt.is_z_basis && !isnothing(prob.sites_qn)
        if haskey(ckpt, :next_sample) && !isnothing(ckpt.next_sample)
            product_mps_from_sample(prob.sites_qn, ckpt.next_sample)
        else
            ψ_c = copy(ckpt.next_state)
            cur = siteinds(ψ_c)
            for j in eachindex(prob.sites_qn)
                cur[j] != prob.sites_qn[j] && (ψ_c[j] = replaceind(ψ_c[j], cur[j] => prob.sites_qn[j]))
            end
            ψ_c
        end
    else
        strip_qns_to_sites(ckpt.next_state, prob.sites_dense)
    end
    basis = hasqns(ϕ) ? :z : :x
    tag = "checkpoint:$(basename(file)):step=$(step)"
    return (; ϕ, basis, next_step = Int(ckpt.next_step), rng = copy(ckpt.rng), tag)
end

function _zx_row(task_id, basis, arm, c, status, res, provenance, ref_arm)
    return (;
        task_id, basis = string(basis), arm, maxdim = c.maxdim, maxdim_qn = c.maxdim_qn, n_sub = c.n_sub,
        qn_shift_rule = string(hasproperty(c, :qn_shift_rule) ? c.qn_shift_rule : :unclamped),
        status, res..., ref_arm, init_provenance = provenance,
    )
end

const _ZX_NAN_RES = (;
    wall_s = NaN, peak_chi = 0, final_chi = 0, D = NaN, E_rel = NaN, truncerr_sum = NaN,
    truncerr_max = NaN, qn_bisections = 0, max_qn_shift_ratio = NaN, max_rss_mib = NaN,
    dD_vs_prod = NaN, dE_vs_prod = NaN, infidelity_vs_prod = NaN, infidelity_vs_ref = NaN,
)

function _write_zx_csv(path, rows)
    tmp = path * ".tmp.$(getpid())"
    open(tmp, "w") do io
        println(io, _ZX_CSV_HEADER)
        for r in rows
            @printf(
                io, "%d,%s,%s,%d,%d,%d,%s,%s,%.6f,%d,%d,%.15e,%.15e,%.6e,%.6e,%d,%.6e,%.3f,%.15e,%.15e,%.15e,%.15e,%s,%s\n",
                r.task_id, r.basis, r.arm, r.maxdim, r.maxdim_qn, r.n_sub, r.qn_shift_rule, r.status,
                r.wall_s, r.peak_chi, r.final_chi, r.D, r.E_rel, r.truncerr_sum, r.truncerr_max,
                r.qn_bisections, r.max_qn_shift_ratio, r.max_rss_mib, r.dD_vs_prod, r.dE_vs_prod,
                r.infidelity_vs_prod, r.infidelity_vs_ref, r.ref_arm, r.init_provenance
            )
        end
    end
    mv(tmp, path; force = true)
    return path
end

"""
    run_probe_zx_arms(cfg) -> (; rows, csv, provenance)

Run every arm of `ITE_PROBE_BASES` on the task's checkpoint states (file
header).  Returns the rows written to `csv` and the provenance per basis.
"""
function run_probe_zx_arms(cfg)
    opt = _zx_options(cfg)
    arms = _zx_arms(cfg, opt)
    mkpath(cfg.outdir)
    bath = _load_bath_from_cfg(cfg)
    task_id = cfg.chain_id
    println("================================================================================")
    @printf(
        "STAGE probe_zx_arms | task=%d | N_B=%d | U=%.4g | β=%.4g | n=%d | n_alt=%d | maxdim=%d | maxdim_qn=%d | maxdim_qn_alt=%d | bases=%s | cutoff=%.1e\n",
        task_id, bath.N_B, cfg.U, cfg.β, cfg.n_sub, cfg.probe_n_alt, cfg.maxdim, cfg.maxdim_qn,
        opt.md_qn_alt, join(string.(opt.bases), ","), cfg.cutoff
    )
    println("================================================================================")
    bundle = _zx_bundle(cfg, bath)
    ck = _zx_checkpoint(bundle, cfg, task_id)
    other = ck.basis === :z ? :x : :z
    basis_alt = AlternatingXZBasis()

    # JIT warmup at small β on both bases, excluded from every recorded wall_s
    β_warm = min(cfg.β, 0.5)
    t_jit = @elapsed begin
        ev_w = evolve_metts(bundle.prob, ck.ϕ, β_warm, _make_propagator(cfg))
        col_w = collapse_metts!(Xoshiro(1), ev_w.state, bundle.prob, basis_alt, ck.next_step)
        ev_w2 = evolve_metts(bundle.prob, col_w.state, β_warm, _make_propagator(cfg))
        measure_double_occupancy(ev_w2.state, bundle.meta)
        _state_infidelity(ev_w2.state, ev_w2.state)
    end
    GC.gc()
    @printf("JIT warmup (β_warm=%.3g) in %.2fs (excluded)\n", β_warm, t_jit)

    states = Dict{Symbol, MPS}(ck.basis => ck.ϕ)
    provenance = Dict{Symbol, String}(ck.basis => "$(ck.tag):direct_$(ck.basis)")
    rows = NamedTuple[]
    csv = joinpath(cfg.outdir, "probe_zx_arms_U$(_fmt_slug(cfg.U))_b$(_fmt_slug(cfg.β))_task$(task_id).csv")

    run_arm(ϕ, c) = begin
        t = @elapsed ev = evolve_metts(bundle.prob, ϕ, cfg.β, _make_propagator(c))
        (; ev, t, D = measure_double_occupancy(ev.state, bundle.meta))
    end

    order = ck.basis in opt.bases ? [ck.basis] : Symbol[]
    other in opt.bases && push!(order, other)
    for b in order
        if b === other
            # Other basis: production arm of the checkpoint basis, collapsed with the
            # checkpoint RNG at next_step (needs that production state).
            ψ_first = if haskey(states, :first_prod_out)
                states[:first_prod_out]
            else
                run_arm(ck.ϕ, cfg).ev.state
            end
            col = collapse_metts!(copy(ck.rng), ψ_first, bundle.prob, basis_alt, ck.next_step)
            got = col.is_z_basis ? :z : :x
            got === other || error("collapse at step $(ck.next_step) gave basis $got, expected $other")
            states[other] = col.state
            provenance[other] = "$(ck.tag):$(ck.basis)_prod_to_$(other)"
            delete!(states, :first_prod_out)
            GC.gc()
        end
        ϕ = states[b]
        list = b === :z ? arms.z : arms.x
        ref_name = b === :z ? arms.z_ref : arms.x_ref
        ψ_prod = nothing
        ψ_ref = nothing
        D_prod = NaN
        E_prod = NaN
        for (name, c) in list
            res = try
                r = run_arm(ϕ, c)
                ψ = r.ev.state
                if name == "$(b)_prod"
                    ψ_prod = ψ
                    D_prod = r.D
                    E_prod = r.ev.energy_rel
                    b === ck.basis && other in opt.bases && (states[:first_prod_out] = ψ)
                end
                name == ref_name && (ψ_ref = ψ)
                (;
                    wall_s = r.t, peak_chi = r.ev.peak_chi_state, final_chi = maxlinkdim(ψ),
                    D = r.D, E_rel = r.ev.energy_rel, truncerr_sum = r.ev.truncerr_sum,
                    truncerr_max = r.ev.truncerr_max, qn_bisections = r.ev.qn_bisections,
                    max_qn_shift_ratio = r.ev.max_qn_shift_ratio, max_rss_mib = _peak_rss_mib(),
                    dD_vs_prod = r.D - D_prod, dE_vs_prod = r.ev.energy_rel - E_prod,
                    infidelity_vs_prod = _state_infidelity(ψ, ψ_prod),
                    infidelity_vs_ref = isnothing(ψ_ref) ? NaN : _state_infidelity(ψ, ψ_ref),
                )
            catch err
                name == "$(b)_prod" && rethrow()
                msg = replace(sprint(showerror, err), r"[,\n\r]" => ";")
                @printf("  task=%d | arm=%-12s | ERROR %s\n", task_id, name, first(msg, 200))
                merge(_ZX_NAN_RES, (; max_rss_mib = _peak_rss_mib()))
            end
            status = isnan(res.D) ? "error" : "ok"
            push!(rows, _zx_row(task_id, b, name, c, status, res, provenance[b], ref_name))
            if status == "ok"
                @printf(
                    "  task=%d | %s | arm=%-12s | wall=%8.2fs | chi=%3d/%3d | D=%.10e | E_rel=%.6e | dD=%+.3e | infid_prod=%.3e | trunc_max=%.2e | RSS=%.0f MiB\n",
                    task_id, b, name, res.wall_s, res.peak_chi, res.final_chi, res.D, res.E_rel,
                    res.dD_vs_prod, res.infidelity_vs_prod, res.truncerr_max, res.max_rss_mib
                )
            end
            _write_zx_csv(csv, rows)
            GC.gc()
        end
        # infidelity vs ref for arms run before the reference (prod only)
        if !isnothing(ψ_ref) && !isnothing(ψ_prod)
            for (i, r) in enumerate(rows)
                if r.basis == string(b) && r.arm == "$(b)_prod"
                    rows[i] = merge(r, (; infidelity_vs_ref = _state_infidelity(ψ_prod, ψ_ref)))
                end
            end
            _write_zx_csv(csv, rows)
        end
        ψ_prod = nothing
        ψ_ref = nothing
        delete!(states, b)
        GC.gc()
    end
    println("Saved task CSV: $csv")
    return (; rows, csv, provenance)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_probe_zx_arms(parse_zx_config(ARGS))
end
