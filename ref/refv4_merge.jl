#!/usr/bin/env julia
#
# REF-V4: check a rebuilt early-time reference against the acceptance values of the
# ticket and merge it with refs_cache_v3_n16.jls into refs_cache_v4_n16.jls.
#
#   julia --project=. ref/refv4_merge.jl <new.jls> <v3.jls> <v4.jls> [tau_split = 4]
#
#   <new.jls>  the `ref` stage at ITE_CUTOFF_REF=1e-14 up to tau_split (all its
#              checkpoints; the stage writes it as refs_cache_v3_n16.jls)
#   <v3.jls>   job 18131482, cutoff_ref = 1e-12, 256 checkpoints up to tau = 1024
#   <v4.jls>   output: new states for tau <= tau_split, v3 states above, all on the
#              site indices of v3.  Must not exist; the inputs are only read.
#
# Next to <v4.jls> it writes refv4_check.csv (one row per checkpoint tau <= tau_split:
# E and chi of both references and their overlap error in the metric of the paper).
# At L = 100 the acceptance table below decides: on a miss the script exits with
# status 1 and writes no v4, so that `sbatch --dependency=afterok` holds the arms back.
# Other L (plumbing tests) check keys and the merge only.
#
# Run by the `refmerge` stage of hpc/paper_samenode.sbatch.

using ITensors, ITensorMPS
using Printf
using Serialization

isdefined(@__MODULE__, :mps_energy) ||
    include(joinpath(@__DIR__, "..", "test", "mps_bench", "heisenberg_common.jl"))

# L = 100 acceptance values (agent-bridge thread t-25ce2802 msg 146): energy of the
# same schedule at cutoff 1e-14 on another machine, exact energy (linear in L, from ED
# at L = 18, 20), and overlap error of v3 against the new reference.
const REFV4_ACCEPT = [
    (tau = 1 / 32, E_1em14 = -26.248603933, E_exact = -26.248605804, err_v3 = 1.3e-5),
    (tau = 1 / 16, E_1em14 = -27.649688927, E_exact = -27.649694157, err_v3 = 1.4e-4),
    (tau = 1 / 8, E_1em14 = -30.160764753, E_exact = -30.160775605, err_v3 = 1.4e-4),
    (tau = 1 / 4, E_1em14 = -34.102955465, E_exact = -34.102975266, err_v3 = 1.3e-4),
    (tau = 1 / 2, E_1em14 = -38.764989553, E_exact = -38.765021293, err_v3 = 1.4e-4),
    (tau = 1.0, E_1em14 = -42.140866346, E_exact = -42.140892253, err_v3 = 1.5e-4),
]
const REFV4_TOL_E_1EM14 = 1e-6
const REFV4_TOL_E_EXACT = 5e-5
const REFV4_RTOL_ERR = 0.10

# The table gives err_v3 to two digits: allow half a unit of the last one on top.
refv4_err_tol(t::Real) = REFV4_RTOL_ERR * t + 0.05 * 10.0^floor(log10(t))

"""
    refv4_acceptance(rows; table = REFV4_ACCEPT) -> Vector{String}

Compare `rows` (named tuples with `tau`, `E_new`, `err_v3`) with the acceptance
table; returns one message per missed value, empty if all pass.
"""
function refv4_acceptance(rows; table = REFV4_ACCEPT)
    misses = String[]
    for a in table
        i = findfirst(r -> isapprox(r.tau, a.tau; atol = 1e-9), rows)
        if isnothing(i)
            push!(misses, "tau = $(a.tau): no checkpoint")
            continue
        end
        r = rows[i]
        # Written as !(x <= tol) so that a NaN counts as a miss.
        !(abs(r.E_new - a.E_1em14) <= REFV4_TOL_E_1EM14) && push!(misses,
            @sprintf("tau = %.5f: E - E(1e-14 table) = %.2e, limit %.0e", a.tau, r.E_new - a.E_1em14, REFV4_TOL_E_1EM14))
        !(abs(r.E_new - a.E_exact) <= REFV4_TOL_E_EXACT) && push!(misses,
            @sprintf("tau = %.5f: E - E(exact) = %.2e, limit %.0e", a.tau, r.E_new - a.E_exact, REFV4_TOL_E_EXACT))
        !(abs(r.err_v3 - a.err_v3) <= refv4_err_tol(a.err_v3)) && push!(misses,
            @sprintf("tau = %.5f: overlap error v3 against new = %.3e, table %.1e", a.tau, r.err_v3, a.err_v3))
    end
    return misses
end

"""
    refv4_merge(refs_new, refs_v3; tau_split = 4.0) -> Dict{Float64, MPS}

New states for `tau <= tau_split`, v3 states above, all on the site indices of v3.
Throws if the new checkpoints are not exactly the v3 checkpoints up to `tau_split`.
"""
function refv4_merge(refs_new::AbstractDict, refs_v3::AbstractDict; tau_split::Real = 4.0)
    early = Set(k for k in keys(refs_v3) if k <= tau_split)
    Set(keys(refs_new)) == early || throw(ArgumentError(
        "checkpoints differ: $(length(refs_new)) new, $(length(early)) in v3 up to tau = $tau_split; " *
        "only new: $(sort(collect(setdiff(keys(refs_new), early)))), " *
        "only v3: $(sort(collect(setdiff(early, keys(refs_new)))))"))
    isempty(early) && throw(ArgumentError("no checkpoint up to tau = $tau_split"))
    sites = siteinds(first(values(refs_v3)))
    out = Dict{Float64, MPS}()
    for (k, ψ) in refs_v3
        # Every state of one cache carries the same site indices, so v3 stays unchanged.
        siteinds(ψ) == sites || throw(ArgumentError("v3 state at tau = $k has other site indices"))
        out[k] = k <= tau_split ? replace_siteinds(refs_new[k], sites) : ψ
    end
    return out
end

same_tensors(a::MPS, b::MPS) =
    length(a) == length(b) && all(j -> inds(a[j]) == inds(b[j]) && norm(a[j] - b[j]) == 0, eachindex(a))

function refv4_main(args)
    length(args) in (3, 4) || error("usage: refv4_merge.jl <new.jls> <v3.jls> <v4.jls> [tau_split]")
    path_new, path_v3, path_v4 = args[1:3]
    tau_split = length(args) == 4 ? parse(Float64, args[4]) : 4.0
    (ispath(path_v4) || islink(path_v4)) && error("$path_v4 exists; this script never overwrites a cache")
    for p in (path_new, path_v3)
        isfile(p) || error("missing input cache $p")
    end
    realpath(path_new) == realpath(path_v3) && error("both inputs are the same file: $(realpath(path_new))")

    refs_new = open(deserialize, path_new)
    refs_v3 = open(deserialize, path_v3)
    println("new: $(length(refs_new)) checkpoints, $(realpath(path_new))")
    println("v3 : $(length(refs_v3)) checkpoints, $(realpath(path_v3))")
    merged = refv4_merge(refs_new, refs_v3; tau_split)

    L = length(first(values(merged)))
    H = heisenberg_mpo(siteinds(first(values(merged))))
    rows = map(sort([k for k in keys(merged) if k <= tau_split])) do k
        a, b = merged[k], refs_v3[k]
        (; tau = k, E_new = mps_energy(a, H), E_v3 = mps_energy(b, H), chi_new = maxlinkdim(a),
            chi_v3 = maxlinkdim(b), err_v3 = overlap_error(b, a; metric = :paper))
    end
    csv = joinpath(dirname(abspath(path_v4)), "refv4_check.csv")
    open(csv, "w") do io
        println(io, "tau,E_new,E_v3,chi_new,chi_v3,err_v3_vs_new")
        for r in rows
            @printf(io, "%.10e,%.12f,%.12f,%d,%d,%.6e\n", r.tau, r.E_new, r.E_v3, r.chi_new, r.chi_v3, r.err_v3)
        end
    end
    println("\n      tau            E_new             E_v3  chi_new  chi_v3  err(v3, new)")
    for r in rows
        ispow2(r.tau) && r.tau >= 1 / 32 && @printf("%9.5f %16.9f %16.9f %8d %7d %13.3e\n",
            r.tau, r.E_new, r.E_v3, r.chi_new, r.chi_v3, r.err_v3)
    end
    println("wrote $csv")

    # The acceptance table ends at tau = 1; this covers the later checkpoints.
    bad = [r.tau for r in rows if !(isfinite(r.E_new) && isfinite(r.err_v3))]
    if !isempty(bad)
        println("\nNON-FINITE energy or overlap error at tau = $bad, no v4 written")
        return 1
    end
    if L == 100
        misses = refv4_acceptance(rows)
        if !isempty(misses)
            println("\nACCEPTANCE FAILED, no v4 written:")
            foreach(m -> println("  ", m), misses)
            return 1
        end
        println("\nacceptance table: all $(3 * length(REFV4_ACCEPT)) values pass")
    else
        println("\nL = $L: no acceptance table, keys and merge checked only")
    end

    tmp = path_v4 * ".tmp.$(getpid())"
    open(io -> serialize(io, merged), tmp, "w")
    back = open(deserialize, tmp)
    ok = keys(back) == keys(refs_v3) &&
        all(same_tensors(back[k], k <= tau_split ? merged[k] : refs_v3[k]) for k in keys(refs_v3))
    if !ok
        rm(tmp)
        println("READBACK FAILED, no v4 written")
        return 1
    end
    mv(tmp, path_v4)
    println("wrote $path_v4: $(length(back)) checkpoints, $(length(rows)) new, ",
        "$(length(back) - length(rows)) equal to v3")
    return 0
end

abspath(PROGRAM_FILE) == @__FILE__() && exit(refv4_main(ARGS))
