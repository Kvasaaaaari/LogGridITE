# TELUM-1 Phase 0, T4 payoff record: Telum arms (SU(2) and U(1)).
#
# DMRG ground states at equal discarded weight (ITensor `cutoff` semantics,
# `svd_truncate` in test/telum/support/dmrg.jl; whole SU(2) multiplets, and for
# the U(1) arm NDTensors' rule for a near-degenerate pair at the cut, so that
# its state counts match the ITensor arm), recording per sweep the
# multiplet count D, the state count chi, the maximal discarded weight, matvec
# and two-site update counts, and Telum's cost counters (multiply counts on
# reduced blocks).  The ITensor U(1) arm is ref/telum_t4_itensor.jl.
#
#   scripts/jrun --project=env/telum ref/telum_t4_payoff.jl <out.csv> [systems] [arms] [cutoffs]
#     systems: heis32,hub8 (default both)    arms: su2,u1 (default both)
#     cutoffs: comma list (default 1e-6,1e-8,1e-10)
#
# T4_TIMING=1 adds wall time per two-site update and a micro-benchmark of one
# effective-operator application and one truncated SVD at the central bond.
# Timings are cited only from kng (STATUS.md §8); leave T4_TIMING unset on the
# Mac and on Colab.  Telum runs `using MKL`, which on x86_64 switches BLAS to
# MKL; T4_BLAS=openblas switches it back to OpenBLAS (the ITensor arm's
# backend) after loading, so library overhead can be compared at equal BLAS.
#
# Systems: heis32 = open S=1/2 Heisenberg L = 32, J = 1, dimer start (SU(2)) /
# Neel start (U(1)); hub8 = open Hubbard L = 8, t = 1, U = 4, mu = U/2 (half
# filling), doubly-occupied/empty start in the sector N = L, S = 0 (SU(2)) or
# Sz = 0 (U(1)).

const SUPPORT = joinpath(@__DIR__, "..", "test", "telum", "support")
include(joinpath(SUPPORT, "dense.jl"))
include(joinpath(SUPPORT, "mpo.jl"))
include(joinpath(SUPPORT, "dmrg.jl"))
using Printf
using LinearAlgebra
import OpenBLAS_jll

const TIMING = get(ENV, "T4_TIMING", "0") == "1"

if get(ENV, "T4_BLAS", "") == "openblas"
    BLAS.lbt_forward(OpenBLAS_jll.libopenblas_path; clear=true)
end
if TIMING   # timed runs pin the BLAS thread count (ITE_BLAS_THREADS, default 1)
    BLAS.set_num_threads(parse(Int, get(ENV, "ITE_BLAS_THREADS", "1")))
    BLAS.get_num_threads() == parse(Int, get(ENV, "ITE_BLAS_THREADS", "1")) ||
        error("BLAS uses $(BLAS.get_num_threads()) threads")
end
@info "BLAS" config = BLAS.get_config() threads = BLAS.get_num_threads() julia_threads = Threads.nthreads()
const NSWEEPS = parse(Int, get(ENV, "T4_NSWEEPS", "16"))
const ETOL = parse(Float64, get(ENV, "T4_ETOL", "1e-10"))
const NKRYLOV = parse(Int, get(ENV, "T4_NKRYLOV", "10"))

function system_setup(sys::String, arm::String)
    if sys == "heis32"
        L = 32
        if arm == "su2"
            H = heisenberg_mpo_su2(L)
            return L, H, dimer_mps(H)
        else
            H = heisenberg_mpo_u1(L)
            return L, H, product_mps(H, (i, x) -> x == ((isodd(i) ? 1 : 0,),) ? 1 : nothing)
        end
    elseif sys == "hub8"
        L, U = 8, 4.0
        opt = arm == "su2" ? FermionSOptions(1, :U1, :SU2, nothing) :
              FermionSOptions(1, :U1, :U1, nothing)
        H = hubbard_mpo(L; t=1.0, U, mu=U / 2, opt)
        ψ = product_mps(H, (i, x) -> x == ((isodd(i) ? 1 : 0,), (0,)) ? 1 : nothing)
        return L, H, ψ
    end
    error("unknown system $sys")
end

"""Median and minimum of `reps` timings of `f()` after one warm-up call."""
function bench(f; reps=5)
    f()
    ts = [(@elapsed f()) for _ in 1:reps]
    return sort(ts)[cld(reps, 2)], minimum(ts)
end

const HEADER = "system,L,arm,cutoff,sweep,E,maxdisc,maxD,maxchi,Dc,chic,nupd,nmatvec,npass2," *
               "contraction_cost,svd_cost,t_update_s,t_matvec_med_s,t_matvec_min_s,t_svd_med_s,t_svd_min_s"

function run_one(io, sys, arm, cutoff)
    L, H, ψ = system_setup(sys, arm)
    # the U(1) arm truncates like ITensor (rule = :itensor: a near-degenerate pair at
    # the cut is dropped whole), so its state counts match the ITensor arm
    rule = arm == "u1" ? :itensor : :exact
    E, log = dmrg2!(ψ, H; nsweeps=NSWEEPS, cutoff, nkrylov=NKRYLOV, etol=ETOL,
                    costs=true, timing=TIMING, rule)
    c = L ÷ 2
    Dc, chic = bond_dims(ψ[c], "SB,$c")
    tm = (NaN, NaN); ts = (NaN, NaN)
    if TIMING
        canonicalize!(ψ, c)
        env = environments(H, ψ)
        for k in L:-1:c+2
            update_right!(env, H, ψ, k)
        end
        Θ = copy(ψ[c] * ψ[c+1])
        tm = bench(() -> apply_heff2(env[c], H[c], H[c+1], env[c+3], Θ))
        lids = [findleg(Θ; itag=t) for t in ("SB,$(c - 1)", "S,$c")]
        ts = bench(() -> svd_truncate(Θ, lids, "SB,$c,left", "SB,$c,right"; cutoff, rule))
    end
    for (k, r) in enumerate(log)
        last = k == length(log)
        @printf(io, "%s,%d,telum_%s,%.0e,%d,%.14f,%.3e,%d,%d,%s,%s,%d,%d,%d,%d,%d,%s,%s,%s,%s,%s\n",
                sys, L, arm, cutoff, r.sweep, r.E, r.maxdisc, r.maxD, r.maxchi,
                last ? string(Dc) : "", last ? string(chic) : "", r.nupd, r.nmv, r.npass2,
                r.ccost, r.scost, isnan(r.tupd) ? "" : @sprintf("%.6g", r.tupd),
                (last && TIMING) ? @sprintf("%.6g", tm[1]) : "", (last && TIMING) ? @sprintf("%.6g", tm[2]) : "",
                (last && TIMING) ? @sprintf("%.6g", ts[1]) : "", (last && TIMING) ? @sprintf("%.6g", ts[2]) : "")
    end
    flush(io)
    return E
end

function main(args)
    isempty(args) && error("usage: ref/telum_t4_payoff.jl <out.csv> [systems] [arms] [cutoffs]")
    out = args[1]
    systems = length(args) >= 2 ? split(args[2], ',') : ["heis32", "hub8"]
    arms = length(args) >= 3 ? split(args[3], ',') : ["su2", "u1"]
    cutoffs = length(args) >= 4 ? parse.(Float64, split(args[4], ',')) : [1e-6, 1e-8, 1e-10]
    mkpath(dirname(abspath(out)))
    newfile = !isfile(out)
    open(out, "a") do io
        newfile && println(io, HEADER)
        for sys in systems, cutoff in cutoffs, arm in arms
            t = @elapsed E = run_one(io, String(sys), String(arm), cutoff)
            @info "done" sys arm cutoff E elapsed_s = round(t; digits=1)
        end
    end
end

main(ARGS)
