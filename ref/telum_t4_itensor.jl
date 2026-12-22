# TELUM-1 Phase 0, T4 payoff record: ITensor U(1) arm.
#
# Same systems, starts and truncation rule as ref/telum_t4_payoff.jl (Telum
# arms), with ITensorMPS `dmrg` (cutoff = relative discarded weight, maxdim in
# states).  Records per sweep the state count chi, the maximal truncation error
# and the number of two-site updates; ITensor exposes no multiply counter.
#
#   scripts/jrun --project=. ref/telum_t4_itensor.jl <out.csv> [systems] [cutoffs]
#
# T4_TIMING=1 adds wall time per two-site update and a micro-benchmark of one
# projected-operator application and one truncated SVD at the central bond
# (kng only, STATUS.md §8).

using ITensors, ITensorMPS
using LinearAlgebra
using Printf

const TIMING = get(ENV, "T4_TIMING", "0") == "1"
if TIMING   # timed runs pin the BLAS thread count (ITE_BLAS_THREADS, default 1)
    BLAS.set_num_threads(parse(Int, get(ENV, "ITE_BLAS_THREADS", "1")))
    BLAS.get_num_threads() == parse(Int, get(ENV, "ITE_BLAS_THREADS", "1")) ||
        error("BLAS uses $(BLAS.get_num_threads()) threads")
end
@info "BLAS" config = BLAS.get_config() threads = BLAS.get_num_threads() julia_threads = Threads.nthreads()
const NSWEEPS = parse(Int, get(ENV, "T4_NSWEEPS", "16"))
const ETOL = parse(Float64, get(ENV, "T4_ETOL", "1e-10"))
const NKRYLOV = parse(Int, get(ENV, "T4_NKRYLOV", "10"))

function system_setup(sys::String)
    if sys == "heis32"
        L = 32
        sites = siteinds("S=1/2", L; conserve_qns=true)
        os = OpSum()
        for j in 1:L-1
            os += "Sz", j, "Sz", j + 1
            os += 0.5, "S+", j, "S-", j + 1
            os += 0.5, "S-", j, "S+", j + 1
        end
        return L, MPO(os, sites), MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:L])
    elseif sys == "hub8"
        L, t, U = 8, 1.0, 4.0
        mu = U / 2
        sites = siteinds("Electron", L; conserve_qns=true)
        os = OpSum()
        for j in 1:L-1, s in ("up", "dn")
            os += -t, "Cdag$s", j, "C$s", j + 1
            os += -t, "Cdag$s", j + 1, "C$s", j
        end
        for j in 1:L
            os += U, "Nupdn", j
            os += -mu, "Ntot", j
        end
        # doubly occupied / empty pattern, as in the Telum arms (N = L, Sz = 0)
        return L, MPO(os, sites), MPS(sites, [isodd(j) ? "UpDn" : "Emp" for j in 1:L])
    end
    error("unknown system $sys")
end

mutable struct T4Observer <: AbstractObserver
    maxtrunc::Float64
    maxchi::Int
    nupd::Int
    tlast::UInt64
    tsum::Float64
    rows::Vector{NamedTuple}
    Eprev::Float64
    done::Bool
end
T4Observer() = T4Observer(0.0, 0, 0, time_ns(), 0.0, NamedTuple[], Inf, false)

function ITensorMPS.measure!(o::T4Observer; energy, psi, bond, sweep, spec, sweep_is_done, kwargs...)
    t = time_ns()
    o.tsum += (t - o.tlast) / 1e9
    o.tlast = t
    o.nupd += 1
    o.maxtrunc = max(o.maxtrunc, truncerror(spec))
    o.maxchi = max(o.maxchi, linkdim(psi, bond))
    if sweep_is_done
        push!(o.rows, (; sweep, E=energy, maxdisc=o.maxtrunc, maxchi=o.maxchi, nupd=o.nupd,
                       tupd=o.tsum / o.nupd))
        o.done = abs(energy - o.Eprev) < ETOL
        o.Eprev = energy
        o.maxtrunc, o.maxchi, o.nupd, o.tsum = 0.0, 0, 0, 0.0
    end
    return nothing
end
ITensorMPS.checkdone!(o::T4Observer; kwargs...) = o.done

function bench(f; reps=5)
    f()
    ts = [(@elapsed f()) for _ in 1:reps]
    return sort(ts)[cld(reps, 2)], minimum(ts)
end

const HEADER = "system,L,arm,cutoff,sweep,E,maxdisc,maxD,maxchi,Dc,chic,nupd,nmatvec,npass2," *
               "contraction_cost,svd_cost,t_update_s,t_matvec_med_s,t_matvec_min_s,t_svd_med_s,t_svd_min_s"

function run_one(io, sys, cutoff)
    L, H, ψ0 = system_setup(sys)
    obs = T4Observer()
    obs.tlast = time_ns()
    E, ψ = dmrg(H, ψ0; nsweeps=NSWEEPS, maxdim=10_000, cutoff, observer=obs, outputlevel=0,
                eigsolve_krylovdim=NKRYLOV, eigsolve_maxiter=1, eigsolve_tol=1e-14)
    c = L ÷ 2
    chic = linkdim(ψ, c)
    tm = (NaN, NaN); ts = (NaN, NaN)
    if TIMING
        ψ = orthogonalize(ψ, c)
        PH = ProjMPO(H)
        PH = position!(PH, ψ, c)
        Θ = ψ[c] * ψ[c+1]
        tm = bench(() -> PH(Θ))
        linds = uniqueinds(ψ[c], ψ[c+1])
        ts = bench(() -> svd(Θ, linds; cutoff, maxdim=10_000))
    end
    for (k, r) in enumerate(obs.rows)
        last = k == length(obs.rows)
        @printf(io, "%s,%d,itensor_u1,%.0e,%d,%.14f,%.3e,,%d,,%s,%d,,,,,%s,%s,%s,%s,%s\n",
                sys, L, cutoff, r.sweep, r.E, r.maxdisc, r.maxchi, last ? string(chic) : "", r.nupd,
                TIMING ? @sprintf("%.6g", r.tupd) : "",
                (last && TIMING) ? @sprintf("%.6g", tm[1]) : "", (last && TIMING) ? @sprintf("%.6g", tm[2]) : "",
                (last && TIMING) ? @sprintf("%.6g", ts[1]) : "", (last && TIMING) ? @sprintf("%.6g", ts[2]) : "")
    end
    flush(io)
    return E
end

function main(args)
    isempty(args) && error("usage: ref/telum_t4_itensor.jl <out.csv> [systems] [cutoffs]")
    out = args[1]
    systems = length(args) >= 2 ? split(args[2], ',') : ["heis32", "hub8"]
    cutoffs = length(args) >= 3 ? parse.(Float64, split(args[3], ',')) : [1e-6, 1e-8, 1e-10]
    mkpath(dirname(abspath(out)))
    newfile = !isfile(out)
    open(out, "a") do io
        newfile && println(io, HEADER)
        for sys in systems, cutoff in cutoffs
            E = run_one(io, String(sys), cutoff)
            @info "done" sys cutoff E
        end
    end
end

main(ARGS)
