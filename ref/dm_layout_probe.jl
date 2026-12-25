#!/usr/bin/env julia
#
# Pre-M8 probe: BUG against two-site linsolve for a Hubbard density matrix in two
# site layouts of the same state.
#
#   |rho(tau)>> = e^{-tau H} |1>>,  tau = beta / 2,  purified in 2L modes
#
#   inter   interleaved chain p_1 a_1 p_2 a_2 ...  2L sites, d = 4
#   super   one site per rung (p_j a_j) fused      L sites,  d = 16
#
# H (t = 1, U = 4, half filling, particle-hole symmetric) acts on the physical modes
# p_j only.  The MPO of the L-site chain is built once with OpSum, so its Jordan-Wigner
# strings run over physical sites only; the ancillas a_j are spectators.  Both layouts
# are made from the same MPO tensors and the same tau = 0 state (`interleave_*`,
# `fuse_*`), so a difference between them is a layout effect and not a model effect.
# QNs: a_j carries the negative charges of p_j, so |1>> has zero flux and both layouts
# conserve the same U(1) x U(1).
#
# Steppers are those of ref/m7_crossover.jl: trap, spec4, spec6 (two-site linsolve),
# tdvp2, and rank-adaptive BUG with these bond expansions before every step:
#   bugF     global Krylov, uncapped reference vectors, expansion cutoff 1.5e-8 (default)
#   bugE<k>  the same with expansion cutoff 1e-<k> (smaller gamma)
#   bug0     none: only the in-step augmentation [U_old | K]
#
# Modes (from the repository root, 1 julia thread, 1 BLAS thread):
#   julia --project=. ref/dm_layout_probe.jl check <L> [<layout> [<method>:<n>...]]
#       MPO, tau = 0 state and short trajectories against dense ED (L <= 6)
#   julia --project=. ref/dm_layout_probe.jl ref <L> <taumax> <P> <cutoff> <file.jls> [<n>=2] [<nsweeps>=4]
#       reference trajectory (spec6, interleaved, bond cap 4096), for L too large for ED; for
#       L <= 6 it prints its error against ED.  Two sweeps are not enough in the interleaved
#       layout: at L = 12 they leave a global residual of 9e-3 on the first panel
#   julia --project=. ref/dm_layout_probe.jl refdiff <a.jls> <b.jls>
#       overlap error between two references at their common panel edges
#   julia --project=. ref/dm_layout_probe.jl run <L> <layout> <taumax> <P> <cutoff> \
#         <outdir> <ed | file.jls | none> <method>:<n>[:<cutoff>]...
#       one CSV row per panel in <outdir>/dm_layout_panels.csv; a repeated job is a new `rep`
#
# Env: DM_U the interaction (default 4), DM_CACHE the directory of the cached L = 6 spectrum,
#      DM_WARMUP=1 runs the first two panels of every method once before its first trajectory,
#      DM_MACS=1 counts operations (below; not for timed runs),
#      M7_MAXDIM the bond cap of all steppers (here 4096 by default),
#      DM_TLIMIT stops a trajectory or a reference after the step in which it exceeds that many seconds
#      (pilots; finished panels are kept, the unfinished one is not written).
#
# Column gamma = chi_exp / chi_in is the expansion factor of BUG (bond after the global
# Krylov expansion over the bond of the state that entered the step), the quantity that
# decides whether its one-site cores beat the two-site ones: the chi^3 terms of the two
# matvecs have the ratio 3 gamma^3 / d (reports/m7-cost-audit-2026-12-17.md §5.3 item 3).
#
# Operation counts (DM_MACS=1), independent of the machine and summed over the panel:
#   macs, macs_expand      multiply-adds of all dense block products (mul!! of NDTensors),
#                          whole steps / the bond expansion alone
#   eig_n3, eig_n3_expand  sum of n^3 over the Hermitian eigen blocks
#   svd_n3, svd_n3_expand  sum of m n min(m, n) over the svd and qr blocks
# Blocks with a single element are scaled without mul!! and are not counted.  The count
# overwrites methods of NDTensors and replaces the global-residual diagnostic by NaN, so
# DM_MACS runs are not for timing.
#
# Not production code (AGENTS.md: experimental code lives in ref/).
get!(ENV, "M7_MAXDIM", "4096")     # full rank at L = 6; the 512 of ref/m7_crossover.jl binds for beta >= 8
include(joinpath(@__DIR__, "m7_crossover.jl"))     # step!, _expand, provenance, open_csv
using Random: Xoshiro

const DM_MAXDIM = MAXDIM        # the cap used inside step! of ref/m7_crossover.jl
const DM_U = parse(Float64, get(ENV, "DM_U", "4"))
const DM_MACS = get(ENV, "DM_MACS", "0") == "1"
const DM_TLIMIT = parse(Float64, get(ENV, "DM_TLIMIT", "Inf"))

# ---------------------------------------------------------------------------
# model: physical chain
# ---------------------------------------------------------------------------
"""Half-filled Hubbard chain with `U (n_up - 1/2)(n_dn - 1/2)`, shifted by `-shift`."""
function ph_hubbard_opsum(L; t = 1.0, U = DM_U, shift = 0.0)
    os = OpSum()
    for j in 1:(L - 1), σ in ("up", "dn")
        os += -t, "Cdag$σ", j, "C$σ", j + 1
        os += -t, "Cdag$σ", j + 1, "C$σ", j
    end
    for j in 1:L
        os += U, "Nupdn", j
        os += -U / 2, "Ntot", j
        os += U / 4 - shift / L, "Id", j
    end
    return os
end

ancilla(s::Index, j) = Index([-qn => n for (qn, n) in space(s)]; tags = "Anc,Site,n=$j")

# spectator identity on an ancilla leg
_id(a::Index) = denseblocks(delta(dag(a), prime(a)))

# ---------------------------------------------------------------------------
# layouts
# ---------------------------------------------------------------------------
"""MPO on `p_1 a_1 p_2 a_2 ...` that acts as `H` on `p` and as the identity on `a`."""
function interleave_mpo(H::MPO, anc)
    L = length(H)
    Ws = ITensor[]
    for j in 1:L
        if j < L
            l = commonind(H[j], H[j + 1])
            m = sim(l)
            push!(Ws, replaceind(H[j], l, m))
            push!(Ws, denseblocks(delta(dag(m), l)) * _id(anc[j]))
        else
            m = Index([QN() => 1]; tags = "Link,l=end")
            push!(Ws, H[j] * onehot(m => 1))
            push!(Ws, onehot(dag(m) => 1) * _id(anc[j]))
        end
    end
    return MPO(Ws)
end

"""Normalised infinite-temperature state: a maximally entangled pair on every rung."""
function identity_mps(ps, anc)
    L = length(ps)
    links = [Index([QN() => 1]; tags = "Link,r=$j") for j in 1:(L - 1)]
    As = ITensor[]
    for j in 1:L
        T = ITensor(QN(), ps[j], anc[j])
        for s in 1:dim(ps[j])
            T[ps[j] => s, anc[j] => s] = 1 / sqrt(dim(ps[j]))
        end
        j > 1 && (T *= onehot(dag(links[j - 1]) => 1))
        j < L && (T *= onehot(links[j] => 1))
        left = j > 1 ? (ps[j], dag(links[j - 1])) : (ps[j],)
        U, S, V = svd(T, left...)
        push!(As, U, S * V)
    end
    return orthogonalize(MPS(As), 1)
end

"""Fuse the pairs `(2j-1, 2j)` of an interleaved MPS into `d = 16` sites."""
fuse_mps(ψ::MPS, Cs) = MPS([ψ[2j - 1] * ψ[2j] * Cs[j] for j in eachindex(Cs)])

fuse_mpo(W::MPO, Cs) =
    MPO([W[2j - 1] * W[2j] * prime(Cs[j]) * dag(Cs[j]) for j in eachindex(Cs)])

"""
    dm_model(L, layout) -> NamedTuple

`H`, `H_s` (shifted by the ground-state energy), `ψ0` and `sites` in the given layout,
with the fields `step!` and `reference` of ref/m7_crossover.jl expect.  `E_max = -E0`:
the partial particle-hole map takes `H(U)` to `H(-U)`, and `-H(U)` is `H(-U)` up to a
sublattice sign.
"""
function dm_model(L::Int, layout::AbstractString)
    layout in ("inter", "super") || throw(ArgumentError("unknown layout $layout"))
    ps = siteinds("Electron", L; conserve_qns = true)
    st = [isodd(j) ? "Up" : "Dn" for j in 1:L]
    # fixed seed: a change of E0 in the last digit moves BUG errors by several per cent
    E0, _ = dmrg(MPO(ph_hubbard_opsum(L), ps), random_mps(Xoshiro(1), ps, st; linkdims = 16);
        nsweeps = 14, maxdim = [32, 64, 128, 256], cutoff = 1e-12, outputlevel = 0)
    anc = [ancilla(ps[j], j) for j in 1:L]
    Hphys = MPO(ph_hubbard_opsum(L), ps)
    H = interleave_mpo(Hphys, anc)
    H_s = interleave_mpo(MPO(ph_hubbard_opsum(L; shift = E0), ps), anc)
    ψ0 = identity_mps(ps, anc)
    Cs = [combiner(ps[j], anc[j]; tags = "Rung,Site,n=$j") for j in 1:L]
    pairs = reduce(vcat, [[ps[j], anc[j]] for j in 1:L])
    base = (; model = "dmhub$(L)_$(layout)", L, layout, ps, anc, Cs, pairs, Hphys, E0, Emax = -E0)
    layout == "inter" && return (; base..., d = 4, sites = pairs, H, H_s, ψ0)
    return (; base..., d = 16, sites = combinedind.(Cs), H = fuse_mpo(H, Cs), H_s = fuse_mpo(H_s, Cs),
        ψ0 = orthogonalize(fuse_mps(ψ0, Cs), 1))
end

"""State vector in the `p_1 a_1 p_2 a_2 ...` product basis, for either layout."""
function pair_vector(m, ψ::MPS)
    # as a (left half) x (right half) matrix: contracting the block-sparse tensors into one
    # 2L-index tensor takes longer than the steps it checks
    N = length(ψ)
    function site_array(j)
        T = m.layout == "inter" ? ψ[j] : ψ[j] * dag(m.Cs[j])
        phys = m.layout == "inter" ? [m.pairs[j]] : m.pairs[(2j - 1):(2j)]
        l = j == 1 ? Index[] : [linkind(ψ, j - 1)]
        r = j == N ? Index[] : [linkind(ψ, j)]
        A = Array(dense(T), removeqns.([l; phys; r])...)
        return reshape(A, prod(dim, l; init = 1), prod(dim, phys), prod(dim, r; init = 1))
    end
    h = N ÷ 2
    X = ones(1, 1)
    for j in 1:h
        A = site_array(j)
        X = reshape(X * reshape(A, size(A, 1), :), :, size(A, 3))
    end
    Y = ones(1, 1)
    for j in N:-1:(h + 1)
        A = site_array(j)
        Y = reshape(reshape(A, :, size(A, 3)) * Y, size(A, 1), :)
    end
    return vec(X * Y)
end

# ---------------------------------------------------------------------------
# dense reference: e^{-tau H} on the physical space, as a vector in the pair basis
# ---------------------------------------------------------------------------
function dense_hamiltonian(m)
    T = ITensor(1.0)
    for W in m.Hphys
        T *= dense(W)
    end
    ps = removeqns.(m.ps)
    D = 4^m.L
    return reshape(Array(T, prime.(ps)..., ps...), D, D)
end

# spectrum of the physical H; cached for L > 4 (DM_CACHE), where it takes most of the start-up
function dense_eigen(m)
    m.L <= 4 && return eigen(Symmetric(dense_hamiltonian(m)))
    path = joinpath(get(ENV, "DM_CACHE", joinpath(tempdir(), "dm_layout_cache")), "ed_L$(m.L)_U$(DM_U).jls")
    isfile(path) && return deserialize(path)
    F = eigen(Symmetric(dense_hamiltonian(m)))
    mkpath(dirname(path))
    tmp = "$(path).tmp.$(getpid())"
    serialize(tmp, F)
    mv(tmp, path; force = true)
    return F
end

"""Function `tau -> (vector of e^{-tau H} / norm in the pair basis, E(2 tau))`."""
function ed_reference(m)
    m.L <= 6 || throw(ArgumentError("dense reference needs L <= 6"))
    F = dense_eigen(m)
    L = m.L
    perm = reduce(vcat, [[j, L + j] for j in 1:L])      # (p..., a...) -> p_1 a_1 p_2 a_2 ...
    return function (τ)
        w = exp.(-τ .* (F.values .- F.values[1]))
        k = count(>(1.0e-24), w)                         # ascending energies; drops < 1e-20 of the norm
        ρ = Matrix(Symmetric(BLAS.syrk('U', 'N', 1.0, F.vectors[:, 1:k] .* sqrt.(w[1:k])'), :U))
        v = vec(permutedims(reshape(ρ, ntuple(_ -> 4, 2L)), perm))
        return v ./ norm(v), sum(F.values .* w .^ 2) / sum(abs2, w)
    end
end

# ---------------------------------------------------------------------------
# operation counts
# ---------------------------------------------------------------------------
const OPS = fill(DM_MACS ? 0.0 : NaN, 3)            # products, eigen, svd + qr
if DM_MACS
    BLAS.get_num_threads() == 1 && Threads.nthreads() == 1 || error("DM_MACS needs one thread")
    let N = ITensors.NDTensors, X = ITensors.NDTensors.Expose
        @eval N function mul!!(CM::AbstractArray, AM::AbstractArray, BM::AbstractArray, α, β)
            $OPS[1] += Float64(size(AM, 1)) * size(AM, 2) * size(BM, 2)
            return mul!(expose(CM), expose(AM), expose(BM), α, β)
        end
        @eval X function LinearAlgebra.eigen(E::Exposed)
            # block-sparse calls pass here twice, with the tensor and with its matrix
            parent(unexpose(E)) isa $N.Tensor || ($OPS[2] += Float64(size(unexpose(E), 1))^3)
            return eigen(unexpose(E))
        end
        @eval X function svd(E::Exposed; kwargs...)
            $OPS[3] += Float64(prod(size(unexpose(E)))) * minimum(size(unexpose(E)))
            return svd(unexpose(E); kwargs...)
        end
        @eval X function qr(E::Exposed)
            $OPS[3] += Float64(prod(size(unexpose(E)))) * minimum(size(unexpose(E)))
            return qr(unexpose(E))
        end
        @eval X function qr_positive(E::Exposed)
            $OPS[3] += Float64(prod(size(unexpose(E)))) * minimum(size(unexpose(E)))
            return qr_positive(unexpose(E))
        end
    end
    # diagnostics only, not part of the algorithm
    @eval parentmodule(spectral_step) stage_rel_residual(M::MPO, Ψ::MPS, rhs::MPS) = NaN
    @eval parentmodule(linear_rel_residual) linear_rel_residual(H::MPO, x::MPS, b::MPS, a0::Number, a1::Number) = NaN
end

# ---------------------------------------------------------------------------
# trajectories
# ---------------------------------------------------------------------------
energy(m, ψ) = real(inner(ψ', m.H, ψ)) / real(inner(ψ, ψ))

"""One step; returns the state and the statistics used in the CSV."""
function dm_step(method, m, ψ, dt, Λ, cutoff)
    chi_in = maxlinkdim(ψ)
    ops0 = copy(OPS)
    ops_expand = zeros(3)
    ops() = (; ops = OPS .- ops0, ops_expand)
    if startswith(method, "bug")        # as in m7's step!, keeping the expanded bond
        xcut = method == "bugF" ? sqrt(eps()) : method == "bug0" ? Inf :
            startswith(method, "bugE") ? exp10(-parse(Float64, method[5:end])) :
            throw(ArgumentError("unknown BUG variant $method"))
        t0 = time_ns()
        ψe = isinf(xcut) ? ψ : expand(ψ, m.H_s; alg = "global_krylov", krylovdim = 2, cutoff = xcut,
            apply_kwargs = (; maxdim = DM_MAXDIM, cutoff))
        t_expand = (time_ns() - t0) / 1e9
        ops_expand .= OPS .- ops0
        r = rank_adaptive_bug_step(m.H_s, ψe, dt; maxdim = DM_MAXDIM, cutoff, EXP_KW...)
        return r.state, (; S = summarize_local_solves(r.log), chi_in, chi_exp = maxlinkdim(ψe),
            chi_aux = r.info.chi_aug, t_expand, t_basis = r.info.t_basis, t_trunc = r.info.t_trunc,
            t_env = r.info.t_env, wall = (time_ns() - t0) / 1e9, global_res = NaN, ops()...)
    end
    t0 = time_ns()
    ψn, st = step!(method, m, ψ, dt, Λ, cutoff)
    wall = (time_ns() - t0) / 1e9 - st.t_excl
    return ψn, (; S = st.S, chi_in, chi_exp = chi_in, chi_aux = st.chi_aux, t_expand = 0.0,
        t_basis = 0.0, t_trunc = 0.0, t_env = st.S.t_env, wall, global_res = st.global_res, ops()...)
end

const DM_HEADER = "L,layout,d,U,method,n,rep,cutoff,maxdim,panel,tau,dtLambda,err,E,E_ref,chi,chi_exp,chi_aux,gamma,n_local,nmatvec,macs,macs_expand,eig_n3,eig_n3_expand,svd_n3,svd_n3_expand,mK_mean,mK_max,frac_ceiling,global_res,wall_s,t_matvec,t_krylov_other,t_factor,t_env,t_expand,t_basis,t_trunc,peak_rss_mib,commit"

"""
Run `method` with `n` substeps on each panel in `panels`.  `ref_at(k)` returns
`(error function of a state, reference energy)` at the end of panel `k`.
"""
function dm_trajectory(method, m, n, cutoff, edges, ref_at; io = nothing, rep = 1, panels = 1:(length(edges) - 1))
    Λ = m.Emax - m.E0
    ψ = copy(m.ψ0)
    out = NamedTuple[]
    tstart = time()
    for k in panels
        dt = (edges[k + 1] - edges[k]) / n
        sts = NamedTuple[]
        for i in 1:n
            if time() - tstart > DM_TLIMIT
                @printf("STOP %s %s n=%d after %.0f s in panel %d, substep %d\n", m.layout, method, n, time() - tstart, k, i)
                return ψ, out
            end
            ψ, st = dm_step(method, m, ψ, dt, Λ, cutoff)
            isfinite(norm(ψ)) || error("$method n=$n: nonfinite state in panel $k")
            push!(sts, st)
        end
        tot(f) = sum(f, sts)
        nloc = tot(s -> s.S.n_local)
        errf, Eref = ref_at(k)
        gres = [s.global_res for s in sts if !isnan(s.global_res)]
        row = (; m.L, m.layout, m.d, U = DM_U, method, n, rep, cutoff, maxdim = DM_MAXDIM, panel = k,
            tau = edges[k + 1], dtLambda = dt * Λ, err = errf(ψ), E = energy(m, ψ), E_ref = Eref,
            chi = maxlinkdim(ψ), chi_exp = maximum(s -> s.chi_exp, sts),
            chi_aux = maximum(s -> s.chi_aux, sts), gamma = maximum(s -> s.chi_exp / s.chi_in, sts),
            n_local = nloc, nmatvec = tot(s -> s.S.nmatvec), macs = tot(s -> s.ops[1]),
            macs_expand = tot(s -> s.ops_expand[1]), eig_n3 = tot(s -> s.ops[2]),
            eig_n3_expand = tot(s -> s.ops_expand[2]), svd_n3 = tot(s -> s.ops[3]),
            svd_n3_expand = tot(s -> s.ops_expand[3]),
            mK_mean = tot(s -> s.S.mK_mean * s.S.n_local) / nloc, mK_max = maximum(s -> s.S.mK_max, sts),
            frac_ceiling = tot(s -> s.S.frac_at_ceiling * s.S.n_local) / nloc,
            global_res = isempty(gres) ? NaN : maximum(gres), wall_s = tot(s -> s.wall),
            t_matvec = tot(s -> s.S.t_matvec), t_krylov_other = tot(s -> s.S.t_gmres_other),
            t_factor = tot(s -> s.S.t_factor), t_env = tot(s -> s.t_env), t_expand = tot(s -> s.t_expand),
            t_basis = tot(s -> s.t_basis), t_trunc = tot(s -> s.t_trunc), peak_rss_mib = peak_rss_mib(),
            commit = COMMIT_TAG)
        push!(out, row)
        if !isnothing(io)
            println(io, join((v isa AbstractFloat ? @sprintf("%.8e", v) : string(v) for v in values(row)), ","))
            flush(io)
        end
    end
    return ψ, out
end

function references(m, spec, edges)
    if spec == "none"
        return k -> (ψ -> NaN, NaN)
    elseif spec == "ed"
        ref = ed_reference(m)
        memo = Dict{Int, Tuple{Vector{Float64}, Float64}}()     # 128 MiB per panel at L = 6
        return function (k)
            v, E = get!(() -> ref(edges[k + 1]), memo, k)
            return ψ -> overlap_error(pair_vector(m, ψ), v), E
        end
    end
    R = deserialize(spec)
    (R.L == m.L && R.U == DM_U && R.edges == edges) || error("$spec was made for other parameters")
    return function (k)
        # the reference has its own site indices: move it onto those of `m`
        A = R.states[k]
        s = siteinds(A)
        φ = MPS([replaceind(A[i], s[i], m.pairs[i]) for i in eachindex(s)])
        m.layout == "super" && (φ = fuse_mps(φ, m.Cs))
        return ψ -> overlap_error(ψ, φ), R.E[k]
    end
end

# ---------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------
function dm_check(L, layouts, jobs)
    τmax, P = 2.0, 4
    edges = panel_edges(τmax, P)
    for layout in layouts
        m = dm_model(L, layout)
        hd = dense_hamiltonian(m)
        vals = eigvals(Symmetric(hd))
        v0 = pair_vector(m, m.ψ0)
        id = ed_reference(m)(0.0)[1]
        @printf("%-5s L=%d d=%2d sites=%d  |H - H'|=%.1e  E0(DMRG)-E0(ED)=%.1e  Emax+E0=%.1e  |v0 - 1/sqrt(D)|=%.1e  <H>_inf=%.1e  bonds=%s\n",
            layout, L, m.d, length(m.ψ0), norm(hd - hd'), m.E0 - vals[1], vals[end] + vals[1],
            norm(v0 - id), energy(m, m.ψ0) - tr(hd) / 4^L, string(linkdims(m.H_s)))
        # independent of the MPO: E0 at L = 2 and E(beta) of free fermions at U = 0
        L == 2 && @printf("      E0 - exact(L = 2) = %.1e\n", m.E0 + sqrt(DM_U^2 / 4 + 4))
        if DM_U == 0
            ε = [-2cos(π * q / (L + 1)) for q in 1:L]
            β = 2τmax
            @printf("      E(beta = %g) - free fermions = %.1e\n", β,
                ed_reference(m)(τmax)[2] - 2sum(ε ./ (exp.(β .* ε) .+ 1)))
        end
        flush(stdout)
        ref = references(m, "ed", edges)
        for job in jobs
            method, n = String.(split(job, ":"))
            _, rows = dm_trajectory(method, m, parse(Int, n), 1e-12, edges, ref)
            r = rows[end]
            @printf("      %-6s n=%s  max_err=%.2e  |E-E_ED|=%.1e  chi=%d  chi_exp=%d  gamma(last)=%.2f  nmatvec=%d\n",
                method, n, maximum(x -> x.err, rows), abs(r.E - r.E_ref), r.chi, r.chi_exp,
                r.gamma, sum(x -> x.nmatvec, rows))
            flush(stdout)
        end
    end
    return nothing
end

function dm_ref(L, τmax, P, cutoff, file, n = 2, nsweeps = 4)
    m = dm_model(L, "inter")
    edges = panel_edges(τmax, P)
    maxdim = 4096
    mkpath(dirname(abspath(file)))
    ed = L <= 6 ? references(m, "ed", edges) : k -> (ψ -> NaN, NaN)
    ψ = copy(m.ψ0)
    states = MPS[]
    Es = Float64[]
    chi_stage = 0
    rm(file * ".part"; force = true)        # of an earlier run
    tstart = time()
    for k in 1:P
        res = ceil = 0.0
        for _ in 1:n
            if time() - tstart > DM_TLIMIT
                println("ref stopped by DM_TLIMIT in panel $k; ", k == 1 ? "no finished panel" : "finished panels in $file.part")
                return nothing
            end
            # settings of "spec6" in ref/m7_crossover.jl except for the cap and the sweeps
            r = spectral_step(m.H_s, ψ, (edges[k + 1] - edges[k]) / n; p = 6, maxdim, cutoff, nsweeps,
                nsweeps_1site = 1, tol_sweep1 = 1e-4, gmres_tol = 1e-9, krylovdim = 20,
                spectral_width = m.Emax - m.E0, endpoint = :hw_auto, normalize_state = true,
                diagnostics = true)
            ψ = r.state
            chi_stage = max(chi_stage, r.info.maxlinkdim)
            res = max(res, r.info.diag.global_rel_residual)
            ceil = max(ceil, r.info.diag.summary.frac_at_ceiling)
        end
        push!(states, copy(ψ))
        push!(Es, energy(m, ψ))
        errf, Eed = ed(k)
        @printf("ref panel %d tau=%g E=%.10f chi=%d chi_stage=%d res=%.1e ceil=%.2f err(ED)=%.2e dE(ED)=%.1e rss=%.0f MiB\n",
            k, edges[k + 1], Es[end], maxlinkdim(ψ), chi_stage, res, ceil, errf(ψ), Es[end] - Eed, peak_rss_mib())
        flush(stdout)
        # <file>.part holds the finished panels, for refdiff if a long run has to be stopped
        serialize(file * ".tmp", (; L, U = DM_U, edges = edges[1:(k + 1)], cutoff, maxdim, n, nsweeps, states,
            E = Es, commit = COMMIT_TAG))
        mv(file * ".tmp", file * ".part"; force = true)
    end
    mv(file * ".part", file; force = true)
    return nothing
end

function dm_refdiff(fa, fb)
    A, B = deserialize(fa), deserialize(fb)
    (A.L == B.L && A.U == B.U) || error("references of different systems")
    for (i, τ) in enumerate(A.edges[2:end])
        j = findfirst(≈(τ), B.edges[2:end])
        isnothing(j) && continue
        a, b = A.states[i], B.states[j]
        b = MPS([replaceind(b[k], siteind(b, k), siteind(a, k)) for k in eachindex(a)])
        @printf("tau=%g overlap_error=%.2e E_a-E_b=%.1e chi=%d,%d\n", τ, overlap_error(a, b), A.E[i] - B.E[j],
            maxlinkdim(a), maxlinkdim(b))
    end
    return nothing
end

function dm_run(L, layout, τmax, P, cutoff, outdir, refspec, jobs)
    mkpath(outdir)
    m = dm_model(L, layout)
    edges = panel_edges(τmax, P)
    ref = references(m, refspec, edges)
    csv = joinpath(outdir, "dm_layout_panels.csv")
    isfile(csv) && error("$csv exists: `rep` counts from 1 in every call, use a new outdir")
    write_manifest(outdir, ARGS)
    io = open_csv(csv, DM_HEADER)
    warm = Set{String}()
    for (i, job) in enumerate(jobs)
        rep = count(==(job), jobs[1:i])
        method, n, c... = String.(split(job, ":"))
        cut = isempty(c) ? cutoff : parse(Float64, only(c))
        if get(ENV, "DM_WARMUP", "0") == "1" && !(method in warm)
            push!(warm, method)
            dm_trajectory(method, m, 1, cut, edges, k -> (ψ -> NaN, NaN); panels = 1:2)
        end
        GC.gc()
        _, rows = dm_trajectory(method, m, parse(Int, n), cut, edges, ref; io, rep)
        isempty(rows) && continue
        r = rows[end]
        @printf("RUN L=%d %-5s %-6s n=%s cut=%.0e rep=%d panels=%d wall=%.2f max_err=%.2e |dE|=%.1e chi=%d chi_exp=%d gamma(last)=%.2f chi_aux=%d nmatvec=%d macs=%.2e ceil=%.2f rss=%.0f MiB\n",
            L, layout, method, n, cut, rep, length(rows), sum(x -> x.wall_s, rows), maximum(x -> x.err, rows), abs(r.E - r.E_ref), maximum(x -> x.chi, rows),
            maximum(x -> x.chi_exp, rows), r.gamma, maximum(x -> x.chi_aux, rows), sum(x -> x.nmatvec, rows), sum(x -> x.macs, rows),
            maximum(x -> x.frac_ceiling, rows), peak_rss_mib())
        flush(stdout)
    end
    close(io)
    return nothing
end

function dm_main(a)
    mode = isempty(a) ? "" : a[1]
    if mode == "check"
        dm_check(parse(Int, a[2]), length(a) >= 3 ? a[3:3] : ["inter", "super"],
            length(a) >= 4 ? a[4:end] : ["spec4:1", "trap:4", "bugF:4"])
    elseif mode == "ref"
        dm_ref(parse(Int, a[2]), parse(Float64, a[3]), parse(Int, a[4]), parse(Float64, a[5]), a[6], parse.(Int, a[7:end])...)
    elseif mode == "refdiff"
        dm_refdiff(a[2], a[3])
    elseif mode == "run"
        dm_run(parse(Int, a[2]), a[3], parse(Float64, a[4]), parse(Int, a[5]), parse(Float64, a[6]), a[7], a[8], a[9:end])
    else
        error("usage: ref/dm_layout_probe.jl check | ref | refdiff | run  (see the file header)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    dm_main(ARGS)
end
