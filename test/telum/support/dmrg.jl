# Chain helpers, truncation adapter and two-site DMRG for the TELUM-1 Phase 0 spike.
#
# `environments`, `lanczos_ground` and `dmrg2!` are adapted from `getHrl`,
# `eigs_GS` and `DMRG_GS_2site!` of Telum.jl `test/support/dmrg.jl`
# (commit 1e3109c, MIT licence, Copyright (c) 2025-2026 Kiyeon Kim): printing
# and timing macros removed, the SVD split goes through `svd_truncate`, and
# sweeps stop on an energy tolerance.  Leg conventions are Telum's:
# MPS tensor ("SB,i-1" | "SLeft" '+', "S,i" '+', "SB,i" | "SRight" '-'),
# MPO tensor ("S,i" '+', "S,i" '-', "OB,i-1" | "OLeft", "OB,i" | "ORight").

using LinearAlgebra
using Telum

# ── truncation adapter ──────────────────────────────────────────────────────

"""
    truncation_rank(s, d; cutoff, maxdim, maxmult, rule = :exact) -> k

Number of multiplets kept from singular values `s` (per state, descending)
with degeneracies `d`.  `rule = :exact` keeps the fewest leading multiplets
whose discarded weight `sum_{j > k} d_j s_j^2 / sum_j d_j s_j^2` is at most
`cutoff`, within `maxdim` states and `maxmult` multiplets, and at least one.
`rule = :itensor` then applies the last step of NDTensors' `truncate!`: values
are kept only above `(p_k + p_{k+1}) / 2` (`p = s^2`), raised by `1e-3 p_k`
when `p_k` and `p_{k+1}` differ by less than `1e-3 p_k`, so a near-degenerate
group at the cut is dropped whole rather than split (ITensor's reported
truncation error leaves that group out).  For SU(2) multiplets the two rules
differ only for accidentally near-degenerate multiplets.
"""
function truncation_rank(s::AbstractVector, d::AbstractVector; cutoff::Real=0.0,
                         maxdim::Int=typemax(Int), maxmult::Int=typemax(Int),
                         rule::Symbol=:exact)
    rule in (:exact, :itensor) || throw(ArgumentError("rule must be :exact or :itensor"))
    w = d .* s .^ 2
    total = sum(w)
    tail = reverse(cumsum(reverse(vcat(w, 0.0))))[2:end]   # discarded if k kept
    k, nstates = 0, 0
    while k < length(s)
        # the first multiplet is kept even if it alone exceeds maxdim (NDTensors: n >= 1)
        k >= 1 && (k + 1 > maxmult || nstates + d[k+1] > maxdim) && break
        k >= 1 && tail[k] <= cutoff * total && break
        k += 1
        nstates += d[k]
    end
    if rule === :itensor && 1 <= k < length(s)
        p = s .^ 2
        docut = (p[k] + p[k+1]) / 2
        abs(p[k] - p[k+1]) < 1e-3 * p[k] && (docut += 1e-3 * p[k])
        k = max(1, count(>(docut), view(p, 1:k)))
    end
    return k
end

"""
    svd_truncate(Θ, left_legs, left_tag, right_tag; cutoff = 0.0, maxdim = typemax(Int),
                 maxmult = typemax(Int), svd_tol = 1e-12)

SVD with ITensor truncation semantics on top of Telum's `svd`.

* `cutoff` is the relative discarded weight `sum_trunc d s^2 / sum_all d s^2`
  (ITensor convention), not Telum's `sigma / sigma_max`;
* `maxdim` bounds the kept **states** `sum_kept d`, `maxmult` the kept multiplets.

Whole multiplets are kept or discarded, largest singular value first (see
`truncation_rank` for `rule`).  The first pass is Telum's
`svd(...; cutoff = svd_tol, get_lists = true)`; when the rule keeps fewer
multiplets than that pass, a second pass with `Nkeep` returns exactly the kept
set.  Returns `(U, S, Vd, info)` where `info` holds the discarded weight (the
weight actually discarded), the kept multiplet and state counts, the multiplet
count before truncation, and the number of SVD passes.
"""
function svd_truncate(Θ::AbstractTLArray, left_legs, left_tag::AbstractString,
                      right_tag::AbstractString; cutoff::Real=0.0, maxdim::Int=typemax(Int),
                      maxmult::Int=typemax(Int), svd_tol::Float64=1e-12, rule::Symbol=:exact)
    r = svd(Θ, left_legs, left_tag, right_tag; cutoff=svd_tol, get_lists=true)
    entries = vcat(r.kept_list, r.trunc_list)
    sort!(entries; by=e -> -e[1])
    s = [e[1] for e in entries]
    d = [e[2] for e in entries]
    total = sum(d .* s .^ 2)
    # the first pass dropped sigma <= svd_tol * sigma_max; it cannot return more than that
    k = min(truncation_rank(s, d; cutoff, maxdim, maxmult, rule), length(r.kept_list))
    nstates = sum(d[1:k]; init=0)
    discarded = k == 0 ? 1.0 : sum(d[k+1:end] .* s[k+1:end] .^ 2; init=0.0) / total
    npass = 1
    if k < length(r.kept_list)
        r = svd(Θ, left_legs, left_tag, right_tag; cutoff=svd_tol, Nkeep=k)
        npass = 2
    end
    info = (; discarded, nmult=k, nstates, nmult_full=length(entries),
            nstates_full=sum(e[2] for e in entries), npass, weight=total)
    return r.U, r.S, r.Vd, info
end

# ── MPS construction ────────────────────────────────────────────────────────

_left_tag(i) = i == 1 ? "SLeft" : "SB,$(i - 1)"
_right_tag(i, L) = i == L ? "SRight" : "SB,$i"

"""
    product_mps(mpo, pick) -> Vector{TLArray}

Product MPS built site by site from Clebsch-Gordan isometries: at site `i` the
running bond leg is fused with the site leg by `getIdentity`, and
`pick(i, qlabel)` selects the fused sector (return a multiplet index, usually
`1`, or `nothing` to drop it).  The last bond carries the target sector of the
whole chain (right-boundary leg "SRight").
"""
function product_mps(mpo::AbstractVector{<:TLArray}, pick)
    L = length(mpo)
    mps = Vector{TLArray{Float64,3}}(undef, L)
    prev = getvac(mpo[1], ("SLeft", "SLeft"))
    for i in 1:L
        li = findleg(prev; itag=_left_tag(i), dir='-')
        A = getIdentity((prev, li), (mpo[i], 2); itag="SL,$i")
        A = getsub(A, 3, x -> pick(i, x))
        A = TLArray(A, (_left_tag(i), "S,$i", _right_tag(i, L)))
        mps[i] = A
        prev = A
    end
    return mps
end

"""
    dimer_mps(mpo)

Product of nearest-neighbour singlets on bonds (1,2), (3,4), ... of an even
SU(2) spin-1/2 chain: the even sites keep only the total-spin-0 sector.
"""
function dimer_mps(mpo::AbstractVector{<:TLArray})
    iseven(length(mpo)) || throw(ArgumentError("dimer_mps needs an even chain length"))
    zq = zero_qlabels(mpo[1])
    return product_mps(mpo, (i, x) -> isodd(i) ? 1 : (x == zq ? 1 : nothing))
end

"""
    init_mps_ed(mpo, nkeep) -> (mps, E)

Iterative diagonalization of growing left blocks, keeping `nkeep` multiplets
per bond and the single lowest state at the end (adapted from `init_MPS` of
Telum's `test/support/dmrg.jl`).  The right-boundary sector is the one of that
lowest state, so later sweeps stay in it.
"""
function init_mps_ed(mpo::AbstractVector{<:TLArray}, nkeep::Int)
    L = length(mpo)
    mps = Vector{TLArray{Float64,3}}(undef, L)
    zq = zero_qlabels(mpo[1])
    prev = getvac(mpo[1], ("SLeft", "SLeft"))
    Hprev = addSingleton(prev; itag="OLeft", dir='-')
    E = NaN
    for i in 1:L
        li = findleg(prev; itag=i == 1 ? "SLeft" : "SB", dir='-')
        A = getIdentity((prev, li), (mpo[i], 2); itag="SL,$i")
        Hnow = A' * lock(A * Hprev * mpo[i]; itag="SL,$i")
        bli = findleg(Hnow; itag=i == L ? "ORight" : "OB,$i")
        Hmat = deleteSingleton(getsub(Hnow, bli, x -> x == zq ? 1 : nothing), bli)
        e = eigen((Hmat + Hmat') / 2; hermitian=true)
        ek, _ = discard_eigen(e, i == L ? 1 : nkeep, _right_tag(i, L), "SD,$i"; tol=0.0)
        mps[i] = prev = A * ek.V
        if i < L
            Hprev = lock(ek.V * Hnow; itag="SB") * ek.V'
        else
            E = ek.eig_list[1][1]
        end
    end
    return mps, E
end

# ── environments, local operator, expectation values ─────────────────────────

"""Left/right MPO environments as in Telum's `getHrl`: `env[i]` is left of site `i`, `env[i+2]` right of `i`."""
function environments(mpo, mps)
    L = length(mps)
    env = Vector{AbstractTLArray}(undef, L + 2)
    li = findleg(mps[1]; itag="SLeft")
    env[1] = addSingleton(getIdentity((mps[1]', li); itag="SLeft"); itag="OLeft", dir='-')
    ri = findleg(mps[end]; itag="SRight")
    env[end] = addSingleton(getIdentity((mps[end], ri); itag="SRight"); itag="ORight", dir='+')
    for i in 1:L
        env[i+1] = mps[i]' * lock(env[i] * mpo[i] * mps[i]; itag=_right_tag(i, L))
    end
    return env
end

"""Right-to-left update of `env[i+1]` (the environment right of site `i-1`) after site `i` changed."""
update_right!(env, mpo, mps, i) =
    (env[i+1] = (env[i+2] * mps[i]) * mpo[i] * lock(mps[i]'; itag=_left_tag(i)); env)

"""Left-to-right update of `env[i+1]` after site `i` changed."""
update_left!(env, mpo, mps, i) =
    (env[i+1] = (env[i] * mps[i]) * mpo[i] * lock(mps[i]'; itag=_right_tag(i, length(mps))); env)

"""Two-site effective operator `x -> Hl * x * W_i * W_{i+1} * Hr`."""
apply_heff2(Hl, Wi, Wj, Hr, x) = (((Hl * x) * Wi) * Wj) * Hr

"""`<psi|W|psi>` by a full left-to-right contraction (no canonical form assumed)."""
function expect_mpo(mpo, mps)
    env = environments(mpo, mps)
    return (env[end-1] * env[end])[]
end

"""`<psi|psi>`."""
function norm2_mps(mps)
    L = length(mps)
    li = findleg(mps[1]; itag="SLeft")
    E = getIdentity((mps[1]', li); itag="SLeft")
    for i in 1:L
        E = mps[i]' * lock(E * mps[i]; itag=_right_tag(i, L))
    end
    ri = findleg(mps[end]; itag="SRight")
    return real((E * getIdentity((mps[end], ri); itag="SRight"))[])
end

"""
    canonicalize!(mps, c)

Mixed canonical form around the two-site block `(c, c+1)`: sites `1..c-1`
left-orthonormal, sites `c+2..L` right-orthonormal.  Telum has no `qr`, so each
step is an untruncated two-site SVD (singular values below `1e-12 sigma_max`
are dropped).

Telum's singular-value tensor `S` has two incoming legs, so a right-to-left
split `(U * S, Vd)` leaves the bond incoming on both sides of `U * S` and
outgoing on the left of `Vd`.  Each right-to-left step therefore flips the new
bond on both tensors with `legflip` (the product is unchanged), so every site
keeps the orientation of the input: left bond and site incoming, right bond
outgoing.  `to_sparse_array` cannot convert a tensor whose legs are all
incoming, and Phase 1 keeps this orientation as the MPS convention.
"""
function canonicalize!(mps, c::Int)
    L = length(mps)
    split(k) = svd_truncate(mps[k] * mps[k+1],
                            [findleg(mps[k] * mps[k+1]; itag=t) for t in (_left_tag(k), "S,$k")],
                            "SB,$k,left", "SB,$k,right"; cutoff=0.0)
    for k in 1:c-1
        U, S, Vd, _ = split(k)
        mps[k] = removeitag(U, "left")
        mps[k+1] = removeitag(S * Vd, "left")
    end
    for k in L-1:-1:c+1
        U, S, Vd, _ = split(k)
        mps[k] = legflip(removeitag(U * S, "right"); itag="$k,SB")
        mps[k+1] = legflip(removeitag(Vd, "right"); itag="$k,SB")
    end
    return mps
end

# ── local eigensolver (Lanczos with full reorthogonalization) ───────────────

"""
Lowest eigenpair of `x -> apply_heff2(...)` by `nkrylov` Lanczos steps from
`x0`, reorthogonalized twice per step as in Telum's `eigs_GS`.
Returns `(x, E, nmatvec)`.
"""
function lanczos_ground(op, x0; nkrylov::Int=10, tol::Float64=1e-13)
    vs = AbstractTLArray[x0 / norm(x0)]
    α = Float64[]; β = Float64[]
    nmv = 0
    for k in 1:nkrylov
        w = op(vs[k]); nmv += 1
        push!(α, real((vs[k]' * w)[]))
        k == nkrylov && break
        for _ in 1:2
            cs = [(vs[j]' * w)[] for j in 1:k]
            w = sum((w, (-cs[j] * vs[j] for j in 1:k)...))
        end
        nw = norm(w)
        nw < tol && break
        push!(β, nw)
        push!(vs, w / nw)
    end
    m = length(α)
    F = eigen(SymTridiagonal(α, β[1:m-1]))
    c = F.vectors[:, 1]
    x = sum((c[j] * vs[j] for j in 1:m))
    return x / norm(x), F.values[1], nmv
end

# ── two-site DMRG ───────────────────────────────────────────────────────────

"""
    dmrg2!(mps, mpo; nsweeps = 10, cutoff = 1e-14, maxdim = typemax(Int), maxmult = typemax(Int),
           nkrylov = 10, etol = 1e-12, costs = false, timing = false, rule = :exact)

Two-site DMRG (right-to-left then left-to-right half sweeps, Telum's
`DMRG_GS_2site!` order) with ITensor-style truncation through `svd_truncate`
(`rule` as in `truncation_rank`).
Stops when two successive full sweeps differ by less than `etol` in energy.
Returns `(E, log)`; each sweep's entry holds the energy, the maximal discarded
weight, the maximal kept multiplet (`maxD`) and state (`maxchi`) counts, the
number of two-site updates, Lanczos matvecs and second SVD passes, and, with
`costs = true`, Telum's contraction and SVD cost counters (multiply counts on
reduced blocks); with `timing = true` the wall time per two-site update
(local solve, SVD and environment update).
"""
function dmrg2!(mps, mpo; nsweeps::Int=10, cutoff::Real=1e-14, maxdim::Int=typemax(Int),
                maxmult::Int=typemax(Int), nkrylov::Int=10, etol::Real=1e-12,
                costs::Bool=false, timing::Bool=false, rule::Symbol=:exact)
    L = length(mps)
    env = environments(mpo, mps)
    log = NamedTuple[]
    Eprev = Inf
    E = Inf
    for sweep in 1:nsweeps
        maxdisc, maxD, maxchi, nmv, nupd, npass2 = 0.0, 0, 0, 0, 0, 0
        costs && (read_reset_costs!(); set_accumul_costs!(true))
        t0 = time_ns()
        try
            for (range, forward) in ((L-1:-1:1, false), (1:L-1, true))
                for i in range
                    Θ0 = mps[i] * mps[i+1]
                    op = x -> apply_heff2(env[i], mpo[i], mpo[i+1], env[i+3], x)
                    Θ, E, n = lanczos_ground(op, Θ0; nkrylov)
                    nmv += n
                    nupd += 1
                    lids = [findleg(Θ; itag=t) for t in (_left_tag(i), "S,$i")]
                    U, S, Vd, info = svd_truncate(Θ, lids, "SB,$i,left", "SB,$i,right";
                                                  cutoff, maxdim, maxmult, rule)
                    npass2 += info.npass - 1
                    maxdisc = max(maxdisc, info.discarded)
                    maxD = max(maxD, info.nmult); maxchi = max(maxchi, info.nstates)
                    if forward
                        mps[i] = removeitag(U, "left")
                        mps[i+1] = removeitag(S * Vd, "left")
                        update_left!(env, mpo, mps, i)
                    else
                        # bond i stays incoming on both sides of U * S until the
                        # left-to-right half-sweep restores the orientation
                        # (see `canonicalize!`); no legflip, to keep the cost
                        # counters to the DMRG work itself
                        mps[i] = removeitag(U * S, "right")
                        mps[i+1] = removeitag(Vd, "right")
                        update_right!(env, mpo, mps, i + 1)
                    end
                end
            end
        finally
            costs && set_accumul_costs!(false)
        end
        tupd = timing ? (time_ns() - t0) / 1e9 / nupd : NaN
        ccost, scost = costs ? read_reset_costs!() : (0, 0)
        push!(log, (; sweep, E, maxdisc, maxD, maxchi, nupd, nmv, npass2, ccost, scost, tupd))
        abs(E - Eprev) < etol && break
        Eprev = E
    end
    return E, log
end

"""Multiplet count and state count of the leg tagged `itag` on `q`."""
function bond_dims(q::AbstractTLArray, itag::AbstractString)
    leg = findleg(q; itag)
    sp = copy(q).spaces[leg]
    return sum(last.(sp)), get_offset(symm(q), sp)[2]
end
