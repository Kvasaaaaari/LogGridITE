# Dense references for Telum `TLArray` tests (TELUM-1 Phase 0).
#
# The block between the COPIED markers is copied verbatim from Telum.jl
# `test/test_utils.jl` at commit 1e3109c21689e5f49c7b751e587118543f035ad9
# (MIT licence, Copyright (c) 2025-2026 Kiyeon Kim), because Telum does not
# export `to_sparse_array`.  Everything after the block is ours.

using LinearAlgebra
using Random
using SparseArrays
using SparseArrayKit
using LurCGT
using Telum

# ── COPIED from Telum test/test_utils.jl (1e3109c), lines 16-232 ──────────────
function _leg_kron(A::AbstractArray, B::AbstractArray, QD::Int)
    da = ntuple(l -> size(A, l), QD)
    db = ntuple(l -> size(B, l), QD)
    Ma, Mb = size(A, QD+1), size(B, QD+1)

    # Expand A: insert QD singleton dims between physical and bond, plus a 1 at end
    #   (da..., 1..._QD, Ma, 1)
    Ar = reshape(A, da..., ones(Int, QD)..., Ma, 1)
    # Expand B: insert QD singleton dims at the front, plus a 1 before Mb
    #   (1..._QD, db..., 1, Mb)
    Br = reshape(B, ones(Int, QD)..., db..., 1, Mb)

    # Broadcast multiply → (da..., db..., Ma, Mb)
    outer = Ar .* Br

    # Permute so matching legs are adjacent: (d1a,d1b, d2a,d2b, ..., Ma,Mb)
    perm = vcat([[l, QD+l] for l in 1:QD]..., 2QD+1, 2QD+2)
    outer_p = permutedims(outer, perm)

    # Reshape interleaved pairs into single legs
    return reshape(outer_p, ntuple(l -> da[l]*db[l], QD)..., Ma*Mb)
end

# ─── _legwise_kron ───────────────────────────────────────────────────────────
# Leg-wise Kronecker product of two QD-dimensional tensors (no bond leg).
#   A: (d_1, ..., d_QD),  B: (s_1, ..., s_QD)
#   Result: (d_1*s_1, ..., d_QD*s_QD)
# Convention: kron(A_l, B_l) per leg — A (CGT) is the slow index, B (RMT) fast.
function _legwise_kron(A::AbstractArray, B::AbstractArray)
    QD = ndims(A)
    da = ntuple(l -> size(A, l), QD)
    db = ntuple(l -> size(B, l), QD)
    # Expand A → (d1,1,d2,1,...), B → (1,s1,1,s2,...)
    Ar = reshape(A, Tuple(Iterators.flatten((da[l], 1) for l in 1:QD)))
    Br = reshape(B, Tuple(Iterators.flatten((1, db[l]) for l in 1:QD)))
    outer = Ar .* Br   # shape (d1, s1, d2, s2, ..., dQD, sQD)
    # Keep pair order (dl, sl) so that dl (A) is fast in the reshape.
    # Combined index per leg = (sl-1)*dl + rl  ↔  kron(B_l, A_l) w/ A fast
    perm = Tuple(Iterators.flatten((2l-1, 2l) for l in 1:QD))
    outer_p = permutedims(outer, perm)  # (d1, s1, d2, s2, ...)
    return reshape(outer_p, ntuple(l -> da[l]*db[l], QD)...)
end

# ─── contract_sparse ─────────────────────────────────────────────────────────
# Arbitrary contraction of two arrays over matching leg pairs.
# Remaining legs keep their original relative order:
#   result legs = (free legs of A in original order, free legs of B in original order)
#
#   A     : any AbstractArray  (works with SparseArray, plain Array, …)
#   B     : any AbstractArray
#   legs_A: legs of A to contract (1-based, length M)
#   legs_B: corresponding legs of B (must match sizes pairwise)
function contract_sparse(A::AbstractArray, B::AbstractArray,
                         legs_A::NTuple{M, Int},
                         legs_B::NTuple{M, Int}) where M
    keep_A = [i for i in 1:ndims(A) if !(i in legs_A)]
    keep_B = [i for i in 1:ndims(B) if !(i in legs_B)]

    @assert all(size(A, legs_A[k]) == size(B, legs_B[k]) for k in 1:M) "contracted leg size mismatch"

    # Permute A → (keep_A..., legs_A...)  and reshape to matrix (free × contr)
    Ap = permutedims(A, [keep_A; collect(legs_A)])
    sz_fA = [size(A, i) for i in keep_A]
    Amat  = reshape(Ap, prod(sz_fA; init=1), :)

    # Permute B → (legs_B..., keep_B...)  and reshape to matrix (contr × free)
    Bp = permutedims(B, [collect(legs_B); keep_B])
    sz_fB = [size(B, i) for i in keep_B]
    Bmat  = reshape(Bp, :, prod(sz_fB; init=1))

    # Contract via matrix multiply, then restore leg shapes
    return reshape(Amat * Bmat, sz_fA..., sz_fB...)
end

# ─────────────────────────────────────────────────────────────────────────────
# Compute offset map from a splist (space list) for a given symmetry tuple.
# Returns (leg_offset::Dict{qlabel => UnitRange}, leg_total::Int)
function get_offset(symm::Tuple, splist::Vector)
    N = length(symm)
    leg_offset = Dict{Any, UnitRange{Int}}()
    sector_size = Dict{Any, Int}()
    
    for (qlabels, RMTd) in splist
        irep_dim = prod(
            isabelian(symm[n]) ? 1 :
            dimension(getNsave_irep(symm[n], BigInt, qlabels[n]))
            for n in 1:N)
        sz = irep_dim * RMTd
        sector_size[qlabels] = sz
    end

    # Assign offsets in sorted qlabel order.
    off = 1
    for ql in sort(collect(keys(sector_size)))
        sz = sector_size[ql]
        leg_offset[ql] = off:off+sz-1
        off += sz
    end
    leg_total = off - 1
    return (leg_offset, leg_total)
end


# ─── to_sparse_array ───────────────────────────────────────────────────────────
# Convert a TLArray to a sparse array using its spaces field for offset computation.
function to_sparse_array(q::TLArray{T, QD, N, RD},
    ::Type{FT}) where {T, QD, N, RD, FT}

    symmetries = symm(q)
    # ── Step 1: offset map ──────────────────────────────────────────────────
    # Use spaces field directly for each leg's offset computation.
    leg_info = [get_offset(symmetries, q.spaces[l]) for l in 1:QD]
    leg_offsets = [li[1] for li in leg_info]
    leg_total = [li[2] for li in leg_info]

    # ── Step 2: allocate output array ───────────────────────────────────────
    result = SparseArray(zeros(FT, leg_total...))

    # ── Step 3: accumulate each sector's contribution ────────────────────────
    for sector_index in Telum.sector_slots(q)
        q.iszero[sector_index] && continue
        # For each symmetry n, build the CGT contracted with its w-matrix.
        # After contracting, cgt_wmats[n] has shape
        #   (d_phys_1^(n), ..., d_phys_QD^(n), M_n)
        # where d_phys_l^(n) = irrep dim at physical leg l for symmetry n,
        # and M_n = size(wmat, 2) (compressed bond dimension after SVD).
        cgt_wmats = Vector{Array{FT}}(undef, N)
        for n in 1:N
            S   = symmetries[n]
            qlabels, cgp, legdir = Telum._sector_cgt_metadata(q, sector_index, n)
            wmat = Telum.sector_wmat(q, sector_index, n)
            M   = size(wmat, 2)

            if isabelian(S)
                # Abelian symmetry: irrep dim = 1 at every leg, outer multiplicity = 1.
                # CGT is trivially the scalar 1; the contracted result is just the
                # w-matrix sector reshaped to (1,...,1, M).
                @assert M == 1 "Unexpected bond dimension for abelian symmetry $n"
                cgt_wmats[n] = reshape(FT.(wmat), ones(Int, QD)..., M)
            else
                # a. Extract CGT qlabels from this CGR.
                nin, nout = legdir
                insp  = Tuple(qlabels[i] for i in 1:nin)
                outsp = Tuple(qlabels[i] for i in nin+1:QD)
                insp_, _ = remove_zeros(S, insp)
                outsp_, _ = remove_zeros(S, outsp)

                CGTom = get_CGTom(S, insp_, outsp_)
                om    = CGTom.totalOM
                @assert om == size(wmat, 1) "outer multiplicity mismatch for symmetry $n"

                canbasis = get_canonical_basis(S, insp, outsp, CGTom)

                # b. Allocate (CGT_shape..., om).
                cgt_shape = size(Array(canbasis[1]))   # (d_in_1,...,d_out_NO) in canonical order
                cgt_arr   = zeros(FT, cgt_shape..., om)

                # c. Fill each om-slice with the corresponding canonical basis element.
                for i in 1:om cgt_arr[fill(:, QD)..., i] .= Array(canbasis[i]) end

                # d. Contract last (om) leg of cgt_arr with first (om) leg of wmat.
                #    cgt_arr: (...cgt_shape..., om)  →  flatten to (prod_shape, om)
                #    wmat:    (om, M)
                #    result:  (prod_shape, M)  →  reshaped to (cgt_shape..., M)
                wmat_data   = wmat                                 # (om, M)
                cgt_flat    = reshape(cgt_arr, :, om)              # (prod(cgt_shape), om)
                result_flat = cgt_flat * wmat_data                 # (prod(cgt_shape), M)
                cgt_wmat_canon = reshape(result_flat, cgt_shape..., M)

                # Permute from canonical leg order to physical leg order using cgp.
                # cgp[l] = canonical axis that corresponds to physical leg l,
                # so permutedims with perm = (cgp..., QD+1) maps canonical → physical.
                perm = (cgp..., QD+1)
                cgt_wmats[n] = permutedims(cgt_wmat_canon, perm)
            end
        end

        # e. Kronecker product over symmetries to get the combined CGT block.
        #    cgt_wmats[n]: (d_1^(n), ..., d_QD^(n), M_n)
        #    cgt_block:    (irep_dim_1, ..., irep_dim_QD, M_total)
        cgt_block = cgt_wmats[1]
        for n in 2:N
            cgt_block = _leg_kron(cgt_block, cgt_wmats[n], QD)
        end
        # cgt_block has shape (irep_dim_1, ..., irep_dim_QD, M_total)
        # where irep_dim_l = prod_n d_l^(n)  and  M_total = prod_n M_n.
        chi = size(cgt_block, QD + 1)   # = M_total

        # ── Step 3a: Merge all OM (non-physical) legs of RMT ─────────────────
        # RMT shape: (s_1, ..., s_QD, M_1, ..., M_N)  →  (s_1, ..., s_QD, chi)
        # Julia column-major reshape: M_1 varies fastest, consistent with how
        # _leg_kron built up the bond dimension in cgt_block.
        rmt = Array(Telum.sector_rmt(q, sector_index))
        rmt_merged = reshape(rmt, size(rmt)[1:QD]..., chi)

        # ── Step 3b: Σ_i kron(CGT[:,...,:,i], RMT[:,...,:,i]) ────────────────
        d_phys = ntuple(l -> size(cgt_block,  l), QD)   # irep dims per leg
        s_phys = ntuple(l -> size(rmt_merged, l), QD)   # RMT free dims per leg
        block  = zeros(FT, ntuple(l -> d_phys[l] * s_phys[l], QD))
        col    = fill(:, QD)   # helper for slicing all physical legs
        for i in 1:chi
            block .+= _legwise_kron(cgt_block[col..., i], rmt_merged[col..., i])
        end

        # ── Step 3c: Scatter block into result at the correct qlabel offsets ─
        ranges = Tuple(leg_offsets[l][Telum.sector_qlabel(q, sector_index, l)] for l in 1:QD)
        result[ranges...] .+= block
    end

    return result
end

to_sparse_array(q::TLArray) = to_sparse_array(q, eltype(q))

to_sparse_array(q::TLArrayView, ::Type{FT} = Float64) where {FT} =
    to_sparse_array(Telum._eager_tlarray(q), FT)
to_sparse_array(q::TLArrayView) = to_sparse_array(q, eltype(q))
# ── end COPIED ──────────────────────────────────────────────────────────────

"""Dense array of a `TLArray` (or view), with legs in the tensor's leg order."""
dense(q::AbstractTLArray) = Array(to_sparse_array(q, promote_type(eltype(q), Float64)))
dense(q::AbstractTLArray, ::Type{FT}) where {FT} = Array(to_sparse_array(q, FT))

"""Copy of `q` with the same sectors and leg data but random reduced tensors."""
function randomize(rng::AbstractRNG, q::TLArray, ::Type{T}=Float64) where {T}
    rmts = [randn(rng, T, size(r)...) for r in q.RMTs]
    return TLArray(symm(q), copy(q.qlabels), copy(q.wmatdata), copy(q.wmatinfo), rmts,
                   q.inds, q.spaces)
end
randomize(rng::AbstractRNG, q::TLArrayView, ::Type{T}=Float64) where {T} =
    randomize(rng, copy(q), T)

_leg_key(ix::TLIndex) = (ix.itags, ix.plev, ix.dual)

"""
    dense_contract(A, indsA, spacesA, B, indsB, spacesB)

Dense contraction that applies the leg-matching rule of Telum's `*`
(same itags, plev and dual, opposite direction, both unlocked, equal spaces)
to dense arrays.  Returns the dense result and the index and space lists of
its legs (free legs of `A`, then free legs of `B`).
"""
function dense_contract(A::AbstractArray, indsA, spacesA, B::AbstractArray, indsB, spacesB)
    la, lb = Int[], Int[]
    for (i, ia) in enumerate(indsA)
        ia.lock == 0 || continue
        for (j, ib) in enumerate(indsB)
            j in lb && continue
            if ib.lock == 0 && _leg_key(ia) == _leg_key(ib) && ia.dir != ib.dir &&
               spacesA[i] == spacesB[j]
                push!(la, i); push!(lb, j)
                break
            end
        end
    end
    isempty(la) && error("dense_contract: no matching legs")
    C = contract_sparse(A, B, Tuple(la), Tuple(lb))
    fa = [i for i in eachindex(indsA) if !(i in la)]
    fb = [j for j in eachindex(indsB) if !(j in lb)]
    inds = vcat([indsA[i] for i in fa], [indsB[j] for j in fb])
    spaces = vcat([spacesA[i] for i in fa], [spacesB[j] for j in fb])
    return Array(C), inds, spaces
end

"""Leg permutation `p` with `inds_from[p[k]] == inds_to[k]` (matched by itags, plev, dual, dir)."""
function leg_perm(inds_from, inds_to)
    p = Int[]
    for it in inds_to
        k = findfirst(i -> _leg_key(inds_from[i]) == _leg_key(it) && inds_from[i].dir == it.dir &&
                           !(i in p), eachindex(inds_from))
        k === nothing && error("leg_perm: no leg $(it) in $(inds_from)")
        push!(p, k)
    end
    return p
end

# ── exact diagonalization references ────────────────────────────────────────

_site_op(op, j, L) = kron((k == j ? op : Matrix{Float64}(I, size(op)...) for k in L:-1:1)...)

"""Dense open-chain spin-1/2 Heisenberg Hamiltonian sum_j J_j S_j.S_{j+1} (site 1 fastest)."""
function dense_heisenberg(L::Int; J=ones(L - 1))
    sp = [0.0 1.0; 0.0 0.0]; sm = collect(sp'); sz = [0.5 0.0; 0.0 -0.5]
    H = zeros(2^L, 2^L)
    for j in 1:L-1
        J[j] == 0 && continue
        H .+= J[j] .* (_site_op(sz, j, L) * _site_op(sz, j + 1, L) .+
                       0.5 .* (_site_op(sp, j, L) * _site_op(sm, j + 1, L) .+
                               _site_op(sm, j, L) * _site_op(sp, j + 1, L)))
    end
    return H
end

"""
Sparse Fock-space annihilators `c[m]` for an open Hubbard chain with modes
(1up, 1dn, 2up, 2dn, ...), Jordan-Wigner ordered (mode 1 fastest).
"""
function hubbard_modes(L::Int)
    nm = 2L
    a = sparse([0.0 1.0; 0.0 0.0])          # |0>,|1> basis: a|1> = |0>
    Z = sparse([1.0 0.0; 0.0 -1.0])
    Id = sparse(1.0I, 2, 2)
    return [kron((k < m ? Z : k == m ? a : Id for k in nm:-1:1)...) for m in 1:nm]
end

"""
Sparse H - mu N for the open Hubbard chain,
-t sum_{i,s} (c^+_{i s} c_{i+1 s} + h.c.) + U sum_i n_{i up} n_{i dn} - mu N,
and the diagonal (N, 2 Sz) label of each Fock basis state.
"""
function sparse_hubbard(L::Int; t=1.0, U=4.0, mu=0.0)
    c = hubbard_modes(L)
    up(i) = 2i - 1; dn(i) = 2i
    n(m) = c[m]' * c[m]
    H = spzeros(4^L, 4^L)
    for i in 1:L-1, s in (up, dn)
        hop = c[s(i)]' * c[s(i + 1)]
        H += -t * (hop + hop')
    end
    for i in 1:L
        H += U * (n(up(i)) * n(dn(i))) - mu * (n(up(i)) + n(dn(i)))
    end
    nup = sum(Vector(diag(n(up(i)))) for i in 1:L)
    ndn = sum(Vector(diag(n(dn(i)))) for i in 1:L)
    labels = [(round(Int, nup[k] + ndn[k]), round(Int, nup[k] - ndn[k])) for k in eachindex(nup)]
    return H, labels, c
end

"""
Lowest eigenvalue of a Hermitian matrix that is block diagonal in the basis
labels `labels`; also returns the label of the minimizing block.
"""
function blocked_ground_energy(H::AbstractMatrix, labels::AbstractVector)
    E, best = Inf, first(labels)
    for lab in unique(labels)
        idx = findall(==(lab), labels)
        e = eigmin(Symmetric(Matrix(H[idx, idx])))
        e < E && ((E, best) = (e, lab))
    end
    return E, best
end
