# Tier A MPO builders for the TELUM-1 Phase 0 spike (`ref/opsum_mpo_design.md` §4.1).
#
# `build_mpo` generalizes `build_MPO` of Telum.jl `test/support/dmrg.jl`
# (commit 1e3109c, MIT licence, Copyright (c) 2025-2026 Kiyeon Kim) to
# site-dependent operator matrices; `hubbard_mpo` follows its `HubbardMPO`.
# Every entry of an operator matrix stays defined at every site (a vanishing
# coupling is a zero multiple), so `oplus` gives the same bond spaces on every
# site and neighbouring tensors contract.

using LinearAlgebra
using Telum

"""
    build_mpo(qss_at, L) -> Vector{TLArray{Float64,4}}

`qss_at(i)` returns the lower-triangular operator matrix of site `i`, whose
entries are rank-4 tensors with legs (site in, site out, left bond, right bond).
The left boundary keeps the last row (`getsub(..., -1)`), the right boundary
the first column, as in Telum's `build_MPO`.  Legs are tagged
`("S,i", "S,i", "OB,i-1" | "OLeft", "OB,i" | "ORight")`.
"""
function build_mpo(qss_at, L::Int)
    mpo = Vector{TLArray{Float64,4}}(undef, L)
    for i in 1:L
        t = oplus(qss_at(i), (3, 4))
        zq = zero_qlabels(t)
        tags = ("S,$i", "S,$i", i > 1 ? "OB,$(i - 1)" : "OLeft", i < L ? "OB,$i" : "ORight")
        if L == 1
            t = getsub(getsub(t, 3, x -> x == zq ? -1 : nothing), 4, x -> x == zq ? 1 : nothing)
        elseif i == 1
            t = getsub(t, 3, x -> x == zq ? -1 : nothing)
        elseif i == L
            t = getsub(t, 4, x -> x == zq ? 1 : nothing)
        end
        mpo[i] = TLArray(t, tags)
    end
    return mpo
end

_coef(c::Number, i) = c
_coef(c::AbstractVector, i) = c[i]
_coef(c::Function, i) = c(i)

"""
    heisenberg_mpo_su2(L; J = 1.0, shift = 0.0)

SU(2)-symmetric open spin-1/2 chain `sum_j J_j S_j.S_{j+1} - shift`, bond
dimension 3 multiplets (D = 3); the shift is distributed as `-(shift/L) 1` per
site.  `J` is a number, a vector of length `L - 1` or a function of the bond.
"""
function heisenberg_mpo_su2(L::Int; J=1.0, shift=0.0)
    q = getLocalSpace(SpinOptions(:SU2, 1), ("site", "site", "op"))
    i4d = addSingleton(q.I; nlegs=2, itag=("left", "right"), dir=('+', '-'))
    s4d = setitag(addSingleton(q.S, 3; itag="left", dir='+'), 4, "right")
    sc4d = permutedims(setitag(addSingleton(q.S'; itag="right", dir='-'), 3, "left"),
                       (2, 1, 3, 4))
    return build_mpo(L) do i
        qss = Matrix{AbstractTLArray{Float64,4}}(undef, 3, 3)
        qss[1, 1] = qss[3, 3] = i4d
        qss[2, 1] = sc4d
        qss[3, 1] = (-shift / L) * i4d
        qss[3, 2] = (i < L ? _coef(J, i) : 0.0) * s4d
        qss
    end
end

"""
    heisenberg_mpo_u1(L; J = 1.0, shift = 0.0)

Same Hamiltonian with only U(1) (S^z) conserved, D = 5 (Telum's `XXZMPO`
pattern with the couplings of `S_j.S_{j+1}`).  Telum's U(1) spin operators are
spherical components; the transverse channels pair `Sp` with the conjugate
`Sp'` on the next site (and `Sm` with `Sm'`), which reproduces
`(S+S- + S-S+)/2` with unit coefficient (checked against ED in `test/telum`).
"""
function heisenberg_mpo_u1(L::Int; J=1.0, shift=0.0)
    q = getLocalSpace(SpinOptions(:U1, 1), ("site", "site", "op"))
    i4d = addSingleton(q.I, (3, 4); itag=("left", "right"), dir=('+', '-'))
    left(op) = setitag(addSingleton(op, 3; itag="left", dir='+'), 4, "right")
    right(op) = permutedims(setitag(addSingleton(op', 4; itag="right", dir='-'), 3, "left"),
                            (2, 1, 3, 4))
    sz4d = addSingleton(q.Sz, (3, 4); itag=("left", "right"), dir=('+', '-'))
    return build_mpo(L) do i
        Jc = i < L ? _coef(J, i) : 0.0
        qss = Matrix{AbstractTLArray{Float64,4}}(undef, 5, 5)
        qss[1, 1] = qss[5, 5] = i4d
        qss[2, 1] = right(q.Sp)
        qss[3, 1] = right(q.Sm)
        qss[4, 1] = sz4d
        qss[5, 1] = (-shift / L) * i4d
        qss[5, 2] = Jc * left(q.Sp)
        qss[5, 3] = Jc * left(q.Sm)
        qss[5, 4] = Jc * sz4d
        qss
    end
end

"""
    hubbard_mpo(L; t = 1.0, U = 4.0, mu = 0.0, opt = FermionSOptions(1, :U1, :SU2, nothing))

Open Hubbard chain `-t sum (c^+_i c_{i+1} + h.c.) + U sum n_up n_dn - mu N`.
With `U(1)_N x SU(2)_S` (default) the annihilator is the spinor `q.F` and
D = 4 multiplets; with `U(1)_N x U(1)_Sz` (`FermionSOptions(1, :U1, :U1,
nothing)`) it is the pair `q.Fu`, `q.Fd` and D = 6.  Operator construction and
the fermionic string `q.Z` follow Telum's `HubbardMPO`; the on-site term is
`U/2 n(n-1) - mu n`.  `t`, `U`, `mu` may be site- or bond-dependent.
"""
function hubbard_mpo(L::Int; t=1.0, U=4.0, mu=0.0,
                     opt::FermionSOptions=FermionSOptions(1, :U1, :SU2, nothing))
    q = getLocalSpace(opt, ("site", "site", "op"))
    Fs = haskey(q, :F) ? (q.F,) : (q.Fu, q.Fd)
    nloc = sum(lock(F', 2) * F for F in Fs)
    n2 = lock(nloc - 1, 1) * nloc                      # n(n-1)
    i4d = addSingleton(q.I; nlegs=2, itag=("left", "right"), dir=('+', '-'))
    chans = map(Fs) do F
        ZF_flip = setitag(legflip(lock(q.Z, 1) * F, 3), 3, "left")
        FcZ = permutedims(F' * lock(q.Z, 2), (1, 3, 2))
        f4d = setitag(addSingleton(F, 3; itag="left", dir='+'), 4, "right")
        fc_flip = addSingleton(legflip(F', 3), 3; itag="left", dir='+')
        fc_flip = setitag(permutedims(fc_flip, (2, 1, 3, 4)), 4, "right")
        fcz4d = setitag(addSingleton(FcZ; itag="right", dir='-'), 3, "left")
        zf4d = addSingleton(ZF_flip; itag="right", dir='-')
        (; fcz4d, zf4d, f4d, fc_flip)
    end
    onsite(Ui, mui) = addSingleton(n2 * (Ui / 2) - mui * nloc;
                                   nlegs=2, itag=("left", "right"), dir=('+', '-'))
    D = 2 + 2 * length(Fs)
    return build_mpo(L) do i
        ti = i < L ? _coef(t, i) : 0.0
        qss = Matrix{AbstractTLArray{Float64,4}}(undef, D, D)
        qss[1, 1] = qss[D, D] = i4d
        for (k, c) in enumerate(chans)
            qss[2k, 1] = c.fcz4d
            qss[2k + 1, 1] = c.zf4d
            qss[D, 2k] = -ti * c.f4d
            qss[D, 2k + 1] = -ti * c.fc_flip
        end
        qss[D, 1] = onsite(_coef(U, i), _coef(mu, i))
        qss
    end
end
