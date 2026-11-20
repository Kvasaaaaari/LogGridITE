# Shared helpers for the Heisenberg benchmarks (trapezoid and spectral).
#
# These are test utilities, not library replacements: `mps_to_vector` has no
# exported equivalent in ITensorMPS, `mps_energy` is the library `inner`
# one-liner, and the rest are model/reference constructions specific to these
# benchmarks.

using ITensors, ITensorMPS
using LinearAlgebra
using Printf: @printf

function heisenberg_mpo(sites; shift::Real = 0.0)
    N = length(sites)
    os = OpSum()
    for j in 1:(N - 1)
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += 1.0, "Sz", j, "Sz", j + 1
    end
    if shift != 0.0
        # Distribute -shift * I uniformly across onsite terms so bond dimension
        # stays D_H = 5 and QN symmetry is preserved without global cancellation.
        per_site = -Float64(shift) / N
        for j in 1:N
            os += per_site, "Id", j
        end
    end
    return MPO(os, sites)
end

neel_mps(sites) = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:length(sites)])

# Exact maximum eigenvalue E_max = (N - 1) / 4 of the 1D spin-1/2
# antiferromagnetic Heisenberg chain (J = 1, OBC), attained on the
# ferromagnetic multiplet |↑↑...↑⟩.  Combined with the DMRG ground-state energy
# E0, this gives the exact spectral width Λ = E_max - E0 and the explicit
# Heun / forward-Euler stability threshold Δτ_crit = 2 / Λ at any chain length N.
heisenberg_emax(N::Int) = 0.25 * (N - 1)

# Ground-state energy E0 and MPS ψ_gs via ITensorMPS.dmrg (O(N χ^3 d^2)),
# scaling to N = 100+ without any 2^N Hilbert-space construction.
function dmrg_ground_state(
        H::MPO, ψ0::MPS;
        nsweeps::Int = 10,
        maxdim = [20, 60, 120, 200, 300],
        cutoff::Real = 1e-12,
        noise = [1e-6, 1e-7, 1e-8, 0.0],
        outputlevel::Int = 0
    )
    E0, ψ_gs = dmrg(H, ψ0; nsweeps, maxdim, cutoff, noise, outputlevel)
    return E0, ψ_gs
end

# Dense Heisenberg Hamiltonian; site 1 is the most significant tensor factor
# (same convention as `mps_to_vector` and test/mps_bench/dmrg_heisenberg.jl).
function dense_heisenberg(N::Int)
    Sz = [0.5 0.0; 0.0 -0.5]
    Sp = [0.0 1.0; 0.0 0.0]
    Sm = [0.0 0.0; 1.0 0.0]
    Id = Matrix{Float64}(I, 2, 2)
    op_at(op, k) = reduce(kron, [i == k ? op : Id for i in 1:N])

    H = zeros(2^N, 2^N)
    for j in 1:(N - 1)
        H .+= 0.5 .* (op_at(Sp, j) * op_at(Sm, j + 1))
        H .+= 0.5 .* (op_at(Sm, j) * op_at(Sp, j + 1))
        H .+= op_at(Sz, j) * op_at(Sz, j + 1)
    end
    return H
end

# Full state vector of an MPS with dense site indices.  Site 1 is the most
# significant tensor factor, matching `dense_heisenberg`.  Complex output so
# that the same helper works for the spectral (possibly complex) states.
function mps_to_vector(ψ::MPS)
    s = siteinds(ψ)
    N = length(ψ)
    onehots = [[onehot(s[k] => v) for v in 1:2] for k in 1:N]
    v = zeros(ComplexF64, 2^N)
    for cfg in Iterators.product(ntuple(_ -> 1:2, N)...)
        idx = 1 + sum((cfg[k] - 1) * 2^(N - k) for k in 1:N)
        T = ITensor(1.0 + 0.0im)
        for k in 1:N
            T *= ψ[k] * onehots[k][cfg[k]]
        end
        v[idx] = scalar(T)
    end
    return v
end

mps_energy(ψ::MPS, H::MPO) = real(inner(ψ', H, ψ)) / real(inner(ψ, ψ))

# panel grid of the paper: P panels with endpoints {0, τmax/2^(P-j)} and
# n uniform steps per panel
function panel_grid(τmax::Real, P::Int, n::Int)
    edges = [j == 0 ? 0.0 : τmax / 2^(P - j) for j in 0:P]
    dτ = Float64[]
    for i in 1:P
        append!(dτ, fill((edges[i + 1] - edges[i]) / n, n))
    end
    return dτ
end

# overlap error sqrt(1 - |<a|b>|^2) for normalized vectors (small-N dense checks)
function overlap_error(a::AbstractVector, b::AbstractVector)
    ov = abs(dot(a, b)) / (norm(a) * norm(b))
    return sqrt(max(0.0, 1 - ov^2))
end

# MPS-native overlap error in O(N χ^3 d) without forming 2^N state vectors.
# `metric = :fidelity_sq` computes sqrt(1 - |<a|b>|^2);
# `metric = :paper` computes sqrt(1 - |<a|b>|) as written in the Fig. 1 caption
# of Zima et al. (arXiv:2606.02930).
function overlap_error(a::MPS, b::MPS; metric::Symbol = :fidelity_sq)
    na = norm(a)
    nb = norm(b)
    (isfinite(na) && isfinite(nb) && na > 0 && nb > 0) || return NaN
    ov = clamp(abs(inner(a, b)) / (na * nb), 0.0, 1.0)
    if metric === :fidelity_sq
        return sqrt(max(0.0, 1.0 - ov^2))
    elseif metric === :paper
        return sqrt(max(0.0, 1.0 - ov))
    else
        throw(ArgumentError("unknown overlap metric = $metric (use :fidelity_sq or :paper)"))
    end
end

function write_compare_csv(path::AbstractString, rows)
    open(path, "w") do io
        println(io, "tau,time,chi,E,err")
        for (τ, t, χ, E, err) in rows
            @printf(io, "%.10e,%.6e,%d,%.12f,%.6e\n", τ, t, χ, E, err)
        end
    end
end
