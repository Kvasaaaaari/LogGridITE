# Shared helpers for the Heisenberg benchmarks (trapezoid and spectral).
#
# These are test utilities, not library replacements: `mps_to_vector` has no
# exported equivalent in ITensorMPS, `mps_energy` is the library `inner`
# one-liner, and the rest are model/reference constructions specific to these
# benchmarks.

using ITensors, ITensorMPS
using LinearAlgebra

function heisenberg_mpo(sites)
    N = length(sites)
    os = OpSum()
    for j in 1:(N - 1)
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += 1.0, "Sz", j, "Sz", j + 1
    end
    return MPO(os, sites)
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

# overlap error sqrt(1 - |<a|b>|^2) for normalized vectors
function overlap_error(a::AbstractVector, b::AbstractVector)
    ov = abs(dot(a, b)) / (norm(a) * norm(b))
    return sqrt(max(0.0, 1 - ov^2))
end
