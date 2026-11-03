# Shared exact-reference helpers for the Fig. 1 comparison.
#
# Only stdlib (SparseArrays, LinearAlgebra) and KrylovKit are used, so this
# file can be included both by the project environment (ITensors 0.9.32) and
# by the separate ITensorTDVP environment (ITensors 0.6.23).
#
# The sparse Hamiltonian uses the same basis convention as the MPS vector
# helpers: site 1 is the most significant tensor factor, i.e. the basis index
# is 1 + sum_k (s_k - 1) * 2^(N-k).

using SparseArrays
using LinearAlgebra
using KrylovKit

function sparse_heisenberg(N::Int)
    Sz = sparse([0.5 0.0; 0.0 -0.5])
    Sp = sparse([0.0 1.0; 0.0 0.0])
    Sm = sparse([0.0 0.0; 1.0 0.0])
    Id = sparse([1.0 0.0; 0.0 1.0])
    ops = Dict("Sz" => Sz, "Sp" => Sp, "Sm" => Sm)
    mats = Dict(
        op => [reduce(kron, [i == k ? ops[op] : Id for i in 1:N]) for k in 1:N]
            for op in keys(ops)
    )
    H = spzeros(2^N, 2^N)
    for j in 1:(N - 1)
        H += 0.5 * (mats["Sp"][j] * mats["Sm"][j + 1])
        H += 0.5 * (mats["Sm"][j] * mats["Sp"][j + 1])
        H += mats["Sz"][j] * mats["Sz"][j + 1]
    end
    return H
end

function neel_vector(N::Int)
    v = zeros(2^N)
    idx = 1
    for k in 1:N
        s = isodd(k) ? 1 : 2       # Up = 1, Dn = 2
        idx += (s - 1) * 2^(N - k)
    end
    v[idx] = 1.0
    return v
end

"""
    exact_state(H, v0, τ; krylovdim=50, maxiter=200, tol=1e-12)

Normalized exact state `exp(-τH)|v0>` from KrylovKit's matrix-free
`exponentiate` (library call; no custom Lanczos).
"""
function exact_state(H, v0, τ::Real; krylovdim = 50, maxiter = 200, tol = 1e-12)
    if τ == 0
        return normalize(copy(v0))
    end
    w, info = exponentiate(H, -τ, v0; krylovdim, maxiter, tol)
    if info.converged == 0
        @warn "exact_state: exponentiate did not converge at τ=$τ" info
    end
    return w ./ norm(w)
end

function exact_ground_energy(H, v0; krylovdim = 40, maxiter = 100, tol = 1e-10)
    vals, _, info = eigsolve(H, v0, 1, :SR; krylovdim, maxiter, tol)
    info.converged == 0 && @warn "exact_ground_energy: eigsolve did not converge" info
    return vals[1]
end

function overlap_error(a::AbstractVector, b::AbstractVector)
    ov = abs(dot(a, b)) / (norm(a) * norm(b))
    return sqrt(max(0.0, 1 - ov^2))
end

# CSV with the columns used by test/fig/plot_compare.py
function write_compare_csv(path, rows)
    open(path, "w") do io
        println(io, "tau,time,chi,energy,err")
        for (τ, t, chi, E, err) in rows
            println(io, join((τ, t, chi, E, err), ","))
        end
    end
    return path
end
