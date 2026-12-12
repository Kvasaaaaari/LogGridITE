# ---------------------------------------------------------------------------
# Logarithmic imaginary-time panel grids for implicit MPS evolution
#
# Reference:
#   J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, and J. Kaye,
#   "Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on
#   Logarithmic Grids", arXiv:2606.02930, Method section & Appendix D.
# ---------------------------------------------------------------------------
module Grids

export panel_edges,
       panel_grid,
       panel_edges_by_tau1,
       panel_widths_by_tau1,
       panel_grid_by_tau1

"""
    panel_edges(τmax::Real, P::Int) -> Vector{Float64}

Return the `P + 1` panel boundary points

    [0.0, τmax / 2^(P - 1), τmax / 2^(P - 2), ..., τmax]

used in Zima et al. (arXiv:2606.02930, Method section, Figs. 1–2).
"""
function panel_edges(τmax::Real, P::Int)
    (isfinite(τmax) && τmax > 0) || throw(ArgumentError("τmax must be finite and positive"))
    P >= 1 || throw(ArgumentError("P must be >= 1"))
    T = Float64(τmax)
    return [j == 0 ? 0.0 : T / 2.0^(P - j) for j in 0:P]
end

"""
    panel_grid(τmax::Real, P::Int, n::Int) -> Vector{Float64}

Return the `P * n` uniform-per-panel imaginary-time step sizes `Δτ_k` on the
`P`-panel logarithmic grid `panel_edges(τmax, P)` with `n` uniform substeps
per panel.
"""
function panel_grid(τmax::Real, P::Int, n::Int)
    n >= 1 || throw(ArgumentError("n must be >= 1"))
    edges = panel_edges(τmax, P)
    dτ = Vector{Float64}(undef, P * n)
    pos = 1
    for i in 1:P
        dt = (edges[i + 1] - edges[i]) / n
        for _ in 1:n
            dτ[pos] = dt
            pos += 1
        end
    end
    return dτ
end

"""
    panel_edges_by_tau1(τmax::Real; tau1::Real = 0.01, min_last_ratio::Real = 0.0) -> Vector{Float64}

Return doubling logarithmic-grid panel boundaries anchored at the fixed UV
first panel `[0, tau1]`,

    0, tau1, 2*tau1, 4*tau1, ..., τmax,

as used for the Anderson impurity model METTS runs in Zima et al.
(arXiv:2606.02930, Appendix D).

When the next doubled edge exceeds `τmax`, the grid terminates at `τmax`.
If `min_last_ratio > 0` and the final panel is narrower than
`min_last_ratio` times the preceding panel width (and at least two panels
exist), the sliver is merged into the preceding panel.
"""
function panel_edges_by_tau1(
        τmax::Real;
        tau1::Real = 0.01,
        min_last_ratio::Real = 0.0
    )
    (isfinite(τmax) && τmax > 0) || throw(ArgumentError("τmax must be finite and positive"))
    (isfinite(tau1) && tau1 > 0) || throw(ArgumentError("tau1 must be finite and positive"))
    (isfinite(min_last_ratio) && 0 <= min_last_ratio < 1) ||
        throw(ArgumentError("min_last_ratio must lie in [0, 1)"))

    T = Float64(τmax)
    t1 = Float64(tau1)
    if T <= t1
        return [0.0, T]
    end

    edges = Float64[0.0, t1]
    while edges[end] < T
        nxt = 2.0 * edges[end]
        if nxt >= T
            push!(edges, T)
            break
        else
            push!(edges, nxt)
        end
    end

    if min_last_ratio > 0 && length(edges) >= 3
        last_w = edges[end] - edges[end - 1]
        prev_w = edges[end - 1] - edges[end - 2]
        if last_w < min_last_ratio * prev_w
            edges[end - 1] = T
            pop!(edges)
        end
    end
    return edges
end

"""
    panel_widths_by_tau1(τmax::Real; tau1::Real = 0.01, min_last_ratio::Real = 0.0) -> Vector{Float64}

Return the panel widths `h_j = edges[j + 1] - edges[j]` of
[`panel_edges_by_tau1`](@ref), suitable for high-order panel solvers such as
`spectral_step` (Gauss–Legendre or Radau IIA).
"""
function panel_widths_by_tau1(
        τmax::Real;
        tau1::Real = 0.01,
        min_last_ratio::Real = 0.0
    )
    return diff(panel_edges_by_tau1(τmax; tau1, min_last_ratio))
end

"""
    panel_grid_by_tau1(τmax::Real; tau1::Real = 0.01, n::Int = 4, min_last_ratio::Real = 0.0)

Subdivide each panel of [`panel_edges_by_tau1`](@ref) into `n` uniform steps,
returning `(; dts, edges, panel_ranges)` where:

- `dts::Vector{Float64}` are the step sizes `Δτ_k` summing to `τmax`;
- `edges::Vector{Float64}` are the panel boundaries;
- `panel_ranges::Vector{UnitRange{Int}}` map each panel index to its slice of `dts`.
"""
function panel_grid_by_tau1(
        τmax::Real;
        tau1::Real = 0.01,
        n::Int = 4,
        min_last_ratio::Real = 0.0
    )
    n >= 1 || throw(ArgumentError("n must be >= 1"))
    edges = panel_edges_by_tau1(τmax; tau1, min_last_ratio)
    P = length(edges) - 1
    dts = Vector{Float64}(undef, P * n)
    panel_ranges = Vector{UnitRange{Int}}(undef, P)
    pos = 1
    for i in 1:P
        dt = (edges[i + 1] - edges[i]) / n
        panel_ranges[i] = pos:(pos + n - 1)
        for _ in 1:n
            dts[pos] = dt
            pos += 1
        end
    end
    return (; dts, edges, panel_ranges)
end

end # module Grids
