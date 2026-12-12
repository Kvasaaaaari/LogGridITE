# ---------------------------------------------------------------------------
# MCMC statistical diagnostics for METTS chains
#
# Provides Madras-Sokal automatic-window integrated autocorrelation time
# (locking the τ_int = 1/2 + Σ ρ(t) convention), power-of-2 binning analysis,
# Gelman et al. (2013) split-R̂, and multi-chain Student-t confidence-interval
# aggregation.
# ---------------------------------------------------------------------------
module MCMCStats

using LinearAlgebra
using Statistics

export autocorrelation_time,
       binning_analysis,
       split_rhat,
       student_t_975,
       aggregate_chains

const _Z_975 = 1.959963984540054

# Exact two-sided 95% Student-t critical values t_{df, 0.975} for df = 1..30
const _T_975_TABLE = (
    12.706204736432095,  # 1
    4.302652729911275,   # 2
    3.182446305284263,   # 3
    2.7764451051977987,  # 4
    2.5705818366147395,  # 5
    2.4469118487916806,  # 6
    2.3646242510102993,  # 7
    2.3060041350333704,  # 8
    2.2621571627409915,  # 9
    2.2281388519649385,  # 10
    2.200985160082949,   # 11
    2.1788128296634177,  # 12
    2.1603686564610127,  # 13
    2.1447866879169273,  # 14
    2.131449545559323,   # 15
    2.1199052992210112,  # 16
    2.1098155778331806,  # 17
    2.10092204024096,    # 18
    2.093024054408263,   # 19
    2.0859634472658364,  # 20
    2.079613844727662,   # 21
    2.0738730679040147,  # 22
    2.0686576104190406,  # 23
    2.0638985616280205,  # 24
    2.059538552753294,   # 25
    2.055529438642871,   # 26
    2.0518305164802833,  # 27
    2.048407141795244,   # 28
    2.045229642132703,   # 29
    2.0422724563012373,  # 30
)

"""
    student_t_975(df::Int) -> Float64

Return the two-sided 95% Student-t quantile `t_{df, 0.975}` for integer
degrees of freedom `df >= 1`. Uses an exact table for `df <= 30` and the
4-term Cornish–Fisher expansion for `df > 30` (relative accuracy `< 1e-7`).
"""
function student_t_975(df::Int)
    df >= 1 || throw(ArgumentError("df must be >= 1 (got $df)"))
    if df <= length(_T_975_TABLE)
        return _T_975_TABLE[df]
    end
    z = _Z_975
    z2 = z * z
    g1 = (z2 + 1.0) * z / 4.0
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
    g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92160.0
    inv_df = 1.0 / Float64(df)
    return z + inv_df * (g1 + inv_df * (g2 + inv_df * (g3 + inv_df * g4)))
end

"""
    autocorrelation_time(x::AbstractVector{<:Real}; c_window::Real = 5.0, max_lag::Union{Nothing, Int} = nothing)

Estimate the integrated autocorrelation time of a scalar Markov chain `x` using
the Madras–Sokal automatic windowing algorithm with the convention

    τ_int = 1/2 + ∑_{t=1}^{W} ρ(t),   N_eff = N / (2 * τ_int),

so that i.i.d. samples satisfy `τ_int = 0.5` and `N_eff = N`.

The summation stops at the smallest lag `W >= 1` satisfying
`W >= c_window * τ_int(W)` (clamped by `max_lag`, default `div(length(x), 2)`).
Returns `(; mean, std, tau_int, window, n_eff, se, ci95)`.
"""
function autocorrelation_time(
        x::AbstractVector{<:Real};
        c_window::Real = 5.0,
        max_lag::Union{Nothing, Int} = nothing
    )
    N = length(x)
    N >= 2 || throw(ArgumentError("autocorrelation_time requires at least 2 samples (got $N)"))
    (isfinite(c_window) && c_window > 0) ||
        throw(ArgumentError("c_window must be finite and positive"))

    vals = Float64.(x)
    all(isfinite, vals) || throw(ArgumentError("input series contains non-finite values"))

    μ = mean(vals)
    dx = vals .- μ
    var0 = dot(dx, dx) / N
    σ = sqrt(dot(dx, dx) / (N - 1))

    if var0 <= 0.0
        return (; mean = μ, std = 0.0, tau_int = 0.5, window = 0, n_eff = Float64(N), se = 0.0, ci95 = 0.0)
    end

    Wmax = isnothing(max_lag) ? div(N, 2) : min(max_lag, N - 1)
    Wmax >= 0 || throw(ArgumentError("max_lag must be >= 0"))

    τ_int = 0.5
    window = 0
    for t in 1:Wmax
        cov_t = dot(@view(dx[1:(N - t)]), @view(dx[(1 + t):N])) / (N - t)
        ρ_t = cov_t / var0
        τ_int += ρ_t
        window = t
        # Guard against negative fluctuations while respecting Madras-Sokal windowing
        if t >= c_window * max(τ_int, 0.5)
            break
        end
    end
    τ_int = max(0.5, τ_int)
    n_eff = clamp(N / (2.0 * τ_int), 1.0, Float64(N))
    se = σ / sqrt(n_eff)
    ci95 = _Z_975 * se
    return (; mean = μ, std = σ, tau_int = τ_int, window, n_eff, se, ci95)
end

"""
    binning_analysis(x::AbstractVector{<:Real}; min_bins::Int = 8)

Perform power-of-2 blocking (binning) error analysis on scalar Markov-chain
samples `x`. Returns a vector of `(; block_size, n_bins, se)` entries for
`block_size = 1, 2, 4, ...` while `div(length(x), block_size) >= min_bins`.
"""
function binning_analysis(x::AbstractVector{<:Real}; min_bins::Int = 8)
    N = length(x)
    min_bins >= 2 || throw(ArgumentError("min_bins must be >= 2"))
    N >= min_bins || throw(ArgumentError("series length $N < min_bins=$min_bins"))
    vals = Float64.(x)
    all(isfinite, vals) || throw(ArgumentError("input series contains non-finite values"))

    levels = NamedTuple{(:block_size, :n_bins, :se), Tuple{Int, Int, Float64}}[]
    b = 1
    while div(N, b) >= min_bins
        nb = div(N, b)
        means = Vector{Float64}(undef, nb)
        for k in 1:nb
            lo = (k - 1) * b + 1
            hi = k * b
            means[k] = mean(@view(vals[lo:hi]))
        end
        se_b = std(means; corrected = true) / sqrt(nb)
        push!(levels, (; block_size = b, n_bins = nb, se = se_b))
        b *= 2
    end
    return levels
end

"""
    split_rhat(chains::AbstractVector{<:AbstractVector{<:Real}}) -> Float64

Compute the classical split Gelman–Rubin potential scale reduction factor `R̂`
(Gelman et al. 2013, BDA3) across `C >= 2` independent post-burn-in chains.
Each chain is split into two equal halves of length `n = div(min_len, 2) >= 2`
(using the trailing `2n` samples of each chain), yielding `m = 2C` half-chains.

Returns `1.0` for identically constant chains and `NaN` when fewer than 2
chains or fewer than 4 samples per chain are available.
"""
function split_rhat(chains::AbstractVector{<:AbstractVector{<:Real}})
    C = length(chains)
    C >= 2 || return NaN
    min_len = minimum(length, chains)
    n = div(min_len, 2)
    n >= 2 || return NaN

    m = 2 * C
    half_means = Vector{Float64}(undef, m)
    half_vars = Vector{Float64}(undef, m)
    idx = 1
    for ch in chains
        vals = Float64.(ch)
        all(isfinite, vals) || throw(ArgumentError("chain contains non-finite values"))
        offset = length(vals) - 2 * n
        h1 = @view(vals[(offset + 1):(offset + n)])
        h2 = @view(vals[(offset + n + 1):(offset + 2 * n)])
        half_means[idx] = mean(h1)
        half_vars[idx] = var(h1; corrected = true)
        idx += 1
        half_means[idx] = mean(h2)
        half_vars[idx] = var(h2; corrected = true)
        idx += 1
    end

    W = mean(half_vars)
    B = n * var(half_means; corrected = true)
    if W <= 0.0
        return B <= 0.0 ? 1.0 : Inf
    end
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return sqrt(max(1.0, var_hat / W))
end

"""
    aggregate_chains(chains::AbstractVector{<:AbstractVector{<:Real}}; burn_in::Int = 0, c_window::Real = 5.0)

Aggregate one or more independent Markov chains after discarding `burn_in`
initial samples from each chain.

Computes both:
- autocorrelation-free **inter-chain** standard error (`se_interchain`,
  Student-t 95% CI `ci95_interchain` with `df = C - 1`), and
- **within-chain** Madras–Sokal autocorrelation-corrected pooled standard error
  (`se_pooled`, `ci95_pooled`), together with `tau_int_mean`, `tau_int_max`,
  `n_eff_total`, and Gelman split-`R̂`.

The headline `(se, ci95)` uses the conservative maximum of inter-chain and
pooled SE when `C >= 4` (and `se_pooled` for `C < 4`).
"""
function aggregate_chains(
        chains::AbstractVector{<:AbstractVector{<:Real}};
        burn_in::Int = 0,
        c_window::Real = 5.0
    )
    !isempty(chains) || throw(ArgumentError("chains must be non-empty"))
    burn_in >= 0 || throw(ArgumentError("burn_in must be >= 0"))

    trimmed = Vector{Vector{Float64}}()
    for (i, ch) in enumerate(chains)
        length(ch) > burn_in + 1 || throw(
            ArgumentError("chain $i has length $(length(ch)) <= burn_in + 1 ($(burn_in + 1))")
        )
        push!(trimmed, Float64.(ch[(burn_in + 1):end]))
    end

    C = length(trimmed)
    lens = length.(trimmed)
    n_total = sum(lens)
    chain_means = mean.(trimmed)
    global_mean = sum(chain_means .* lens) / n_total

    ac_stats = [autocorrelation_time(ch; c_window) for ch in trimmed]
    tau_ints = [s.tau_int for s in ac_stats]
    n_effs = [s.n_eff for s in ac_stats]
    n_eff_total = sum(n_effs)

    # Pooled within-chain variance of global_mean assuming independent chains:
    # Var(∑ w_c μ_c) = ∑ w_c^2 * Var(μ_c) with w_c = N_c / N_total
    var_pooled = sum((lens[c] / n_total)^2 * (ac_stats[c].se)^2 for c in 1:C)
    se_pooled = sqrt(var_pooled)
    ci95_pooled = _Z_975 * se_pooled

    se_interchain = NaN
    ci95_interchain = NaN
    if C >= 2
        # Length-weighted inter-chain variance of global_mean = ∑ (N_c / N_total) μ_c:
        #   Var(global_mean) ≈ ∑_c N_c (μ_c - global_mean)^2 / ((C - 1) * N_total)
        # Reduces identically to var(chain_means; corrected=true) / C for equal-length chains.
        weighted_ss = sum(lens[c] * (chain_means[c] - global_mean)^2 for c in 1:C)
        se_interchain = sqrt(max(0.0, weighted_ss / ((C - 1) * n_total)))
        ci95_interchain = student_t_975(C - 1) * se_interchain
    end

    rhat = split_rhat(trimmed)

    se = (C >= 4 && isfinite(se_interchain)) ? max(se_interchain, se_pooled) : se_pooled
    ci95 = (C >= 4 && isfinite(ci95_interchain)) ? max(ci95_interchain, ci95_pooled) : ci95_pooled

    return (;
        mean = global_mean,
        se,
        ci95,
        se_interchain,
        ci95_interchain,
        se_pooled,
        ci95_pooled,
        tau_int_mean = mean(tau_ints),
        tau_int_max = maximum(tau_ints),
        n_eff_total,
        rhat,
        n_chains = C,
        n_samples_total = n_total,
        min_chain_len = minimum(lens),
        max_chain_len = maximum(lens),
        chain_means,
    )
end

end # module MCMCStats
