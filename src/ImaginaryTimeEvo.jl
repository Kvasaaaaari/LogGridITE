"""
    ImaginaryTimeEvo

Implicit and explicit tensor-network imaginary-time evolution on logarithmic
grids (implicit trapezoid, Gauss–Legendre / Radau IIA spectral collocation,
explicit Heun), logarithmic panel grids, MCMC diagnostics, and a solver-agnostic
METTS engine built on `ITensors` and `ITensorMPS`.
"""
module ImaginaryTimeEvo

include("grids.jl")
include("solver_diagnostics.jl")
include("trapezoid.jl")
include("heun.jl")
include("spectral.jl")
include("mcmc_stats.jl")
include("metts.jl")

using .Grids
using .SolverDiagnostics
using .Trapezoid
using .Heun
using .Spectral
using .MCMCStats
using .METTS

# Submodules
export Grids,
       SolverDiagnostics,
       Trapezoid,
       Heun,
       Spectral,
       MCMCStats,
       METTS

# Grids
export panel_edges,
       panel_grid,
       panel_edges_by_tau1,
       panel_widths_by_tau1,
       panel_grid_by_tau1

# SolverDiagnostics
export LocalSolveLog,
       instrumented_linsolve,
       instrumented_exponentiate_updater,
       timing_observer,
       summarize_local_solves,
       linear_rel_residual

# Trapezoid
export trapezoid_rhs,
       trapezoid_step

# Heun
export heun_step

# Spectral
export spectral_rule,
       gauss_legendre,
       gauss_radau_iia,
       spectral_step,
       eval_stage_mps,
       stage_mode_norms,
       stage_rel_residual

# MCMCStats
export autocorrelation_time,
       binning_analysis,
       split_rhat,
       student_t_975,
       aggregate_chains

# METTS
export TrapezoidPropagator,
       SpectralPropagator,
       AlternatingXZBasis,
       WindowedXZBasis,
       RandomOrthogonalBasis,
       METTSProblem,
       METTSSampleRecord,
       real_hadamard_matrix,
       real_random_orthogonal_matrix,
       product_mps_from_sample,
       strip_qns_to_sites,
       collapse_metts!,
       evolve_metts,
       seed_initial_state,
       run_metts_chain

end # module ImaginaryTimeEvo
