#!/usr/bin/env julia
#
# Single-step 2TDVP in imaginary time vs. step size (pre-M7 cost audit,
# reports/m7-cost-audit-2026-12-17.md §6.1).
#
# ITensorMPS `tdvp(H, -dt, ψ; nsite = 2)` runs a symmetric sweep whose
# backward one-site substeps apply exp(+dt/2 H_eff).  In imaginary time that
# amplifies the high end of the local spectrum by exp(dt * spread / 2); once
# that exceeds the ~1e16 range of Float64 the step returns a high-energy state.
# This script takes one step of size dt from a warm (entangled) L = 8
# Heisenberg state and prints E - E0 after the step (exact: decreasing in dt).
#
#   julia --project=. ref/tdvp_backstep_probe.jl
using ITensors, ITensorMPS, Printf
include(joinpath(@__DIR__, "..", "test", "mps_bench", "heisenberg_common.jl"))

L = 8
sites = siteinds("S=1/2", L; conserve_qns = true)
E0, _ = dmrg(heisenberg_mpo(sites), random_mps(sites, [isodd(j) ? "Up" : "Dn" for j in 1:L]; linkdims = 8);
    nsweeps = 10, maxdim = 64, cutoff = 1e-14, outputlevel = 0)
H = heisenberg_mpo(sites; shift = E0)
kw = (; maxdim = 64, cutoff = 1e-14, normalize = true,
    updater_kwargs = (; krylovdim = 30, tol = 1e-12, ishermitian = true))
ψ = tdvp(H, -0.2, neel_mps(sites); nsteps = 20, nsite = 2, kw...)   # warm start, τ = 0.2
for dt in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    φ = tdvp(H, -dt, ψ; nsteps = 1, nsite = 2, kw...)
    @printf("dt = %5.1f   E - E0 after one step = % .3e   chi = %d\n",
        dt, real(inner(φ', H, φ)) / real(inner(φ, φ)), maxlinkdim(φ))
end
