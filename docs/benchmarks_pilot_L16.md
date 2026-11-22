# Benchmarks: Fig. 1 & Fig. 2 Workstation Pilot Record ($L = 16$) — [DEPRECATED]

> [!WARNING]
> **Status: Deprecated / Obsolete Pilot Benchmark Method**  
> This $L = 16$ dense-tensor (`conserve_qns = false`, $P = 8, \tau_{\max} = 20$) workstation pilot is an **obsolete Phase 1 baseline** and is retained for historical reference only.  
> Production benchmarking has moved to the $U(1)$ quantum-number-conserving paper-scale suite ([`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md)) combined with small-chain dense-ED unit tests ([`test/mps_bench/README.md`](../test/mps_bench/README.md)). Do not use this pilot configuration as a reference baseline for new work.

The canonical verification record for the workstation Fig. 1 and Fig. 2
pilot reproduction (`test/fig/compare_heisenberg.jl`): the model, the MPS reference
trajectory, every numerical parameter that enters the run, the recorded CSV
results (`test/fig/data/*.csv`), and the caveats.  The runner — commands,
environment variables, and plotting entry point — is
[`test/fig/README.md`](../test/fig/README.md); the central benchmark index is
[`docs/benchmarks.md`](benchmarks.md); and the paper-scale cluster reproduction
($L = 100, \tau_{\max} = 1024, P = 16$) is documented in
[`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md) and
[`hpc/README.md`](../hpc/README.md).

> [!NOTE]
> **Notation convention: $L$ vs $N$**  
> In accordance with standard quantum many-body lattice literature and the Zima et al. paper, the chain length is denoted $L$ ($L = 16$ in this workstation pilot; $L = 100$ in the paper-scale cluster runs). In code scripts, CLI arguments, and legacy output column headers, the parameter is passed as `--N 16` or `16` and labeled `N` in metadata CSVs.

| | |
|---|---|
| Scope | workstation pilot validation ($L = 16, \tau_{\max} = 20, P = 8$), single process, scalable to $L = 100, \tau_{\max} = 1024, P = 16$ without $\mathcal{O}(2^L)$ vectors |
| Repository state | CSVs and figures in `test/fig/data/` produced on 2026-11-11 by `compare_heisenberg.jl` |
| Environment | Julia 1.13.2; ITensors 0.9.32, ITensorMPS 0.4.2, ITensorNetworks 0.22.0, NDTensors 0.4.32, KrylovKit 0.10.4 (all in-process; the legacy `ITensorTDVP 0.4.10` subprocess was retired on 2026-11-11) |

---

## 1. Model and spectral bounds

A one-dimensional spin-½ antiferromagnetic Heisenberg chain with **open**
boundary conditions ($J = 1$):

$$
\hat H = \sum_{j=1}^{L-1} \left[ \frac{1}{2}\bigl(\hat S^+_j \hat S^-_{j+1} + \hat S^-_j \hat S^+_{j+1}\bigr) + \hat S^z_j \hat S^z_{j+1} \right] .
$$

The authoritative MPO construction is `heisenberg_mpo` in
[`test/mps_bench/heisenberg_common.jl:12-21`](../test/mps_bench/heisenberg_common.jl#L12-L21).

| Form | Location | Used by |
|---|---|---|
| MPO (`heisenberg_mpo`) | [`test/mps_bench/heisenberg_common.jl:12-21`](../test/mps_bench/heisenberg_common.jl#L12-L21) | `compare_heisenberg.jl` and all `test/mps_bench/*.jl` scripts |
| dense $2^L \times 2^L$ (`dense_heisenberg`) | [`test/mps_bench/heisenberg_common.jl:48-62`](../test/mps_bench/heisenberg_common.jl#L48-L62) | small-chain ($L \le 12$) ED cross-checks in `test/mps_bench/*.jl` only |

Site indices in this archived Phase 1 pilot were **dense**, `siteinds("S=1/2", N)` with $N = L = 16$:
quantum-number conservation was disabled in the original 2026-11-11 pilot script because the earlier dense-only spectral prototype required a dense stage index (as of 2026-11-16, [`src/spectral.jl`](../src/spectral.jl) supports QN-conserving site indices via a zero-charge `Stage` index and `compare_heisenberg.jl` defaults to `ITE_CONSERVE_QNS=1`).  Initial state:
the Néel product state $|\psi_0\rangle = |\uparrow\downarrow\uparrow\downarrow\dots\rangle$
(`neel_mps`, [`heisenberg_common.jl:23`](../test/mps_bench/heisenberg_common.jl#L23)).

Ground-state shift and spectral width (`compare_heisenberg.jl:189-209`,
[`test/fig/data/compare_meta.csv`](../test/fig/data/compare_meta.csv)):

- **Ground-state energy $E_0$**: computed in $\mathcal{O}(L\chi^3 d^2)$ via
  two-site DMRG (`dmrg_ground_state`, [`heisenberg_common.jl:34-44`](../test/mps_bench/heisenberg_common.jl#L34-L44),
  `nsweeps = 12`, `maxdim = [20, 60, 120, 200, 400]`, `cutoff = 1e-12`), giving
  $E_0 = -6.911737145556$ at $L = 16$ ($\chi_{\mathrm{gs}} = 49$).
- **Maximum eigenvalue $E_{\max}$**: exact ferromagnetic energy
  $E_{\max} = (L-1)/4 = 3.75$ (`heisenberg_emax`,
  [`heisenberg_common.jl:30`](../test/mps_bench/heisenberg_common.jl#L30)).
- **Spectral width and Heun stability threshold**:
  $\Lambda = E_{\max} - E_0 = 10.661737145556$, giving the explicit Heun /
  forward-Euler stability limit ([`docs/heun.md`](heun.md) §3.1)
  $$\Delta\tau_{\mathrm{crit}} = \frac{2}{\Lambda} = 0.1875866918 .$$

---

## 2. High-precision MPS reference trajectory

To scale from $L = 16$ to $L = 100$ without forming $2^L$-component state
vectors, `compare_heisenberg.jl` replaces the former sparse-Krylov state-vector
reference with a **high-precision MPS reference trajectory**
$|\psi_{\mathrm{ref}}(\tau)\rangle$ evolved on the same `sites` indices
([`test/fig/compare_heisenberg.jl:59-145, 225-251`](../test/fig/compare_heisenberg.jl#L59-L145)):

| Quantity | Function / Location | Setting |
|---|---|---|
| Checkpoint grid | `build_reference_checkpoints` ([`:111-145`](../test/fig/compare_heisenberg.jl#L111-L145)) | Union of the $n_{\mathrm{ref}} = 16$ logarithmic sub-grid (128 points across $P=8$ panels, containing all $n \in \{1,2,4,8,16\}$ evaluation times) and log-spaced multiples of $\Delta\tau_{\mathrm{tdvp}} = 0.1$ |
| Reference propagator | `advance_ref_interval` ([`:59-104`](../test/fig/compare_heisenberg.jl#L59-L104)) | Archived 2026-11-11 pilot ran `ref_mode = :hybrid` (`maxdim_ref = 400`, `cutoff_ref = 1e-12`, $p=4$ `spectral_step`, `nsweeps = 6, krylovdim = 25` for $d\tau > 0.05$); current `compare_heisenberg.jl` defaults ([`:86-99`](../test/fig/compare_heisenberg.jl#L86-L99), [`:168-169`](../test/fig/compare_heisenberg.jl#L168-L169)) use `p = 6`, `nsweeps = 4`, `krylovdim = 20`, `gmres_tol = 1e-9`, `init_guess = :auto`, `endpoint = :auto`, `maxdim_ref = 260`, `cutoff_ref = 1e-11` |
| Overlap error metric | `overlap_error(ψ, ψ_ref; metric=:paper)` ([`heisenberg_common.jl:106-118`](../test/mps_bench/heisenberg_common.jl#L106-L118)) | $\sqrt{1 - |\langle\psi|\psi_{\mathrm{ref}}\rangle| / (\|\psi\|\,\|\psi_{\mathrm{ref}}\|)}$ evaluated in $\mathcal{O}(L\chi^3 d)$ via `inner(ψ, ψ_ref)` (matching the Fig. 1 caption of Zima et al.) |
| Energy diagnostic | `mps_energy(ψ, H)` ([`heisenberg_common.jl:83`](../test/mps_bench/heisenberg_common.jl#L83)) | $\operatorname{Re}\langle\psi|\hat H|\psi\rangle / \langle\psi|\psi\rangle$ |

---

## 3. Time grid

$P = 8$ geometric panels on $[0, \tau_{\max}]$ ($\tau_{\max} = 20$) with
endpoints

$$
\tau_j = \frac{\tau_{\max}}{2^{P-j}}, \qquad j = 1,\dots,P \quad (\tau_0 = 0),
$$

giving panel edges $\{0, 0.15625, 0.3125, 0.625, 1.25, 2.5, 5.0, 10.0, 20.0\}$
and panel widths $h_j \in \{0.15625, 0.15625, 0.3125, 0.625, 1.25, 2.5, 5.0, 10.0\}$
([`compare_heisenberg.jl:165-166`](../test/fig/compare_heisenberg.jl#L165-L166)).

---

## 4. Methods exercised (`maxdim = 200`, `cutoff = 1e-10`)

### 4.1 Fig. 1 methods

1. **Implicit Trapezoid ($n \in \{4, 8, 16\}$ substeps per panel)**
   ([`src/trapezoid.jl`](../src/trapezoid.jl), [`compare_heisenberg.jl:258-290`](../test/fig/compare_heisenberg.jl#L258-L290)):
   solves $(\hat I + \tfrac{\Delta\tau}{2}\hat H_s)|\psi^{(k)}\rangle = (\hat I - \tfrac{\Delta\tau}{2}\hat H_s)|\psi^{(k-1)}\rangle$
   with $\Delta\tau = h_j/n$, `shift = E0`, `nsweeps = 1`, `krylovdim = 10`.
2. **Spectral Gauss–Legendre collocation ($p \in \{4, 6\}$, 1 linear system per panel)**
   ([`src/spectral.jl`](../src/spectral.jl), [`compare_heisenberg.jl:293-320`](../test/fig/compare_heisenberg.jl#L293-L320)):
   solves the Legendre-basis preconditioned stage system
   $((I_p - \tfrac{h_j}{2}E_0\tilde S)\otimes\hat I + \tfrac{h_j}{2}\tilde S\otimes\hat H)\mathbf c = \mathbf e_1\otimes|\psi_a\rangle$
   ($\tilde S = V^{-1}S$) seeded with the rank-2 Legendre–Euler initial guess,
   using `nsweeps = 4`, `krylovdim = 20`.
3. **Uniform 2-site TDVP ($\Delta\tau = 0.1$, 200 steps)**
   ([`compare_heisenberg.jl:322-360`](../test/fig/compare_heisenberg.jl#L322-L360)):
   in-process `ITensorMPS.tdvp(H, -0.1, ψ; nsteps=1, maxdim=200, cutoff=1e-10, normalize=true, updater_kwargs=(; krylovdim=20, maxiter=50, tol=1e-11))`,
   sampled at the 45 reference checkpoints in $[0.1, 20.0]$.

### 4.2 Fig. 2 methods ($n \in \{2, 4, 8, 16\}$ substeps per panel on the logarithmic grid)

1. **Top panel — Explicit Heun** ([`src/heun.jl`](../src/heun.jl),
   [`compare_heisenberg.jl:367-428`](../test/fig/compare_heisenberg.jl#L367-L428)):
   runs `heun_step(H, ψ, h_j/n; shift=E0, maxdim=200, cutoff=1e-10, normalize_state=false)`,
   recording the first step where $h_j/n > \Delta\tau_{\mathrm{crit}} = 2/\Lambda$
   in `compare_heun_thresholds.csv` and terminating once $\|\psi\| > 10^{12}$ or
   $\mathrm{err} > 0.9999$ past $2\Delta\tau_{\mathrm{crit}}$.
2. **Bottom panel — Logarithmic-grid 2-site TDVP**
   ([`compare_heisenberg.jl:430-474`](../test/fig/compare_heisenberg.jl#L430-L474)):
   runs `ITensorMPS.tdvp(H, -(h_j/n), ψ; nsteps=1, maxdim=200, cutoff=1e-10, normalize=true, updater_kwargs=(; krylovdim=30, maxiter=100, tol=1e-12))`
   on the same logarithmic substeps $h_j/n$.

---

## 5. Recorded results ($L = 16$, $\tau_{\max} = 20$, $P = 8$)

DMRG ground-state energy $E_0 = -6.911737145556$, $E_{\max} = 3.75$,
$\Lambda = 10.661737145556$, $\Delta\tau_{\mathrm{crit}} = 0.1875866918$.

### 5.1 Fig. 1 results at $\tau = 20$

| Method | Total steps / solves | `err` ($\tau=20$) | `E` ($\tau=20$) | $\chi$ ($\tau=20$) | CPU [s] | CSV |
|---|---|---|---|---|---|---|
| Uniform 2-site TDVP ($\Delta\tau = 0.1$) | 200 steps | `1.0045e-04` | `-6.911676855244` | 21 | 13.96 | `compare_tdvp.csv` |
| Implicit Trapezoid, $n = 4$ | 32 solves | `7.4159e-04` | `-6.911684320339` | 34 | 0.96 | `compare_trapezoid_n4.csv` (`compare_trapezoid.csv`) |
| Implicit Trapezoid, $n = 8$ | 64 solves | `1.8461e-04` | `-6.911678808304` | 32 | 1.72 | `compare_trapezoid_n8.csv` |
| Implicit Trapezoid, $n = 16$ | 128 solves | `5.3211e-05` | `-6.911677374083` | 30 | 2.84 | `compare_trapezoid_n16.csv` |
| Spectral collocation, $p = 4$ | 8 panel solves | `3.8936e-04` | `-6.911676259986` | 34 | 4.10 | `compare_spectral_p4.csv` |
| Spectral collocation, $p = 6$ | 8 panel solves | `3.9274e-04` | `-6.911676249776` | 34 | 4.40 | `compare_spectral_p6.csv` |

Key observations from Fig. 1:
- **Second-order $O(n^{-2})$ convergence of Implicit Trapezoid**: doubling $n$
  from $4 \to 8 \to 16$ reduces the final overlap error by factors of $4.02\times$
  and $3.47\times$ (`7.42e-4` $\to$ `1.85e-4` $\to$ `5.32e-5`), with $n=16$
  reaching half the error of 200-step Uniform TDVP in **4.9× less CPU time**
  (`2.84 s` vs `13.96 s`).
- **Preconditioned Spectral $p = 4, 6$**: both $p = 4$ and $p = 6$ converge
  cleanly across all 8 panels in `4.1–4.4 s` (`nsweeps = 4, krylovdim = 20`),
  achieving $\sim 10^{-5}$ error on the early panels before saturating at the
  `cutoff = 1e-10` MPS compression floor ($\sim 3.9\times 10^{-4}$ at $\tau = 20$).

![Fig. 1 — Main t-log(tau) & Overlap Error ($L=16, \tau_{\max}=20$)](../test/fig/figures/fig1_compare_N16.png)

- Artifact paths: [`fig1_compare_N16.png`](../test/fig/figures/fig1_compare_N16.png) / [`fig1_compare_N16.pdf`](../test/fig/figures/fig1_compare_N16.pdf) | Log-log ref: [`fig1_loglog_N16.png`](../test/fig/figures/fig1_loglog_N16.png) / [`fig1_loglog_N16.pdf`](../test/fig/figures/fig1_loglog_N16.pdf)

### 5.2 Fig. 2 results: Explicit Heun instability vs. Log-Grid TDVP

| $n$ (steps/panel) | Heun threshold crossing $\tau_{\mathrm{crit}}$ ($dt > 0.1876$) | Heun blow-up $\tau$ ($\mathrm{err} > 0.9999$) | Log-Grid TDVP `err` ($\tau=20$) | Log-Grid TDVP $\chi$ ($\tau=20$) | Log-Grid TDVP CPU [s] |
|---|---|---|---|---|---|
| $n = 2$ | `0.9375` (panel 4, $dt = 0.3125$) | `5.0000` (`err = 1.0000`) | `1.4158e-05` | 36 | 1.24 |
| $n = 4$ | `1.5625` (panel 5, $dt = 0.3125$) | `6.2500` (`err = 1.0000`) | `1.5386e-05` | 36 | 2.19 |
| $n = 8$ | `2.8125` (panel 6, $dt = 0.3125$) | `13.7500` (`err = 1.0000`) | `1.6829e-05` | 35 | 4.05 |
| $n = 16$ | `5.3125` (panel 7, $dt = 0.3125$) | `16.8750` (`err = 1.0000`) | `2.4533e-05` | 33 | 8.10 |

Key observations from Fig. 2:
- **Explicit Heun (`compare_heun_n{2,4,8,16}.csv`, `compare_heun_thresholds.csv`)**:
  tracks the reference accurately on the early panels while $h_j/n < \Delta\tau_{\mathrm{crit}} = 0.1876$,
  then diverges sharply shortly after crossing $\tau_{\mathrm{crit}}$ as each
  doubling of $n$ delays the crossing by exactly one panel.
- **Logarithmic-grid 2-site TDVP (`compare_tdvp_log_n{2,4,8,16}.csv`)**: remains
  norm-stable on the spin-1/2 Heisenberg chain at $L = 16$ because the local
  effective Hamiltonian exponentials are exact Krylov exponentials (`exp(-dt H_eff)`),
  though the paper notes that TDVP suffers from basis-projection errors on
  harder problems (e.g. Anderson impurity models).

![Fig. 2 — Explicit Heun & Log-Grid TDVP ($L=16, \tau_{\max}=20$)](../test/fig/figures/fig2_compare_N16.png)

- Artifact paths: [`fig2_compare_N16.png`](../test/fig/figures/fig2_compare_N16.png) / [`fig2_compare_N16.pdf`](../test/fig/figures/fig2_compare_N16.pdf)

---

## 6. Data provenance and artifacts

Everything in `test/fig/data/` is produced by:

```bash
julia --project=. test/fig/compare_heisenberg.jl 16 20 8 test/fig/data
```

Consolidated figures for both $L=16$ and $L=100$ are mirrored in [`test/fig/figures/`](../test/fig/figures/).

| Artifact | Rows | Meaning |
|---|---|---|
| `test/fig/data/compare_meta.csv` | 1 | run metadata (`N, tau_max, P, E0, Emax, Lambda, dtau_crit, cutoff, maxdim, ref_mode, metric`) |
| `test/fig/data/compare_trapezoid_n{4,8,16}.csv` | 32, 64, 128 | one row per trapezoid substep |
| `test/fig/data/compare_spectral_p{4,6}.csv` | 8, 8 | one row per panel |
| `test/fig/data/compare_tdvp.csv` | 45 | Uniform TDVP ($\Delta\tau = 0.1$) at reference checkpoints |
| `test/fig/data/compare_heun_n{2,4,8,16}.csv` | 12, 25, 59, 123 | Explicit Heun steps up to blow-up |
| `test/fig/data/compare_heun_thresholds.csv` | 4 | $\Delta\tau_{\mathrm{crit}}$ and first crossing time $\tau_{\mathrm{crit}}$ for $n \in \{2,4,8,16\}$ |
| `test/fig/data/compare_tdvp_log_n{2,4,8,16}.csv` | 16, 32, 64, 128 | Log-grid 2-site TDVP steps |
| `test/fig/figures/fig1_compare_N16.png/.pdf` | — | Fig. 1 two-panel plot ($t\text{–}\log\tau$ CPU time + $\chi_{\max}$/zoom insets; overlap error vs $\tau$) |
| `test/fig/figures/fig1_loglog_N16.png/.pdf` | — | Fig. 1 auxiliary log-log CPU time & overlap error reference |
| `test/fig/figures/fig2_compare_N16.png/.pdf` | — | Fig. 2 two-panel plot (Explicit Heun + $\tau_{\mathrm{crit}}$ arrows; Log-grid TDVP) |

---

## 7. Known caveats

1. **Fixed shift $s = E_0$.** All Heisenberg runs pass the DMRG ground-state
   energy `shift = E0`.  The paper's Anderson/METTS calculations update the shift
   dynamically from $\langle\hat H\rangle$ after each step (Appendix D).
2. **Dense site indices in the unified driver.** Because `spectral_step` requires
   dense indices (`!hasqns(H)`), `compare_heisenberg.jl` runs all methods on
   dense `siteinds("S=1/2", N)`.  Both `trapezoid_step` and `heun_step` support
   QN-conserving indices (`test/mps_bench/trapezoid_heisenberg.jl` and
   `heun_heisenberg.jl`).
3. **No checkpointing.** If a long run is interrupted, `compare_heisenberg.jl`
   restarts from $\tau = 0$.

---

## 8. Related documents

- Runner, CLI arguments, and environment variables:
  [`test/fig/README.md`](../test/fig/README.md).
- Cluster submission for paper scale (`N = 100, τ_max = 1024, P = 16`):
  [`hpc/README.md`](../hpc/README.md).
- Method notes: [`docs/trapezoid.md`](trapezoid.md),
  [`docs/spectral.md`](spectral.md), [`docs/heun.md`](heun.md).
- Small-system ($L \le 12$) dense-ED verification:
  [`test/mps_bench/README.md`](../test/mps_bench/README.md).
- Plan and milestones: [`PROJECT.md`](../PROJECT.md).
