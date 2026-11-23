# Benchmarks Index: Imaginary Time Evolution Reproductions

This document serves as the canonical hub and index for all benchmark reproductions of the algorithms in:
> **J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, and J. Kaye**,  
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*,  
> [arXiv:2606.02930](https://arxiv.org/abs/2606.02930) (2026).

---

## 1. Dual-Tier Benchmark Architecture

To guarantee numerical correctness while maintaining fast turnaround during development, the verification suite is structured into two distinct operational tiers:

```mermaid
flowchart TD
    Hub["docs/benchmarks.md<br/>(Central Benchmark Index)"]
    
    subgraph Tier1["Tier 1: Workstation Pilot (L = 16)"]
        PilotDoc["docs/benchmarks_pilot_L16.md"]
        PilotRunner["test/fig/compare_heisenberg.jl"]
        PilotData["test/fig/data/*.csv"]
    end

    subgraph Tier2["Tier 2: Paper-Scale Cluster Reproduction (L = 100)"]
        PaperDoc["docs/benchmarks_paper_L100.md"]
        PaperRunner["hpc/paper.sbatch & compare_heisenberg.jl"]
        PaperData["cluster_results/paper-L100-*/"]
    end

    Hub --> PilotDoc
    Hub --> PaperDoc
    PilotDoc --> PilotRunner
    PilotRunner --> PilotData
    PaperDoc --> PaperRunner
    PaperRunner --> PaperData
```

1. **Tier 1: Workstation Pilot ($L = 16, \tau_{\max} = 20, P = 8$) — [DEPRECATED / Obsolete Method]**  
   - **Canonical record**: [`docs/benchmarks_pilot_L16.md`](benchmarks_pilot_L16.md) *(superseded by $U(1)$ QN paper-scale runs and `test/mps_bench/` ED checks)*
   - **Driver & Runner**: [`test/fig/README.md`](../test/fig/README.md), [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl)
   - **Data directory**: [`test/fig/data/`](../test/fig/data/) (CSVs) / [`test/fig/figures/`](../test/fig/figures/) (plots)
   - **Purpose**: Historical Phase 1 dense-tensor regression ($\sim 40\text{ s}$ CPU time); retained for provenance only.

2. **Tier 2: Paper-Scale Cluster Reproduction ($L = 100, \tau_{\max} = 1024 / 20, P = 16 / 8$)**  
   - **Canonical record**: [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md)
   - **SLURM scripts & Runbook**: [`hpc/README.md`](../hpc/README.md), [`hpc/paper.sbatch`](../hpc/paper.sbatch), [`hpc/paper_samenode.sbatch`](../hpc/paper_samenode.sbatch) (same-node `v3` fair-timing run)
   - **Data directory**: [`cluster_results/`](../cluster_results/)
   - **Purpose**: Exact quantitative reproduction of the paper's physical scale, reproducing the numerical stability boundaries (Fig. 2) and high-efficiency long-time convergence (Fig. 1).

### 1.1 Execution Routing & Cloud Offload Criteria (Google AI Pro + `google-colab-cli`)

Under a **Google AI Pro** subscription (`200.00` Compute Units [CUs] observed via `colab usage`), verified Colab runtime burn rates are **`0.08 CU/hr`** (Standard CPU: `12 GiB` RAM, 2 vCPUs), **`0.26 CU/hr`** (High-RAM CPU `--high-mem`: `50 GiB` RAM, 4 cores / 8 vCPUs EPYC 7B12), and **`1.15 CU/hr`** (`T4` GPU). On `test/mps_bench/spectral_heisenberg.jl 10 10 4`, the local **Apple M4 (`16 GiB`) is $\sim 2.7\times$ faster** than Colab High-RAM CPU in both Julia JIT/loading and MPS contractions, and Colab incurs $\sim 107\text{ s}$ cold-start setup (`colab new` + `juliaup` + `Pkg.instantiate()`/`precompile()`). **Do not offload CPU jobs to Colab expecting a wall-time speedup**; route by **memory, architecture (`MKL`), and GPU suitability** (operational rules in [`AGENTS.md`](../AGENTS.md)):

| Execution Target | Primary Criterion | Typical Workloads | Rationale & Provisioning Notes |
|---|---|---|---|
| **Local Workstation** (`Apple M4`, `16 GiB`) | **Default** (fits in `16 GiB` RAM) | • $L \le 12$ dense-ED checks (`test/mps_bench/*.jl`)<br/>• Single-shot $L = 16, \tau_{\max} = 20, P = 8$ pilot ($\sim 40\text{ s}$ CPU time)<br/>• Any short/medium CPU run fitting comfortably in `16 GiB` | $\sim 2.7\times$ faster per run than Colab High-RAM CPU with zero provisioning or Julia setup latency. |
| **Colab CPU** (`google-colab-cli`, `--high-mem`, `50 GiB`, `0.26 CU/hr`) | **$> 16\text{ GiB}$ RAM (up to `50 GiB`)**, **`x86_64`+`MKL`**, or **background sweeps** | • Intermediate scales ($L \approx 20\text{--}60$), high-`maxdim` / dense spectral stage solves, and Phase 4 `tanTRG` prototypes exceeding `16 GiB`<br/>• Phase 2 `Telum.jl` (`MKL` / `HPTT_jll`) interactive `x86_64-linux-gnu` audits<br/>• Multi-session or 10–60 min background sweeps | Avoids SLURM queue wait and macOS swap. Reuse a warm session (`colab ssh` dispatch overhead $\sim 5.4\text{ s}$) to amortize the $\sim 1.8\text{ min}$ Julia setup, and run `colab stop` when done. (Standard CPU `12 GiB` / `0.08 CU/hr` has less RAM than the workstation.) See [`test/fig/README.md`](../test/fig/README.md). |
| **Colab CUDA GPU** (`--gpu T4`, `1.15 CU/hr`) | **Dense `ITensors` at $\chi \gtrsim 300\text{--}500+$** | • Large-$\chi$ dense `tanTRG` (Phase 4), 2D-mapped/long-range MPOs, or batched Born-sampling contractions (Phase 5) | Not beneficial for small-$\chi$ 1D Heisenberg ($\chi \le 200$, kernel-launch bound) or `Telum.jl` (`MKL` CPU-only). Build `combined_mpo` on CPU before `cu(...)`. |
| **LMU `kng` HPC Cluster** (SLURM) | **Paper-scale / $> 1\text{ hr}$ batch** | • Paper-scale $L = 100, \tau_{\max} = 1024, P = 16$ reproductions (`hpc/paper.sbatch`) | Dedicated multi-core nodes (32 cores/node on `th-cl-rome*`) and batch queueing without interactive session timeouts. |

---

## 2. Notation & Dimension Convention: $L$ vs $N$

Throughout all documentation, mathematical formulas, and analysis:
- **$L$** denotes the physical number of lattice sites (chain length), matching the standard many-body notation and the Zima et al. publication ($L = 16$ or $L = 100$).
- **$N$** is preserved in code implementations, CLI flags (e.g. `--N 16` or positional argument `16`), and metadata CSV columns (`N,tau_max,P,...`) for backwards compatibility with earlier drivers.

---

## 3. Cross-Scale Comparison Table

| Attribute | Workstation Pilot ($L = 16$, **Deprecated**) | Paper-Scale Reproduction ($L = 100$, $U(1)$ QN) |
|---|---|---|
| **Detailed Document** | [`docs/benchmarks_pilot_L16.md`](benchmarks_pilot_L16.md) | [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md) |
| **System Size** | $L = 16$ (`conserve_qns = false`) | $L = 100$ (`conserve_qns = true`, $S^z_{\text{tot}} = 0$) |
| **Log-Grid Panels** | $P = 8$ ($\tau \in [0, 20]$) | Fig. 1 & Fig. 2: $P = 16$ ($\tau \in [0, 1024]$) |
| **Platform** | Local workstation (`Julia 1.13.2`) / Apple Silicon | LMU `kng` SLURM cluster (`Julia 1.13.1`, sequential QN, `BLAS = 1`, same-node `v3` on `th-cl-hua27`) |
| **Execution Time** | $\sim 40\text{ s}$ total | Canonical `v3` same-node (`th-cl-hua27`, matched `tol = 1e-6`, `H_s`): Fig. 1 `307 s` (`Trap n=4 sw=1`) / `460–1444 s` (`Trap n=4/8/16 sw=2`), `269–522 s` (`Spec fast-v2 / modal-hyb / modal-tol6`);<br/>Fig. 2: `~5.9 min` (`Heun`), `~132 min` (`TDVP` to $\tau=136$) |
| **DMRG $E_0$** | $-6.911737145556$ ($\chi_{\text{gs}} = 49$) | $-44.127739892938$ ($\chi_{\text{gs}} = 182$ at `cutoff_ref = 1e-12`, `maxdim_ref = 300`; `-44.127739889959` at `1e-11`, $\chi_{\text{gs}} = 141$) |
| **Ferromagnetic $E_{\max}$** | $+3.750000000000$ | $+24.750000000000$ |
| **Spectral Width $\Lambda$** | $10.661737145556$ | $68.877739892938$ |
| **Heun Threshold $\Delta\tau_{\text{crit}} = 2/\Lambda$** | $\mathbf{0.1875866918}$ | $\mathbf{0.029036957413}$ |
| **Fig. 1 Status** | Deprecated (`test/fig/figures/fig1_compare_N16.png`) | Complete (`cluster_results/paper-itensor-L100-P16-fig12-samenode/`) |
| **Fig. 2 Status** | Deprecated (`test/fig/figures/fig2_compare_N16.png`) | Complete (`cluster_results/paper-itensor-L100-P16-fig12-samenode/`) |

---

## 4. Key Scientific Findings Across Scales

1. **Second-Order Convergence of Implicit Trapezoid ($O(n^{-2})$ with `H_s`, App. B `nsweeps=1`, Late-Time Drift)**:
   - On the same physical node (`th-cl-hua27`) with `conserve_qns = true`, distributed shifted MPO `H_s = heisenberg_mpo(sites; shift = E0)`, `spectral_width = Λ`, and `gmres_tol = 1e-6` ([`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §2.1–§2.2), doubling substeps ($n = 4 \to 8 \to 16$) yields monotonic $\mathcal{O}(n^{-2})$ separation through $\tau = 64$ (`9.15e-4` $\to$ `2.23e-4` $\to$ `9.30e-5`, `460 -> 812 -> 1444 s`) against independent `refs_cache_v3_n16.jls` (`err_gs = 6.51e-6`), and `nsweeps = 1` cuts `n=4` time to **`307.24 s`** with identical accuracy. Past $\tau = 64$, `sh n=16` still drifts slightly upward (`9.30e-5 -> 1.77e-4` with period-2 $\chi$ oscillation `105/104..104/100`) due to non-L-stability ($g(\infty) = -1$) and cumulative `cutoff = 1e-10` compression.
2. **Preconditioned `Spectral` Collocation (`modal-tol6-v2` vs `fast-v2` / `modal-hyb-v2`) under Fair Timing & Independent `TDVP` Ref**:
   - At matched `tol = 1e-6` and `H_s` on `th-cl-hua27`, **`Spectral modal-tol6-v2` (`p=6`, `521.77 s`) achieves `2.00e-4` at $\tau = 16$ against the 100% independent 2-site `TDVP` segment of `refs_cache_v3_n16.jls` (`2.77×` faster than `Trapezoid n=16`, `1.56×` faster than `n=8`) and finishes at `1.10e-4` vs $|\psi_{\text{gs}}\rangle$**. `fast-v2` (`p=4`, `269.20 s`) runs **`5.36×` faster than `n=16`** (`1.71×` vs `n=4 sw=2`, `1.14×` vs `sw=1`), whereas `modal-hyb-v2` (`423.95 s`, `peak χ_stage = 200`) degrades **`7.3×` (`1.45e-3`)** at $\tau = 16$.
3. **Explicit Heun Stability Thresholds**:
   - At $L = 100, P = 16, \tau_{\max} = 1024$ ($h_1 = 0.03125$), all four arms start inside the stable regime and cross $\Delta\tau_{\text{crit}} = 0.029037$ sequentially on Panels 3, 4, 5, and 6 ($\tau_{\text{crit}} = 0.0938, 0.1563, 0.2813, 0.5313$), matching Zima et al. Fig. 2.
4. **Logarithmic-Grid TDVP Breakdown Shift (`dt = 8.0` on `H_s` vs `dt = 2.0` on Unshifted `H`)**:
   - Driving Log-Grid 2-site `ITensorMPS.tdvp` with pre-shifted `H_s` (`18131483`) eliminates the global $-E_0 = +44.13$ backward-step gauge amplification, allowing all four $n$ arms to track `refs_cache_v3_n16.jls` cleanly (`5.7–7.1e-5` error) through `dt = 4.0` before collapsing sharply at **`dt = 8.0`** ($\tau = 24, 40, 72, 136$, halting points $\tau = 16, 32, 64, 128$ in close agreement with Zima et al. Fig. 2). (Historical dense runs & postmortem are archived in [`reports/paper-L100-dense-postmortem-2026-11-16.md`](../reports/paper-L100-dense-postmortem-2026-11-16.md).)

---

## 5. Navigation and Document Map

- **Pilot Benchmark Record**: [`docs/benchmarks_pilot_L16.md`](benchmarks_pilot_L16.md)
- **Paper-Scale Benchmark Record**: [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md)
- **Small-Scale Verification ($L \le 12$) vs Dense ED**: [`test/mps_bench/README.md`](../test/mps_bench/README.md)
- **Unified Driver & Plotting Runner**: [`test/fig/README.md`](../test/fig/README.md)
- **HPC Cluster Execution Runbook**: [`hpc/README.md`](../hpc/README.md)
- **Method Formulations**:
  - Implicit Trapezoid: [`docs/trapezoid.md`](trapezoid.md)
  - Spectral Gauss–Legendre Collocation: [`docs/spectral.md`](spectral.md)
  - Explicit Heun Predictor–Corrector: [`docs/heun.md`](heun.md)
