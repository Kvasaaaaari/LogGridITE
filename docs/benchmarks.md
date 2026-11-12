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

1. **Tier 1: Workstation Pilot ($L = 16, \tau_{\max} = 20, P = 8$)**  
   - **Canonical record**: [`docs/benchmarks_pilot_L16.md`](benchmarks_pilot_L16.md)
   - **Driver & Runner**: [`test/fig/README.md`](../test/fig/README.md), [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl)
   - **Data directory**: [`test/fig/data/`](../test/fig/data/)
   - **Purpose**: Rapid local regression and algorithmic validation. Executes all Fig. 1 and Fig. 2 methods in $\sim 40\text{ s}$ total CPU time without requiring cluster scheduling.

2. **Tier 2: Paper-Scale Cluster Reproduction ($L = 100, \tau_{\max} = 1024 / 20, P = 16 / 8$)**  
   - **Canonical record**: [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md)
   - **SLURM scripts & Runbook**: [`hpc/README.md`](../hpc/README.md), [`hpc/paper.sbatch`](../hpc/paper.sbatch)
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

| Attribute | Workstation Pilot ($L = 16$) | Paper-Scale Reproduction ($L = 100$) |
|---|---|---|
| **Detailed Document** | [`docs/benchmarks_pilot_L16.md`](benchmarks_pilot_L16.md) | [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md) |
| **System Size** | $L = 16$ | $L = 100$ |
| **Log-Grid Panels** | $P = 8$ ($\tau \in [0, 20]$) | Fig. 1: $P = 16$ ($\tau \in [0, 1024]$)<br/>Fig. 2: $P = 8$ ($\tau \in [0, 20]$) |
| **Platform** | Local workstation / Apple Silicon | LMU `kng` SLURM cluster (32 CPU cores / node) |
| **Execution Time** | $\sim 40\text{ s}$ total | $\sim 1\text{ hr}$ (Fig. 2); $\sim 3\text{ hrs}$ (Fig. 1) |
| **DMRG $E_0$** | $-6.911737145556$ ($\chi_{\text{gs}} = 49$) | $-44.127739567990$ ($\chi_{\text{gs}} = 200$) |
| **Ferromagnetic $E_{\max}$** | $+3.750000000000$ | $+24.750000000000$ |
| **Spectral Width $\Lambda$** | $10.661737145556$ | $68.877739567990$ |
| **Heun Threshold $\Delta\tau_{\text{crit}} = 2/\Lambda$** | $\mathbf{0.1875866918}$ | $\mathbf{0.029036957388}$ |
| **Fig. 1 Status** | Complete (`test/fig/data/fig1_compare_N16.png`) | Complete (`cluster_results/paper-L100-P16-fig1-notdvp/`) |
| **Fig. 2 Status** | Complete (`test/fig/data/fig2_compare_N16.png`) | Complete (`cluster_results/paper-L100-P8-fig2/`) |

---

## 4. Key Scientific Findings Across Scales

1. **Second-Order Convergence of Implicit Trapezoid**:
   - At both $L = 16$ and $L = 100$, doubling substeps per panel ($n = 4 \to 8 \to 16$) systematically drops error by $\approx 4\times$, fully verifying the unconditional A-stability and $\mathcal{O}(n^{-2})$ theoretical rate on logarithmic grids.
2. **Spectral Collocation Preconditioning**:
   - Preconditioned Gauss–Legendre spectral stepping ($p = 4, 6$) reaches the MPS compression floor ($\sim 10^{-4}$ at `cutoff = 1e-10`) in a single solve per panel without encountering rank-1 stalls.
3. **Explicit Method Collapse**:
   - Explicit Heun stepping exhibits strict blow-up when local $dt > \Delta\tau_{\text{crit}} = 2/\Lambda$. At $L = 100$, the much larger spectral width ($\Lambda \approx 68.88$) forces collapse significantly earlier than at $L = 16$, precisely matching theoretical threshold crossings.
4. **Logarithmic-Grid TDVP Breakdown**:
   - While 2-site TDVP on the Heisenberg chain at $L = 16$ manages to track the state, at $L = 100$ large time steps ($dt > 1.0$) on the logarithmic grid cause TDVP to lose the ground-state manifold with errors jumping to $\sim 0.6$, highlighting the fundamental advantage of implicit stepping.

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
