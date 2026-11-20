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

| Attribute | Workstation Pilot ($L = 16$, **Deprecated**) | Paper-Scale Reproduction ($L = 100$, $U(1)$ QN) |
|---|---|---|
| **Detailed Document** | [`docs/benchmarks_pilot_L16.md`](benchmarks_pilot_L16.md) | [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md) |
| **System Size** | $L = 16$ (`conserve_qns = false`) | $L = 100$ (`conserve_qns = true`, $S^z_{\text{tot}} = 0$) |
| **Log-Grid Panels** | $P = 8$ ($\tau \in [0, 20]$) | Fig. 1 & Fig. 2: $P = 16$ ($\tau \in [0, 1024]$) |
| **Platform** | Local workstation / Apple Silicon | LMU `kng` SLURM cluster (sequential QN, `BLAS = 1`) |
| **Execution Time** | $\sim 40\text{ s}$ total | Fig. 1: `7 min` (`Trap n=4`)–`35 min` (`Trap n=16`), `9.5–10.7 min` (`Spec` base) / `3.0–5.2 min` (`Spec` refined `fast-v2` / `modal-hyb` / `modal-tol6`);<br/>Fig. 2: `~4 min` (`Heun`), `~27 min` (`TDVP` w/ threshold stop) |
| **DMRG $E_0$** | $-6.911737145556$ ($\chi_{\text{gs}} = 49$) | $-44.127739889959$ ($\chi_{\text{gs}} = 141$) |
| **Ferromagnetic $E_{\max}$** | $+3.750000000000$ | $+24.750000000000$ |
| **Spectral Width $\Lambda$** | $10.661737145556$ | $68.877739889959$ |
| **Heun Threshold $\Delta\tau_{\text{crit}} = 2/\Lambda$** | $\mathbf{0.1875866918}$ | $\mathbf{0.029036957415}$ |
| **Fig. 1 Status** | Deprecated (`test/fig/figures/fig1_compare_N16.png`) | Complete (`cluster_results/paper-L100-P16-fig1-notdvp/`) |
| **Fig. 2 Status** | Deprecated (`test/fig/figures/fig2_compare_N16.png`) | Complete (`cluster_results/paper-L100-P16-fig2/`) |

---

## 4. Key Scientific Findings Across Scales

1. **Second-Order Convergence of Implicit Trapezoid ($O(n^{-2})$ without `maxdim` Lock-In)**:
   - At both $L = 16$ and $L = 100$ (using `conserve_qns = true`, `init_guess = :auto`, `nsweeps = 2`, `normalize_state = true`), doubling substeps per panel ($n = 4 \to 8 \to 16$) drops early/intermediate overlap error by $\approx 4\times$ before all three curves converge smoothly onto the `cutoff = 1e-10` MPS floor ($\sim 7.7 \times 10^{-5}$ at $\tau = 1024, \chi = 108$).
2. **Preconditioned `Spectral` Collocation, Stiffness Mitigation & Bond-Dimension Dynamics**:
   - With zero-charge `Stage` QN conservation (`Index([QN() => p], "Stage")`), baseline `Spectral (p = 4, 6)` runs in `~9.5–10.7 min` at $L = 100$ and saturates `χ_stage = 200` on $\tau \in [4, 64]$ (`~2.2e-2` transient hump).
   - Round-1/2 ablation improvements (`init_guess = :auto`, `endpoint = :modal`/`:auto`, `gmres_tol = 1e-6`, `2×2-site + 1×1-site` hybrid sweeps; [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md) §2.4) eliminate the `χ_stage = 200` saturation (`peak χ_stage = 145–161` in `modal-hyb`/`modal-tol6`), cut transient $\tau \in [4, 128]$ error to `1.1–3.4e-3` (`1.01–1.05e-4` final), and drop runtime to `181–309 s` (**`1.3–2.3×`** faster than `Trapezoid n=4`).
3. **Explicit Heun Stability Thresholds**:
   - At $L = 100, P = 16, \tau_{\max} = 1024$ ($h_1 = 0.03125$), all four arms start inside the stable regime and cross $\Delta\tau_{\text{crit}} = 0.029037$ sequentially on Panels 3, 4, 5, and 6 ($\tau_{\text{crit}} = 0.0938, 0.1563, 0.2813, 0.5313$), matching Zima et al. Fig. 2.
4. **Logarithmic-Grid TDVP Breakdown at $dt = 2.0$**:
   - At $L = 100$, 2-site `ITensorMPS.tdvp` tracks the trajectory with error $\le 1.87 \times 10^{-3}$ while $dt \le 1.0$, then breaks down abruptly at $dt = 2.0$ ($\text{err} \in [0.27, 0.64]$) at geometrically spaced halting times $\tau = 4, 8, 16, 32$. (Historical dense runs & postmortem are archived in [`reports/paper-L100-dense-postmortem-2026-11-16.md`](../reports/paper-L100-dense-postmortem-2026-11-16.md).)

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
