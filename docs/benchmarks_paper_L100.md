# Benchmarks: Paper-Scale Reproduction Record ($L = 100$)

Canonical record of the paper-scale reproduction ($L = 100$) of Fig. 1 and Fig. 2 in:
> **J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, and J. Kaye**,  
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*,  
> [arXiv:2606.02930](https://arxiv.org/abs/2606.02930) (2026).

---

## 1. Physical Model and Exact Spectral Bounds

| Parameter                    | Symbol / Formula                                   | Exact Value ($L = 100$)                                                                                      |     |                                                                |
| ---------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | --- | -------------------------------------------------------------- |
| Model                        | 1D Antiferromagnetic Heisenberg chain ($J=1$, OBC) | $\hat{H} = \sum_{j=1}^{L-1} \left[ \frac{1}{2}(S^+_j S^-_{j+1} + S^-_j S^+_{j+1}) + S^z_j S^z_{j+1} \right]$ |     |                                                                |
| System Size                  | $L$                                                | $100$                                                                                                        |     |                                                                |
| Initial State                | Néel Product State $                               | \psi_0\rangle$                                                                                               | $   | \uparrow\downarrow\uparrow\downarrow\dots\rangle$ ($\chi = 1$) |
| DMRG Ground-State Energy     | $E_0$                                              | $-44.127739567990$ ($\chi_{\text{gs}} = 200$, 141.28 s)                                                      |     |                                                                |
| Exact Ferromagnetic Energy   | $E_{\max} = (L-1)/4$                               | $+24.750000000000$                                                                                           |     |                                                                |
| Full Spectral Width          | $\Lambda = E_{\max} - E_0$                         | $68.877739567990$                                                                                            |     |                                                                |
| Explicit Stability Threshold | $\Delta\tau_{\text{crit}} = 2 / \Lambda$           | $\mathbf{0.029036957388}$                                                                                    |     |                                                                |

---

## 2. Fig. 1 Reproduction: High-Accuracy Convergence on Logarithmic Grids ($L=100, \tau_{\max}=1024, P=16$)

- **Status**: **Completed** (All 5 logarithmic-grid curves: `Trapezoid n=4, 8, 16` and `Spectral p=4, 6`; CSVs and figures in [`cluster_results/paper-L100-P16-fig1-notdvp/`](../cluster_results/paper-L100-P16-fig1-notdvp/) and consolidated in [`test/fig/figures/`](../test/fig/figures/)).
- **Cluster Output Directory**: `$SCRATCH/imaginary_time_evo/runs/paper-L100-P16-fig1-notdvp/`
- **MPS Reference**: Hybrid 2-site TDVP + 8th-order Spectral Collocation ($\chi_{\text{ref}} \le 260$, $\text{cutoff}_{\text{ref}} = 10^{-11}$, cached in `refs_cache_n4.jls` and reused across $n=16$ and $p=4,6$).

### 2.1 Benchmark Arms Status and Summary Table

| Method / Arm | Panels / Steps | Status | CPU Walltime | Final Energy $E(\tau=1024)$ | Final Overlap Error |
|---|---|---|---|---|---|
| **Trapezoid ($n=4$)** | 16 panels / 64 steps | **COMPLETED** | 2949.35 s (~49.2 min) | $-44.127723165795$ | $1.5135 \times 10^{-3}$ |
| **Trapezoid ($n=8$)** | 16 panels / 128 steps | **COMPLETED** | 5241.67 s (~87.4 min) | $-44.127720297656$ | $1.8051 \times 10^{-3}$ |
| **Trapezoid ($n=16$)** | 16 panels / 256 steps | **COMPLETED** | 9455.09 s (~2.63 h) | $-44.127723407214$ | $1.6952 \times 10^{-3}$ |
| **Spectral ($p=4$)** | 16 panels / 16 steps | **COMPLETED** | 1134.81 s (~18.9 min) | $-44.127739807734$ | $1.4997 \times 10^{-4}$ |
| **Spectral ($p=6$)** | 16 panels / 16 steps | **COMPLETED** | 1350.46 s (~22.5 min) | $-44.127739811629$ | $1.3392 \times 10^{-4}$ |
| **Uniform TDVP ($\Delta\tau=0.1$)** | 10240 steps | **SKIPPED** | $>25\text{ h}$ (infeasible) | — | — |

### 2.2 Key Observations and Generated Figures

- **Logarithmic $t \propto \log \tau$ scaling**: Once the bond dimension saturates ($\tau \gtrsim 16$), all Trapezoid arms ($n=4, 8, 16$) exhibit linear growth on the $t\text{–}\log\tau$ plot with slopes strictly in the ratio $1 : 2 : 4$, while Spectral ($p=4, 6$) attains the lowest total runtime (~19–22.5 min) and reaches an order-of-magnitude lower final overlap error ($\sim 1.3\text{--}1.5 \times 10^{-4}$) without hitting the $\chi=200$ cap ($\chi_{\text{final}} = 102$).
- **Truncation floor for Trapezoid**: For $n=4, 8, 16$, the bond dimension saturates at `maxdim = 200` around $\tau \approx 7\text{--}16$, so the late-time overlap error plateaus near $\sim 1.5\text{--}1.8 \times 10^{-3}$.

#### Main Figure ($t\text{–}\log\tau$ CPU Time & Overlap Error)

![Fig. 1 — Main t-log(tau) & Overlap Error ($L=100, \tau_{\max}=1024$)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.png)

- Artifact paths: [`fig1_compare_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.png) / [`fig1_compare_N100.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.pdf)

#### Reference Figure (Log-Log CPU Time & Overlap Error)

![Fig. 1 Reference — Log-Log CPU Time & Overlap Error ($L=100, \tau_{\max}=1024$)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_loglog_N100.png)

- Artifact paths: [`fig1_loglog_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_loglog_N100.png) / [`fig1_loglog_N100.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_loglog_N100.pdf)

### 2.3 Side-by-Side Comparison with Paper & Discrepancy Hypotheses

![Fig. 1 Paper vs Reproduction Comparison](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.png)

- Comparison figure: [`fig1_paper_vs_repro_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.png)

> [!IMPORTANT]
> **[Hypothesis / Speculation] Root-Cause Analysis of Discrepancies vs. Paper Fig. 1**
>
> Comparing the side-by-side panels and measured CSVs establishes two key facts: (a) our **`Spectral (p=4)` late-time state closely matches the paper** ($\chi_{\text{final}} = 102$ vs. `~105` in the paper, final energy residual $\sim 8 \times 10^{-8}$, and final overlap error $1.50 \times 10^{-4}$ vs. `~1–2 × 10^-4`); however, (b) **`Trapezoid` ($n=4,8,16$)** saturates the hard `maxdim = 200` cap and stalls at ~10× higher late-time error (`1.5–1.8 × 10^-3`, energy error `~1.7 × 10^-5`), while **`Spectral (p=4,6)`** shows a `~1.5 × 10^-2` intermediate hump over $\tau \in [16, 128]$ (vs. `~2–3 × 10^-3` in the paper). We propose the following testable hypotheses:
>
> 1. **Why `Trapezoid` hits `maxdim = 200` and loses late-time $O(n^{-2})$ separation (`err ~ 1.6e-3` across $n=4,8,16$)**:
>    - **Hypothesis 1A (Under-converged single-sweep GMRES (`nsweeps=1, krylovdim=10`) trapping spurious bond entanglement)**: Both our `Trapezoid` and `Spectral` paths share identical dense site indices, Hamiltonian MPO, shift $E_0$, and `cutoff = 1e-10`. The key solver difference is that `Trapezoid` seeds `ITensorMPS.linsolve` with `x0 = copy(b)` (built via `densitymatrix` MPO–MPS apply + `directsum` + `truncate`) and executes only **`nsweeps=1, krylovdim=10`**, whereas `Spectral` runs **`nsweeps=4, krylovdim=20`**. Across the transient entanglement peak ($\tau \approx 6\text{--}16$), incomplete convergence of a single two-site sweep on the stiff shifted linear system $(I + \frac{\Delta\tau}{2}(H-E_0))x=b$ can leave residual excited-state weight or suboptimal gauge structure above $10^{-10}$, driving $\chi$ up to `maxdim = 200`. Once pinned at `200`, the hard bond-dimension truncation error (~`1.5e-3`) dominates every subsequent substep and masks the theoretical $O(n^{-2})$ ordering between $n=4, 8, 16$.
>    - **Hypothesis 1B (Dense tensors vs. $U(1)$ quantum-number conservation `conserve_qns = true` in the paper)**: If the paper used block-sparse $S^z_{\text{tot}} = 0$ tensors for its Heisenberg benchmark, block-sparse SVD prevents symmetry-breaking numerical noise from inflating bond dimension, letting $\chi_{\max}$ peak around `~130–150` and relax smoothly back to `~105–115`. Block sparsity (and/or threading/solver tuning) could also explain why the paper's `Spectral` run finishes in `~100 s` compared to our `1135 s` dense stage solve.
>    - **Hypothesis 1C (Per-step normalization interaction with truncation & tolerances)**: Appendix D of Zima et al. explicitly notes that the Heisenberg study **normalized the state after every step** (*"unlike in the case of the Heisenberg model study, here we not only normalize the state after each step, but also shift..."*), whereas our `Trapezoid.trapezoid_step` leaves `normalize_state = false` by default in `compare_heisenberg.jl`. Any small norm drift between substeps changes the scale of the initial guess `b` relative to `linsolve` solver tolerances.
>
> 2. **Why `Spectral (p=4, 6)` exhibits a `~1.5 × 10^-2` hump over $\tau \in [16, 128]$**:
>    - Crucially, `p=4` peaks at `1.511e-2` ($\tau=32$) and increasing the collocation degree to `p=6` yields almost the exact same peak (`1.488e-2`) and overlapping curve across $\tau \in [16, 128]$. This strongly indicates the hump is **not** temporal collocation error (which would drop sharply from $p=4$ to $p=6$).
>    - **Hypothesis 2A (Multi-stage linear solve conditioning at large panel widths $h_k \in [8, 64]$, or reference-trajectory discrepancy in `refs_cache_n4.jls`)**: At $\tau \in [16, 128]$, the stacked `Stage` MPO couples $p$ Legendre modes across wide steps $h_k = 8, 16, 32, 64$; four sweeps with `maxiter = 1` may slightly under-converge intermediate modes, or our cached hybrid reference (`maxdim_ref = 260`, `cutoff_ref = 1e-11`) may differ slightly from the paper's reference in this transient regime before both trajectories exponentially collapse onto the ground state for $\tau \ge 256$ (`1.3–1.5 × 10^-4`).
>
> 3. **Proposed diagnostic ablations (fast checks at $L=16$ or $L=40$)**:
>    - Sweep `Trapezoid` over `(nsweeps ∈ {1, 2, 4}, krylovdim ∈ {10, 20}, normalize_state ∈ {false, true}, conserve_qns ∈ {false, true})` to isolate which factor eliminates the `maxdim = 200` lock-in and restores $O(n^{-2})$ convergence.
>    - Evaluate $|\langle \psi_{\text{Spectral},p=4} | \psi_{\text{Spectral},p=6} \rangle|$ and higher-`nsweeps` `Spectral` runs on $\tau \in [16, 128]$ to separate `spectral_step` solve residual from `refs_cache_n4.jls` reference error.

---

## 3. Fig. 2 Reproduction: Why Implicit Stepping Is Needed — Explicit Heun & Log-Grid TDVP ($L=100, \tau_{\max}=20, P=8$)

Having established the $\mathcal{O}(\log\tau_{\max})$ convergence of implicit logarithmic-grid stepping in Fig. 1, Fig. 2 tests what happens if the implicit linear solve is replaced on the same geometric grid by either an explicit Runge–Kutta stepper (Heun's method) or standard two-site TDVP.

- **Status**: **Completed** (CSVs and figures stored in [`cluster_results/paper-L100-P8-fig2/`](../cluster_results/paper-L100-P8-fig2/) and [`test/fig/figures/`](../test/fig/figures/)).
- **Objective**: Verify the conditional stability limit $\Delta\tau_{\text{crit}} = 2/\Lambda$ of explicit methods and expose step-size breakdown of large-step TDVP on a logarithmic grid.

### 3.1 Stability Limit Validation (Explicit Heun)

Theory dictates that the explicit Heun step ($R(z) = 1 - z + z^2/2$) amplifies high-energy eigenvalues when the local step size $\Delta\tau$ exceeds the critical threshold $\Delta\tau_{\text{crit}} = 2/\Lambda \approx 0.029037$:

| Arm | Step size $\Delta\tau$ formula | Predicted Panel of Collapse ($\Delta\tau > \Delta\tau_{\text{crit}}$) | Observed First Threshold Crossing $\tau$ | Blowup Characteristic |
|---|---|---|---|---|
| $n = 2$ | $h_j / 2$ | Panel 1 ($\Delta\tau = 0.0781 > 0.0290$) | $\tau = 0.0781$ | Immediate divergence from step 1; error $\to 1.0$ |
| $n = 4$ | $h_j / 4$ | Panel 1 ($\Delta\tau = 0.0391 > 0.0290$) | $\tau = 0.0391$ | Immediate instability on step 1 (`err = 0.0788`), blowup $\to 1.0$ |
| $n = 8$ | $h_j / 8$ | Panel 4 ($\Delta\tau = 0.0391 > 0.0290$) | $\tau = 0.3516$ | Pre-collapse oscillations, sharp divergence $\to 1.0$ at $\tau \sim 2.0$ |
| $n = 16$ | $h_j / 16$ | Panel 5 ($\Delta\tau = 0.0391 > 0.0290$) | $\tau = 0.6641$ | Pre-collapse oscillations, sharp divergence $\to 1.0$ at $\tau \sim 3.75$ |

> [!NOTE]
> **Why do $n=8$ and $n=16$ exhibit oscillatory ripples before collapse?**  
> On a logarithmic grid, step size $dt_j = h_j / n$ doubles across consecutive panels ($dt_{j+1} = 2 dt_j$). As $dt_j$ approaches $2/\Lambda$, high-frequency modes in the Heisenberg spectrum ($\lambda_k \approx \Lambda$) develop amplification factors $|1 - \lambda_k dt + \frac{1}{2}(\lambda_k dt)^2| \approx 1$, leading to phase beating against the bulk ground-state projection before the dominant mode exponentially explodes.

### 3.2 Logarithmic-Grid 2-Site TDVP Breakdown

In the bottom panel of Fig. 2, 2-site TDVP is evaluated on the exact same logarithmic substeps:
- For $n=2$ and $n=4$, once $dt > 1.0$, TDVP overlap error jumps to `0.58–0.59` (loss of ground-state manifold tracking).
- For $n=8$ and $n=16$, projection errors stay finite through $\tau=20$ (`9.17e-3` and `1.51e-3`, respectively), illustrating stiffness degradation at large time steps compared with $L=16$.

![Fig. 2 — Explicit Heun & Log-Grid TDVP ($L=100, \tau_{\max}=20$)](../cluster_results/paper-L100-P8-fig2/fig2_compare_N100.png)

- Artifact paths: [`fig2_compare_N100.png`](../cluster_results/paper-L100-P8-fig2/fig2_compare_N100.png) / [`fig2_compare_N100.pdf`](../cluster_results/paper-L100-P8-fig2/fig2_compare_N100.pdf)

### 3.3 Side-by-Side Comparison with Paper & Discrepancy Hypotheses

![Fig. 2 Paper vs Reproduction Comparison](../cluster_results/paper-L100-P8-fig2/fig2_paper_vs_repro_N100.png)

- Comparison figure: [`fig2_paper_vs_repro_N100.png`](../cluster_results/paper-L100-P8-fig2/fig2_paper_vs_repro_N100.png)

> [!WARNING]
> **[Hypothesis / Speculation] Root-Cause Analysis of Discrepancies vs. Paper Fig. 2**
>
> 1. **Different logarithmic-grid parameters (verified primary cause)**:
>    - Paper Fig. 2 states *"Same parameters as in Fig. 1"* ($\tau_{\max}=1024, P=16$), giving a first-panel width $h_1 = 1024/2^{15} = 0.03125$. Consequently, all four arms ($n=2,4,8,16$) start inside the stable regime ($\Delta\tau_1 < \Delta\tau_{\text{crit}} \approx 0.0290$) and cross the stability boundary sequentially at $\tau \approx 0.1, 0.2, 0.4, 0.8$.
>    - Our Fig. 2 cluster job ran with $P=8, \tau_{\max}=20$ ($h_1 = 20/2^7 = 0.15625$, a **5× coarser** initial panel), so $n=2$ ($\Delta\tau_1 = 0.0781$) and $n=4$ ($\Delta\tau_1 = 0.0391$) violate $\Delta\tau_{\text{crit}}$ **on the very first time step**, causing high initial errors (`0.451` and `0.0788`) and placing the orange ($n=4$) threshold arrow to the left of the blue ($n=2$) arrow.
>    - **Hypothesis**: Rerunning Fig. 2 at $P=16, \tau_{\max}=1024$ should align the pre-collapse error curves ($n=4 \sim 5\times 10^{-3}$, $n=8 \sim 1.5\times 10^{-3}$, $n=16 \sim 4\times 10^{-4}$) and sequential threshold arrows ($\tau \approx 0.1, 0.2, 0.4, 0.8$) with the paper.
>
> 2. **Log-grid TDVP halting vs. continuation past stiffness breakdown**:
>    - In the paper's bottom panel, TDVP halts at $\tau \approx 10, 20, 40, 80$ (marked by large symbols and arrows) due to blow-up / non-convergence in local Krylov solves.
>    - Under our driver settings (`ITensorMPS.tdvp(..., updater_kwargs=(; krylovdim=30, maxiter=100, tol=1e-12))`), large steps ($\Delta\tau > 1$) do not raise an abort exception, allowing $n=2, 4$ to jump to `~0.58–0.59` error and $n=8, 16$ to continue to $\tau=20$. Recording per-sweep local Krylov convergence flags at $P=16, \tau_{\max}=1024$ would confirm whether those jumps coincide with the paper's halting points.

---

## 4. Run Scripts and Cluster Reproducibility

- Execution Driver: [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl)
- Plotting Script: [`test/fig/plot_compare.py`](../test/fig/plot_compare.py)
- HPC Submission Script: [`hpc/paper.sbatch`](../hpc/paper.sbatch)
- Consolidated Figures ($L=16$ and $L=100$): [`test/fig/figures/`](../test/fig/figures/)
- Decoupled Submission & Local Plot Commands:
  ```bash
  # Job A: Spectral (p=4, 6) + builds and caches refs_cache_n4.jls (~2 h total)
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4,6" ITE_RUN_TDVP=0 \
    sbatch --job-name=fig1-spectral hpc/paper.sbatch

  # Job B: Trapezoid (n=16) reusing refs_cache_n4.jls (~2.6 h total)
  ITE_FIGS=1 ITE_TRAPEZOID_NS="16" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 ITE_N_REF=4 \
    sbatch --job-name=fig1-trap16 hpc/paper.sbatch

  # Local plotting (generates Fig. 1 t-log(tau), Fig. 1 log-log ref, and Fig. 2)
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P16-fig1-notdvp 100 1024
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P8-fig2 100 20
  ```
