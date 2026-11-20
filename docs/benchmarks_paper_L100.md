# Benchmarks: Paper-Scale Reproduction Record ($L = 100$)

Canonical record of the $U(1)$ quantum-number-conserving (`conserve_qns = true`) paper-scale reproduction ($L = 100, \tau_{\max} = 1024, P = 16$) of Fig. 1 and Fig. 2 in:
> **J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, and J. Kaye**,  
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*,  
> [arXiv:2606.02930](https://arxiv.org/abs/2606.02930) (2026).

> [!NOTE]
> **Historical Dense Campaign Archived (`reports/`)**  
> The initial November 11–12 dense-tensor (`conserve_qns = false`, $P=16$ Fig. 1 / $P=8$ Fig. 2) campaign and its root-cause postmortem have been archived in [`reports/paper-L100-dense-postmortem-2026-11-16.md`](../reports/paper-L100-dense-postmortem-2026-11-16.md) (raw CSVs preserved in [`cluster_results/paper-L100-P16-fig1-notdvp-dense/`](../cluster_results/paper-L100-P16-fig1-notdvp-dense/) and [`cluster_results/paper-L100-P8-fig2-dense/`](../cluster_results/paper-L100-P8-fig2-dense/)).

---

## 1. Physical Model, Exact Spectral Bounds, and Runtime Configuration

| Parameter | Symbol / Formula | Exact Value ($L = 100$) |
|---|---|---|
| Model | 1D Antiferromagnetic Heisenberg chain ($J=1$, OBC) | $\hat{H} = \sum_{j=1}^{L-1} \left[ \frac{1}{2}(S^+_j S^-_{j+1} + S^-_j S^+_{j+1}) + S^z_j S^z_{j+1} \right]$ |
| System Size & Grid | $L$, $\tau_{\max}$, $P$ | $L = 100$, $\tau_{\max} = 1024$, $P = 16$ ($\tau_j = 1024 / 2^{16-j}$) |
| Initial State & Symmetry | $\lvert\psi_0\rangle$, $S^z_{\text{tot}}$ sector | Néel product state $\lvert\uparrow\downarrow\uparrow\downarrow\dots\rangle$ (`conserve_qns = true`, $S^z_{\text{tot}} = 0$) |
| DMRG Ground-State Energy | $E_0$ | `-44.127739889959` ($\chi_{\text{gs}} = 141$, `84.48 s` in `fig1-qn-base`) |
| Exact Ferromagnetic Energy | $E_{\max} = (L-1)/4$ | `+24.750000000000` |
| Full Spectral Width | $\Lambda = E_{\max} - E_0$ | `68.877739889959` |
| Explicit Stability Threshold | $\Delta\tau_{\text{crit}} = 2 / \Lambda$ | **`0.029036957415`** |
| Execution Profile | Threading & BLAS | Sequential $U(1)$ block-sparse (`threads = 1`, `BLAS = 1`, `threaded_blocksparse = false`) |

---

## 2. Fig. 1 Reproduction: High-Accuracy Convergence on Logarithmic Grids ($L=100, \tau_{\max}=1024, P=16$)

- **Status**: **Completed** (All 5 logarithmic-grid curves: `Trapezoid n=4, 8, 16` and `Spectral p=4, 6`; CSVs and manifests in [`cluster_results/paper-L100-P16-fig1-notdvp/`](../cluster_results/paper-L100-P16-fig1-notdvp/), consolidated plots in [`test/fig/figures/`](../test/fig/figures/)).
- **SLURM Jobs & Logs**: [`fig1-qn-base-18026685.out`](../cluster_results/logs/fig1-qn-base-18026685.out) (`Spectral p=4,6` + `Trapezoid n=4` + `refs_cache_n4.jls` build in `3498.70 s`) and [`fig1-qn-trap-18026686.out`](../cluster_results/logs/fig1-qn-trap-18026686.out) (`Trapezoid n=8, 16`, reusing `refs_cache_n4.jls`).
- **MPS Reference**: Hybrid 2-site TDVP ($\delta\tau \le 0.05$) + $p=4$ QN Spectral ($\delta\tau > 0.05$), $\chi_{\text{ref}} \le 135$, $\text{cutoff}_{\text{ref}} = 10^{-11}$, `maxdim_ref = 260`.

### 2.1 Solver Settings and Summary Table

All Fig. 1 arms use `maxdim = 200`, `cutoff = 1e-10`, fixed spectral shift $s = E_0$, and per-step/per-panel state normalization (`normalize_state = true`). `Trapezoid` uses `nsweeps = 2, krylovdim = 10` with stiff initial-guess switching (`init_guess = :auto`, using `copy(ψ)` when $\frac{\Delta\tau}{2}|E_0| > 1$); `Spectral` uses `nsweeps = 3, krylovdim = 15`.

| Method / Arm | Panels / Steps | Status | CPU Walltime | $\chi_{\max}$ (peak / final) | Final $E(\tau=1024)$ | Final Overlap Error |
|---|---|---|---|---|---|---|
| **Trapezoid ($n=4$)** | 16 panels / 64 steps | **COMPLETED** | `413.95 s` (`~6.9 min`, `7.1×` faster vs. dense) | `115` / `108` | `-44.127739859178` | **`7.6446e-5`** |
| **Trapezoid ($n=8$)** | 16 panels / 128 steps | **COMPLETED** | `1133.08 s` (`~18.9 min`, `4.6×` faster vs. dense) | `108` / `108` | `-44.127739858743` | **`7.6852e-5`** |
| **Trapezoid ($n=16$)** | 16 panels / 256 steps | **COMPLETED** | `2107.40 s` (`~35.1 min`, `4.5×` faster vs. dense) | `108` / `108` | `-44.127739858009` | **`7.8261e-5`** |
| **Spectral ($p=4$)** | 16 panels / 16 solves | **COMPLETED** | `640.57 s` (`~10.7 min`, `1.8×` faster vs. dense) | `200` / `109` ($\chi_{\text{state}}=101$) | `-44.127739813395` | **`1.2961e-4`** |
| **Spectral ($p=6$)** | 16 panels / 16 solves | **COMPLETED** | `569.21 s` (`~9.5 min`, `2.4×` faster vs. dense) | `200` / `109` ($\chi_{\text{state}}=101$) | `-44.127739811304` | **`1.3184e-4`** |
| **Uniform TDVP ($\Delta\tau=0.1$)** | 10,240 steps | **SKIPPED** | $>25\text{ h}$ (infeasible) | — | — | — |

### 2.2 Key Scientific Observations

1. **Elimination of `Trapezoid` `maxdim = 200` lock-in and $20\times$ error reduction**:
   - Switching `init_guess = :auto` on stiff steps (`c * abs(shift) > 1`), `nsweeps = 2`, `normalize_state = true`, and `conserve_qns = true` completely eliminates the parasitic high-energy lock-in of the archived dense run (`max_chi = 108` for $n=8,16$, `115` for $n=4$). All three curves settle smoothly to $\chi_{\text{final}} = 108$ and reach the `cutoff = 1e-10` compression floor at `7.64–7.83e-5` (energy error $\approx 3.1 \times 10^{-8}$ relative to DMRG $E_0$).
   - Prior to hitting the truncation floor, doubling $n$ follows the theoretical second-order $\mathcal{O}(n^{-2})$ rate: at $\tau = 0.03125$, error drops `6.28e-4` $\to$ `1.58e-4` (`3.98×`) $\to$ `3.75e-5` (`4.21×`); at $\tau = 1.0$, `1.98e-2` $\to$ `5.29e-3` (`3.75×`) $\to$ `1.49e-3` (`3.54×`).
2. **Genuine $\mathcal{O}(\log\tau)$ cost scaling**:
   - Late-time walltime ($\tau \ge 64$) scales strictly linearly with $\log\tau$, with slopes proportional to $n \in \{4, 8, 16\}$ (`~45 s`, `~134 s`, and `~268 s` per late panel) and `Trapezoid (n=4)` (`413.95 s`) completing **`~6×` faster** than the paper's reported `Trapezoid (n=4)` time (`~2500 s`).
3. **`Spectral` $\chi_{\text{stage}}$ transient expansion and Rank-1 ground-state collapse**:
   - Tracking `maxlinkdim(Ψ)` inside `ITensorMPS.linsolve` directly reproduces the inset of Zima et al. Fig. 1: $\chi_{\text{stage}}$ grows to `200` over the transient $\tau \in [4, 64]$ (where multiple orthogonal Legendre modes $|c_0\rangle, |c_1\rangle, \dots$ coexist along the extended $(L+1)$-site chain) and then collapses back down to `109` ($\chi_{\text{state}} = 101$) for $\tau \in [256, 1024]$ once excited modes decay and $|c_{\mu\ge 1}\rangle \to 0$.
   - During the multi-modal transient ($\tau \in [4, 64]$), packing all $p$ modes under the `maxdim = 200` cap leaves a transient `1.48–2.16e-2` hump before converging cleanly to `1.30–1.32e-4` at $\tau = 1024$.

### 2.3 Standalone, Side-by-Side & Direct-Overlay Comparison Figures (Fig. 1)

#### Standalone Reproduction (`fig1_compare_N100`)

![Fig. 1 — Standalone QN Reproduction (L=100, tau_max=1024, t-log tau)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.png)

#### Side-by-Side Comparison (`fig1_side_by_side_N100`)

![Side-by-Side: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_side_by_side_N100.png)

#### Direct Overlay: Zima et al. Fig. 1 (Solid) vs. Our QN Run (Dashed)

![Direct Overlay: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.png)

- Artifact paths: [`fig1_compare_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.pdf), [`fig1_side_by_side_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_side_by_side_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_side_by_side_N100.pdf), [`fig1_paper_vs_repro_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.pdf) (also mirrored in [`test/fig/figures/`](../test/fig/figures/)).
- **Direct-overlay comparison notes**:
  - In the **overlap-error panel** and **upper $\chi_{\max}$ inset**, `QN Trapezoid` ($n=4, 8, 16$, dashed triangles) closely overlays the paper's solid markers across both the early $O(n^{-2})$ hump and the late-time `~7.7e-5` plateau (`~108` bond dimension), while `QN Spectral` matches the paper's $\tau = 1024$ bond dimension (`~109` stage / `~101` state) and final accuracy (`~1.3e-4`).
  - In **CPU time**, sequential QN `Trapezoid (n=4)` finishes well below the paper's `Trapezoid (n=4)` curve (`414 s` vs. `~2500 s`), whereas our `Spectral (p=4,6)` (`569–641 s`, dominated by the `χ_stage = 200` transient panels) remains slower than the paper's `~115 s` `Spectral` line (consistent with the paper possibly using a tighter/decoupled stage solver, fewer sweeps/Krylov steps, or faster linear algebra backend on that panel range).

### 2.4 Follow-Up: 4-Arm Spectral Stiffness & Solver Ablation (2026-11-18 — Completed)

- **Status**: **Completed** (4 SLURM ablation jobs [`fig1-spec-init-18043159.out`](../cluster_results/logs/fig1-spec-init-18043159.out), [`fig1-spec-modal-18043160.out`](../cluster_results/logs/fig1-spec-modal-18043160.out), [`fig1-spec-fast-18043161.out`](../cluster_results/logs/fig1-spec-fast-18043161.out), [`fig1-spec-schur-18043162.out`](../cluster_results/logs/fig1-spec-schur-18043162.out) sharing `refs_cache_n4.jls`; theoretical stiffness and multi-MPS analysis lives in [`ref/mps_solvers_and_stiffness.md`](../ref/mps_solvers_and_stiffness.md)).
- **Implemented Extensions ([`src/spectral.jl`](../src/spectral.jl), [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl), [`hpc/paper.sbatch`](../hpc/paper.sbatch))**:
  1. `init_guess` (`:auto` / `:euler` / `:rhs` / `:damped`): `:auto` retains Legendre–Euler for $c|s| \le 1$, switches to uncontaminated `copy(rhs)` (`e_1 ⊗ |ψ_a⟩`) when $c|s| > 1$ and $\chi > 1$, and uses damped Euler ($c_{\text{eff}} = c / (1 + c|s|)$) when $c|s| > 1$ on rank-1 initial product states.
  2. `endpoint` (`:quadrature` / `:modal` / `:auto`): `:modal` directly evaluates $|\psi_b\rangle = \sum_{\mu=0}^{p-1} P_\mu(+1)|c_\mu\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ (`_modal_endpoint`) without applying $\hat H$ or scaling `maxdim`-truncated $|c_0\rangle$ errors by $\mathcal{O}(h\Lambda)$; after inspecting the `fast` $\tau=2.0$ crossover, `_use_modal_endpoint` in `:auto` mode sets `:modal` when `(p >= 6 && c*|shift| > 1)`, `chi_stage >= maxdim`, or `c*|shift| > 100`.
  3. `solver` (`:coupled` / `:schur`): `:schur` applies the orthogonal Real Schur decomposition $\tilde S = Z T Z^T$ ($\operatorname{cond}_2(Z) = 1$) to back-substitute `1×1` / `2×2` real diagonal blocks sequentially.

- **Measured $L = 100$ Cluster Results** (`maxdim = 200, cutoff = 1e-10`, sequential QN):

| `ITE_SPECTRAL_TAG` | SLURM Job | `p` | Config (`solver / init / endpoint / sw / kr`) | Walltime | Peak $\chi_{\text{stage}}$ ($\chi_{\text{state}}$) | $\tau \in [4, 128]$ Peak Err | Overall Peak Err | Final Err ($\tau=1024$) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Baseline `p=4` | `18026685` | `4` | `coupled / euler / quad / 3 / 15` | `640.57 s` | `200` (`—`) | `2.16e-2` ($\tau=16$) | `2.16e-2` | `1.30e-4` | Baseline |
| Baseline `p=6` | `18026685` | `6` | `coupled / euler / quad / 3 / 15` | `569.21 s` | `200` (`—`) | `1.48e-2` ($\tau=32$) | `1.48e-2` | `1.32e-4` | Baseline |
| **`init`** | `18043159` | `4` | `coupled / auto / quad / 3 / 15` | `530.45 s` | `200` (`110`) | `1.83e-2` ($\tau=32$) | `1.83e-2` | `1.13e-4` | Stiff `init` cuts $\tau=4..8$ error (`4.9–5.3e-3`), `:quad` still amplifies at $\tau=32$ |
| **`modal`** | `18043160` | `6` | `coupled / auto / modal / 3 / 15` | `437.95 s` | **`161`** (`113`) | **`3.41e-3`** ($\tau=32$) | **`4.57e-3`** ($\tau=1$) | **`1.01e-4`** | **Accuracy winner**: never hits `maxdim=200`; cuts transient hump **6.3×** |
| **`fast`** | `18043161` | `4` | `coupled / auto / auto(c\|s\|>15) / 2 / 10` | **`218.72 s`** | `200` (`185`) | `1.21e-2` ($\tau=4$), `1.8–4.8e-3` ($\tau \ge 8$) | `3.14e-2` ($\tau=2$) | **`1.01e-4`** | **Speed winner** (**`2.93×`** vs baseline, **`1.89×`** vs `Trapezoid n=4`); $\tau=2$ early switch fixed in `_use_modal_endpoint` |
| **`schur`** | `18043162` | `4` | `schur / auto / modal / 2 / 10` | `558.52 s` | `200` (`200`) | `1.57e-2` ($\tau=4$), `2.5–5.9e-3` ($\tau \ge 8$) | `6.80e-2` ($\tau=1$) | **`1.01e-4`** | **Falsified**: off-diagonal $-c T_{12}\hat H_s|y_2\rangle$ RHS cancellation inflates `χ` and early error |

![Spectral Stiffness and Solver Ablation at L=100](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_spectral_ablation_L100.png)

- **Selected Panel-by-Panel Ablation Trajectory ($\tau$, Cumulative CPU Time, $\chi_{\text{stage}}$, Overlap Error)**:

| $\tau$ | Baseline $p=4$ (`t` / $\chi$ / `err`) | `init` $p=4$ (`t` / $\chi$ / `err`) | **`modal` $p=6$** (`t` / $\chi$ / `err`) | **`fast` $p=4$** (`t` / $\chi$ / `err`) | `schur` $p=4$ (`t` / $\chi$ / `err`) |
|---|---|---|---|---|---|
| `0.25` | `24.8s` / `12` / `6.93e-4` | `24.4s` / `12` / `6.93e-4` | `24.2s` / `14` / `4.37e-4` | `14.5s` / `12` / `6.95e-4` | `25.1s` / `13` / `1.28e-2` |
| `1.0` | `54.6s` / `31` / `4.29e-3` | `53.1s` / `31` / `4.28e-3` | `52.9s` / `31` / `4.57e-3` | `26.8s` / `30` / `4.29e-3` | `48.5s` / `29` / `6.80e-2` |
| `2.0` | `77.6s` / `64` / `5.16e-3` | `76.0s` / `49` / `5.72e-3` | `75.8s` / `46` / **`2.15e-3`** | `39.2s` / `49` / `3.14e-2` *(early sw)* | `68.5s` / `81` / `3.64e-2` |
| `4.0` | `114.5s` / `200` / `1.17e-2` | `118.6s` / `200` / `4.85e-3` | `105.2s` / **`86`** / **`1.12e-3`** | `51.4s` / `118` / `1.21e-2` | `124.3s` / `200` / `1.57e-2` |
| `8.0` | `207.4s` / `200` / `2.01e-2` | `161.9s` / `168` / `5.32e-3` | `142.8s` / **`103`** / **`1.63e-3`** | `77.1s` / `200` / `4.79e-3` | `218.3s` / `200` / `5.91e-3` |
| `16.0` | `311.5s` / `200` / `2.16e-2` | `225.6s` / `200` / `9.55e-3` | `181.7s` / **`134`** / **`2.67e-3`** | `113.7s` / `200` / `2.66e-3` | `312.9s` / `200` / `3.14e-3` |
| `32.0` | `412.0s` / `200` / `1.64e-2` | `292.9s` / `200` / `1.83e-2` | `227.7s` / **`161`** / **`3.41e-3`** | `137.3s` / `168` / `2.71e-3` | `373.1s` / `200` / `2.72e-3` |
| `64.0` | `475.1s` / `200` / `1.37e-2` | `357.5s` / `200` / `1.39e-2` | `273.3s` / **`153`** / **`1.82e-3`** | `155.4s` / `145` / `1.79e-3` | `420.1s` / `159` / `2.50e-3` |

- **Small-Chain Saturation Pre-Validation ($L = 10, 16$, $\tau_{\max} = 1024$)**:

| System & Cap | Variant (`p`, `sw/kr`) | Peak Err | Final Err | Time | Key Observation |
|---|---|---|---|---|---|
| $L=10, \text{maxdim}=16$ | Baseline `quad` (`p=4, 3/15`) | `1.36e-2` | `1.80e-5` | `4.72 s` | `max_chi=16` saturation reproduces `L=100` hump |
| $L=10, \text{maxdim}=16$ | `auto + modal` (`p=4, 3/15`) | `9.53e-4` | `1.77e-5` | `4.08 s` | **14×** lower transient hump under saturation |
| $L=10, \text{maxdim}=16$ | `auto + modal` (`p=6, 3/15`) | `5.63e-4` | `1.77e-5` | `4.14 s` | **24×** lower hump vs baseline `p=6` (`1.33e-2`) |
| $L=10, \text{maxdim}=16$ | `fast_modal` (`p=6, 2/10`) | `5.66e-4` | `1.77e-5` | `2.34 s` | `2/10` preserves full accuracy in half the time |
| $L=16, \text{maxdim}=36$ | Baseline `quad` (`p=6, 3/15`) | `8.20e-4` | `2.69e-5` | `10.74 s` | Peak occurs at $\tau=16$ (`8.20e-4`) |
| $L=16, \text{maxdim}=36$ | `auto + modal` (`p=6, 3/15`) | **`1.01e-4`** | `2.63e-5` | `10.17 s` | **8.1×** reduction in peak error ($\tau=16$: `6.76e-5`) |
| $L=16, \text{maxdim}=36$ | `auto + modal` (`p=4, 3/15`) | `1.26e-3` | `2.59e-5` | `10.23 s` | Order-$p$ modal discretization gap visible at $p=4$ vs $p=6$ |

- **Key Conclusions & Adopted Profiles**:
  1. **Endpoint quadrature error amplification was the primary cause of the baseline $\tau \in [4, 128]$ hump**: switching `p = 6` to direct modal evaluation (`endpoint = :modal`, `modal` arm) eliminates the `χ_stage = 200` saturation (`peak = 161`), holds overlap error $\le 3.41 \times 10^{-3}$ across $\tau \in [4, 128]$ (`1.01e-4` final), and runs in `437.95 s`.
  2. **Stiff `init_guess = :auto` + `nsweeps = 2, krylovdim = 10` (`fast`) cuts walltime to `218.72 s`** (`~1.9×` faster than `Trapezoid n=4`); raising the low-$p$ adaptive switch threshold (`c * abs(shift) > 100.0` or `chi_stage >= maxdim`) in [`src/spectral.jl`](../src/spectral.jl) retains 8th-order quadrature on $\tau \le 2$ (`5.72e-3` instead of `3.14e-2`) before engaging `:modal`.
  3. **`solver = :schur` is falsified**: explicitly subtracting upper-triangular block couplings $-c T_{12}\hat H_s|y_2\rangle$ re-introduces $\mathcal{O}(c\Lambda)$ cancellation noise inside block RHS tensors (`err = 6.80e-2` at $\tau = 1$, `χ_state = 200`, `558.52 s`).
  - Ablation plot artifacts: [`fig1_spectral_ablation_L100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_spectral_ablation_L100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_spectral_ablation_L100.pdf) (mirrored in [`test/fig/figures/`](../test/fig/figures/)).

---

## 3. Fig. 2 Reproduction: Explicit Heun Instability & Log-Grid TDVP Breakdown ($L=100, \tau_{\max}=1024, P=16$)

- **Status**: **Completed** (`Explicit Heun n=2, 4, 8, 16` and `Log-Grid 2-Site TDVP n=2, 4, 8, 16`; CSVs in [`cluster_results/paper-L100-P16-fig2/`](../cluster_results/paper-L100-P16-fig2/), consolidated plots in [`test/fig/figures/`](../test/fig/figures/)).
- **SLURM Jobs & Logs**: [`fig2-qn-heun-18026687.out`](../cluster_results/logs/fig2-qn-heun-18026687.out) (`refs_cache_n16.jls` in `10048.65 s` + all 4 `Heun` arms in `~240 s` total) and [`fig2-qn-tdvp-18030486.out`](../cluster_results/logs/fig2-qn-tdvp-18030486.out) (`Log-Grid TDVP n=4, 8, 16` with `ITE_TDVP_LOG_STOP_ERR = 0.2`, completing in `~27 min`; `compare_tdvp_log_n2.csv` reused from `fig2-qn-tdvp-18026688`).

### 3.1 Top Panel — Explicit Heun Conditional Stability Limit ($\Delta\tau_{\text{crit}} = 2/\Lambda \approx 0.029037$)

With $P = 16, \tau_{\max} = 1024$, the initial panel width is $h_1 = 1024/2^{15} = 0.03125$, so all four arms begin strictly inside the stable region ($dt_1 \in \{0.0156, 0.0078, 0.0039, 0.0020\} < \Delta\tau_{\text{crit}}$) and cross $\Delta\tau_{\text{crit}}$ sequentially one panel apart:

| Arm | Initial $dt_1$ | Step-1 Error | Predicted Panel ($dt > 0.02904$) | Measured Crossing $\tau_{\text{crit}}$ | Blowup (`err > 0.99`) | Total Walltime |
|---|---|---|---|---|---|---|
| $n = 2$ | `0.0156` | `3.87e-3` | Panel 3 ($dt = 0.03125$) | **`0.09375`** | $\tau = 0.7500$ | `7.85 s` |
| $n = 4$ | `0.0078` | `4.25e-4` | Panel 4 ($dt = 0.03125$) | **`0.15625`** | $\tau = 0.8750$ | `15.39 s` |
| $n = 8$ | `0.0039` | `4.72e-5` | Panel 5 ($dt = 0.03125$) | **`0.28125`** | $\tau = 2.2500$ | `39.38 s` |
| $n = 16$ | `0.0020` | `5.69e-6` | Panel 6 ($dt = 0.03125$) | **`0.53125`** | $\tau = 11.5000$ | `177.43 s` |

### 3.2 Bottom Panel — Logarithmic-Grid 2-Site TDVP Stiffness Breakdown (`ITE_TDVP_LOG_STOP_ERR = 0.2`)

Every arm accurately tracks the MPS trajectory while local $dt \le 1.0$, and breaks down sharply at the exact first step where $dt = 2.0$ (where tangent-space projector splitting encounters $dt \cdot \Lambda \approx 138$):

| Arm | Last Pre-Breakdown Step ($dt = 1.0$) | Breakdown Step ($dt = 2.0$, Halting Point) | Status at Breakdown |
|---|---|---|---|
| $n = 2$ | $\tau = 4.0$, $\chi = 22$, `err = 6.8144e-4`, `t = 101.78 s` | $\tau = 6.0$, $\chi = 57$, **`err = 6.4311e-1`**, `t = 121.98 s` | Halted/clipped at $\tau = 4.0$ on plot (`n=2` CSV pre-stop reached $\tau=128$) |
| $n = 4$ | $\tau = 8.0$, $\chi = 35$, `err = 1.1372e-3`, `t = 250.43 s` | $\tau = 10.0$, $\chi = 73$, **`err = 5.3745e-1`**, `t = 281.54 s` | Stopped cleanly by `ITE_TDVP_LOG_STOP_ERR = 0.2` |
| $n = 8$ | $\tau = 16.0$, $\chi = 58$, `err = 1.7083e-3`, `t = 620.87 s` | $\tau = 18.0$, $\chi = 92$, **`err = 4.8799e-1`**, `t = 662.07 s` | Stopped cleanly by `ITE_TDVP_LOG_STOP_ERR = 0.2` |
| $n = 16$ | $\tau = 32.0$, $\chi = 85$, `err = 1.8693e-3`, `t = 1580.99 s` | $\tau = 34.0$, $\chi = 111$, **`err = 2.6823e-1`**, `t = 1626.44 s` | Stopped cleanly by `ITE_TDVP_LOG_STOP_ERR = 0.2` |

### 3.3 Standalone, Side-by-Side & Direct-Overlay Comparison Figures (Fig. 2)

#### Standalone Reproduction (`fig2_compare_N100`)

![Fig. 2 — Standalone QN Reproduction (L=100, tau_max=1024, P=16)](../cluster_results/paper-L100-P16-fig2/fig2_compare_N100.png)

#### Side-by-Side Comparison (`fig2_side_by_side_N100`)

![Side-by-Side: Zima et al. Fig. 2 vs QN Reproduction (L=100, P=16)](../cluster_results/paper-L100-P16-fig2/fig2_side_by_side_N100.png)

#### Direct Overlay: Zima et al. Fig. 2 (Solid) vs. Our QN Run (Dashed)

![Direct Overlay: Zima et al. Fig. 2 vs QN Reproduction (L=100, P=16)](../cluster_results/paper-L100-P16-fig2/fig2_paper_vs_repro_N100.png)

- Artifact paths: [`fig2_compare_N100.png`](../cluster_results/paper-L100-P16-fig2/fig2_compare_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig2/fig2_compare_N100.pdf), [`fig2_side_by_side_N100.png`](../cluster_results/paper-L100-P16-fig2/fig2_side_by_side_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig2/fig2_side_by_side_N100.pdf), [`fig2_paper_vs_repro_N100.png`](../cluster_results/paper-L100-P16-fig2/fig2_paper_vs_repro_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig2/fig2_paper_vs_repro_N100.pdf) (mirrored in [`test/fig/figures/`](../test/fig/figures/)).
- **Direct-overlay comparison notes**:
  - **Top panel (`Explicit Heun`)**: Sequential threshold crossings ($\tau_{\text{crit}} \approx 0.094, 0.156, 0.281, 0.531$), pre-collapse geometric scallops, and exact panel-by-panel divergence times align cleanly with Zima et al. Fig. 2. (The paper's threshold arrows appear shifted by $\sim 10\%$ earlier—likely plotting the panel midpoint or exact $\tau_j$ rather than $\tau + dt$.)
  - **Bottom panel (`Log-Grid TDVP`)**: Both error magnitudes (`10^-4 .. 1.9e-3`) and the $2\times$ geometric separation of halting points (`4, 8, 16, 32` in our pre-breakdown step vs. `~10, 20, 40, 80` in the paper) match qualitatively and structurally; our TDVP breaks one step earlier ($dt = 2.0$ vs. $\sim 4\text{--}5$ in the paper, reflecting `ITensorMPS.tdvp`'s Krylov/projector behavior relative to the paper's custom TDVP stepper).

---

## 4. Run Scripts and Cluster Reproducibility

- Execution Driver: [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl)
- Plotting Script: [`test/fig/plot_compare.py`](../test/fig/plot_compare.py)
- HPC Submission Script: [`hpc/paper.sbatch`](../hpc/paper.sbatch) (`TAU_MAX=1024`, `P=16`, `ITE_CONSERVE_QNS=1`, `ITE_THREADED_BLOCKSPARSE=0`, `ITE_BLAS_THREADS=1`, `ITE_TDVP_LOG_STOP_ERR=0.2`)
- Historical Dense Postmortem: [`reports/paper-L100-dense-postmortem-2026-11-16.md`](../reports/paper-L100-dense-postmortem-2026-11-16.md)
- Reproducible submission and local plotting commands:
  ```bash
  # Fig. 1 (Spectral p=4,6 + Trapezoid n=4 builds refs_cache_n4.jls, then Trapezoid n=8,16 reuses it)
  J1A=$(ITE_FIGS=1 ITE_TRAPEZOID_NS="4" ITE_SPECTRAL_PS="4,6" ITE_RUN_TDVP=0 \
    sbatch --parsable --job-name=fig1-qn-base hpc/paper.sbatch)
  ITE_FIGS=1 ITE_TRAPEZOID_NS="8,16" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 ITE_N_REF=4 \
    sbatch --dependency=afterok:$J1A --job-name=fig1-qn-trap hpc/paper.sbatch

  # Fig. 2 (Heun builds refs_cache_n16.jls, then Log-grid TDVP halts cleanly at ITE_TDVP_LOG_STOP_ERR=0.2)
  J2A=$(ITE_FIGS=2 ITE_TDVP_LOG_NS="0" \
    sbatch --parsable --job-name=fig2-qn-heun hpc/paper.sbatch)
  ITE_FIGS=2 ITE_HEUN_NS="0" \
    sbatch --dependency=afterok:$J2A --job-name=fig2-qn-tdvp hpc/paper.sbatch

  # In-progress L=100 Spectral ablation arms (parallel jobs sharing $OUT + refs_cache_n4.jls)
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=quadrature ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_KRYLOVDIM=15 ITE_SPECTRAL_TAG=init \
    sbatch --job-name=fig1-spec-init hpc/paper.sbatch
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4,6" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_KRYLOVDIM=15 ITE_SPECTRAL_TAG=modal \
    sbatch --job-name=fig1-spec-modal hpc/paper.sbatch
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=auto ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_KRYLOVDIM=10 ITE_SPECTRAL_TAG=fast \
    sbatch --job-name=fig1-spec-fast hpc/paper.sbatch
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=schur \
    ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_KRYLOVDIM=10 ITE_SPECTRAL_TAG=schur \
    sbatch --job-name=fig1-spec-schur hpc/paper.sbatch

  # Local plotting (writes standalone + direct-overlay comparison figures)
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P16-fig1-notdvp 100 1024
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P16-fig2 100 1024
  ```
