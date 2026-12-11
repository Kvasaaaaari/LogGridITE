# Benchmarks: Paper-Scale Reproduction Record ($L = 100$)

Canonical record of the $U(1)$ quantum-number-conserving (`conserve_qns = true`) paper-scale reproduction ($L = 100, \tau_{\max} = 1024, P = 16$) of Fig. 1 and Fig. 2 in:
> **J. P. Zima, E. M. Stoudenmire, S. R. White, O. Parcollet, and J. Kaye**,  
> *Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*,  
> [arXiv:2606.02930](https://arxiv.org/abs/2606.02930) (2026).

> [!NOTE]
> **Archived Historical Runs & Intermediate Diagnostics (`reports/`)**  
> - Initial dense-tensor campaign (`2026-11-12`, `conserve_qns = false`) and root-cause postmortem: [`reports/paper-L100-dense-postmortem-2026-11-16.md`](../reports/paper-L100-dense-postmortem-2026-11-16.md).  
> - Intermediate QN ablations (`v1`/`v2`), superseded `v3` Broadwell (`th-cl-hua27`) Fig. 1 timing baseline, and Phase 1/2 Spectral diagnostics (`18428895–18428901`, `18437737–18437742`): [`reports/paper-L100-phase1-ablations-2026-12-04.md`](../reports/paper-L100-phase1-ablations-2026-12-04.md).

---

## 1. Physical Model, Exact Spectral Bounds, and Runtime Configuration

| Parameter | Symbol / Formula | Exact Value ($L = 100$) |
|---|---|---|
| Model | 1D Antiferromagnetic Heisenberg chain ($J=1$, OBC) | $\hat{H} = \sum_{j=1}^{L-1} \left[ \frac{1}{2}(S^+_j S^-_{j+1} + S^-_j S^+_{j+1}) + S^z_j S^z_{j+1} \right]$ |
| System Size & Grid | $L$, $\tau_{\max}$, $P$ | $L = 100$, $\tau_{\max} = 1024$, $P = 16$ ($\tau_j = 1024 / 2^{16-j}$) |
| Initial State & Symmetry | $\lvert\psi_0\rangle$, $S^z_{\text{tot}}$ sector | Néel product state $\lvert\uparrow\downarrow\uparrow\downarrow\dots\rangle$ (`conserve_qns = true`, $S^z_{\text{tot}} = 0$) |
| DMRG Ground-State Energy | $E_0$ | `-44.127739892938` ($\chi_{\text{gs}} = 182$ at `cutoff_ref = 1e-12`, `maxdim_ref = 300`; `105.06–110.50 s` on `th-cl-rome05n1`, `120.64 s` on `th-cl-rome01n3`, `150.08–155.60 s` on `th-cl-hua27`) |
| Exact Ferromagnetic Energy | $E_{\max} = (L-1)/4$ | `+24.750000000000` |
| Full Spectral Width | $\Lambda = E_{\max} - E_0$ | `68.877739892938` |
| Explicit Stability Threshold | $\Delta\tau_{\text{crit}} = 2 / \Lambda$ | **`0.029036957413`** |
| Execution Profile | Threading, BLAS & Runtime | Sequential $U(1)$ block-sparse (`threads = 1`, `BLAS = 1`, `threaded_blocksparse = false`); LMU `kng` `Julia 1.13.1` (`Manifest.toml` locked on `1.13.2` locally):<br/>• **Fig. 1 Final (`18438277`, `th-cl-rome05n1`)**: `AMD EPYC 7352` (`commit = 97e61ad2`, reuses symlinked `refs_cache_v3_n16.jls`)<br/>• **`v3` Ref (`18131482`, `th-cl-rome01n3`)**: `AMD EPYC 7352`, `Elapsed 03:46:14`, `MaxRSS 2.10 GiB` (`commit = 6f0b4c52`)<br/>• **Fig. 2 (`18131483`, `th-cl-hua27`)**: `Intel Xeon E5-2680 v4`, `Elapsed 03:59:37`, `MaxRSS 2.50 GiB` |

---

## 2. Fig. 1 Reproduction: High-Accuracy Convergence on Logarithmic Grids ($L=100, \tau_{\max}=1024, P=16$)

- **Status**: **Finalized (Unified Single-Node Same-Node Campaign on `th-cl-rome05n1`)**. CSVs and manifest live in [`cluster_results/paper-itensor-L100-P16-fig1-final/`](../cluster_results/paper-itensor-L100-P16-fig1-final/), consolidated plots in [`test/fig/figures/`](../test/fig/figures/), and SLURM log in [`zima-fig1-final-18438277.out`](../cluster_results/logs/zima-fig1-final-18438277.out).
- **MPS Reference (`refs_cache_v3_n16.jls`, [`zima-ref-v3-18131482.out`](../cluster_results/logs/zima-ref-v3-18131482.out))**: Constructed on pre-shifted `H_s` at `n_ref = 16`, `cutoff_ref = 1e-12`, `maxdim_ref = 300`. Across Panels 1–10 (`dτ <= 0.5`, $\tau \in [0, 16]$, 160 checkpoints), `advance_ref_interval` uses **independent 2-site `ITensorMPS.tdvp`** (`dt <= 0.025` for `dτ <= 0.05`, `dt <= 0.1` otherwise), decoupling the early-to-mid reference from `Spectral`; across Panels 11–16 ($\tau \in (16, 1024]$), it uses `p = 6` `Spectral` (`H_s`, `spectral_width = Λ`, `gmres_tol = 1e-9`). Terminal cross-check against `ITensorMPS.dmrg` $|\psi_{\text{gs}}\rangle$ ($\tau = 1024$): `χ_ref = 170`, `ΔE = 3.12e-10`, **`err_gs = 6.51e-06`**.

### 2.1 Final Same-Node Solver Settings and Fig. 1 Summary (`18438277` on `th-cl-rome05n1`)

All 7 Fig. 1 arms ran sequentially inside one SLURM allocation on **`th-cl-rome05n1`** (`AMD EPYC 7352`, sequential QN `threads = 1, BLAS = 1`, `maxdim = 200`, `cutoff = 1e-10`, distributed pre-shifted MPO `H_s = heisenberg_mpo(sites; shift = E0)`, `shift = 0.0`, `spectral_width = Λ`, matched local GMRES tolerance `gmres_tol = 1e-6`, `normalize_state = true`; DMRG warmup consistency `105.06–110.50 s`):

| Method / Arm | Config (`sw(2s+1s) / kr / tol / endpoint`) | Same-Node CPU Time (`rome05n1`) | $\chi_{\max}$ (peak / final) | Peak Err | $\tau = 1.0$ / $4.0$ Err | $\tau = 16$ / $64$ Err | Final $E(\tau=1024)$ | Final Err (vs `v3` / DMRG $\psi_{\text{gs}}$) |
|---|---|---|---|---|---|---|---|---|
| **Trapezoid ($n=4$, $H_s$)** | `2+0 / 10 / 1e-6` | `306.48 s` | `108` / `102` | `3.86e-2` | `1.97e-2` / `4.47e-3` | `1.49e-3` / `9.15e-4` | `-44.127739698493` | `1.730e-4` / `1.73e-4` |
| **Trapezoid ($n=4$, $H_s$, `sw=1` App. B)** | `1+0 / 10 / 1e-6` | **`191.40 s`** | `108` / `102` | `3.86e-2` | `1.97e-2` / `4.47e-3` | `1.49e-3` / `9.14e-4` | `-44.127739696066` | `1.733e-4` / `1.73e-4` |
| **Trapezoid ($n=8$, $H_s$)** | `2+0 / 10 / 1e-6` | `541.82 s` | `109` / `102` | `9.31e-3` | `5.09e-3` / `1.08e-3` | `3.48e-4` / `2.23e-4` | `-44.127739682445` | `1.778e-4` / `1.78e-4` |
| **Trapezoid ($n=16$, $H_s$)** | `2+0 / 10 / 1e-6` | `941.68 s` | `111` / `100` | `2.39e-3` | `1.37e-3` / `4.07e-4` | `1.99e-4` / **`9.30e-5`** | `-44.127739686638` | `1.766e-4` / `1.77e-4` |
| **Spectral ($p=4$, `hw_auto`, $H_s$)** | `2+0 / 10 / 1e-6 / hw_auto` | `197.74 s` | `200` / `109` (`χ_state=103`) | `5.79e-3` | `2.54e-3` / `5.79e-3` | `1.85e-3` / `6.78e-4` | `-44.127739831777` | **`1.099e-4`** / **`1.10e-4`** |
| **Spectral ($p=6$, `hw_auto`, $H_s$)** | `3+0 / 15 / 1e-6 / hw_auto` | **`299.58 s`** | `161` / `109` (`χ_state=103`) | **`6.93e-4`** | **`4.29e-4`** / `6.93e-4` | **`1.49e-4`** / `2.71e-4` | `-44.127739831952` | **`1.098e-4`** / **`1.10e-4`** |
| **Spectral ($p=6$, `modal`, $H_s$)** | `3+0 / 15 / 1e-6 / modal` | `353.23 s` | `161` / `109` (`χ_state=103`) | `4.64e-3` | `4.64e-3` / `8.65e-4` | `2.00e-4` / `2.73e-4` | `-44.127739831952` | **`1.098e-4`** / **`1.10e-4`** |
| **Uniform TDVP ($\Delta\tau=0.1$)** | `—` | $>25\text{ h}$ (**SKIPPED**) | — | — | — | — | — | — |

### 2.2 Key Scientific Observations (`18438277` Same-Node Verification)

1. **Same-node walltime ordering & Pareto dominance of `Spectral (p=6, hw_auto)`**: running all curves on `th-cl-rome05n1` establishes monotonic cost ordering: `Trap n=4 sw=1` (`191.40 s`) `< Spec p=4 hw_auto` (`197.74 s`) `< Spec p=6 hw_auto` (`299.58 s`) `< Trap n=4 sw=2` (`306.48 s`) `< Spec p=6 modal` (`353.23 s`) `< Trap n=8` (`541.82 s`) `< Trap n=16` (`941.68 s`). `Spec p=6 hw_auto` runs faster than every `sw=2` Trapezoid arm (**`3.14×`** faster than `n=16`, **`1.81×`** faster than `n=8`, and **`1.18×`** faster than `p=6 modal`) while achieving the lowest peak error (**`6.93e-4`**, `3.4×` below `Trap n=16`'s `2.39e-3` and `6.7×` below `p=6 modal`'s `4.64e-3`) and finishing at **`1.10e-4`** ($\Delta E = 6.10\times 10^{-8}$).
2. **Low-order speed profile (`Spectral p=4, hw_auto`)**: at `197.74 s`, `p=4 hw_auto` matches single-sweep `Trap n=4 sw=1` (`191.40 s`) in runtime (**`4.76×`** faster than `Trap n=16`), cuts peak error `6.7×` (`5.79e-3` vs `3.86e-2`), and reaches the same `1.10e-4` terminal floor (`ΔE = 6.12e-8`).
3. **Shifted-MPO `Trapezoid` $\mathcal{O}(n^{-2})$ scaling, App. B `sw=1`, & non-L-stable late drift**: `Trap H_s` exhibits clean $\mathcal{O}(n^{-2})$ decay through $\tau = 64$ (`9.15e-4 -> 2.23e-4 -> 9.30e-5`), and `nsweeps = 1` cuts `n=4` runtime **`1.60×`** (`306.48 -> 191.40 s`) with identical accuracy at every checkpoint. Past $\tau = 64$, `n=16` still drifts upward (`9.30e-5 -> 1.77e-4`) with period-2 substep $\chi$ oscillations due to non-L-stability ($g(\infty) = -1$) under cumulative `cutoff = 1e-10` compression, whereas `Spectral` settles cleanly at `1.10e-4`.
4. **Endpoint ablation provenance & comparison against Zima et al. Fig. 1**: across $\tau \in [0.125, 512]$, `p=6 hw_auto` achieves `2×–11×` lower overlap error than Zima et al.'s digitized red Spectral markers and matches their `1.06e-4` terminal plateau and `χ ≈ 184 -> 107` envelope (while remaining `~2.7×` above Zima et al.'s `111 s` absolute runtime due to ITensor stage-layout/BLAS overheads). Full Phase 1/2 endpoint (`:quadrature` vs `:hw` vs `:hw_auto`), 256-point `eval_stage_mps` interior curves, and `rel_residual ~ 2.4e-4 * h` diagnostics are archived in [`reports/paper-L100-phase1-ablations-2026-12-04.md`](../reports/paper-L100-phase1-ablations-2026-12-04.md) §4–§5.

### 2.3 Standalone, Side-by-Side & Direct-Overlay Comparison Figures (Fig. 1)

#### Standalone Reproduction (`fig1_compare_N100`)

![Fig. 1 — Standalone QN Reproduction (L=100, tau_max=1024, t-log tau)](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_compare_N100.png)

#### Side-by-Side Comparison (`fig1_side_by_side_N100`)

![Side-by-Side: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_side_by_side_N100.png)

#### Direct Overlay: Zima et al. Fig. 1 (Solid) vs. Our QN Run (Dashed)

![Direct Overlay: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_paper_vs_repro_N100.png)

- Artifact paths: [`fig1_compare_N100.png`](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_compare_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_compare_N100.pdf), [`fig1_side_by_side_N100.png`](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_side_by_side_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_side_by_side_N100.pdf), [`fig1_paper_vs_repro_N100.png`](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_paper_vs_repro_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig1-final/fig1_paper_vs_repro_N100.pdf) (mirrored in [`test/fig/figures/`](../test/fig/figures/)).

### 2.4 Opt-In Radau IIA vs. Gauss–Legendre Same-Node Comparison (`18623170` on `th-cl-rome06n3`)

Executed sequentially on a single AMD EPYC 7352 node (`th-cl-rome06n3`, commit `dd0e376`, `ITE_STAGE=radau`, `ITE_SPECTRAL_DIAG=1`, reusing `refs_cache_v3_n16.jls`; archive [`cluster_results/paper-itensor-L100-P16-radau/`](../cluster_results/paper-itensor-L100-P16-radau/) and [`cluster_results/logs/zima-radau-18623170.out`](../cluster_results/logs/zima-radau-18623170.out)):

| Method ($L=100, P=16, \tau_{\max}=1024$) | Settings (`sw / kr / tol / ep`) | Same-Node Time | Peak / End $\chi_{\mathrm{stage}}$ ($\chi_{\mathrm{state}}$) | Peak Err | Err @ $\tau=1$ / $\tau=4$ | Err @ $\tau=16$ / $\tau=64$ | Final $E$ ($\tau=1024$) | Err @ $\tau=1024$ |
|---|---|---|---|---|---|---|---|---|
| **GL ($p=6$, `hw_auto`, anchor)** | `3+0 / 15 / 1e-6 / hw_auto` | `353.94 s` | `161` / `109` (`113` / `103`) | **`6.93e-4`** | **`4.29e-4`** / `6.93e-4` | `1.49e-4` / `2.71e-4` | `-44.127739831952` | **`1.098e-4`** |
| **Radau IIA ($p=4$, `sw=2`)** | `2+0 / 10 / 1e-6 / modal` | **`182.88 s`** | `151` / `109` (`114` / `103`) | `4.12e-3` | `4.12e-3` / `7.10e-4` | `2.00e-3` / `3.88e-4` | `-44.127739831704` | `1.100e-4` |
| **Radau IIA ($p=4$, `sw=3`)** | `3+0 / 15 / 1e-6 / modal` | `342.34 s` | `160` / `109` (`112` / `103`) | `3.83e-3` | `3.83e-3` / `5.49e-4` | **`1.30e-4`** / **`2.41e-4`** | `-44.127739832035` | **`1.098e-4`** |
| **Radau IIA ($p=5$, `sw=3`)** | `3+0 / 15 / 1e-6 / modal` | `339.45 s` | `161` / `109` (`113` / `103`) | `1.26e-3` | `1.26e-3` / **`4.46e-4`** | `1.51e-4` / `2.68e-4` | `-44.127739831919` | `1.099e-4` |
| **Radau IIA ($p=6$, `sw=3`)** | `3+0 / 15 / 1e-6 / modal` | `335.58 s` | `161` / `109` (`113` / `103`) | `1.25e-3` | `1.25e-3` / `6.13e-4` | `1.73e-4` / `2.72e-4` | `-44.127739831387` | `1.103e-4` |

**Key findings (`18623170`):**
1. **`GL (p=6, hw_auto)` remains the overall $L=100$ default**: `Radau (p=6, sw=3)` is only `1.05×` faster (`335.58 s` vs `353.94 s`) while incurring `1.81×` higher peak error (`1.25e-3` at $\tau=1$ vs `6.93e-4` at $\tau=4$). Unlike small systems ($L=12, 16$) where `c * stiff_scale > 100` stays inactive through the peak-entanglement panels, on $L=100$ ($\Lambda = 68.88$) `hw_auto` switches from `:hw` to `:modal` at Panel 9 ($\tau = 8$), capturing the full `max χ_state = 113` compression benefit without sacrificing early-panel accuracy.
2. **Why `:hw` beats pure `:modal` Radau on early high-decay panels (P01–P07)**: on Panel 1 ($h = 0.03125$, `rnr = 0.559`), `GL-p6-modal` and `Radau p=4,5,6` all share the exact same `8.23–8.34e-5` error (13× above `GL-p6-hw`'s `6.43e-6`) because $|\psi_b^{\mathrm{modal}}\rangle - |\psi_b^{\mathrm{HW}}\rangle = \pm(\sum_\mu (-1)^\mu |c_\mu\rangle - |\psi_a\rangle)$: `:modal` inherits the $\mathcal{O}(\sqrt{L\cdot\mathrm{cutoff}})/\mathrm{rnr}$ truncation defect in the dominant $|c_0\rangle$ mode, whereas even-$p$ `:hw` anchors directly to the uncorrupted $|\psi_a\rangle$ and skips $|c_0\rangle$. On Panels 5–6 (`rnr = 0.157, 0.191`), Radau's order $2p-1$ and strong L-damping cut `GL-p6-modal`'s peak error **`3.7×`** (`4.64e-3 -> 1.25e-3`), hitting the linear-solver floor `res / rnr ≈ 8e-4`, where `p=5` (`1.26e-3`) and `p=6` (`1.25e-3`) plateau together.
3. **Where Radau IIA wins**: (i) as a heuristic-free pure `:modal` scheme (`3.7×` below `GL-p6-modal` with zero `:hw` bond-dim bloat); (ii) in the stiff crossover window Panel 8 ($\tau=4$, where `GL-p6-hw-auto` still runs `:hw` with `χ_state = 42`), where all `sw=3` Radau arms cut `χ_state` by `17–21%` (`33–35`) and lower error (`4.46e-4` for `p=5` vs `6.93e-4`); and (iii) at `p=4`, where `Radau p=4 sw=2` (`182.88 s`, peak `4.12e-3`) beats `GL p=4 hw_auto` (`197.74 s`, peak `5.79e-3`, `8×–14×` better on Panels 8–9) and `Radau p=4 sw=3` outperforms all `p=5, 6` arms across Panels 9–12 (`1.30e-4` at $\tau=16$). Across Panels 12–16, `stage_rank` collapses naturally (`3 -> 2 -> 2 -> 1 -> 1`) across all arms, which also explains why `p=4, 5, 6` have nearly identical `sw=3` walltimes (`335–342 s`).

![Same-Node Radau IIA vs. Gauss-Legendre Comparison (L=100, P=16)](../cluster_results/paper-itensor-L100-P16-radau/fig1_radau_vs_gl_L100.png)

- Artifact paths: [`fig1_radau_vs_gl_L100.png`](../cluster_results/paper-itensor-L100-P16-radau/fig1_radau_vs_gl_L100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-radau/fig1_radau_vs_gl_L100.pdf).

---

## 3. Fig. 2 Reproduction: Explicit Heun Instability & Log-Grid TDVP Breakdown ($L=100, \tau_{\max}=1024, P=16$)

- **Status**: **Completed (Same-Node `v3` `H_s` Run on `th-cl-hua27` + Historical `v1` Baseline)**: `Explicit Heun n=2, 4, 8, 16` and `Log-Grid 2-Site TDVP n=2, 4, 8, 16` with distributed pre-shifted MPO `H_s` and evaluated against `refs_cache_v3_n16.jls`; CSVs in [`cluster_results/paper-itensor-L100-P16-fig12-samenode/`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/), consolidated plots in [`test/fig/figures/`](../test/fig/figures/).
- **SLURM Jobs & Logs**:
  - **Canonical `v3` Same-Node (`H_s`, `18131483` on `th-cl-hua27`)**: [`zima-bench-v3-18131483.out`](../cluster_results/logs/zima-bench-v3-18131483.out) (`Heun`: `353 s` total across all 4 arms; `Log-Grid TDVP` with `ITE_TDVP_LOG_STOP_ERR = 0.2`: `7941 s` total reaching `τ = 24, 40, 72, 136`).
  - *Historical `v1` unshifted `H` baseline (`refs_cache_n16.jls`)*: [`fig2-qn-heun-18026687.out`](../cluster_results/logs/fig2-qn-heun-18026687.out) & [`fig2-qn-tdvp-18030486.out`](../cluster_results/logs/fig2-qn-tdvp-18030486.out) (`cluster_results/paper-L100-P16-fig2/`, where unshifted `H` shifted TDVP breakdown earlier to `dt = 2.0`).

### 3.1 Top Panel — Explicit Heun Conditional Stability Limit ($\Delta\tau_{\text{crit}} = 2/\Lambda \approx 0.029037$)

With $P = 16, \tau_{\max} = 1024$, the initial panel width is $h_1 = 1024/2^{15} = 0.03125$, so all four arms begin strictly inside the stable region ($dt_1 \in \{0.0156, 0.0078, 0.0039, 0.0020\} < \Delta\tau_{\text{crit}}$) and cross $\Delta\tau_{\text{crit}}$ sequentially one panel apart:

| Arm | Initial $dt_1$ | Step-1 Error | Predicted Panel ($dt > 0.02904$) | Measured Crossing $\tau_{\text{crit}}$ | Blowup (`err > 0.99`) | Same-Node Walltime (`hua27`) |
|---|---|---|---|---|---|---|
| $n = 2$ | `0.0156` | `3.87e-3` | Panel 3 ($dt = 0.03125$) | **`0.09375`** | $\tau = 0.7500$ | `10.70 s` |
| $n = 4$ | `0.0078` | `4.25e-4` | Panel 4 ($dt = 0.03125$) | **`0.15625`** | $\tau = 0.8750$ | `21.38 s` |
| $n = 8$ | `0.0039` | `4.97e-5` | Panel 5 ($dt = 0.03125$) | **`0.28125`** | $\tau = 1.8750$ | `53.85 s` |
| $n = 16$ | `0.0020` | `6.00e-6` | Panel 6 ($dt = 0.03125$) | **`0.53125`** | $\tau = 13.0000$ | `266.91 s` |

### 3.2 Bottom Panel — Logarithmic-Grid 2-Site TDVP Stiffness Breakdown (`ITE_TDVP_LOG_STOP_ERR = 0.2`)

Every arm accurately tracks the MPS trajectory (`err = 5.7–7.1e-5` just before breakdown) through `dt = 4.0` when driven with the shifted MPO `H_s = H - E0 I`, then collapses abruptly at **`dt = 8.0`** ($\tau = 24, 40, 72, 136$). Physically, 2-site TDVP projector splitting integrates 1-site tensors backward in imaginary time via $\exp(+\frac{dt}{2} H_{\text{eff}}^{(1)})$ (Haegeman et al. 2016; Paeckel et al. 2019; Yang & White 2020): in the historical unshifted `H` run (`18030486`), the global $-E_0 = +44.13$ offset added huge positive/negative exponential gauge disparity ($\exp(+44.13 \cdot dt/2) \approx 1.5\times 10^{19}$ already at `dt = 2.0`), triggering premature failure at $\tau = 6, 10, 18, 34$; pre-shifting to `H_s` anchors the ground-state eigenvalue at `0` so stability depends only on the active local tangent-space bandwidth $\Lambda_{\text{eff}}$, shifting the cliff cleanly to `dt = 8.0` (`τ = 16, 32, 64, 128` last pre-breakdown step, closely aligning with Zima et al. Fig. 2):

| Arm | Last Pre-Breakdown Step ($dt = 4.0$, vs `v3` ref) | Breakdown Step ($dt = 8.0$, Halting Point) | Status at Breakdown |
|---|---|---|---|
| $n = 2$ | $\tau = 16.0$, $\chi = 61$, `err = 5.6974e-5`, `t = 322.63 s` | $\tau = 24.0$, $\chi = 200$, **`err = 9.9591e-1`**, `t = 409.06 s` | Stopped cleanly by `ITE_TDVP_LOG_STOP_ERR = 0.2` |
| $n = 4$ | $\tau = 32.0$, $\chi = 94$, `err = 6.8053e-5`, `t = 788.73 s` | $\tau = 40.0$, $\chi = 200$, **`err = 9.9950e-1`**, `t = 891.61 s` | Stopped cleanly by `ITE_TDVP_LOG_STOP_ERR = 0.2` |
| $n = 8$ | $\tau = 64.0$, $\chi = 111$, `err = 7.1102e-5`, `t = 1901.07 s` | $\tau = 72.0$, $\chi = 200$, **`err = 9.9647e-1`**, `t = 2015.30 s` | Stopped cleanly by `ITE_TDVP_LOG_STOP_ERR = 0.2` |
| $n = 16$ | $\tau = 128.0$, $\chi = 113$, `err = 6.8392e-5`, `t = 4510.23 s` | $\tau = 136.0$, $\chi = 200$, **`err = 9.9582e-1`**, `t = 4625.59 s` | Stopped cleanly by `ITE_TDVP_LOG_STOP_ERR = 0.2` |

### 3.3 Standalone, Side-by-Side & Direct-Overlay Comparison Figures (Fig. 2)

#### Standalone Reproduction (`fig2_compare_N100`)

![Fig. 2 — Standalone QN Reproduction (L=100, tau_max=1024, P=16)](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_compare_N100.png)

#### Side-by-Side Comparison (`fig2_side_by_side_N100`)

![Side-by-Side: Zima et al. Fig. 2 vs QN Reproduction (L=100, P=16)](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_side_by_side_N100.png)

#### Direct Overlay: Zima et al. Fig. 2 (Solid) vs. Our QN Run (Dashed)

![Direct Overlay: Zima et al. Fig. 2 vs QN Reproduction (L=100, P=16)](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_paper_vs_repro_N100.png)

- Artifact paths: [`fig2_compare_N100.png`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_compare_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_compare_N100.pdf), [`fig2_side_by_side_N100.png`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_side_by_side_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_side_by_side_N100.pdf), [`fig2_paper_vs_repro_N100.png`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_paper_vs_repro_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig2_paper_vs_repro_N100.pdf) (mirrored in [`test/fig/figures/`](../test/fig/figures/)).
- **Direct-overlay comparison notes**:
  - **Top panel (`Explicit Heun`)**: Sequential threshold crossings ($\tau_{\text{crit}} \approx 0.094, 0.156, 0.281, 0.531$), pre-collapse geometric scallops, and exact panel-by-panel divergence times align cleanly with Zima et al. Fig. 2. (The paper's threshold arrows appear shifted by $\sim 10\%$ earlier—likely plotting the panel midpoint or exact $\tau_j$ rather than $\tau + dt$.)
  - **Bottom panel (`Log-Grid TDVP`)**: Both the inverted early-$n$ curve ordering ($n=16 > n=8 > n=4 > n=2$ over $\tau \in [0.1, 10]$ due to cumulative 2-site/1-site projector truncation at `cutoff = 1e-10`), the $10^{-5}\text{–}10^{-3}$ error magnitude, and the $2\times$ geometric halting cascade (`τ = 16, 32, 64, 128` at `dt = 4.0`, breaking at `dt = 8.0` vs paper's `~10, 20, 40, 80`) closely match Zima et al. Fig. 2.

---

## 4. Run Scripts and Cluster Reproducibility

- Execution Driver: [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl)
- Plotting Script: [`test/fig/plot_compare.py`](../test/fig/plot_compare.py)
- HPC Submission Scripts: [`hpc/paper.sbatch`](../hpc/paper.sbatch) (`TAU_MAX=1024`, `P=16`, `ITE_CONSERVE_QNS=1`, `ITE_THREADED_BLOCKSPARSE=0`, `ITE_BLAS_THREADS=1`, `ITE_TDVP_LOG_STOP_ERR=0.2`) and [`hpc/paper_samenode.sbatch`](../hpc/paper_samenode.sbatch) (same-node `ref` / `fig1` / `radau` / `bench` pipeline)
- Historical Archives: [`reports/paper-L100-dense-postmortem-2026-11-16.md`](../reports/paper-L100-dense-postmortem-2026-11-16.md) (dense `v0`) and [`reports/paper-L100-phase1-ablations-2026-12-04.md`](../reports/paper-L100-phase1-ablations-2026-12-04.md) (`v1`/`v2`/diagnostics)
- Canonical submission and local plotting commands:
  ```bash
  # 1. Build independent v3 reference cache + full Fig. 1 & Fig. 2 same-node run
  JREF=$(ITE_STAGE=ref sbatch --parsable --job-name=zima-ref-v3 hpc/paper_samenode.sbatch)
  ITE_STAGE=bench sbatch --dependency=afterok:$JREF --job-name=zima-bench-v3 hpc/paper_samenode.sbatch

  # 2. Final same-node Fig. 1 run (7 arms incl. p6-hw-auto / p4-hw-auto, reusing refs_cache_v3_n16.jls)
  export OUT="$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig1-final"
  mkdir -p "$OUT"
  ln -sf "$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig12-samenode/refs_cache_v3_n16.jls" \
         "$OUT/refs_cache_v3_n16.jls"
  ITE_STAGE=fig1 sbatch --export=ALL --time=03:00:00 --job-name=zima-fig1-final \
    -o logs/zima-fig1-final-%j.out hpc/paper_samenode.sbatch

  # 3. Same-node Radau IIA vs Gauss-Legendre L=100 comparison (5 arms, reusing refs_cache_v3_n16.jls)
  OUT="$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-radau"
  mkdir -p "$OUT"
  ln -sf "$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig1-final/refs_cache_v3_n16.jls" "$OUT/"
  ITE_STAGE=radau OUT="$OUT" sbatch --time=03:00:00 --job-name=zima-radau hpc/paper_samenode.sbatch

  # 4. Local plotting (canonical Fig. 1, Fig. 2, Phase 2 diagnostic, and Radau IIA comparison)
  uv run python test/fig/plot_compare.py cluster_results/paper-itensor-L100-P16-fig1-final 100 1024
  uv run python test/fig/plot_compare.py cluster_results/paper-itensor-L100-P16-fig12-samenode 100 1024
  uv run python test/fig/plot_compare.py cluster_results/paper-itensor-L100-P16-spectral-diag-p2 100 1024
  uv run python test/fig/plot_compare.py cluster_results/paper-itensor-L100-P16-radau 100 1024
  ```
