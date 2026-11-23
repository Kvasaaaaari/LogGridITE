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
| DMRG Ground-State Energy | $E_0$ | `-44.127739892938` ($\chi_{\text{gs}} = 182$ at `cutoff_ref = 1e-12`, `maxdim_ref = 300`; `120.64 s` on `th-cl-rome01n3`, `150.08–155.60 s` on `th-cl-hua27`; earlier `cutoff_ref = 1e-11` gave `-44.127739889959`, $\chi_{\text{gs}} = 141$) |
| Exact Ferromagnetic Energy | $E_{\max} = (L-1)/4$ | `+24.750000000000` |
| Full Spectral Width | $\Lambda = E_{\max} - E_0$ | `68.877739892938` |
| Explicit Stability Threshold | $\Delta\tau_{\text{crit}} = 2 / \Lambda$ | **`0.029036957413`** |
| Execution Profile | Threading, BLAS & Runtime | Sequential $U(1)$ block-sparse (`threads = 1`, `BLAS = 1`, `threaded_blocksparse = false`); LMU `kng` `Julia 1.13.1` (`Manifest.toml` locked on `1.13.2` locally); canonical `v3` same-node campaign (`18131482` `th-cl-rome01n3` AMD EPYC 7352 `Elapsed 03:46:14`, `MaxRSS 2.10 GiB`; `18131483` `th-cl-hua27` Intel Xeon E5-2680 v4 `Elapsed 03:59:37`, `TotalCPU 04:00:40`, `MaxRSS 2.50 GiB`; commit `6f0b4c52`, `dirty = 13`) |

---

## 2. Fig. 1 Reproduction: High-Accuracy Convergence on Logarithmic Grids ($L=100, \tau_{\max}=1024, P=16$)

- **Status**: **Completed (Canonical Same-Node `v3` Campaign + Historical `v1`/`v2` Ablations)**. Same-node Fig. 1 + Fig. 2 CSVs and manifests live in [`cluster_results/paper-itensor-L100-P16-fig12-samenode/`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/), consolidated plots in [`test/fig/figures/`](../test/fig/figures/), and prior `v1`/`v2` ablation runs in [`cluster_results/paper-L100-P16-fig1-notdvp/`](../cluster_results/paper-L100-P16-fig1-notdvp/).
- **SLURM Jobs & Logs**:
  - **2026-11-22/23 (`v3` Independent Reference & Fair Same-Node Run)**: [`zima-ref-v3-18131482.out`](../cluster_results/logs/zima-ref-v3-18131482.out) (`th-cl-rome01n3`, builds `refs_cache_v3_n16.jls` in `13191.69 s` / `3.66 h`) and [`zima-bench-v3-18131483.out`](../cluster_results/logs/zima-bench-v3-18131483.out) (`th-cl-hua27`, sequential execution of all Fig. 1 + Fig. 2 arms on one physical CPU node in `03:59:37`).
  - **2026-11-20 (`v2` Shifted-MPO `Trapezoid` & `p=6` `refs_cache_v2_n4.jls` Ablations)**: [`fig1-spec-tol6-v2-18090798.out`](../cluster_results/logs/fig1-spec-tol6-v2-18090798.out), [`fig1-trap-sh48-18090799.out`](../cluster_results/logs/fig1-trap-sh48-18090799.out), [`fig1-trap-sh16-18090800.out`](../cluster_results/logs/fig1-trap-sh16-18090800.out), [`fig1-trap-unsh16-18090801.out`](../cluster_results/logs/fig1-trap-unsh16-18090801.out), [`fig1-spec-hyb-v2-18090802.out`](../cluster_results/logs/fig1-spec-hyb-v2-18090802.out).
  - **2026-11-17 (`v1` Baseline)**: [`fig1-qn-base-18026685.out`](../cluster_results/logs/fig1-qn-base-18026685.out) and [`fig1-qn-trap-18026686.out`](../cluster_results/logs/fig1-qn-trap-18026686.out).
- **MPS Reference (`refs_cache_v3_n16.jls`)**: Constructed on pre-shifted `H_s` at `n_ref = 16`, `cutoff_ref = 1e-12`, `maxdim_ref = 300`. Across Panels 1–10 (`dτ <= 0.5`, $\tau \in [0, 16]$, 160 checkpoints), `advance_ref_interval` uses **independent 2-site `ITensorMPS.tdvp`** (`dt <= 0.025` for `dτ <= 0.05`, `dt <= 0.1` otherwise), completely decoupling the early-to-mid reference from `Spectral`; across Panels 11–16 ($\tau \in (16, 1024]$), it uses `p = 6` `Spectral` (`H_s`, `spectral_width = Λ`, `gmres_tol = 1e-9`). Terminal cross-check against `ITensorMPS.dmrg` $|\psi_{\text{gs}}\rangle$ ($\tau = 1024$): `χ_ref = 170`, `ΔE = 3.12e-10`, **`err_gs = 6.51e-06`**. *(Historical caveat notes for `v1` `refs_cache_n4.jls` and `v2` `refs_cache_v2_n4.jls` are preserved in §2.5.)*

### 2.1 Same-Node Solver Settings and Canonical Fig. 1 Summary (`18131483` on `th-cl-hua27`)

All canonical Fig. 1 arms ran sequentially inside one SLURM allocation on **`th-cl-hua27`** (`Intel Xeon E5-2680 v4`, sequential QN `threads = 1, BLAS = 1`, `maxdim = 200`, `cutoff = 1e-10`, distributed pre-shifted MPO `H_s = heisenberg_mpo(sites; shift = E0)`, `shift = 0.0`, `spectral_width = Λ`, matched local GMRES tolerance `gmres_tol = 1e-6`, `normalize_state = true`; DMRG warmup consistency `150.08–155.60 s`):

| Method / Arm | Config (`sw(2s+1s) / kr / tol / endpoint`) | Same-Node CPU Time (`th-cl-hua27`) | $\chi_{\max}$ (peak / final) | $\tau = 16$ / $64$ Error | Final $E(\tau=1024)$ | Final Err (vs `v3` ref / DMRG $\psi_{\text{gs}}$) |
|---|---|---|---|---|---|---|
| **Trapezoid ($n=4$, $H_s$)** | `2+0 / 10 / 1e-6` | `459.99 s` | `108` / `102` | `1.49e-3` / `9.15e-4` | `-44.127739698493` | `1.730e-4` / `1.73e-4` |
| **Trapezoid ($n=4$, $H_s$, `sw=1` App. B)** | `1+0 / 10 / 1e-6` | **`307.24 s`** | `108` / `102` | `1.49e-3` / `9.14e-4` | `-44.127739696066` | `1.733e-4` / `1.73e-4` |
| **Trapezoid ($n=8$, $H_s$)** | `2+0 / 10 / 1e-6` | `811.76 s` | `109` / `102` | `3.48e-4` / `2.23e-4` | `-44.127739682445` | `1.778e-4` / `1.78e-4` |
| **Trapezoid ($n=16$, $H_s$)** | `2+0 / 10 / 1e-6` | `1444.12 s` | `111` / `100` | **`1.99e-4`** / **`9.30e-5`** | `-44.127739686638` | `1.766e-4` / `1.77e-4` |
| **Spectral ($p=6$, `modal-tol6-v2`, $H_s$)** | `3+0 / 15 / 1e-6 / modal` | `521.77 s` | `161` / `109` (`χ_state=103`) | **`2.00e-4`** / `2.73e-4` | `-44.127739831952` | **`1.098e-4`** / **`1.10e-4`** |
| **Spectral ($p=6$, `modal-hyb-v2`, $H_s$)** | `2+1 / 15 / 1e-4→1e-6 / modal` | `423.95 s` | `200` / `109` (`χ_state=103`) | `1.45e-3` / `4.71e-4` | `-44.127739832178` | `1.135e-4` / `1.14e-4` |
| **Spectral ($p=4$, `fast-v2`, $H_s$)** | `2+0 / 10 / 1e-6 / auto` | **`269.20 s`** | `165` / `109` (`χ_state=103`) | `1.85e-3` / `6.91e-4` | `-44.127739831776` | **`1.099e-4`** / **`1.10e-4`** |
| **Uniform TDVP ($\Delta\tau=0.1$)** | `—` | $>25\text{ h}$ (**SKIPPED**) | — | — | — | — |

### 2.2 Key Scientific Observations (`v3` Fair Same-Node Verification)

1. **Fair Same-Node Walltime Ordering & `nsweeps = 1` Appendix B Confirmation**:
   - Eliminating heterogeneous node clock differences and unmatched tolerances restores clean monotonic walltime ordering: `Spectral fast-v2 (p=4)` **`269.20 s`** `< Trapezoid sh-sw1 (n=4, nsweeps=1)` **`307.24 s`** `< Spectral modal-hyb-v2 (p=6)` `423.95 s` `< Trapezoid sh (n=4, nsweeps=2)` `459.99 s` `< Spectral modal-tol6-v2 (p=6)` `521.77 s` `< Trapezoid sh (n=8)` `811.76 s` `< Trapezoid sh (n=16)` `1444.12 s`.
   - `Trapezoid (n=4, sw=1, tol=1e-6)` cuts CPU time by **`1.50×`** (`459.99 s -> 307.24 s`) with identical accuracy to `nsweeps = 2` at every checkpoint (`1.49e-3`, `9.14e-4`, `1.73e-4`), directly validating Zima et al. Appendix B's single-sweep recipe.
   - At matched `tol = 1e-6` on the exact same node, **`Spectral modal-tol6-v2` (`521.77 s`) matches `Trapezoid n=16` (`1444.12 s`) accuracy at $\tau = 16$ (`2.00e-4` vs `1.99e-4`) in `2.77×` less time** (`1.56×` faster than `n=8` `811.76 s`), and `fast-v2` (`269.20 s`) runs **`5.36×`** faster than `n=16` (`1.71×` faster than `n=4 sw=2`, `1.14×` faster than `n=4 sw=1`) with `1.85e-3 .. 1.10e-4` error past $\tau = 16$. Meanwhile, `Spectral`'s relative speedup vs `Trapezoid n=4` (`~1.5×–1.7×` matched, vs `~22×` in Zima et al. Fig. 1) pinpoints an algorithmic implementation gap (the paper likely decodes stages or uses stricter single-sweep/BLAS-MKL paths; see [docs/spectral.md](spectral.md) §7).
2. **Independent `TDVP` Reference Confirms `modal-tol6-v2` Precision and Refutes `modal-hyb-v2` Parity**:
   - Evaluated against the independent 2-site TDVP segment of `refs_cache_v3_n16.jls` at $\tau = 16$ (`100%` TDVP ref), `modal-tol6-v2` achieves **`2.00e-4`** (virtually identical to `2.15e-4` vs `v2`), whereas `modal-hyb-v2` drops **`7.3×` worse (`1.45e-3`)** and hits `peak χ_stage = 200` on panel 8/9 ($\tau = 4..8$) — confirming `modal-tol6-v2` as the canonical `p=6` Spectral profile.
3. **Shifted-MPO `Trapezoid`: Monotonic $\mathcal{O}(n^{-2})$ Decay Through $\tau = 64$ vs. Late-Time Compression Drift**:
   - At $\tau = 64$, `Trapezoid H_s` displays clean $\mathcal{O}(n^{-2})$ separation (`9.15e-4 -> 2.23e-4 -> 9.30e-5`). Past $\tau = 64$, even with `spectral_width = Λ` preventing `:auto` reversion to `copy(b)`, `sh n=16` drifts monotonically upward (`9.30e-5` at $\tau=64 \to 1.08e-4 \to 1.49e-4 \to$ **`1.77e-4`** at $\tau=1024$), warms slightly past $\tau=216$ (`ΔE = 2.06e-7`), and retains the **period-2 substep oscillation** in $\chi$ on $\tau \in [544, 1024]$ (`105, 104, 105, 103, ..., 104, 100`). Keeping `copy(ψ)` (`spectral_width = Λ`) leaves the terminal amplitude unchanged, proving the drift and period-2 beat stem structurally from non-L-stability ($g(\infty) = -1$) coupled with cumulative `cutoff = 1e-10` Schmidt-tail trimming (`182 -> 109 -> 100`). Meanwhile `Spectral p=6` preserves `χ_state = 103` and finishes at **`1.10e-4`** against both `refs_cache_v3` and `ψ_gs` (`ΔE = 6.10e-8`).

### 2.3 Standalone, Side-by-Side & Direct-Overlay Comparison Figures (Fig. 1)

#### Standalone Reproduction (`fig1_compare_N100`)

![Fig. 1 — Standalone QN Reproduction (L=100, tau_max=1024, t-log tau)](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_compare_N100.png)

#### Side-by-Side Comparison (`fig1_side_by_side_N100`)

![Side-by-Side: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_side_by_side_N100.png)

#### Direct Overlay: Zima et al. Fig. 1 (Solid) vs. Our QN Run (Dashed)

![Direct Overlay: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_paper_vs_repro_N100.png)

- Artifact paths: [`fig1_compare_N100.png`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_compare_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_compare_N100.pdf), [`fig1_side_by_side_N100.png`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_side_by_side_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_side_by_side_N100.pdf), [`fig1_paper_vs_repro_N100.png`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_paper_vs_repro_N100.png) / [`.pdf`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/fig1_paper_vs_repro_N100.pdf) (mirrored in [`test/fig/figures/`](../test/fig/figures/)).
- **Direct-overlay comparison notes**:
  - In **CPU time** (top panel and zoom inset), running all curves on `th-cl-hua27` produces clean, non-crossing curves scaling strictly as `O(log τ)`: `Trapezoid (sh)` separates cleanly across `n = 4, 8, 16` (`460 -> 812 -> 1444 s`), while `Spectral (modal-hyb / modal-tol6)` (`424 / 522 s`) tracks tightly below `Trapezoid n=8, 16` (note the 4:1 aspect ratio difference vs the paper's `n=4` curve reflecting matched `tol = 1e-6` + BLAS/solver overhead on Intel E5-2680 v4).
  - In **overlap error** and **upper $\chi_{\max}$ inset**, shifted `QN Trapezoid` ($n=4, 8, 16$) and `Spectral p=6` (`modal-tol6-v2`) overlay Zima et al.'s solid markers across $\tau \in [0.1, 1024]$ against the independent `v3` reference (`refs_cache_v3_n16.jls`, `err_gs = 6.51e-6`).

### 2.4 Follow-Up: Two-Round Spectral Stiffness & Solver-Tolerance Ablation (2026-11-18 / 2026-11-20 — Completed)

- **Status**: **Completed** across two SLURM rounds sharing `refs_cache_n4.jls` (theoretical stiffness and multi-MPS analysis lives in [`ref/mps_solvers_and_stiffness.md`](../ref/mps_solvers_and_stiffness.md)):
  - **Round 1 (Stiffness & Formulations, 2026-11-18)**: [`fig1-spec-init-18043159.out`](../cluster_results/logs/fig1-spec-init-18043159.out), [`fig1-spec-modal-18043160.out`](../cluster_results/logs/fig1-spec-modal-18043160.out), [`fig1-spec-fast-18043161.out`](../cluster_results/logs/fig1-spec-fast-18043161.out), [`fig1-spec-schur-18043162.out`](../cluster_results/logs/fig1-spec-schur-18043162.out).
  - **Round 2 (GMRES Tolerance, Hybrid Sweeps & Threshold v2, 2026-11-20)**: [`fig1-spec-tol6-18087299.out`](../cluster_results/logs/fig1-spec-tol6-18087299.out), [`fig1-spec-hyb-18087301.out`](../cluster_results/logs/fig1-spec-hyb-18087301.out), [`fig1-spec-fast2-18087302.out`](../cluster_results/logs/fig1-spec-fast2-18087302.out).
- **Implemented Extensions ([`src/spectral.jl`](../src/spectral.jl), [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl), [`hpc/paper.sbatch`](../hpc/paper.sbatch))**:
  1. `init_guess` (`:auto` / `:euler` / `:rhs` / `:damped`): `:auto` retains Legendre–Euler for $c|s| \le 1$, switches to uncontaminated `copy(rhs)` (`e_1 ⊗ |ψ_a⟩`) when $c|s| > 1$ and $\chi > 1$, and uses damped Euler ($c_{\text{eff}} = c / (1 + c|s|)$) when $c|s| > 1$ on rank-1 initial product states.
  2. `endpoint` (`:quadrature` / `:modal` / `:auto`): `:modal` directly evaluates $|\psi_b\rangle = \sum_{\mu=0}^{p-1} P_\mu(+1)|c_\mu\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ (`_modal_endpoint`) without applying $\hat H$ or scaling `maxdim`-truncated $|c_0\rangle$ errors by $\mathcal{O}(h\Lambda)$; mathematically, this changes the scalar transfer function from Padé $(p,p)$ to $R_p^{\mathrm{modal}}(z) = \mathbf{1}^T(I_p + \tfrac{z}{2}\tilde S)^{-1}\mathbf{e}_1 = O(1/z) \to 0$, adding **implicit L-damping** at the price of classical **order reduction** ($2p \to p - 1$; see [`docs/spectral.md`](spectral.md) §4.1). After inspecting the `fast` $\tau=2.0$ crossover, `_use_modal_endpoint` in `:auto` mode sets `:modal` when `(p >= 6 && c*stiff_scale > 1)`, `chi_stage >= maxdim`, or `c*stiff_scale > 100` (guarded to require $p \ge 2$).
  3. `solver` (`:coupled` / `:schur`): `:schur` applies the orthogonal Real Schur decomposition $\tilde S = Z T Z^T$ ($\operatorname{cond}_2(Z) = 1$) to back-substitute `1×1` / `2×2` real diagonal blocks sequentially.
  4. `gmres_tol`, `tol_sweep1`, `nsweeps_1site` (`_solve_stage_system`, [`src/spectral.jl#L406-L445`](../src/spectral.jl#L406-L445)): relaxes local KrylovKit GMRES tolerance from the `1e-12` default to `gmres_tol = 1e-6`, and adds hybrid two-phase sweeping (`nsweeps` 2-site DMRG sweeps—optionally starting sweep 1 at relaxed `tol_sweep1 = 1e-4` while bond dimension is still growing—followed by `nsweeps_1site` 1-site DMRG polishing sweeps at `gmres_tol`, avoiding SVD bond-expansion overhead on late sweeps).

- **Measured $L = 100$ Cluster Results** (`maxdim = 200, cutoff = 1e-10`, sequential QN, evaluated vs `refs_cache_n4.jls` [`v1`]; DMRG-normalized ratios use each job's DMRG warmup):

| `ITE_SPECTRAL_TAG` | SLURM / Node (DMRG) | `p` | Config (`solver / init / endpoint / sw(2s+1s) / kr / tol`) | Walltime (`t / t_dmrg`) | Peak $\chi_{\text{stage}}$ ($\chi_{\text{state}}$) | $\tau \in [4, 128]$ Peak Err | Overall Peak Err | Final Err ($\tau=1024$) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Baseline `p=4` | `18026685` / `lx022` (`84.5s`) | `4` | `coupled / euler / quad / 3+0 / 15 / 1e-12` | `640.57 s` (`7.58×`) | `200` (`—`) | `2.16e-2` ($\tau=16$) | `2.16e-2` | `1.30e-4` | Baseline |
| Baseline `p=6` | `18026685` / `lx022` (`84.5s`) | `6` | `coupled / euler / quad / 3+0 / 15 / 1e-12` | `569.21 s` (`6.74×`) | `200` (`—`) | `1.48e-2` ($\tau=32$) | `1.48e-2` | `1.32e-4` | Baseline |
| **`init`** (R1) | `18043159` / `rome07n4` (`83.2s`) | `4` | `coupled / auto / quad / 3+0 / 15 / 1e-12` | `530.45 s` (`6.37×`) | `200` (`110`) | `1.83e-2` ($\tau=32$) | `1.83e-2` | `1.13e-4` | Stiff `init` cuts $\tau=4..8$ error (`4.9–5.3e-3`), `:quad` still amplifies at $\tau=32$ |
| **`modal`** (R1) | `18043160` / `rome07n4` (`84.1s`) | `6` | `coupled / auto / modal / 3+0 / 15 / 1e-12` | `437.95 s` (`5.21×`) | `161` (`113`) | `3.41e-3` ($\tau=32$) | **`4.57e-3`** ($\tau=1$) | **`1.01e-4`** | Eliminates `maxdim=200` saturation via L-damped `:modal` |
| **`fast`** (R1) | `18043161` / `rome08n4` (`80.7s`) | `4` | `coupled / auto / auto(c\|s\|>15) / 2+0 / 10 / 1e-12` | `218.72 s` (`2.71×`) | `200` (`185`) | `1.21e-2` ($\tau=4$), `1.8–4.8e-3` ($\tau \ge 8$) | `3.14e-2` ($\tau=2$) | **`1.01e-4`** | Early $\tau=2$ `:modal` switch spike motivated `:auto` `v2` |
| **`schur`** (R1) | `18043162` / `rome07n1` (`79.1s`) | `4` | `schur / auto / modal / 2+0 / 10 / 1e-12` | `558.52 s` (`7.06×`) | `200` (`200`) | `1.57e-2` ($\tau=4$), `2.5–5.9e-3` ($\tau \ge 8$) | `6.80e-2` ($\tau=1$) | **`1.01e-4`** | **Falsified**: off-diagonal $-c T_{12}\hat H_s|y_2\rangle$ RHS cancellation inflates `χ` and early error |
| **`modal-tol6`** (R2) | `18087299` / `rome08n4` (`80.4s`) | `6` | `coupled / auto / modal / 3+0 / 15 / 1e-6` | `309.27 s` (`3.85×`) | `161` (`113`) | `3.41e-3` ($\tau=32$) | `4.58e-3` ($\tau=1$) | **`1.01e-4`** | **Preferred accuracy/speed profile**: `1.35×` faster normalized vs R1 `modal`, identical accuracy; stays `5.2–6.9×` more accurate than `modal-hyb` on `v2` ref (§2.5) |
| **`modal-hyb`** (R2) | `18087301` / `rome08n4` (`80.6s`) | `6` | `coupled / auto / modal / 2+1 / 15 / 1e-4→1e-6` | `220.96 s` (`2.74×`) | **`145`** (`115`) | **`2.79e-3`** *(v1)* (`1.27e-3` in v2) | `6.76e-3` ($\tau=1$) | `1.05e-4` | **Superseded (`modal-tol6` preferred)**: R2 apparent win came from error cancellation with `v1` ref; `5.2×–6.9×` worse at $\tau=16, 32$ on `v2` ref |
| **`fast-v2`** (R2) | `18087302` / `rome08n4` (`80.4s`) | `4` | `coupled / auto / auto(c\|s\|>100) / 2+0 / 10 / 1e-6` | **`181.11 s`** (`2.25×`) | `200` (`189`) | `1.53e-2` ($\tau=4$), `1.8–4.0e-3` ($\tau \ge 8$) | `1.53e-2` ($\tau=4$) | **`1.01e-4`** | **Speed profile** (`3.36×` normalized vs Base `p=4`; still awaits `v3` ref check) |

![Spectral Stiffness and Solver Ablation at L=100](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_spectral_ablation_L100.png)

- **Selected Panel-by-Panel Ablation Trajectory ($\tau$, Cumulative CPU Time, $\chi_{\text{stage}}$, Overlap Error)**:

| $\tau$ | Baseline $p=4$ (`t` / $\chi$ / `err`) | R1 `modal` $p=6$ (`t` / $\chi$ / `err`) | **R2 `modal-tol6` $p=6$** (`t` / $\chi$ / `err`) | **R2 `modal-hyb` $p=6$** (`t` / $\chi$ / `err`) | R1 `fast` $p=4$ (`t` / $\chi$ / `err`) | **R2 `fast-v2` $p=4$** (`t` / $\chi$ / `err`) |
|---|---|---|---|---|---|---|
| `0.25` | `24.8s` / `12` / `6.93e-4` | `24.2s` / `14` / `4.37e-4` | `8.7s` / `14` / `4.47e-4` | `6.0s` / `13` / `1.07e-3` | `14.5s` / `12` / `6.95e-4` | `6.7s` / `12` / `6.97e-4` |
| `1.0` | `54.6s` / `31` / `4.29e-3` | `52.9s` / `31` / `4.57e-3` | `19.7s` / `31` / `4.58e-3` | `12.4s` / `27` / `6.76e-3` | `26.8s` / `30` / `4.29e-3` | `14.7s` / `30` / `4.27e-3` |
| `2.0` | `77.6s` / `64` / `5.16e-3` | `75.8s` / `46` / `2.15e-3` | `33.8s` / `45` / `2.16e-3` | `25.3s` / `67` / `5.28e-3` | `39.2s` / `49` / `3.14e-2` *(early sw)* | `22.7s` / `49` / `5.44e-3` |
| `4.0` | `114.5s` / `200` / `1.17e-2` | `105.2s` / `86` / **`1.12e-3`** | `58.1s` / `95` / **`1.12e-3`** | `47.5s` / `123` / `2.77e-3` | `51.4s` / `118` / `1.21e-2` | `34.5s` / `139` / `1.53e-2` |
| `8.0` | `207.4s` / `200` / `2.01e-2` | `142.8s` / `103` / `1.63e-3` | `93.4s` / `97` / `1.63e-3` | `78.1s` / `141` / **`1.25e-3`** | `77.1s` / `200` / `4.79e-3` | `59.5s` / `200` / `3.96e-3` |
| `16.0` | `311.5s` / `200` / `2.16e-2` | `181.7s` / `134` / `2.67e-3` | `125.1s` / `134` / `2.67e-3` | `108.1s` / `136` / **`2.08e-3`** | `113.7s` / `200` / `2.66e-3` | `84.7s` / `148` / `2.52e-3` |
| `32.0` | `412.0s` / `200` / `1.64e-2` | `227.7s` / `161` / `3.41e-3` | `162.6s` / `161` / `3.41e-3` | `131.2s` / **`145`** / **`2.79e-3`** | `137.3s` / `168` / `2.71e-3` | `103.6s` / `151` / `2.59e-3` |
| `64.0` | `475.1s` / `200` / `1.37e-2` | `273.3s` / `153` / `1.82e-3` | `200.1s` / `153` / `1.82e-3` | `155.1s` / **`144`** / **`1.66e-3`** | `155.4s` / `145` / `1.79e-3` | `120.8s` / `145` / `1.76e-3` |

- **Small-Chain Saturation & Solver-Tolerance Pre-Validation ($L = 10, 16$, $\tau_{\max} = 1024$)**:

| System & Cap | Variant (`p`, `sw/kr`, `tol`) | Peak Err | Final Err | Time | Key Observation |
|---|---|---|---|---|---|
| $L=10, \text{maxdim}=16$ | Baseline `quad` (`p=4, 3/15, 1e-12`) | `1.36e-2` | `1.80e-5` | `4.72 s` | `max_chi=16` saturation reproduces `L=100` hump |
| $L=10, \text{maxdim}=16$ | `auto + modal` (`p=4, 3/15, 1e-12`) | `9.53e-4` | `1.77e-5` | `4.08 s` | **14×** lower transient hump under saturation |
| $L=10, \text{maxdim}=16$ | `auto + modal` (`p=6, 3/15, 1e-12`) | `5.63e-4` | `1.77e-5` | `4.14 s` | **24×** lower hump vs baseline `p=6` (`1.33e-2`) |
| $L=10, \text{maxdim}=16$ | `fast_modal` (`p=6, 2/10, 1e-12`) | `5.66e-4` | `1.77e-5` | `2.34 s` | `2/10` preserves full accuracy in half the time |
| $L=16, \text{maxdim}=36$ | Baseline `quad` (`p=6, 3/15, 1e-12`) | `8.20e-4` | `2.69e-5` | `10.74 s` | Peak occurs at $\tau=16$ (`8.20e-4`) |
| $L=16, \text{maxdim}=36$ | `auto + modal` (`p=6, 3/15, 1e-12`) | **`1.01e-4`** | `2.63e-5` | `10.17 s` | **8.1×** reduction in peak error ($\tau=16$: `6.76e-5`) |
| $L=16, \text{maxdim}=36$ | `auto + modal` (`p=4, 3/15, 1e-12`) | `1.26e-3` | `2.59e-5` | `10.23 s` | Order-$p$ modal discretization gap visible at $p=4$ vs $p=6$ |
| $L=16, \text{maxdim}=48$ | R2 `auto + modal` (`p=6, 3+0/15, 1e-6`) | `—` | `9.90e-5` | `5.04 s` | Local GMRES `tol=1e-6` benchmark baseline before 1-site mix |
| $L=16, \text{maxdim}=48$ | R2 hybrid `2×2s + 1×1s` (`p=6, 15, [1e-4,1e-6,1e-6]`) | `—` | `1.71e-4` | `3.14 s` | **1.61×** faster vs `3+0` while preserving `~1e-4` accuracy |
| $L=16, \text{maxdim}=48$ | R2 hybrid `1×2s + 2×1s` (`p=6, 15`) | `—` | `1.96e-2` | `3.54 s` | Insufficient 2-site sweeps trap bond structure (`p=6` needs $\ge 2$ two-site sweeps) |

- **Key Conclusions & Adopted Profiles**:
  1. **Endpoint quadrature error amplification + absence of L-damping drove the baseline $\tau \in [4, 128]$ hump**: switching `p = 6` to `:modal` evaluation (`R1 modal`) eliminates `χ_stage = 200` saturation (`peak = 161`) via $O(1/z)$ implicit L-damping (`R_p^modal(z) -> 0`) while avoiding `apply(H, c0)` amplification (`1.01e-4` final, `437.95 s` on `rome07n4` / `5.21×` DMRG), at the trade-off of classical order reduction ($2p \to p - 1$; $\tau = 1.0$ error stays `4.57–4.64e-3`).
  2. **Eliminating KrylovKit GMRES over-solving (`gmres_tol = 1e-6`) yields ~`1.35×` normalized speedup (`1.42×` raw vs `rome07n4`)**: `modal-tol6` (`18087299`) finishes in `309.27 s` (`3.85×` DMRG vs `5.21×` for `tol = 1e-12`) while matching `tol = 1e-12` to 3–4 digits at every checkpoint (`peak χ_stage = 161`, `1.01e-4` final).
  3. **Withdrawing the `modal-hyb` "Balanced winner" label in favor of `modal-tol6`**: although `modal-hyb` (`220.96 s` on `rome08n4` / `2.74×` DMRG, `328.19 s` on `1024us05` / `2.93×` DMRG, `peak χ_stage = 145`) looked strongest on the biased `v1` reference, the `v2` evaluation (§2.5) shows **`modal-hyb-v2` is `5.2×–6.9×` worse than `modal-tol6-v2` at $\tau = 16, 32$** (`1.11e-3, 1.27e-3` vs `2.15e-4, 1.84e-4`). `modal-tol6` is therefore the preferred `Spectral p = 6` profile (`1×2s + 2×1s` fails at `1.96e-2` on $L=16$, confirming $\ge 2$ two-site sweeps are necessary).
  4. **Updated `:auto` threshold + `tol=1e-6` (`fast-v2`, `18087302`) reaches `181.11 s` (`2.25×` DMRG; `3.36×` normalized vs Base `p=4`)**: raising the low-$p$ `:auto` threshold removes `R1 fast`'s $\tau = 2.0$ premature-switch spike (`3.14e-2 -> 5.44e-3`) and reduces `χ_stage = 200` saturation to one panel ($\tau=8$); fair evaluation against `v3` ref awaits `hpc/paper_samenode.sbatch`.
  5. **`solver = :schur` is falsified**: explicitly subtracting upper-triangular block couplings $-c T_{12}\hat H_s|y_2\rangle$ re-introduces $\mathcal{O}(c\Lambda)$ cancellation noise inside block RHS tensors (`err = 6.80e-2` at $\tau = 1$, `χ_state = 200`, `558.52 s` / `7.06×` DMRG).
  - Ablation plot artifacts: [`fig1_spectral_ablation_L100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_spectral_ablation_L100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_spectral_ablation_L100.pdf) (mirrored in [`test/fig/figures/`](../test/fig/figures/)).

### 2.5 Follow-Up: Shifted-MPO Trapezoid & `v2` `p=6` Reference Ablation (2026-11-20 — Completed)

- **Status**: **Completed** across 5 SLURM jobs (`18090798–18090802`) sharing `refs_cache_v2_n4.jls` (`p = 6, init_guess = :auto, endpoint = :auto` $\to$ `:modal`, `gmres_tol = 1e-9` for $\delta\tau > 0.05$; `cutoff_ref = 1e-11`, `maxdim_ref = 260`; [`fig1-spec-tol6-v2-18090798.out`](../cluster_results/logs/fig1-spec-tol6-v2-18090798.out), `2769.70 s`).
- **Root Cause Diagnosed (`v1` $\tau \approx 5\text{--}128$ Inversion)**:
  1. **Biased `v1` reference floor (`refs_cache_n4.jls`)**: pre-fix `p = 4` (`:euler` + `:quadrature`) injected a `1.1e-3 -> 3.4e-3` reference bias across $\tau \in [4, 128]$, masking the decay of `Trapezoid n=8, 16` and `Spectral modal` once their true errors fell to $\sim 10^{-3}$.
  2. **Incoherent density-matrix trace inflation in unshifted QN `Trapezoid` (`src/trapezoid.jl#L102-L133`)**: passing unshifted `H` (`shift = E0`) to `apply(H, ψ)` and QN `+(ψscaled, (-c)*Hψ; alg="densitymatrix", cutoff)` forms $\rho_n = \rho_1 + \rho_2$ without cross-term interference, inflating $\operatorname{Tr}(\rho_n) \approx 1 + 2(c|E_0|)^2 \gg 1$ ($\sim 1.5\times 10^4\text{--}2.5\times 10^5$ at $\tau = 64\text{--}128$) and raising the effective `cutoff` by $E_0^2/\sigma_H^2(\tau)$ (canceling $c^2$, projecting away cooling components at every substep, and causing an `n=16 > n=8 > n=4` error inversion).
- **Controlled Cluster Comparison (`v1` vs. `v2` Ref, Shifted MPO `H_s` vs. `unsh-fix`)**:

| Arm / Tag | SLURM / Node (DMRG) | Walltime (`t / t_dmrg`) | Peak / Final $\chi$ | $\tau = 16$ Err | $\tau = 32$ Err | $\tau = 64$ Err | $\tau = 128$ Err | $\tau = 1024$ Err |
|---|---|---|---|---|---|---|---|---|
| `v1` unshifted `n=4` | `18026685` / `lx022` (`84.5s`) | `413.95 s` (`4.90×`) | `115` / `108` | `2.45e-3` | `4.29e-3` | `4.29e-3` | `5.86e-3` | `7.64e-5` *(v1)* |
| `v1` unshifted `n=8` | `18026686` / `hua19` (`116.9s`) | `1133.08 s` (`9.69×`) | `108` / `108` | `2.83e-3` | `5.46e-3` | `5.23e-3` | `6.71e-3` | `7.69e-5` *(v1)* |
| `v1` unshifted `n=16` | `18026686` / `hua19` (`116.9s`) | `2107.40 s` (`18.03×`) | `108` / `108` | `2.99e-3` | `5.73e-3` | `6.90e-3` | `8.17e-3` | `7.83e-5` *(v1)* |
| **`unsh-fix n=16`** (`H` + `add_cutoff`, v2) | `18090801` / `262h03n4` (`81.1s`) | `3510.87 s` (`43.30×`) | **`200`** / **`200`** | `5.37e-4` | `7.57e-4` | `5.82e-4` | `5.13e-4` | `9.38e-4` |
| **`sh n=4`** (`H_s`, v2) | `18090799` / `hua02` (`176.6s`) | `952.00 s` (`5.39×`) | `108` / `104` | `1.54e-3` | `9.32e-4` | `9.24e-4` | `5.82e-4` | `1.70e-4` |
| **`sh n=8`** (`H_s`, v2) | `18090799` / `hua02` (`176.6s`) | `2567.01 s` (`14.54×`) | `108` / `101` | `3.71e-4` | `2.29e-4` | `2.22e-4` | `1.83e-4` | `1.76e-4` |
| **`sh n=16`** (`H_s`, v2) | `18090800` / `262h03n4` (`79.8s`) | `1621.71 s` (`20.32×`) | `111` / `100` | **`2.37e-4`** | **`1.43e-4`** | **`8.86e-5`** | **`1.04e-4`** | `1.73e-4` |
| **`modal-tol6-v2`** (`p=6`, v2) | `18090798` / `rome01n1` (`98.6s`) | `352.68 s` (`3.58×`) | `161` / `109` | **`2.15e-4`** | **`1.84e-4`** | `2.74e-4` | `1.48e-4` | **`1.02e-4`** |
| **`modal-hyb-v2`** (`p=6`, v2) | `18090802` / `1024us05` (`111.9s`) | `328.19 s` (`2.93×`) | **`145`** / `109` | `1.11e-3` | `1.27e-3` | `4.31e-4` | `1.54e-4` | **`1.06e-4`** |

![Shifted-MPO Trapezoid and v2 Reference Ablation at L=100](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_trapezoid_shift_ablation_L100.png)

- **Key Conclusions**:
  1. **Distributed shifted MPO `H_s` (`heisenberg_mpo(sites; shift = E0)`) fixes the $\tau \in [5, 128]$ cooling lag and $n$-order inversion**: at $\tau = 64$, `sh n=16` drops error **`78×`** (`6.90e-3 -> 8.86e-5`), at $\tau = 128$ **`79×`** (`8.17e-3 -> 1.04e-4`), and restores monotonic $n$-convergence (`9.24e-4 -> 2.22e-4 -> 8.86e-5`).
  2. **Hardware-matched falsification of `add_cutoff` alone (`sh16` vs. `unsh-fix` on identical node `th-cl-262h03n4`)**: tightening `add_cutoff` on unshifted `H` without pre-shifting the MPO allows truncation noise inside `apply(H, ψ)` (`||Hψ|| ≈ 44.13`) to leak directly into `b`, inflating $\chi$ to the `maxdim = 200` ceiling by $\tau = 512..1024$, increasing walltime **`2.16×`** (`1621.71 s -> 3510.87 s`), and degrading final error to `9.38e-4`.
  3. **Same-family caveats on `refs_cache_v2_n4.jls`**: against `v2`, `modal-tol6-v2` (`352.68 s` / `3.58×` DMRG) drops the `v1` hump to **`1.84e-4`** at $\tau=32$ and **`1.02–3.66e-4`** across $\tau \in [8, 1024]$, whereas `modal-hyb-v2` degrades to `1.11–1.27e-3` at $\tau=16, 32$. However, `v2` shares `p=6 :modal` with both curves and uses `cutoff_ref = 1e-11` (`χ_ref = 133 < χ_gs = 141`), so final verification requires the independent `TDVP` + `cutoff_ref = 1e-12` `v3` cache (`hpc/paper_samenode.sbatch`).
  4. **Late-time `sh Trapezoid` upward drift and period-2 oscillation**: instead of settling onto a flat plateau after $\tau = 64$, `sh n=16` error nearly doubles (`8.86e-5 -> 1.73e-4` at $\tau = 1024$), energy reheats slightly past $\tau = 216$ (`ΔE = 2.02e-7`), and $\chi$ oscillates period-2 (`105/103..105/100`) — caused by `g(∞) = -1` sign flips, cumulative `cutoff = 1e-10` Schmidt-tail trimming (`141 -> 100`), and the prior `shift = 0` `:auto` reversal to `copy(b)` (fixed in Round 4 via `spectral_width = Λ`).
  5. **Heterogeneous cluster timing & asymmetric tolerance**: SLURM DMRG warmups show `hua02` (`176.6 s`) is `~2.2×` slower per FLOP than `262h03n4` (`79.8–81.1 s`), and `Trapezoid` ran with `gmres_tol = 1e-12` vs `Spectral`'s `1e-6` (equalized on a single physical node in `hpc/paper_samenode.sbatch`).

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
- HPC Submission Scripts: [`hpc/paper.sbatch`](../hpc/paper.sbatch) (`TAU_MAX=1024`, `P=16`, `ITE_CONSERVE_QNS=1`, `ITE_THREADED_BLOCKSPARSE=0`, `ITE_BLAS_THREADS=1`, `ITE_TDVP_LOG_STOP_ERR=0.2`) and [`hpc/paper_samenode.sbatch`](../hpc/paper_samenode.sbatch) (same-node `v3` fair-timing pipeline for Fig. 1 + Fig. 2)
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

  # Completed Round-1 + Round-2 L=100 Spectral ablation arms (parallel jobs sharing $OUT + refs_cache_n4.jls)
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

  # Round 2: GMRES tolerance relaxation, hybrid 2-site/1-site sweeping, and auto-endpoint v2
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_NSWEEPS_1SITE=0 ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TAG=modal-tol6 \
    sbatch --job-name=fig1-spec-tol6 hpc/paper.sbatch
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_NSWEEPS_1SITE=1 ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TOL_SWEEP1=1e-4 ITE_SPECTRAL_TAG=modal-hyb \
    sbatch --job-name=fig1-spec-hyb hpc/paper.sbatch
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=auto ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_NSWEEPS_1SITE=0 ITE_SPECTRAL_KRYLOVDIM=10 \
    ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TAG=fast-v2 \
    sbatch --job-name=fig1-spec-fast2 hpc/paper.sbatch

  # Round 3 (2026-11-20): Rebuild v2 p=6 modal reference (refs_cache_v2_n4.jls) & shifted-MPO Trapezoid
  JREF=$(ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_KRYLOVDIM=15 ITE_SPECTRAL_TOL=1e-6 \
    ITE_SPECTRAL_TAG=modal-tol6-v2 ITE_N_REF=4 \
    sbatch --parsable --job-name=fig1-spec-tol6-v2 hpc/paper.sbatch)
  ITE_FIGS=1 ITE_TRAPEZOID_NS="4,8" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_SHIFTED_MPO=1 ITE_TRAPEZOID_INIT=auto ITE_TRAPEZOID_TAG=sh ITE_N_REF=4 \
    sbatch --dependency=afterok:$JREF --job-name=fig1-trap-sh48 hpc/paper.sbatch
  ITE_FIGS=1 ITE_TRAPEZOID_NS="16" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 \
    ITE_TRAPEZOID_SHIFTED_MPO=1 ITE_TRAPEZOID_INIT=auto ITE_TRAPEZOID_TAG=sh ITE_N_REF=4 \
    sbatch --dependency=afterok:$JREF --job-name=fig1-trap-sh16 hpc/paper.sbatch
  ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
    ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
    ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_NSWEEPS_1SITE=1 ITE_SPECTRAL_KRYLOVDIM=15 \
    ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TOL_SWEEP1=1e-4 ITE_SPECTRAL_TAG=modal-hyb-v2 ITE_N_REF=4 \
    sbatch --dependency=afterok:$JREF --job-name=fig1-spec-hyb-v2 hpc/paper.sbatch

  # Round 4 (same-node fair-timing Fig. 1 + Fig. 2 against v3 independent TDVP/spectral reference)
  sinfo -p cluster -N -o "%N %c %m %f %T" | head -30
  JREF=$(ITE_STAGE=ref sbatch --parsable --job-name=zima-ref-v3 hpc/paper_samenode.sbatch)
  ITE_STAGE=bench sbatch --dependency=afterok:$JREF --job-name=zima-bench-v3 hpc/paper_samenode.sbatch
  sacct -j "$JREF,<bench_jobid>" --format=JobID,NodeList,Elapsed,TotalCPU,MaxRSS,State

  # Local plotting (writes standalone + direct-overlay + ablation comparison figures)
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-itensor-L100-P16-fig12-samenode 100 1024
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P16-fig1-notdvp 100 1024
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P16-fig2 100 1024
  ```
