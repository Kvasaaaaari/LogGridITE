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
| Execution Profile | Threading, BLAS & Runtime | Sequential $U(1)$ block-sparse (`threads = 1`, `BLAS = 1`, `threaded_blocksparse = false`); cluster runs execute on LMU `kng` `Julia 1.13.1` (`Manifest.toml` locked on `1.13.2` locally); Round 3 (`18090798–18090802`) ran atop `d104ffb` (`dirty = 13`), pending clean `v3` same-node rerun (`hpc/paper_samenode.sbatch`) |

---

## 2. Fig. 1 Reproduction: High-Accuracy Convergence on Logarithmic Grids ($L=100, \tau_{\max}=1024, P=16$)

- **Status**: **Completed** across two reference generations (`v1` legacy baseline + `v2` `p=6 :modal` reference; CSVs and manifests in [`cluster_results/paper-L100-P16-fig1-notdvp/`](../cluster_results/paper-L100-P16-fig1-notdvp/), consolidated plots in [`test/fig/figures/`](../test/fig/figures/)), with a clean single-node `v3` pipeline prepared in [`hpc/paper_samenode.sbatch`](../hpc/paper_samenode.sbatch).
- **SLURM Jobs & Logs**:
  - **2026-11-20 (`v2` Shifted-MPO `Trapezoid` & `p=6` `refs_cache_v2_n4.jls`)**: [`fig1-spec-tol6-v2-18090798.out`](../cluster_results/logs/fig1-spec-tol6-v2-18090798.out) (builds `refs_cache_v2_n4.jls` in `2769.70 s` + `modal-tol6-v2`), [`fig1-trap-sh48-18090799.out`](../cluster_results/logs/fig1-trap-sh48-18090799.out) (`H_s n=4, 8`), [`fig1-trap-sh16-18090800.out`](../cluster_results/logs/fig1-trap-sh16-18090800.out) (`H_s n=16`), [`fig1-trap-unsh16-18090801.out`](../cluster_results/logs/fig1-trap-unsh16-18090801.out) (`unsh-fix n=16` control), [`fig1-spec-hyb-v2-18090802.out`](../cluster_results/logs/fig1-spec-hyb-v2-18090802.out) (`modal-hyb-v2`).
  - **2026-11-17 (`v1` Baseline)**: [`fig1-qn-base-18026685.out`](../cluster_results/logs/fig1-qn-base-18026685.out) (`Spectral p=4,6` + `Trapezoid n=4` + `refs_cache_n4.jls` in `3498.70 s`) and [`fig1-qn-trap-18026686.out`](../cluster_results/logs/fig1-qn-trap-18026686.out) (`Trapezoid n=8, 16`).
- **MPS Reference (`refs_cache_v2_n4.jls`) & Caveats**: Hybrid 2-site TDVP ($\delta\tau \le 0.05$) + $p=6$ QN Spectral (`init_guess = :auto`, `endpoint = :auto` $\to$ `:modal`, `gmres_tol = 1e-9`) for $\delta\tau > 0.05$, $\chi_{\text{ref}} \le 137$, $\text{cutoff}_{\text{ref}} = 10^{-11}$, `maxdim_ref = 260`. *(Important caveats: first, because `v2` uses `p=6 :modal` beyond $\tau > 0.25$, it shares solver family and `:modal` discretization bias with `Spectral p=6 modal`; second, `cutoff_ref = 1e-11` gives an amplitude floor only $\sqrt{10}\times$ tighter than `cutoff = 1e-10`, leaving $\chi_{\text{ref}} = 133 < \chi_{\text{gs}} = 141$ and $\Delta E = 2.9\times 10^{-9}$ at $\tau = 1024$. Both motivate the upgraded `refs_cache_v3_n16.jls` — 2-site TDVP on $H_s$ through `dτ <= 0.5` / $\tau \le 16$, `cutoff_ref = 1e-12`, `maxdim_ref = 300` — in `hpc/paper_samenode.sbatch`. Meanwhile, `refs_cache_n4.jls` [`v1`] carried a `1.1–3.4e-3` pre-fix `p=4 :quadrature` bias on $\tau \in [4, 128]$; see §2.5.)*

### 2.1 Solver Settings and Summary Table

All Fig. 1 arms use `maxdim = 200`, `cutoff = 1e-10`, and per-step/per-panel normalization (`normalize_state = true`). `Trapezoid` `v2` arms use the distributed shifted MPO `H_s = heisenberg_mpo(sites; shift = E0)` (`shift = 0.0`, `nsweeps = 2`, `krylovdim = 10`, `gmres_tol = 1e-12`, `init_guess = :auto`), whereas refined `Spectral` arms use unshifted `H` (`shift = E0`) and `gmres_tol = 1e-6` — an explicit solver-tolerance asymmetry against `Trapezoid` (`1e-12`) to be equalized at `tol = 1e-6` on a single node in `hpc/paper_samenode.sbatch`. Because compute nodes span a `2.2×` clock-speed spread (`79.81 s` DMRG on `th-cl-262h03n4` vs `176.57 s` on `th-cl-hua02`), the table below reports **DMRG-normalized ratios (`walltime / t_dmrg`)** alongside raw seconds as an approximate first-order calibration (note that exact cross-method comparison still requires same-node sequential runs due to Roofline and shared-node contention differences):

| Method / Arm | SLURM / Node | CPU Walltime (DMRG ref \| `t / t_dmrg`) | $\chi_{\max}$ (peak / final) | $\tau = 64$ Error | Final $E(\tau=1024)$ | Final Overlap Error |
|---|---|---|---|---|---|---|
| **Trapezoid ($n=4$, $H_s$, v2)** | `18090799` / `hua02` | `952.00 s` (`176.57 s` \| **`5.39×`**)* | `108` / `104` | `9.24e-4` | `-44.127739698379` | `1.6985e-4` |
| **Trapezoid ($n=8$, $H_s$, v2)** | `18090799` / `hua02` | `2567.01 s` (`176.57 s` \| **`14.54×`**)* | `108` / `101` | `2.22e-4` | `-44.127739681788` | `1.7582e-4` |
| **Trapezoid ($n=16$, $H_s$, v2)** | `18090800` / `262h03n4` | `1621.71 s` (`79.81 s` \| **`20.32×`**) | `111` / `100` | **`8.86e-5`** | `-44.127739688178` | `1.7318e-4` |
| **Spectral ($p=6$, `modal-tol6-v2`)** | `18090798` / `rome01n1` | `352.68 s` (`98.64 s` \| **`3.58×`**) | `161` / `109` (`χ_state=103`) | `2.74e-4` | `-44.127739831952` | **`1.0214e-4`** |
| **Spectral ($p=6$, `modal-hyb-v2`)** | `18090802` / `1024us05` | `328.19 s` (`111.87 s` \| **`2.93×`**) | **`145`** / `109` (`χ_state=103`) | `4.31e-4` | `-44.127739832178` | **`1.0584e-4`** |
| *Legacy `v1` Trapezoid (`n=4/8/16`, unsh)* | `18026685–86` / `lx022, hua19` | `413.95 / 1133.08 / 2107.40 s` (`4.90 / 9.69 / 18.03×`) | `115/108/108` $\to$ `108` | `4.29 / 5.23 / 6.90e-3` | `-44.127739858..859` | `7.64–7.83e-5` *(v1 ref)* |
| *Legacy `v1` Spectral (`p=4, 6`, base)* | `18026685` / `met-cl-lx022` | `640.57 / 569.21 s` (`84.48 s` \| `7.58 / 6.74×`) | `200` / `109` | `1.37 / 1.16e-2` | `-44.127739811..813` | `1.30–1.32e-4` *(v1 ref)* |
| **Uniform TDVP ($\Delta\tau=0.1$)** | `—` | $>25\text{ h}$ (**SKIPPED**) | — | — | — | — |

*\*`sh n=4, 8` ran on `th-cl-hua02` (`~2.2×` slower per FLOP than `262h03n4` by DMRG time), explaining why `sh n=8` (`2567 s`) exceeded `sh n=16` (`1622 s` on `262h03n4`) in raw walltime; by `t / t_dmrg`, `n=4/8/16` scale cleanly as `5.39× < 14.54× < 20.32×`.*

### 2.2 Key Scientific Observations

1. **Monotonic $\mathcal{O}(n^{-2})$ Separation through $\tau = 64$ vs. Late-Time Compression Drift (`H_s` + `refs_cache_v2`)**:
   - Pre-shifting `H_s = heisenberg_mpo(sites; shift = E0)` and evaluating against `refs_cache_v2_n4.jls` eliminates the unshifted QN `densitymatrix` cooling lag on $\tau \in [5, 128]$ (§2.5). At $\tau = 64$, overlap error drops monotonically with $n$: **`9.24e-4`** (`n=4`) $\to$ **`2.22e-4`** (`n=8`) $\to$ **`8.86e-5`** (`n=16`).
   - Beyond $\tau = 64$, however, `sh Trapezoid` **does not sit on a flat plateau**: on `sh n=16`, overlap error climbs monotonically at every late panel (`8.86e-5` at $\tau=64 \to 1.04e-4 \to 1.26e-4 \to 1.44e-4 \to$ **`1.73e-4`** at $\tau=1024$), energy warms monotonically after $\tau=216$ (`-44.127739796134` $\to$ `-44.127739688178`, leaving $\Delta E = 2.02\times 10^{-7}$ vs `3.1e-8` in unshifted `v1`), terminal errors invert (`n=4: 1.70e-4` slightly below `n=16: 1.73e-4`, `n=8: 1.76e-4`), and bond dimension exhibits a **period-2 substep oscillation** on $\tau \in [544, 1024]$ (`105, 103, 105, 102, ..., 105, 100`). This stems from three coupled effects: (i) non-L-stability ($g(\infty) = -1$) causing sign-flipping SVD truncation residuals; (ii) prior `init_guess = :auto` under `shift = 0` reverting to `copy(b)` once $\|H_s\psi\| \to 0$ (now prevented via `spectral_width = Λ` in [`src/trapezoid.jl#L222-L229`](../src/trapezoid.jl#L222-L229)); and (iii) repeated per-step `cutoff = 1e-10` compressions ($16$ per panel) gradually trimming the ground-state Schmidt tail (`141 -> 109 -> 100`).
2. **Preconditioned `Spectral` (`modal-tol6-v2` vs. `modal-hyb-v2`) Matches High-Order `Trapezoid` at Mid-to-Late Times**:
   - Against `refs_cache_v2_n4.jls` (`p=6 :modal`), `modal-tol6-v2` (`p=6`, `tol=1e-6`, `352.68 s` / `3.58×` DMRG) reaches **`8.34e-4`** at $\tau=4$, **`3.66e-4`** at $\tau=8$, **`2.15e-4`** at $\tau=16$, **`1.84e-4`** at $\tau=32$, and **`1.02e-4`** at $\tau=1024$ — clearly superior to `modal-hyb-v2` (`1.11–1.27e-3` on $\tau = 16, 32$, `5.2×–6.9×` higher error despite finishing only ~`22%` faster in DMRG-normalized runtime `2.93×` vs `3.58×`). Because `modal-tol6-v2` runs at `tol=1e-6` vs `Trapezoid`'s `tol=1e-12`, the `5.7×` normalized speedup vs `sh n=16` (`20.32×` vs `3.58×`) and `1.51×` vs `sh n=4` (`5.39×` vs `3.58×`) overstates `Spectral`'s advantage prior to matched-tolerance `v3` tests.
   - Tracking `maxlinkdim(Ψ)` inside `linsolve` captures transient stage bond growth (`peak χ_stage = 161` in `modal-tol6`, `145` in `modal-hyb`, avoiding `maxdim = 200` saturation) followed by Rank-1 collapse to `109` (`χ_state = 103`) at $\tau \in [256, 1024]$.

### 2.3 Standalone, Side-by-Side & Direct-Overlay Comparison Figures (Fig. 1)

#### Standalone Reproduction (`fig1_compare_N100`)

![Fig. 1 — Standalone QN Reproduction (L=100, tau_max=1024, t-log tau)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.png)

#### Side-by-Side Comparison (`fig1_side_by_side_N100`)

![Side-by-Side: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_side_by_side_N100.png)

#### Direct Overlay: Zima et al. Fig. 1 (Solid) vs. Our QN Run (Dashed)

![Direct Overlay: Zima et al. Fig. 1 vs QN Reproduction (L=100)](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.png)

- Artifact paths: [`fig1_compare_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_compare_N100.pdf), [`fig1_side_by_side_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_side_by_side_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_side_by_side_N100.pdf), [`fig1_paper_vs_repro_N100.png`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.png) / [`.pdf`](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_paper_vs_repro_N100.pdf) (mirrored in [`test/fig/figures/`](../test/fig/figures/)).
- **Direct-overlay comparison notes**:
  - In the **overlap-error panel** and **upper $\chi_{\max}$ inset**, shifted-MPO `QN Trapezoid` ($n=4, 8, 16$, dashed triangles) overlays Zima et al.'s solid markers across $\tau \in [0.1, 128]$ (monotonic decay down to `8.86e-5` at $\tau=64$ for `n=16`) before drifting slightly upward (`1.04e-4 -> 1.73e-4` over $\tau \in [128, 1024]$ due to late-time `cutoff = 1e-10` compression and period-2 oscillation), while `Spectral p=6` (`modal-tol6-v2`) drops the former `v1` hump to `1.84e-4` at $\tau=32$ and reaches `1.02e-4` at $\tau=1024$ (though evaluated against `v2` `p=6 :modal` ref).
  - In **CPU time**, heterogeneous hardware (`hua02` vs `262h03n4`) and matched vs unmatched `gmres_tol` (`1e-6` Spectral vs `1e-12` Trapezoid) affect raw vertical ordering (`n=8` on `hua02` plots above `n=16` on `262h03n4`), motivating the single-node `v3` run in `hpc/paper_samenode.sbatch`.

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

- **Status**: **Completed** (`Explicit Heun n=2, 4, 8, 16` and `Log-Grid 2-Site TDVP n=2, 4, 8, 16`; CSVs in [`cluster_results/paper-L100-P16-fig2/`](../cluster_results/paper-L100-P16-fig2/), consolidated plots in [`test/fig/figures/`](../test/fig/figures/)). *(Note: current Fig. 2 CSVs from `18026687`/`18030486` were evaluated against legacy `v1` `refs_cache_n16.jls`, so pre-breakdown TDVP errors carry its `~10^-3` transient bias; `hpc/paper_samenode.sbatch` schedules a fresh `H_s` + `v3` evaluation.)*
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

Every arm accurately tracks the MPS trajectory while local $dt \le 1.0$, and breaks down sharply at the exact first step where $dt = 2.0$. Because 2-site TDVP projector splitting integrates 1-site tensors **backward in imaginary time** via $\exp(+\frac{dt}{2} H_{\text{eff}}^{(1)})$ (Haegeman et al. 2016; Paeckel et al. 2019; Yang & White 2020), the dynamic-range amplification across $[0, \Lambda]$ jumps from $\exp(+\frac{1.0}{2}\Lambda) \approx e^{34.4} \approx 9\times 10^{14} < 1/\epsilon_{\text{mach}}$ at $dt = 1.0$ to $\exp(+\frac{2.0}{2}\Lambda) \approx e^{68.9} \approx 8\times 10^{29} \gg 1/\epsilon_{\text{mach}}$ at $dt = 2.0$, exhausting IEEE-754 `Float64` dynamic range inside Krylov exponentiation and explaining why all four $n$ arms collapse at the same $dt = 2.0$ threshold regardless of $\tau$ or $\chi$:

| Arm | Last Pre-Breakdown Step ($dt = 1.0$, vs `v1` ref) | Breakdown Step ($dt = 2.0$, Halting Point) | Status at Breakdown |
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
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P16-fig1-notdvp 100 1024
  .venv/bin/python test/fig/plot_compare.py cluster_results/paper-L100-P16-fig2 100 1024
  ```
