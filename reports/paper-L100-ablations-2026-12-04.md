# Historical Snapshot: M3 $L = 100$ Ablations, Broadwell Baseline & Spectral Diagnostics (2026-12-04)

> [!NOTE]
> **Status: Superseded Historical Record (Read-Only Snapshot)**  
> This report archives the intermediate November–December 2026 M3 QN ablations (`v1` / `v2`), the superseded `v3` Broadwell (`th-cl-hua27`) Fig. 1 timing baseline, and the two-phase Spectral endpoint/interior/residual diagnostics (`18428895–18428901`, `18437737–18437742`) previously held in `docs/benchmarks_paper_L100.md`.  
> The canonical active paper-scale record has been finalized on a unified single-node EPYC 7352 allocation (`18438277`, `th-cl-rome05n1`) alongside the canonical Fig. 2 `v3` run in [`docs/benchmarks_paper_L100.md`](../docs/benchmarks_paper_L100.md).  
> Note (2026-12-25): the `v3` errors below are not corrected for the error of `v3` itself (up to `1.5e-4` at $\tau \le 16$); see §1.1 there.

---

## 1. Round 1 & Round 2: Spectral Stiffness & Solver-Tolerance Ablation (2026-11-18 / 2026-11-20)

- **Status**: **Completed** across two SLURM rounds sharing `refs_cache_n4.jls` (`v1` ref; theoretical stiffness and multi-MPS analysis lives in [`ref/mps_solvers_and_stiffness.md`](../ref/mps_solvers_and_stiffness.md)):
  - **Round 1 (Stiffness & Formulations, 2026-11-18)**: [`fig1-spec-init-18043159.out`](../cluster_results/logs/fig1-spec-init-18043159.out), [`fig1-spec-modal-18043160.out`](../cluster_results/logs/fig1-spec-modal-18043160.out), [`fig1-spec-fast-18043161.out`](../cluster_results/logs/fig1-spec-fast-18043161.out), [`fig1-spec-schur-18043162.out`](../cluster_results/logs/fig1-spec-schur-18043162.out).
  - **Round 2 (GMRES Tolerance, Hybrid Sweeps & Threshold v2, 2026-11-20)**: [`fig1-spec-tol6-18087299.out`](../cluster_results/logs/fig1-spec-tol6-18087299.out), [`fig1-spec-hyb-18087301.out`](../cluster_results/logs/fig1-spec-hyb-18087301.out), [`fig1-spec-fast2-18087302.out`](../cluster_results/logs/fig1-spec-fast2-18087302.out).
  - **Historical `v1` Baseline Logs**: [`fig1-qn-base-18026685.out`](../cluster_results/logs/fig1-qn-base-18026685.out) and [`fig1-qn-trap-18026686.out`](../cluster_results/logs/fig1-qn-trap-18026686.out) in [`cluster_results/paper-L100-P16-fig1-notdvp/`](../cluster_results/paper-L100-P16-fig1-notdvp/).
- **Implemented Extensions ([`src/spectral.jl`](../src/spectral.jl), [`scripts/compare_heisenberg.jl`](../scripts/compare_heisenberg.jl), [`hpc/paper.sbatch`](../hpc/paper.sbatch))**:
  1. `init_guess` (`:auto` / `:euler` / `:rhs` / `:damped`): `:auto` retains Legendre–Euler for $c|s| \le 1$, switches to uncontaminated `copy(rhs)` ($\mathbf{e}_1 \otimes |\psi_a\rangle$) when $c|s| > 1$ and $\chi > 1$, and uses damped Euler ($c_{\text{eff}} = c / (1 + c|s|)$) when $c|s| > 1$ on rank-1 initial product states.
  2. `endpoint` (`:quadrature` / `:modal` / `:auto`): `:modal` directly evaluates $|\psi_b\rangle = \sum_{\mu=0}^{p-1} P_\mu(+1)|c_\mu\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$ (`_modal_endpoint`) without applying $\hat H$ or scaling `maxdim`-truncated $|c_0\rangle$ errors by $\mathcal{O}(h\Lambda)$, yielding implicit L-damping $R_p^{\mathrm{modal}}(z) = O(1/z) \to 0$ at the price of classical order reduction ($2p \to p - 1$; see [`docs/spectral.md`](../docs/spectral.md) §4.1).
  3. `solver` (`:coupled` / `:schur`): `:schur` applies the orthogonal Real Schur decomposition $\tilde S = Z T Z^T$ ($\operatorname{cond}_2(Z) = 1$) to back-substitute `1×1` / `2×2` real diagonal blocks sequentially.
  4. `gmres_tol`, `tol_sweep1`, `nsweeps_1site`: relaxes local KrylovKit GMRES tolerance from `1e-12` to `gmres_tol = 1e-6` and supports hybrid two-phase sweeping (`nsweeps` 2-site + `nsweeps_1site` 1-site polishing sweeps).

- **Measured $L = 100$ Cluster Results** (`maxdim = 200, cutoff = 1e-10`, sequential QN, evaluated vs `refs_cache_n4.jls` [`v1`]; DMRG-normalized ratios use each job's DMRG warmup):

| `ITE_SPECTRAL_TAG` | SLURM / Node (DMRG) | `p` | Config (`solver / init / endpoint / sw(2s+1s) / kr / tol`) | Walltime (`t / t_dmrg`) | Peak $\chi_{\text{stage}}$ ($\chi_{\text{state}}$) | $\tau \in [4, 128]$ Peak Err | Overall Peak Err | Final Err ($\tau=1024$) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Baseline `p=4` | `18026685` / `lx022` (`84.5s`) | `4` | `coupled / euler / quad / 3+0 / 15 / 1e-12` | `640.57 s` (`7.58×`) | `200` (`—`) | `2.16e-2` ($\tau=16$) | `2.16e-2` | `1.30e-4` | Baseline |
| Baseline `p=6` | `18026685` / `lx022` (`84.5s`) | `6` | `coupled / euler / quad / 3+0 / 15 / 1e-12` | `569.21 s` (`6.74×`) | `200` (`—`) | `1.48e-2` ($\tau=32$) | `1.48e-2` | `1.32e-4` | Baseline |
| **`init`** (R1) | `18043159` / `rome07n4` (`83.2s`) | `4` | `coupled / auto / quad / 3+0 / 15 / 1e-12` | `530.45 s` (`6.37×`) | `200` (`110`) | `1.83e-2` ($\tau=32$) | `1.83e-2` | `1.13e-4` | Stiff `init` cuts $\tau=4..8$ error (`4.9–5.3e-3`), `:quad` still amplifies at $\tau=32$ |
| **`modal`** (R1) | `18043160` / `rome07n4` (`84.1s`) | `6` | `coupled / auto / modal / 3+0 / 15 / 1e-12` | `437.95 s` (`5.21×`) | `161` (`113`) | `3.41e-3` ($\tau=32$) | **`4.57e-3`** ($\tau=1$) | **`1.01e-4`** | Eliminates `maxdim=200` saturation via L-damped `:modal` |
| **`fast`** (R1) | `18043161` / `rome08n4` (`80.7s`) | `4` | `coupled / auto / auto(c\|s\|>15) / 2+0 / 10 / 1e-12` | `218.72 s` (`2.71×`) | `200` (`185`) | `1.21e-2` ($\tau=4$), `1.8–4.8e-3` ($\tau \ge 8$) | `3.14e-2` ($\tau=2$) | **`1.01e-4`** | Early $\tau=2$ `:modal` switch spike motivated `:auto` `v2` |
| **`schur`** (R1) | `18043162` / `rome07n1` (`79.1s`) | `4` | `schur / auto / modal / 2+0 / 10 / 1e-12` | `558.52 s` (`7.06×`) | `200` (`200`) | `1.57e-2` ($\tau=4$), `2.5–5.9e-3` ($\tau \ge 8$) | `6.80e-2` ($\tau=1$) | **`1.01e-4`** | **Falsified**: off-diagonal $-c T_{12}\hat H_s|y_2\rangle$ RHS cancellation inflates `χ` and early error |
| **`modal-tol6`** (R2) | `18087299` / `rome08n4` (`80.4s`) | `6` | `coupled / auto / modal / 3+0 / 15 / 1e-6` | `309.27 s` (`3.85×`) | `161` (`113`) | `3.41e-3` ($\tau=32$) | `4.58e-3` ($\tau=1$) | **`1.01e-4`** | `1.35×` faster normalized vs R1 `modal`, identical accuracy; stays `5.2–6.9×` better than `modal-hyb` on `v2` ref (§2) |
| **`modal-hyb`** (R2) | `18087301` / `rome08n4` (`80.6s`) | `6` | `coupled / auto / modal / 2+1 / 15 / 1e-4→1e-6` | `220.96 s` (`2.74×`) | **`145`** (`115`) | **`2.79e-3`** *(v1)* (`1.27e-3` in v2) | `6.76e-3` ($\tau=1$) | `1.05e-4` | **Superseded (`modal-tol6` preferred)**: R2 apparent win came from error cancellation with `v1` ref; `5.2×–6.9×` worse at $\tau=16, 32$ on `v2` ref |
| **`fast-v2`** (R2) | `18087302` / `rome08n4` (`80.4s`) | `4` | `coupled / auto / auto(c\|s\|>100) / 2+0 / 10 / 1e-6` | **`181.11 s`** (`2.25×`) | `200` (`189`) | `1.53e-2` ($\tau=4$), `1.8–4.0e-3` ($\tau \ge 8$) | `1.53e-2` ($\tau=4$) | **`1.01e-4`** | Speed profile (`3.36×` normalized vs Base `p=4`; superseded by `p4-hw-auto`) |

![Spectral Stiffness and Solver Ablation at L=100](../cluster_results/paper-L100-P16-fig1-notdvp/fig1_spectral_ablation_L100.png)

- **Selected Panel-by-Panel Ablation Trajectory ($\tau$, Cumulative CPU Time, $\chi_{\text{stage}}$, Overlap Error)**:

| $\tau$ | Baseline $p=4$ (`t` / $\chi$ / `err`) | R1 `modal` $p=6$ (`t` / $\chi$ / `err`) | R2 `modal-tol6` $p=6$ (`t` / $\chi$ / `err`) | R2 `modal-hyb` $p=6$ (`t` / $\chi$ / `err`) | R1 `fast` $p=4$ (`t` / $\chi$ / `err`) | R2 `fast-v2` $p=4$ (`t` / $\chi$ / `err`) |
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

- **Key Conclusions from Round 1 & Round 2**:
  1. Switching `p = 6` to `:modal` eliminates `χ_stage = 200` saturation (`peak = 161`) via $O(1/z)$ implicit L-damping at the cost of order reduction ($2p \to p - 1$; $\tau = 1.0$ error stays `4.57–4.64e-3`).
  2. Relaxing `gmres_tol` from `1e-12` to `1e-6` yields `~1.35×` normalized speedup with identical checkpoint accuracy (`309.27 s`, `3.85×` DMRG vs `5.21×`).
  3. `modal-hyb` looked best only against the biased `v1` reference (`modal-hyb-v2` drops `5.2×–6.9×` worse at $\tau = 16, 32$ on `v2`).
  4. Raising the `:auto` threshold (`c|s| > 100`) removes `R1 fast`'s premature $\tau = 2.0$ switching spike (`3.14e-2 -> 5.44e-3`).
  5. `solver = :schur` is falsified in compressed MPS: subtracting upper-triangular block couplings $-c T_{12}\hat H_s|y_2\rangle$ re-injects $\mathcal{O}(c\Lambda)$ cancellation noise (`err = 6.80e-2` at $\tau = 1$, `χ_state = 200`, `558.52 s` / `7.06×` DMRG).

---

## 2. Shifted-MPO Trapezoid & `v2` `p=6` Reference Ablation (2026-11-20)

- **Status**: **Completed** across 5 SLURM jobs (`18090798–18090802`) sharing `refs_cache_v2_n4.jls` (`p = 6, init_guess = :auto, endpoint = :auto` $\to$ `:modal`, `gmres_tol = 1e-9` for $\delta\tau > 0.05$; `cutoff_ref = 1e-11`, `maxdim_ref = 260`; logs: [`fig1-spec-tol6-v2-18090798.out`](../cluster_results/logs/fig1-spec-tol6-v2-18090798.out), [`fig1-trap-sh48-18090799.out`](../cluster_results/logs/fig1-trap-sh48-18090799.out), [`fig1-trap-sh16-18090800.out`](../cluster_results/logs/fig1-trap-sh16-18090800.out), [`fig1-trap-unsh16-18090801.out`](../cluster_results/logs/fig1-trap-unsh16-18090801.out), [`fig1-spec-hyb-v2-18090802.out`](../cluster_results/logs/fig1-spec-hyb-v2-18090802.out)).
- **Root Cause Diagnosed (`v1` $\tau \approx 5\text{--}128$ Inversion)**:
  1. **Biased `v1` reference floor (`refs_cache_n4.jls`)**: pre-fix `p = 4` (`:euler` + `:quadrature`) injected a `1.1e-3 -> 3.4e-3` reference bias across $\tau \in [4, 128]$.
  2. **Incoherent density-matrix trace inflation in unshifted QN `Trapezoid` ([`src/trapezoid.jl`](../src/trapezoid.jl))**: passing unshifted `H` (`shift = E0`) to `apply(H, ψ)` and QN `+(ψscaled, (-c)*Hψ; alg="densitymatrix", cutoff)` forms $\rho_n = \rho_1 + \rho_2$ without cross-term interference, inflating $\operatorname{Tr}(\rho_n) \approx 1 + 2(c|E_0|)^2 \gg 1$ ($\sim 1.5\times 10^4\text{--}2.5\times 10^5$ at $\tau = 64\text{--}128$) and raising the effective `cutoff` by $E_0^2/\sigma_H^2(\tau)$.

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
  1. Distributed shifted MPO `H_s = heisenberg_mpo(sites; shift = E0)` cuts `sh n=16` error by **`78–79×`** over `v1` at $\tau = 64, 128$ and restores monotonic $n$-convergence (`9.24e-4 -> 2.22e-4 -> 8.86e-5`).
  2. Tightening `add_cutoff` on unshifted `H` alone (`unsh-fix n=16` vs `sh n=16` on identical node `th-cl-262h03n4`) allows `apply(H, ψ)` noise to saturate `χ = 200`, inflating walltime `2.16×` (`1621.71 s -> 3510.87 s`) and degrading final error (`9.38e-4`).
  3. Because `refs_cache_v2_n4.jls` shared `p=6 :modal` (`cutoff_ref = 1e-11`, $\chi_{\text{ref}} = 133$), final independent verification moved to `refs_cache_v3_n16.jls` (2-site `TDVP` on $\tau \in [0, 16]$ + `cutoff_ref = 1e-12`, $\chi_{\text{ref}} = 170$, `err_gs = 6.51e-6`).
  4. Late-time `sh Trapezoid` upward drift (`8.86e-5 -> 1.73e-4`) and period-2 $\chi$ beat stem structurally from $g(\infty) = -1$ sign flips under `cutoff = 1e-10`.

---

## 3. Superseded `v3` Broadwell Same-Node Fig. 1 Baseline (`18131483` on `th-cl-hua27`, 2026-11-23)

Preserves the Fig. 1 measurements from the `2026-11-23` `v3` same-node run (`18131483` on `th-cl-hua27`, `Intel Xeon E5-2680 v4`, DMRG warmup `150.08–155.60 s`, commit `6f0b4c52`, CSVs in [`cluster_results/paper-itensor-L100-P16-fig12-samenode/`](../cluster_results/paper-itensor-L100-P16-fig12-samenode/), log [`zima-bench-v3-18131483.out`](../cluster_results/logs/zima-bench-v3-18131483.out)). The Fig. 1 timing table below was superseded after `diag-r2` by [`cluster_results/paper-itensor-L100-P16-fig1-final/`](../cluster_results/paper-itensor-L100-P16-fig1-final/) (`18438277` on `th-cl-rome05n1`, incorporating `p6-hw-auto` and `p4-hw-auto`); the Fig. 2 `Heun` / `TDVP` measurements and `refs_cache_v3_n16.jls` from `18131482–18131483` remain active and canonical in [`docs/benchmarks_paper_L100.md`](../docs/benchmarks_paper_L100.md).

| Method / Arm | Config (`sw(2s+1s) / kr / tol / endpoint`) | Same-Node CPU Time (`th-cl-hua27`) | $\chi_{\max}$ (peak / final) | $\tau = 16$ / $64$ Error | Final $E(\tau=1024)$ | Final Err (vs `v3` ref / DMRG $\psi_{\text{gs}}$) |
|---|---|---|---|---|---|---|
| **Trapezoid ($n=4$, $H_s$)** | `2+0 / 10 / 1e-6` | `459.99 s` | `108` / `102` | `1.49e-3` / `9.15e-4` | `-44.127739698493` | `1.730e-4` / `1.73e-4` |
| **Trapezoid ($n=4$, $H_s$, `sw=1` App. B)** | `1+0 / 10 / 1e-6` | **`307.24 s`** | `108` / `102` | `1.49e-3` / `9.14e-4` | `-44.127739696066` | `1.733e-4` / `1.73e-4` |
| **Trapezoid ($n=8$, $H_s$)** | `2+0 / 10 / 1e-6` | `811.76 s` | `109` / `102` | `3.48e-4` / `2.23e-4` | `-44.127739682445` | `1.778e-4` / `1.78e-4` |
| **Trapezoid ($n=16$, $H_s$)** | `2+0 / 10 / 1e-6` | `1444.12 s` | `111` / `100` | **`1.99e-4`** / **`9.30e-5`** | `-44.127739686638` | `1.766e-4` / `1.77e-4` |
| **Spectral ($p=6$, `modal-tol6-v2`, $H_s$)** | `3+0 / 15 / 1e-6 / modal` | `521.77 s` | `161` / `109` (`χ_state=103`) | **`2.00e-4`** / `2.73e-4` | `-44.127739831952` | **`1.098e-4`** / **`1.10e-4`** |
| **Spectral ($p=6$, `modal-hyb-v2`, $H_s$)** | `2+1 / 15 / 1e-4→1e-6 / modal` | `423.95 s` | `200` / `109` (`χ_state=103`) | `1.45e-3` / `4.71e-4` | `-44.127739832178` | `1.135e-4` / `1.14e-4` |
| **Spectral ($p=4$, `fast-v2`, $H_s$)** | `2+0 / 10 / 1e-6 / auto` | **`269.20 s`** | `165` / `109` (`χ_state=103`) | `1.85e-3` / `6.91e-4` | `-44.127739831776` | **`1.099e-4`** / **`1.10e-4`** |

---

## 4. `diag-r1`: Spectral Endpoint, Stage-Order & Sweep-Budget Diagnostic (2026-12-03/04)

- **Status**: **Completed** across 7 parallel SLURM jobs (`18428895–18428901`) using distributed pre-shifted MPO `H_s`, `cutoff = 1e-10`, `gmres_tol = 1e-6`, sequential QN, evaluated against the symlinked `v3` independent reference (`refs_cache_v3_n16.jls`). Results in [`cluster_results/paper-itensor-L100-P16-spectral-diag/`](../cluster_results/paper-itensor-L100-P16-spectral-diag/); logs in [`sd-p6-quad-18428895.out`](../cluster_results/logs/sd-p6-quad-18428895.out), [`sd-p4-quad-18428896.out`](../cluster_results/logs/sd-p4-quad-18428896.out), [`sd-p4-sw1q-18428897.out`](../cluster_results/logs/sd-p4-sw1q-18428897.out), [`sd-p6-sw1q-18428898.out`](../cluster_results/logs/sd-p6-sw1q-18428898.out), [`sd-p6-sw1m-18428899.out`](../cluster_results/logs/sd-p6-sw1m-18428899.out), [`sd-p3-quad-18428900.out`](../cluster_results/logs/sd-p3-quad-18428900.out), [`sd-p5-quad-18428901.out`](../cluster_results/logs/sd-p5-quad-18428901.out).

| `ITE_SPECTRAL_TAG` | SLURM / Node (DMRG) | Config (`p / ep / sw / kr / maxdim`) | Walltime (`t / t_dmrg`) | Peak $\chi_{\text{stage}}$ / $\chi_{\text{state}}$ | $\tau = 0.5$ | $\tau = 1.0$ | $\tau = 16$ | $\tau = 64$ | $\tau = 128$ | $\tau = 1024$ |
|---|---|---|---|---|---|---|---|---|---|---|
| `p3-quad-m400` | `18428900` / `826bac01` (`95.7s`) | `3 / quad / 3 / 15 / 400` | `2255.92 s` (`23.58×`) | `400` / `400` | `1.24e-2` | `2.04e-2` | `1.96e-2` | `2.41e-2` | `2.58e-2` | `8.74e-2` |
| `p4-quad-m400` | `18428896` / `rome09n3` (`127.1s`) | `4 / quad / 2 / 10 / 400` | `1760.73 s` (`13.85×`) | `400` / `400` | `8.88e-4` | **`2.48e-3`** | `3.77e-3` | `2.54e-2` | `7.16e-2` | `9.59e-1` |
| `p5-quad-m400` | `18428901` / `826bac01` (`103.5s`) | `5 / quad / 3 / 15 / 400` | `1386.55 s` (`13.40×`) | `273` / `400` | `3.76e-4` | `4.29e-4` | `1.26e-3` | `4.14e-3` | `8.55e-3` | `8.43e-2` |
| `p6-quad-m400` | `18428895` / `rome09n2` (`103.6s`) | `6 / quad / 3 / 15 / 400` | `1534.58 s` (`14.81×`) | `400` / `400` | **`3.73e-4`** | **`3.82e-4`** | `1.12e-3` | `3.88e-3` | `1.06e-2` | `1.04e-1` |
| `p4-sw1-quad` | `18428897` / `rome09n4` (`111.3s`) | `4 / quad / 1 / 10 / 400` | `1081.38 s` (`9.72×`) | `400` / `400` | `1.34e-3` | `3.25e-3` | `2.80e-2` | `4.53e-1` | `9.69e-1` | `9.81e-1` |
| `p6-sw1-quad` | `18428898` / `183r01` (`82.3s`) | `6 / quad / 1 / 15 / 400` | `1133.52 s` (`13.78×`) | `400` / `400` | `1.09e-3` | `2.62e-3` | `7.17e-1` | `9.64e-1` | `9.70e-1` | `9.96e-1` |
| `p6-sw1-modal` | `18428899` / `826bac01` (`97.0s`) | `6 / modal / 1 / 15 / 200` | `322.87 s` (`3.33×`) | `200` / `200` | `1.87e-1` | `3.57e-1` | `5.08e-1` | `8.03e-1` | `9.96e-1` | `8.29e-1` |

- **Key Diagnostic Conclusions**:
  1. **Post-solve `_quadrature_endpoint` (`|ψ_a⟩ - h H_s |c_0⟩`) drives linear $\mathcal{O}(h)$ blowup even on `H_s` + `maxdim = 400`**: across 9 consecutive doublings ($h=2\to 512$), `p6-quad-m400` and `p5-quad-m400` follow $\mathrm{err} \approx 1.4\times 10^{-4}\,h$ while $\chi_{\text{stage}}$ inside `linsolve` stays modest (`99–234`) and `apply(H_s, c0)` saturates $\chi_{\text{state}} = 400$; resolved algebraically via Hairer–Wanner completion `:hw` / `:hw_auto` ([`docs/spectral.md`](../docs/spectral.md) §3.5).
  2. **Stage order `p = 3` falsified**: `2.04e-2` at $\tau = 1.0$ (`8×` above Zima et al.'s digitized peak), whereas order-$2p$ `p = 4` (`2.48e-3` at $\tau = 1.0$, `8.88e-4` at $\tau = 0.5$) matches the early-time peak.
  3. **Site-1 `nsweeps = 1` falsified on current stage-MPS layout**: all three single-sweep arms collapse (`0.83–0.996`), showing Zima et al.'s `111 s` walltime is not explained simply by setting `nsweeps = 1` with `Stage` at site 1.
  4. **Digitized paper profile & `diag-r2` motivation**: column-wise digitization of [`zima2026_fig1_crop.png`](../test/fig/assets/zima2026_fig1_crop.png) shows discontinuous panel-boundary jumps, intra-panel arches across `[32, 256]`, and flat late plateaus, motivating `diag-r2` (§5).

---

## 5. `diag-r2`: Hairer–Wanner Endpoint, 256-Point Interior & Residual Diagnostic (2026-12-04)

- **Status**: **Completed** across 6 parallel SLURM jobs (`18437737–18437742`) at $L=100, \tau_{\max}=1024, P=16$ (`H_s`, `cutoff = 1e-10`, `gmres_tol = 1e-6`, `maxdim = 200`, sequential QN, `ITE_SPECTRAL_INTERIOR = 16`, `ITE_SPECTRAL_DIAG = 1`) against symlinked `refs_cache_v3_n16.jls`. Results in [`cluster_results/paper-itensor-L100-P16-spectral-diag-p2/`](../cluster_results/paper-itensor-L100-P16-spectral-diag-p2/); logs in [`sd2-p4-hw-18437737.out`](../cluster_results/logs/sd2-p4-hw-18437737.out), [`sd2-p4-hwa-18437738.out`](../cluster_results/logs/sd2-p4-hwa-18437738.out), [`sd2-p4-hw3-18437739.out`](../cluster_results/logs/sd2-p4-hw3-18437739.out), [`sd2-p6-hw-18437740.out`](../cluster_results/logs/sd2-p6-hw-18437740.out), [`sd2-p6-hwa-18437741.out`](../cluster_results/logs/sd2-p6-hwa-18437741.out), [`sd2-p6-mod-18437742.out`](../cluster_results/logs/sd2-p6-mod-18437742.out).

| `ITE_SPECTRAL_TAG` | SLURM / Node (DMRG) | Config (`p / ep / sw / kr / maxdim`) | Walltime (`t / t_dmrg`) | Peak $\chi_{\text{stage}}$ / $\chi_{\text{state}}$ | $\tau = 0.5$ | $\tau = 1.0$ | $\tau = 4.0$ | $\tau = 16$ | $\tau = 64$ | $\tau = 1024$ (Peak) |
|---|---|---|---|---|---|---|---|---|---|---|
| `p4-hw` | `18437737` / `th-cl-rome05n1` (`107.39s`) | `4 / hw / 2 / 10 / 200` | `306.44 s` (`2.85×`) | `200` / `200` | `1.10e-3` | `2.54e-3` | `5.79e-3` | `9.77e-3` | `1.16e-2` | `1.21e-2` (`1.21e-2`) |
| `p4-hw-auto` | `18437738` / `th-cl-rome09n1` (`98.08s`) | `4 / hw_auto / 2 / 10 / 200` | **`175.81 s`** (`1.79×`) | `200` / `156` | `1.10e-3` | `2.54e-3` | `5.79e-3` | `1.85e-3` | `6.78e-4` | **`1.10e-4`** (`5.79e-3`) |
| `p4-hw-sw3` | `18437739` / `th-cl-naples06` (`127.89s`) | `4 / hw / 3 / 15 / 200` | `593.62 s` (`4.64×`) | `183` / `200` | `1.08e-3` | `2.58e-3` | `1.97e-3` | `3.29e-3` | `3.96e-3` | `3.98e-3` (`3.98e-3`) |
| `p6-hw` | `18437740` / `usm-cl-183r01` (`79.46s`) | `6 / hw / 3 / 15 / 200` | `244.50 s` (`3.08×`) | `167` / `183` | **`3.65e-4`** | **`4.29e-4`** | **`6.93e-4`** | `9.46e-4` | `1.05e-3` | `1.07e-3` (`1.07e-3`) |
| **`p6-hw-auto`** | `18437741` / `usm-cl-826bac02` (`108.20s`) | `6 / hw_auto / 3 / 15 / 200` | `284.20 s` (`2.63×`) | `161` / `113` | **`3.65e-4`** | **`4.29e-4`** | **`6.93e-4`** | **`1.49e-4`** | **`2.71e-4`** | **`1.10e-4`** (**`6.93e-4`**) |
| `p6-modal-diag` | `18437742` / `usm-cl-826bac02` (`98.48s`) | `6 / modal / 3 / 15 / 200` | `279.71 s` (`2.84×`) | `161` / `113` | `2.49e-3` | `4.64e-3` | `8.65e-4` | `2.00e-4` | `2.73e-4` | `1.10e-4` (`4.64e-3`) |

![diag-r2 Spectral Endpoint, Intra-Panel & Residual Diagnostic](../test/fig/figures/fig1_spectral_phase2_diag_L100.png)

- **Key Diagnostic Conclusions**:
  1. **`p6-hw-auto` is strictly Pareto-optimal across all 16 panels**: on the same `usm-cl-826bac02` node (`284.20s` vs `279.71s`, `2.63×` vs `2.84×` DMRG), `p6-hw-auto` (`:hw` on panels 1–8, switching to `:modal` at panel 9 where $h=4, \tau=8$) beats `p6-modal-diag` at **every** panel (`10.8×` lower at $\tau=1.0$, `6.7×` lower peak error, $\Delta E = 6.10\times 10^{-8}$, `χ_state = 113`).
  2. **Separation of post-solve `h H_s` noise vs. $|R_p(\infty)| = 1$ stiffness reflection**: switching `:quadrature -> :hw` cuts final error `97×` (`1.04e-1 -> 1.07e-3` at $p=6$), while pure `:hw` still plateaus above the ground-state floor (`1.07e-3`–`1.21e-2`, `χ_state = 183–200`) from non-L-stable reflection once $h\Lambda > 100$.
  3. **Odd-mode sweep sensitivity under `:hw`**: `p4-hw` (`sw=2, kr=10`) exhibits `7.7×` higher `rel_residual` at panel 7 (`2.08e-3` vs `2.70e-4` in `p4-hw-sw3`) because `:hw` sums odd Legendre modes $2(|c_1\rangle + |c_3\rangle)$.
  4. **Intra-panel geometry & asymptotic residual law**: 256-point `eval_stage_mps` curves reproduce panel-boundary jumps, `[16, 256]` arches, and flat late plateaus, while late-panel `rel_residual` obeys `~2.4e-4 * h` across P13–P16 (`cutoff = 1e-10` floor $\|H_s \delta c_0\| \sim 4.8\times 10^{-4}$).

---

## 6. Archived Historical SLURM Submission Commands (`v1`, `v2` & Diagnostic Runs)

```bash
# Historical v1 Fig. 1 & Fig. 2 baselines (refs_cache_n4.jls / refs_cache_n16.jls)
J1A=$(ITE_FIGS=1 ITE_TRAPEZOID_NS="4" ITE_SPECTRAL_PS="4,6" ITE_RUN_TDVP=0 \
  sbatch --parsable --job-name=fig1-qn-base hpc/paper.sbatch)
ITE_FIGS=1 ITE_TRAPEZOID_NS="8,16" ITE_SPECTRAL_PS="0" ITE_RUN_TDVP=0 ITE_N_REF=4 \
  sbatch --dependency=afterok:$J1A --job-name=fig1-qn-trap hpc/paper.sbatch

J2A=$(ITE_FIGS=2 ITE_TDVP_LOG_NS="0" \
  sbatch --parsable --job-name=fig2-qn-heun hpc/paper.sbatch)
ITE_FIGS=2 ITE_HEUN_NS="0" \
  sbatch --dependency=afterok:$J2A --job-name=fig2-qn-tdvp hpc/paper.sbatch

# Round 1 & Round 2 Spectral ablations (shared $OUT + refs_cache_n4.jls)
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
ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
  ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
  ITE_SPECTRAL_NSWEEPS=3 ITE_SPECTRAL_NSWEEPS_1SITE=0 ITE_SPECTRAL_KRYLOVDIM=15 \
  ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TAG=modal-tol6 sbatch --job-name=fig1-spec-tol6 hpc/paper.sbatch
ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="6" ITE_RUN_TDVP=0 \
  ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=modal ITE_SPECTRAL_SOLVER=coupled \
  ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_NSWEEPS_1SITE=1 ITE_SPECTRAL_KRYLOVDIM=15 \
  ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TOL_SWEEP1=1e-4 ITE_SPECTRAL_TAG=modal-hyb \
  sbatch --job-name=fig1-spec-hyb hpc/paper.sbatch
ITE_FIGS=1 ITE_TRAPEZOID_NS="0" ITE_SPECTRAL_PS="4" ITE_RUN_TDVP=0 \
  ITE_SPECTRAL_INIT=auto ITE_SPECTRAL_ENDPOINT=auto ITE_SPECTRAL_SOLVER=coupled \
  ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_NSWEEPS_1SITE=0 ITE_SPECTRAL_KRYLOVDIM=10 \
  ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_TAG=fast-v2 sbatch --job-name=fig1-spec-fast2 hpc/paper.sbatch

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

# diag-r2 Spectral diagnostic (reusing v3 refs_cache_v3_n16.jls)
export RUNS="$SCRATCH/imaginary_time_evo/runs/spectral-diag-phase2"
mkdir -p "$RUNS/paper-L100-P16-fig1-notdvp" logs
ln -sf "$SCRATCH/imaginary_time_evo/runs/paper-itensor-L100-P16-fig12-samenode/refs_cache_v3_n16.jls" \
       "$RUNS/paper-L100-P16-fig1-notdvp/refs_cache_v3_n16.jls"
ITE_FIGS=1 ITE_TRAPEZOID_NS=0 ITE_RUN_TDVP=0 ITE_SKIP_EXISTING=0 ITE_MAXDIM=200 \
  ITE_SPECTRAL_PS=4 ITE_SPECTRAL_ENDPOINT=hw_auto ITE_SPECTRAL_NSWEEPS=2 ITE_SPECTRAL_KRYLOVDIM=10 \
  ITE_SPECTRAL_TOL=1e-6 ITE_SPECTRAL_INTERIOR=16 ITE_SPECTRAL_DIAG=1 ITE_SPECTRAL_TAG=p4-hw-auto \
  sbatch --cpus-per-task=4 --mem=48G --time=02:00:00 hpc/paper.sbatch
```
