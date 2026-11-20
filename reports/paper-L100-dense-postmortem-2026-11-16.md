# Historical Snapshot & Postmortem: Initial Dense $L = 100$ Reproduction (2026-11-12)

> [!NOTE]
> **Status: Superseded Historical Record (Read-Only Snapshot)**  
> This report archives the original November 11–12 dense-tensor (`conserve_qns = false`) $L = 100$ campaign previously recorded in `docs/benchmarks_paper_L100.md`, together with the root-cause postmortem diagnosing all runtime and accuracy discrepancies against Zima et al. (arXiv:2606.02930).  
> The canonical active paper-scale record has been superseded by the $U(1)$ quantum-number block-sparse campaign in [`docs/benchmarks_paper_L100.md`](../docs/benchmarks_paper_L100.md).

---

## 1. Historical Physical Model and Archived Runs

- **Model**: 1D spin-$1/2$ antiferromagnetic Heisenberg chain ($J = 1$, OBC, $L = 100$), initial Néel product state $|\uparrow\downarrow\uparrow\downarrow\dots\rangle$, **dense site indices** (`conserve_qns = false`).
- **DMRG baseline**: $E_0 = -44.127739567990$ ($\chi_{\text{gs}} = 200$, $141.28\text{ s}$), $E_{\max} = +24.75$, $\Lambda = 68.877739567990$, $\Delta\tau_{\text{crit}} = 2/\Lambda = 0.029036957388$.
- **Archived data directories**:
  - Fig. 1 (`P = 16, τ_max = 1024`): [`cluster_results/paper-L100-P16-fig1-notdvp-dense/`](../cluster_results/paper-L100-P16-fig1-notdvp-dense/)
  - Fig. 2 (`P = 8, τ_max = 20`): [`cluster_results/paper-L100-P8-fig2-dense/`](../cluster_results/paper-L100-P8-fig2-dense/)
  - Raw SLURM logs: [`cluster_results/logs/fig1-spectral-17925918.out`](../cluster_results/logs/fig1-spectral-17925918.out), [`fig1-trap16-17925967.out`](../cluster_results/logs/fig1-trap16-17925967.out), [`fig1-trap16-17929578.out`](../cluster_results/logs/fig1-trap16-17929578.out)

---

## 2. Recorded Dense Fig. 1 Results ($L = 100, \tau_{\max} = 1024, P = 16$)

| Method / Arm | Panels / Steps | Status | CPU Walltime | Final Energy $E(\tau=1024)$ | Final Overlap Error |
|---|---|---|---|---|---|
| **Trapezoid ($n=4$)** | 16 panels / 64 steps | Completed (locked at $\chi=200$) | `2949.35 s` (~49.2 min) | `-44.127723165795` | `1.5135e-3` |
| **Trapezoid ($n=8$)** | 16 panels / 128 steps | Completed (locked at $\chi=200$) | `5241.67 s` (~87.4 min) | `-44.127720297656` | `1.8051e-3` |
| **Trapezoid ($n=16$)** | 16 panels / 256 steps | Completed (locked at $\chi=200$) | `9455.09 s` (~2.63 h) | `-44.127723407214` | `1.6952e-3` |
| **Spectral ($p=4$)** | 16 panels / 16 steps | Completed | `1134.81 s` (~18.9 min) | `-44.127739807734` | `1.4997e-4` |
| **Spectral ($p=6$)** | 16 panels / 16 steps | Completed | `1350.46 s` (~22.5 min) | `-44.127739811629` | `1.3392e-4` |
| **Uniform TDVP ($\Delta\tau=0.1$)** | 10,240 steps | Skipped | $> 25\text{ h}$ | — | — |

![Archived Dense Fig. 1 Side-by-Side Comparison](../cluster_results/paper-L100-P16-fig1-notdvp-dense/fig1_paper_vs_repro_N100.png)

---

## 3. Recorded Dense Fig. 2 Results ($L = 100, \tau_{\max} = 20, P = 8$)

| Explicit Heun Arm | Step Size $\Delta\tau$ | First Crossing $\tau_{\text{crit}}$ | Blowup Characteristic |
|---|---|---|---|
| $n = 2$ | $h_j / 2$ | $\tau = 0.0781$ (Panel 1, $dt = 0.0781 > 0.0290$) | Immediate step-1 instability; error $\to 1.0$ |
| $n = 4$ | $h_j / 4$ | $\tau = 0.0391$ (Panel 1, $dt = 0.0391 > 0.0290$) | Immediate step-1 instability (`err = 0.0788`), blowup $\to 1.0$ |
| $n = 8$ | $h_j / 8$ | $\tau = 0.3516$ (Panel 4, $dt = 0.0391 > 0.0290$) | Pre-collapse oscillations, blowup $\to 1.0$ at $\tau \sim 2.0$ |
| $n = 16$ | $h_j / 16$ | $\tau = 0.6641$ (Panel 5, $dt = 0.0391 > 0.0290$) | Pre-collapse oscillations, blowup $\to 1.0$ at $\tau \sim 3.75$ |

![Archived Dense Fig. 2 Side-by-Side Comparison](../cluster_results/paper-L100-P8-fig2-dense/fig2_paper_vs_repro_N100.png)

---

## 4. Root-Cause Postmortem & Verification Against the 2026-11-17 QN Campaign

Four coupled numerical and engineering defects caused the discrepancies in Section 2 and Section 3 above. Each root cause was isolated and verified in [`docs/benchmarks_paper_L100.md`](../docs/benchmarks_paper_L100.md):

### 4.1 Why Dense `Trapezoid` Locked at `maxdim = 200` and Lost $O(n^{-2})$ Separation
- **Mechanism**: The implicit trapezoid amplification factor $R_{\text{trap}}(z) = \frac{1 - z/2}{1 + z/2}$ ($z = \lambda \Delta\tau$) is A-stable but **not L-stable**: for high-energy eigenmodes in the stiff regime ($\Delta\tau \Lambda \gg 2$, reaching $z \sim 10^2\text{--}10^3$ on late panels), $\lim_{z\to\infty} R_{\text{trap}}(z) = -1$.
- **Trigger**: [`src/trapezoid.jl`](../src/trapezoid.jl) first formed the explicit right-hand side $|b\rangle = (\hat{I} - \frac{\Delta\tau}{2}\hat{H}_s)|\psi\rangle$, which explicitly multiplied any tiny residual high-energy mode by $\frac{\Delta\tau}{2}\lambda \gg 1$. Seeding `ITensorMPS.linsolve` directly with this high-energy-amplified `x0 = copy(b)` alongside **`nsweeps = 1`**, **`normalize_state = false`**, and **dense (`conserve_qns = false`) tensors** prevented the single two-site sweep from fully inverting $(\hat{I} + \frac{\Delta\tau}{2}\hat{H}_s)$. Once residual volume-law excited weight hit `maxdim = 200` at $\tau \approx 8$, every subsequent stiff step re-injected un-damped high-energy entanglement, pinning $\chi = 200$ and stalling overlap error at `1.5–1.8e-3` across all $n \in \{4, 8, 16\}$.
- **Fix & Result**: Adding `init_guess = :auto` (switching `x0` to the uncontaminated `copy(ψ)` whenever $\frac{\Delta\tau}{2}|\text{shift}| > 1$), setting `nsweeps = 2` and `normalize_state = true`, and enabling `conserve_qns = true` eliminated the `maxdim = 200` lock-in completely: $\chi_{\max}$ stabilizes at **`108`**, final overlap error drops **20×** to **`7.6–7.8e-5`**, and runtime drops **4.5×–7.1×** (`414 s`, `1133 s`, `2107 s`).

### 4.2 Why `Spectral` Took `1135–1350 s` (~10× Paper CPU Time) and Hid the $\chi_{\max} \approx 200$ Peak
- **Two causes**:
  1. **Missing $U(1)$ symmetry block-sparsity & dense `OPENBLAS_NUM_THREADS=1`**: Because `spectral_step` originally rejected `hasqns(H)`, the dense `Stage` solve operated on unblocked $\mathcal{O}(\chi^3)$ tensors (`chi_stage = 200` internally during transient panels $\tau \in [4, 64]$) while `hpc/paper.sbatch` pinned OpenBLAS to 1 thread. Adding a zero-charge `Stage` index (`Index([QN() => p], "Stage")`) cut `Spectral (p=4, 6)` runtime down to **`569–641 s`** (and **`22.5–35×`** fewer sweeps/work in sequential QN mode).
  2. **Post-slice bond-dimension reporting**: The driver recorded `maxlinkdim(ψb)` (after projecting out `t => 1` and re-truncating) rather than `maxlinkdim(Ψ)` inside `linsolve`. Recording `chi_stage = maxlinkdim(Ψ)` directly reproduces the paper's Fig. 1 inset: `χ_stage` rises to `200` across the multi-modal transient $\tau \in [4, 64]$ and collapses back to `109` (`χ_state = 101`) once higher Legendre modes $|c_{\mu \ge 1}\rangle \to 0$ in the ground state.

### 4.3 Block-Sparse Multithreading Pitfall Discovered During QN Bring-Up (`6×–31×` Slowdown)
- Initial $L=100$ QN jobs (`JULIA_NUM_THREADS=16` + `ITensors.enable_threaded_blocksparse()`) slowed `ref checkpoint 32/64` by **6.2×** (`739.83 s` vs. `118.76 s`) before being cancelled (`logs/fig1-qn-base-18026685` replaced the cancelled attempt).
- Local microbenchmarks on $N = 20$ (`BLAS = 1`, `Strided` disabled) quantified why `NDTensors` `threaded_threads` / `threaded_folds` underperforms on 1D chains at $\chi \le 200$ (where $S^z$ sub-blocks have dimension $\chi_b \lesssim 50$):

| Configuration ($N=20$) | QN (`threaded=true`, `-t 4`) | QN (`threaded=false`) | Dense (`BLAS=1`) | Dense (`BLAS=4`) |
|---|---|---|---|---|
| `spectral_step` ($\chi = 51$) | `9.848 s` | **`0.808 s`** (`12.2×` faster) | `0.347 s` | `3.700 s` |
| `trapezoid_step` ($\chi = 150$) | `13.141 s` | **`0.423 s`** (**`31.1×` faster**) | `1.915 s` (`4.5×` slower than QN) | `9.651 s` |

- Resolution: Keep `ITE_THREADED_BLOCKSPARSE=0` (`disable_threaded_blocksparse()`, `BLAS=1`, `JULIA_NUM_THREADS=1`) by default (`ref/itensor_symmetry.md` §8.3).

### 4.4 Why Archived Fig. 2 Thresholds Were Inverted and Log-Grid TDVP Timed Out
- **Grid mismatch (`P = 8, τ_max = 20`)**: With $h_1 = 20 / 2^7 = 0.15625$ (5× coarser than the paper's $P = 16, \tau_{\max} = 1024 \implies h_1 = 0.03125$), `Heun` $n=2$ and $n=4$ exceeded $\Delta\tau_{\text{crit}} = 0.02904$ on step 1. Switching `hpc/paper.sbatch` defaults to `TAU_MAX=1024, P=16` restored the exact sequential threshold ordering across Panels 3–6.
- **Unbounded Log-grid TDVP past $dt = 2.0$ breakdown**: Without an error-threshold early stop, `KrylovKit.exponentiate` saturated `maxiter = 100` Krylov restarts at $dt = 4\text{--}32$ ($\sim 1\text{ hr}$ per panel), exceeding the `8 h` SLURM limit before reaching $n=8, 16$. Adding `ITE_TDVP_LOG_STOP_ERR=0.2` cleanly halts each curve at $dt = 2.0$ ($\tau = 6, 10, 18, 34$), aligning with the paper's halting points and completing the full 4-curve run in ~27 minutes.
