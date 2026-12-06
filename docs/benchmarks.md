# Benchmarks Index: Imaginary Time Evolution Reproductions

Canonical hub for Zima et al. ([arXiv:2606.02930](https://arxiv.org/abs/2606.02930)) benchmark reproductions.

- **Paper-Scale Reproduction ($L = 100, \tau_{\max} = 1024, P = 16$, $U(1)$ QN):** [`docs/benchmarks_paper_L100.md`](benchmarks_paper_L100.md)
- **Driver & Plotting:** [`test/fig/README.md`](../test/fig/README.md), [`test/fig/compare_heisenberg.jl`](../test/fig/compare_heisenberg.jl)
- **Cluster Runbook:** [`hpc/README.md`](../hpc/README.md), [`hpc/paper.sbatch`](../hpc/paper.sbatch), [`hpc/paper_samenode.sbatch`](../hpc/paper_samenode.sbatch)
- **Small-System ED Checks ($L \le 12$):** [`test/runtests.jl`](../test/runtests.jl), [`test/mps_bench/README.md`](../test/mps_bench/README.md)
- **Archived Phase 1 Ablations & Dense Postmortem:** [`reports/paper-L100-phase1-ablations-2026-12-04.md`](../reports/paper-L100-phase1-ablations-2026-12-04.md), [`reports/paper-L100-dense-postmortem-2026-11-16.md`](../reports/paper-L100-dense-postmortem-2026-11-16.md)

## Notation: $L$ vs $N$

- **$L$** denotes chain length in docs and formulas; **$N$** is retained in CLI arguments and CSV column headers (`N,tau_max,P,...`) for backwards compatibility.

## Paper-Scale Baseline Summary ($L = 100$, $U(1)$ QN, `th-cl-rome05n1`, `18438277`)

- $E_0 = -44.127739892938$ ($\chi_{\text{gs}} = 182$), $E_{\max} = +24.75$, $\Lambda = 68.877739892938$, $\Delta\tau_{\text{crit}} = 2/\Lambda = 0.029036957413$.
- **Fig. 1 (`cluster_results/paper-itensor-L100-P16-fig1-final/`):** `Spectral p=6 hw_auto` (`299.58 s`, peak `6.93e-4`, final `1.10e-4`) is `3.14×` faster than `Trap n=16` (`941.68 s`) and faster than `Trap n=4 sw=2` (`306.48 s`).
- **Fig. 2 (`cluster_results/paper-L100-P16-fig2/`):** Explicit Heun crosses $\Delta\tau_{\text{crit}}$ sequentially on Panels 3–6; pre-shifted $H_s$ Log-Grid TDVP holds cleanly through `dt = 4.0` before collapsing at `dt = 8.0`.
