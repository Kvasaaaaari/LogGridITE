# Fig. 1 & Fig. 2 comparison (`compare_heisenberg.jl`)

Reproduces the structure and curves of **Fig. 1** and **Fig. 2** of J. P. Zima et al.
(*Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids*,
arXiv:2606.02930) for the 1D spin-$1/2$ antiferromagnetic Heisenberg chain with open
boundary conditions ($J = 1$), scaling seamlessly from workstation checks ($N = 16$,
$\tau_{\max} = 20$, $P = 8$) to full paper scale ($N = 100$, $\tau_{\max} = 1024$,
$P = 16$) without any $\mathcal{O}(2^N)$ exact-diagonalization or state-vector operations:

- **Ground-state energy $E_0$ and spectral width $\Lambda$**: $E_0$ is computed via
  two-site DMRG (`ITensorMPS.dmrg` in `dmrg_ground_state`), and $E_{\max} = (N-1)/4$ is
  the exact ferromagnetic eigenvalue, giving $\Lambda = E_{\max} - E_0$ and the explicit
  Heun stability threshold $\Delta\tau_{\text{crit}} = 2 / \Lambda$.
- **High-precision MPS reference trajectory $|\psi_{\text{ref}}(\tau)\rangle$**: evolved
  on the MPS manifold (`maxdim_ref = 400`, `cutoff_ref = 1e-12`) across the union of the
  finest $n_{\text{ref}} = 16$ logarithmic sub-grid and uniform-TDVP checkpoints.
  Overlap error is evaluated in $\mathcal{O}(N \chi^3 d)$ via `inner(ψ, ψ_ref)`.
- **Fig. 1 curves**:
  - **Uniform 2-site TDVP** ($\Delta\tau = 0.1$, in-process `ITensorMPS.tdvp`),
  - **Implicit Trapezoid** ($n \in \{4, 8, 16\}$ uniform substeps per panel),
  - **Spectral Gauss–Legendre collocation** ($p \in \{4, 6\}$, one linear system per panel,
    solved in the preconditioned Legendre mode basis $\tilde{S} = V^{-1} S$).
- **Fig. 2 curves** ($n \in \{2, 4, 8, 16\}$ steps per panel on the logarithmic grid):
  - **Top panel — Explicit Heun** (`heun_step`), alongside the theoretical stability
    thresholds $\Delta\tau = 2 / \Lambda$,
  - **Bottom panel — Logarithmic-grid 2-site TDVP** (`ITensorMPS.tdvp` with step $h_j / n$).

Algorithm docs: [`docs/trapezoid.md`](../../docs/trapezoid.md),
[`docs/spectral.md`](../../docs/spectral.md),
[`docs/heun.md`](../../docs/heun.md).  The canonical record of parameters and results is
[`docs/benchmarks.md`](../../docs/benchmarks.md) (with workstation details in
[`docs/benchmarks_pilot_L16.md`](../../docs/benchmarks_pilot_L16.md) and cluster paper-scale details in
[`docs/benchmarks_paper_L100.md`](../../docs/benchmarks_paper_L100.md)).

## Files

| File | What |
|---|---|
| `compare_heisenberg.jl` | unified Fig. 1 & Fig. 2 driver: DMRG $E_0$, high-precision MPS reference $|\psi_{\text{ref}}(\tau)\rangle$, Trapezoid ($n=4,8,16$), Spectral ($p=4,6$), in-process Uniform TDVP, Explicit Heun ($n=2,4,8,16$), and Log-Grid TDVP ($n=2,4,8,16$) |
| `plot_compare.py` | reads CSVs from a run directory and writes `fig1_compare_N<N>.png/.pdf`, `fig1_loglog_N<N>.png/.pdf`, and `fig2_compare_N<N>.png/.pdf` |
| `data/` | workstation pilot ($N=16$) CSVs and generated plots |
| `figures/` | consolidated PNG/PDF figures and paper comparison plots for both $L=16$ and $L=100$ |

## Run

Workstation validation ($N = 16, \tau_{\max} = 20, P = 8$):

```bash
julia --project=. test/fig/compare_heisenberg.jl 16 20 8 test/fig/data
```

Paper-scale HPC configuration ($N = 100, \tau_{\max} = 1024, P = 16$):

```bash
julia --project=. test/fig/compare_heisenberg.jl 100 1024 16 test/fig/data_L100
```

Environment variable overrides:
- `ITE_REF_MODE=hybrid|tdvp|spectral` (default `hybrid`: 2-site TDVP for $\delta\tau \le 0.05$, $p=4$ spectral with `cutoff = 1e-12, maxdim = 400` for $\delta\tau > 0.05$)
- `ITE_OVERLAP_METRIC=paper|fidelity_sq` (default `paper`: $\sqrt{1 - |\langle\psi|\psi_{\text{ref}}\rangle|}$)
- `ITE_FIGS=both|1|2` (default `both`)
- `ITE_MAXDIM=200`, `ITE_CUTOFF=1e-10`, `ITE_MAXDIM_REF=400`, `ITE_CUTOFF_REF=1e-12`

The plot script can be rerun standalone:

```bash
.venv/bin/python test/fig/plot_compare.py test/fig/data 16 20
```

### Optional Cloud Offload via `google-colab-cli` (Memory $> 16\text{ GiB}$ / Background Sweeps)

For CPU workloads exceeding local `16 GiB` RAM (up to `50 GiB`, e.g., $N \approx 20\text{--}60$ or high-`maxdim` sweeps), `x86_64`+`MKL` tests, or multi-parameter background sweeps to spare local workstation load, runs can be offloaded headlessly to Google Colab using [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (installed locally via `uv tool install google-colab-cli`). Note that **Apple M4 is $\sim 2.7\times$ faster** per run than Colab High-RAM CPU (EPYC 7B12), and cold setup takes $\sim 1.8\text{ min}$, so keep single-shot $N \le 16$ runs local. Under **Google AI Pro** (`200 CU` observed), High-RAM CPU burns `0.26 CU/hr` (`0.08 CU/hr` Standard CPU; `1.15 CU/hr` `T4` GPU).

> **Notes:**
> - `--auth=oauth2` is the CLI default (Keychain-cached); global flags like `--auth` must precede the subcommand (`colab --auth=oauth2 new ...`).
> - Never use `colab drivemount` from headless agents (it blocks on interactive browser consent); transfer code/results as tarballs via `colab upload` / `colab download`.
> - Prefer `colab ssh -s <name> -- "<cmd>" </dev/null` for shell/Julia commands; if SSH hits 429 connection limits, fall back to `colab exec -s <name> --timeout 0` (the default `30s` idle timeout fails quiet Julia runs).

```bash
# 1. Provision a named 50 GiB high-memory CPU session
colab new -s ite-bench --high-mem

# 2. Package and upload code (avoids interactive drivemount)
tar -czf /tmp/ite_bundle.tar.gz Project.toml Manifest.toml src test/mps_bench test/fig/compare_heisenberg.jl test/fig/plot_compare.py
colab upload -s ite-bench /tmp/ite_bundle.tar.gz /content/ite_bundle.tar.gz

# 3. Install exact Julia 1.13.2 and unpack (once per session)
colab ssh -s ite-bench -- "mkdir -p /content/imaginary_time_evo && \
  tar -xzf /content/ite_bundle.tar.gz -C /content/imaginary_time_evo && \
  curl -fsSL https://install.julialang.org | sh -s -- -y --default-channel 1.13.2" </dev/null

# 4. Instantiate, run benchmark + plotting, and download outputs
colab ssh -s ite-bench -- "cd /content/imaginary_time_evo && \
  ~/.juliaup/bin/julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' && \
  ~/.juliaup/bin/julia --project=. test/fig/compare_heisenberg.jl 16 20 8 /content/out && \
  python3 test/fig/plot_compare.py /content/out 16 20 && \
  tar -czf /content/out.tar.gz -C /content out" </dev/null
colab download -s ite-bench /content/out.tar.gz ./colab_out.tar.gz

# 5. Inspect compute-unit burn rate / balance and tear down the session when done
colab usage
colab stop -s ite-bench
colab sessions
```
