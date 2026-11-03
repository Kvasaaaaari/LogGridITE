# ITensor project — working folder

This folder is the **working area only**: your own scripts, notebooks and build
config. The upstream ITensor sources live **outside** it, in a separate library
area, so that `ls` here shows only work of your own.

| Purpose | Path |
|---|---|
| Working folder (your files) | `/Users/kvasaari/Documents/code_projects/imaginary_time_evo` |
| Upstream library sources | `/Users/kvasaari/Documents/code_projects/ITensor_libs` |

**Status: set up; benchmark scripts verified manually (no CI).** C++ library
builds and runs; the Julia environment installs from the Julia General registry
and passes the DMRG benchmark; the Python side is managed by uv.

**Project instructions** (development rules, including "check ITensors /
ITensorMPS / stdlib for an existing function before implementing one") are in
[AGENTS.md](AGENTS.md).

> **Note on older paths.** This project has been moved twice:
> `~/Documents/Python/ITensor_proj` → `~/Documents/Julia/ITensor_proj` →
> `~/Documents/code_projects/imaginary_time_evo` (with the library area moving
> alongside as `~/Documents/code_projects/ITensor_libs`). Any tool still holding an
> older path fails, and neither `~/Documents/Python/` nor `~/Documents/Julia/` exists
> any more. To leave a compatibility symlink for the previous name:
> `ln -s ~/Documents/code_projects/imaginary_time_evo ~/Documents/Julia/ITensor_proj`
> (after `mkdir -p ~/Documents/Julia`). See
> [Moving or renaming this project](#moving-or-renaming-this-project) if you move it again.

## Documentation map

| Document | Role |
|---|---|
| [PROJECT.md](PROJECT.md) | plan, baseline, milestones and open decisions |
| [000_Index_MOC.md](000_Index_MOC.md) | index of every note |
| [AGENTS.md](AGENTS.md) | coding and layout rules |
| [docs/trapezoid.md](docs/trapezoid.md) | implicit trapezoid step (Eq. 4) |
| [docs/spectral.md](docs/spectral.md) | spectral Gauss–Legendre step |
| [docs/heun.md](docs/heun.md) | explicit Heun comparison arm |
| [docs/benchmarks.md](docs/benchmarks.md) | Fig. 1 pilot: parameters, results, caveats |
| [test/README.md](test/README.md) | benchmark scripts, commands, environment split |
| [hpc/README.md](hpc/README.md) | LMU `kng` cluster runbook |
| [ref/README.md](ref/README.md) | reference code and investigations |

The algorithm sections in this README are short summaries.  The canonical
formulas, defaults, verification tables and caveats live in `docs/`; do not
add a second copy of a result table here.

## Library sources (`~/Documents/code_projects/ITensor_libs`)

Only the C++ library and the ITensorTDVP package keep a local checkout. The Julia
packages this folder uses (`ITensors`, `ITensorMPS`, `ITensorNetworks`) are
installed from the Julia General registry — see
[Julia environments](#julia-environments-verified) below.

| Directory | Upstream | Version / branch | HEAD | Upstream activity |
|---|---|---|---|---|
| `ITensor/` | `ITensor/ITensor` | branch `v3` (C++) | `ea88f512` | last commit 2023-08-28 |
| `ITensorTDVP.jl/` | `ITensor/ITensorTDVP.jl` | `0.4.10` (`main`) | `c1bba27` | last commit 2024-11-18 |

Both are full independent git checkouts with their own `origin` remote, clean
(no local modifications).

### Note: `NDTensors` is not installed separately

`NDTensors` was **moved into the `ITensors.jl` monorepo** back in 2021. The
standalone `ITensor/NDTensors.jl` repo is frozen at 0.1.32 (last commit
2021-12-06) and is **deprecated**; it was cloned initially and then removed, since
it is both unnecessary and actively harmful to a working environment — adding it
as a path dependency fails with an unsatisfiable-requirements error because
`ITensors.jl` requires `NDTensors = "0.4.32"`.

`NDTensors` is pulled in automatically as a dependency of `ITensors` (0.4.32, from
the registry, installed under `~/.julia/packages/NDTensors/`). It is still
recoverable from `~/.Trash/NDTensors.jl-deprecated-2021` if ever needed.

## Julia environments (verified)

The packages **cannot all share one environment** — their compat constraints
conflict, so two environments exist.

**1. This folder's environment** (`--project=.`) — `ITensors`, `ITensorMPS`,
`ITensorNetworks`, plus `KrylovKit` (used only for the exact sparse reference
of the Fig. 1 comparison), installed from the Julia General registry, which is the
[official install method](https://docs.itensor.org/ITensors/stable/getting_started/Installing.html)
(`pkg> add ITensors`). Run it from this folder:

```bash
cd /Users/kvasaari/Documents/code_projects/imaginary_time_evo
julia --project=. -e 'using ITensors, ITensorMPS, ITensorNetworks, KrylovKit'

julia --project=. -e 'using Pkg; Pkg.instantiate()'   # rebuild env from Project.toml
julia --project=. -e 'using Pkg; Pkg.update()'        # upgrade to newer releases
```

Verified: `ITensors 0.9.32` + `ITensorMPS 0.4.2` + `ITensorNetworks 0.22.0`
+ `KrylovKit 0.10.4`, all loaded from `~/.julia/packages/`, with the DMRG
benchmark below passing to machine precision on this environment.

`Project.toml` records **only package UUIDs — no absolute paths** — so the
environment is portable: on another machine `julia --project=. -e 'using Pkg;
Pkg.instantiate()'` reproduces it. That is deliberate: the previous setup pinned
the packages to git checkouts through a `[sources]` section of hard-coded absolute
paths, which broke whenever `ITensor_libs` moved.

**2. ITensorTDVP environment** — lives with its own package in the library area:

```bash
julia --project=/Users/kvasaari/Documents/code_projects/ITensor_libs/ITensorTDVP.jl -e 'using ITensorTDVP'
```

Verified: `ITensorTDVP 0.4.10` with `ITensors 0.6.23`. It needs its own environment
because it pins `ITensors = "0.6.10"` / `NDTensors = "0.3.31"`, incompatible with
the `ITensors 0.9.32` used by the others. It is registry-based too, and its
`Project.toml`/`Manifest.toml` contain no absolute paths.

> **Hacking on ITensor source?** Add a path override for just that package:
> `julia --project=. -e 'using Pkg; Pkg.develop(path="/path/to/ITensors.jl")'`.
> To undo it: `julia --project=. -e 'using Pkg; Pkg.free("ITensors")'`. The three
> Julia checkouts this folder used before the registry switch (`ITensors.jl/`,
> `ITensorMPS.jl/`, `ITensorNetworks.jl/` under `ITensor_libs`) were removed;
> re-clone from GitHub (`git clone https://github.com/ITensor/ITensors.jl`) if you
> want them back.

Julia itself was installed with juliaup (1.13.2, in `~/.juliaup/bin`, on `PATH` via
`~/.zshrc`, `~/.profile`, `~/.bash_profile`).

## C++ library (built and verified)

The C++ library builds with its own Makefile (`ITensor/INSTALL.md`); it does **not**
use CMake. `options.mk` is configured for this machine
(`clang++ -std=c++17 -fPIC -Wno-gcc-compat`, `PLATFORM=macos`, Accelerate framework).

```bash
cd /Users/kvasaari/Documents/code_projects/ITensor_libs/ITensor && make -j 1
```

Already built: `lib/libitensor.a` (10.8 MB) and `lib/libitensor-g.a` (debug), plus a
working `sample/dmrg` binary. A standalone test program compiled against the library
and ran correctly. The Makefile build is relocatable — moving the directory does not
require a rebuild.

To build your own program (put the source **here**, in the working folder):

```bash
LIB=/Users/kvasaari/Documents/code_projects/ITensor_libs/ITensor
clang++ -std=c++17 -fPIC -Wno-gcc-compat -I"$LIB" -O2 -DNDEBUG \
  mycode.cc -o mycode -L"$LIB/lib" -litensor -framework Accelerate
```

Optional HDF5: an HDF5 install is available from Anaconda. Uncomment
`HDF5_PREFIX=/opt/anaconda3` in `ITensor_libs/ITensor/options.mk` and rebuild to
write HDF5 files, which the Python `h5py` below can read.

## Python side (uv)

```bash
uv run python -c "import numpy, scipy, h5py, matplotlib; print('ok')"
uv add <package>          # add a runtime dependency
uv add --dev <package>    # add a dev dependency
uv sync                   # recreate .venv from pyproject.toml + uv.lock
uv run jupyter lab        # notebooks
```

Dependencies: `numpy`, `scipy`, `matplotlib`, `h5py`; dev group: `jupyterlab`,
`pytest`, `ruff`. Verified working (Python 3.12.13, numpy 2.5.4, scipy 1.18.1,
matplotlib 3.11.2, h5py 3.16.0, jupyterlab 4.6.4, pytest 9.1.1, ruff 0.17.0).

**Interpreter is uv-managed, not Anaconda.** `.python-version` pins `3.12.13`, and
`.venv` is built on uv's own CPython at
`~/.local/share/uv/python/cpython-3.12-macos-aarch64-none/` — verified to import
numpy/scipy/matplotlib/h5py with Anaconda entirely off `PATH`. Do not delete that uv
Python; `uv python install 3.12.13` restores it. Earlier the venv was linked to
`/opt/anaconda3/bin/python3` (only the packages were isolated), which made the whole
environment depend on the conda base install staying put.

**Why not the system Python?** The Anaconda `base` environment cannot run this
project: its `h5py` 3.14.0 is built against `hdf5` 1.14.5 but fails to load
(`Symbol not found: _H5Pget_fapl_ros3`), and it otherwise trails the venv (numpy
2.3.3, scipy 1.17.1, matplotlib 3.9.2, jupyterlab 4.2.5, pytest 7.4.4, no `ruff`).
Cross-version HDF5 was checked explicitly: files written by Anaconda's libhdf5
1.14.5 read correctly with the venv's h5py 3.16.0 (libhdf5 2.0.0).

**There is no official ITensor Python package**, so uv manages your own Python
analysis/plotting code, not ITensor itself. Two similarly named PyPI packages are
unrelated to the ITensor organization: `itensors` (0.1.3, abandoned third-party
port) and `itensorpy` (general relativity, a different project).

## Editor setup (VS Code)

`.vscode/` is committed, so opening this folder in VS Code gives a working setup
for all three languages (verified against VS Code 1.140.0).

| File | What it configures |
|---|---|
| `settings.json` | Julia executable + active environment, the uv `.venv` interpreter, C++ IntelliSense for the ITensor headers |
| `tasks.json` | Run/build tasks for all three languages |
| `launch.json` | Debug configurations: Julia, Python, C++ (lldb) |
| `extensions.json` | Recommended extensions |

**Extensions.** All the recommended ones are installed: `julialang.language-julia`
(1.249.2), `ms-python.python`, `ms-python.debugpy`, `ms-toolsai.jupyter` and
`ms-vscode.cpptools`. On another machine `extensions.json` makes VS Code offer
them automatically, or install the Julia one from a shell:

```bash
"/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code" \
  --install-extension julialang.language-julia
```

A freshly installed language extension only activates after
`Developer: Reload Window`.

**How each language finds its environment**

- **Julia** — the extension activates the environment of the workspace folder
  automatically because `Project.toml` sits at the root; `julia.environmentPath`
  pins it to `${workspaceFolder}` explicitly. `julia.executablePath` points at the
  juliaup shim. The **Julia env** button in the status bar shows which environment
  is active. Restart VS Code after changing either setting.
- **Python** — `python.defaultInterpreterPath` points at `.venv/bin/python` and
  `python.terminal.activateEnvironment` activates it in new terminals. This
  matters here: `~/.zshrc` puts `/opt/anaconda3/bin` first on `PATH`, so a bare
  `python` in a terminal is Anaconda's — whose `h5py` is broken.
- **C++** — cpptools is given `includePath` for
  `/Users/kvasaari/Documents/code_projects/ITensor_libs/ITensor` (that absolute path is
  machine-specific), plus `-std=c++17 -fPIC -Wno-gcc-compat -DNDEBUG` to match
  `test/cpp_dmrg/Makefile`.

**Tasks** (`Terminal → Run Task`; `Cmd+Shift+B` runs the default build):

| Task | Command |
|---|---|
| Julia: run DMRG benchmark (N=8) | `julia --project=. test/mps_bench/dmrg_heisenberg.jl 8` |
| Julia: instantiate environment | `julia --project=. -e 'using Pkg; Pkg.instantiate()'` |
| Julia: package status | `julia --project=. -e 'using Pkg; Pkg.status()'` |
| C++: build benchmark | `make` in `test/cpp_dmrg/` |
| C++: run benchmark (N=8) | `./heisenberg_dmrg 8` (depends on the build) |
| C++: clean | `make clean` in `test/cpp_dmrg/` |
| Python: uv sync | `uv sync` |
| Python: smoke test | `uv run python -c "import numpy, scipy, h5py, matplotlib; ..."` |
| Python: ruff check | `uv run ruff check .` |
| Python: pytest | `uv run pytest` — exits 5 ("no tests ran") until tests are added |

**Notebooks.** Python notebooks work already (the Jupyter extension picks up
`.venv`). Julia notebooks need `IJulia`, which is **not** installed:

```bash
julia -e 'using Pkg; Pkg.add("IJulia")'      # into the default env, not this project
```

Install it into the default Julia environment so it does not become a dependency
of this project. Because the kernel then starts in that default environment, the
first cell of an ITensor notebook should activate this project before loading the
packages:

```julia
using Pkg; Pkg.activate("/Users/kvasaari/Documents/code_projects/imaginary_time_evo")
using ITensors, ITensorMPS
```

**`code` on the command line** is not installed. Add it with `Cmd+Shift+P` →
`Shell Command: Install 'code' command in PATH`, after which `code .` opens this
folder directly.

## Moving or renaming this project

Current layout:

```
/Users/kvasaari/Documents/code_projects/
├── ITensor_libs/           C++ library (ITensor) + ITensorTDVP environment
└── imaginary_time_evo/     this working folder — Julia project, uv venv, tests
```

**The Julia and Python dependency setups need no edits to move**: the Julia
environment is registry-based and stores no absolute paths, and uv resolves `.venv`
relative to the project. What does need attention:

| # | What breaks | Fix |
|---|---|---|
| 1 | `.venv/bin/*` launcher scripts (`jupyter`, `pytest`, ... — 41 files) embed the absolute venv path in their shebang | `uv sync --reinstall` (or `rm -rf .venv && uv sync`) |
| 2 | `ITensor/this_dir.mk` — a generated file recording the library's absolute path | rewrite that one line (below). **Do not** run `make` in the library just for this: its `configure` step rewrites `itensor/config.h` and triggers a full library rebuild, which the already-built `libitensor.a` does not need |
| 3 | Absolute paths quoted earlier in this README | update them — see the list below |
| 4 | VS Code "recent folders" entries | harmless; just reopen the folder |

`test/cpp_dmrg/Makefile` and `.vscode/settings.json` derive the library location from the
project's own location (`../../ITensor_libs/ITensor`), so they survive a rename.
`test/cpp_dmrg/Makefile` still honours an explicit override: `make LIBRARY_DIR=/path/to/ITensor`.

### Procedure (for the next move)

```bash
# 0. quit VS Code and any running Julia / Python jobs, and cd out of the tree
mv /Users/kvasaari/Documents/code_projects /Users/kvasaari/Documents/<NewParent>
mv /Users/kvasaari/Documents/<NewParent>/imaginary_time_evo \
   /Users/kvasaari/Documents/<NewParent>/<NewName>

cd /Users/kvasaari/Documents/<NewParent>/<NewName>
uv sync --reinstall
echo "THIS_DIR=$(cd ../ITensor_libs/ITensor && pwd)" > ../ITensor_libs/ITensor/this_dir.mk

grep -rn "Documents/code_projects" . --exclude-dir=.venv --exclude-dir=.git

julia --project=. test/mps_bench/dmrg_heisenberg.jl 8   # expect -3.374932598688
cd test/cpp_dmrg && make && ./heisenberg_dmrg 8          # expect -3.374932598688
```

This is exactly the sequence applied for the `Julia` → `code_projects` and
`ITensor_proj` → `imaginary_time_evo` rename.

`~/Documents` is **not** iCloud-synced, so `mv` inside it is an instant local rename,
not a re-upload.

### The three names

| Layer | Current value | What a rename touches |
|---|---|---|
| parent folder | `code_projects` | `mv`, plus the absolute paths listed below |
| project folder | `imaginary_time_evo` | `mv`, plus the same paths |
| project name string | `itensor-proj` in `pyproject.toml`; the README title | cosmetic, no functional effect |

A possible future project name is **`Telum`**. Nothing in the Julia or Python
dependency setup encodes the folder name, so renaming again is cheap — only the
absolute paths in this README need updating: the table at the top, the Julia/C++/uv
command examples, the notebook `Pkg.activate` example, the C++ compile snippet, and
the `Quick status check` block at the end.

## DMRG benchmark (`test/`)

`test/` holds a verified Heisenberg-model DMRG benchmark for **N = 8** sites, in
both Julia and C++ — see [test/README.md](test/README.md):
`mps_bench/` (Julia MPS benchmarks), `fig/` (Fig. 1 comparison),
`cpp_dmrg/` (C++). Since 2^8 = 256, the
exact ground-state energy is obtained by dense diagonalization, and both
implementations reproduce it (`-3.374932598688`) to machine precision.

```bash
julia --project=. test/mps_bench/dmrg_heisenberg.jl 8   # Julia / ITensorMPS
cd test/cpp_dmrg && make && ./heisenberg_dmrg 8          # C++ / ITensor
```

## Implicit trapezoid step (`src/`)

`src/trapezoid.jl` implements Eq. (4) of Zima et al., arXiv:2606.02930
(implicit trapezoid imaginary-time step on an MPS), following the paper's
Appendix B and the ITensor/ITensorMPS interface:

```julia
include("src/trapezoid.jl")
using .Trapezoid

res = trapezoid_step(H, ψ, Δτ;
                     shift = E0,          # shift H -> H - E0 (ground state at 0)
                     maxdim = 200, cutoff = 1e-10,
                     nsweeps = 1, krylovdim = 10)
ψ = res.state
```

The step forms `b = (I - Δτ/2 H_s)|ψ>` with the density-matrix MPO-MPS
product, then solves `(I + Δτ/2 H_s)|x> = |b>` with ITensorMPS's exported
`linsolve`, where `H_s = H - shift*I`, the library's two-site DMRG-style
solver: `b` is projected into the same basis as
`x`, each local problem is solved with KrylovKit's GMRES (one Krylov subspace
of size 10), and the solution is truncated by discarded weight.  The linear
solver is not reimplemented here.  A `shift` keyword implements the paper's
`H -> H - E_k`, and `normalize_state = true` gives the normalization used in
the Anderson/METTS runs.  Both dense and QN-conserving site indices are
supported.

The verification/benchmark on a small Heisenberg chain (dense-ED reference,
single-step residual, QN consistency, full evolution and convergence in the
number of steps per panel) is

```bash
julia --project=. test/mps_bench/trapezoid_heisenberg.jl 10 4 10
```

See [docs/trapezoid.md](docs/trapezoid.md) for a detailed explanation of the
algorithm, the formulas and the function reference.  The
numerical-linear-algebra background — QR, Householder reflectors,
conditioning, and the iterative solvers — now lives in the separate
[numerical-linalg review](../numerical_linalg_review/README.md); see its
[PROJECT.md](../numerical_linalg_review/PROJECT.md).  The original
hand-written two-site DMRG-GMRES linear solver (removed from the production
path in favour of `ITensorMPS.linsolve`) is kept as reference code in
[ref](ref/README.md), together with its formulas and a comparison to the
library solver; the same folder has the investigation of ITensor's
QN/symmetry protection in
[ref/itensor_symmetry.md](ref/itensor_symmetry.md).  The
verification/benchmark checks and reference output are in
[test/mps_bench/README.md](test/mps_bench/README.md#implicit-trapezoid-step-trapezoid_heisenbergjl).

## Spectral (Gauss–Legendre) step (`src/spectral.jl`)

`src/spectral.jl` implements the higher-order spectral variant described in
the Method section of Zima et al.: per panel, the state is expanded in
Legendre polynomials, the integral equation is enforced at the
Gauss–Legendre nodes, and a single linear system is solved for the Legendre
coefficients.  The coefficient vector is an MPS on `L+1` sites (the extra
stage site has dimension `p`), the operator is an MPO of bond dimension
`D+1`, and the solve again delegates to `ITensorMPS.linsolve`:

```julia
include("src/spectral.jl")
using .Spectral

res = spectral_step(H, ψ, h; p = 4, shift = E0,
                    maxdim = 200, cutoff = 1e-10,
                    nsweeps = 10, krylovdim = 30)
ψ = res.state
```

`p = 1` reduces exactly to the implicit midpoint/trapezoid step.  The stage
formulation is dense-only (the extra stage index is a dense `Index(p)`); the
trapezoid step remains the QN-conserving path.

The verification/benchmark (dense-ED reference, dense coefficient solve,
`p=1,2,4,6` convergence, tight-truncation comparison) is

```bash
julia --project=. test/mps_bench/spectral_heisenberg.jl 10 10 4
```

See [docs/spectral.md](docs/spectral.md) for the derivation and
[test/mps_bench/README.md](test/mps_bench/README.md#spectral-gausslegendre-step-spectral_heisenbergjl)
for the results.

## Explicit Heun comparison (`src/heun.jl`)

`src/heun.jl` implements the explicit predictor–corrector step used as the
comparison arm in the paper's Fig. 2:

```julia
include("src/heun.jl")
using .Heun

res = heun_step(H, ψ, Δτ; shift = E0, maxdim = 200, cutoff = 1e-10)
ψ = res.state
```

Heun needs two MPO applications per step and no linear solve.  It is second
order but only conditionally stable, `Δτ*λ_max <= 2`, and not A-stable; the
log-grid experiment fails once every step is above that threshold.  See
[docs/heun.md](docs/heun.md) for the derivation, the stability polynomial and
the caveats, and
[test/mps_bench/README.md](test/mps_bench/README.md#explicit-heun-step-heun_heisenbergjl)
for the recorded numbers.

## Fig. 1 comparison (`test/fig/compare_heisenberg.jl`)

A small-system **structural pilot** of Fig. 1 (default `N = 16`), not the
paper's parameter set: CPU time versus τ,
bond dimension inset, and overlap error versus the exact evolved state,
comparing TDVP (uniform `Δτ=0.1`), trapezoid `n=4`, and spectral `p=4,5` (plus
a tight-truncation spectral curve).

```bash
julia --project=. test/fig/compare_heisenberg.jl 16 20 8
```

The TDVP curve is produced by the separate `ITensorTDVP` environment
(`ITensorTDVP 0.4.10` pins `ITensors 0.6.23`), spawned as a subprocess by the
driver.  `P=8` panels are used so that the first trapezoid step is small
enough at early τ.  The exact reference is `KrylovKit.exponentiate` on the
sparse `2^N` Hamiltonian.  A tight-truncation spectral curve
(`cutoff=1e-14`) is included to expose the high-order accuracy.  Outputs:

```
test/fig/data/compare_N16.png
test/fig/data/compare_N16.pdf
test/fig/data/*.csv
```

See [test/fig/README.md](test/fig/README.md) for the runner and
[docs/benchmarks.md](docs/benchmarks.md) for the parameters, the five final
numbers and the caveats.

## Known system gotcha

`~/.tcshrc` is owned by `root` and cannot be written by your user. The juliaup
installer treats any un-editable shell profile as fatal and **aborts the entire
install silently** — it prints a success-looking message but installs nothing. The
fix used here was `--add-to-path no`, then adding the PATH line to the writable
profiles manually. Fixing ownership (`sudo chown $(whoami) ~/.tcshrc`) would make
future installers work unaided.

## Quick status check

```bash
LIBS=/Users/kvasaari/Documents/code_projects/ITensor_libs
for r in ITensor ITensorTDVP.jl; do
  printf '%-20s %s dirty=%s\n' "$r" \
    "$(git -C "$LIBS/$r" rev-parse --short HEAD)" \
    "$(git -C "$LIBS/$r" status --porcelain | wc -l | tr -d ' ')"
done

cd /Users/kvasaari/Documents/code_projects/imaginary_time_evo
julia --project=. -e 'using Pkg; Pkg.status()'                    # Julia (registry)
julia --project=. test/mps_bench/dmrg_heisenberg.jl 8             # DMRG benchmark
uv run python -c "import numpy, scipy, h5py, matplotlib; print('python ok')"
```
