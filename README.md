# ITensor project — working folder

This folder is the **working area only**: your own scripts, notebooks and build
config. The upstream ITensor sources live **outside** it, in a separate library
area, so that `ls` here shows only work of your own.

| Purpose | Path |
|---|---|
| Working folder (your files) | `/Users/kvasaari/Documents/Julia/ITensor_proj` |
| Upstream library sources | `/Users/kvasaari/Documents/Julia/ITensor_libs` |

**Status: set up and verified.** C++ library builds and runs; the Julia
environment installs from the Julia General registry and passes the DMRG
benchmark; the Python side is managed by uv.

> **Note on the old path.** This project was originally opened as
> `~/Documents/Python/ITensor_proj`. That folder was renamed to `~/Documents/Julia/`,
> so the canonical path is now `~/Documents/Julia/ITensor_proj`. The old
> `~/Documents/Python/` directory **no longer exists**, so anything still holding
> the old path fails. To restore a compatibility symlink:
> `mkdir -p ~/Documents/Python && ln -s ~/Documents/Julia/ITensor_proj ~/Documents/Python/ITensor_proj`

## Library sources (`~/Documents/Julia/ITensor_libs`)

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
`ITensorNetworks`, installed from the Julia General registry, which is the
[official install method](https://docs.itensor.org/ITensors/stable/getting_started/Installing.html)
(`pkg> add ITensors`). Run it from this folder:

```bash
cd /Users/kvasaari/Documents/Julia/ITensor_proj
julia --project=. -e 'using ITensors, ITensorMPS, ITensorNetworks'

julia --project=. -e 'using Pkg; Pkg.instantiate()'   # rebuild env from Project.toml
julia --project=. -e 'using Pkg; Pkg.update()'        # upgrade to newer releases
```

Verified: `ITensors 0.9.32` + `ITensorMPS 0.4.2` + `ITensorNetworks 0.22.0`, all
loaded from `~/.julia/packages/`, with the DMRG benchmark below passing to machine
precision on this environment.

`Project.toml` records **only package UUIDs — no absolute paths** — so the
environment is portable: on another machine `julia --project=. -e 'using Pkg;
Pkg.instantiate()'` reproduces it. That is deliberate: the previous setup pinned
the packages to git checkouts through a `[sources]` section of hard-coded absolute
paths, which broke whenever `ITensor_libs` moved.

**2. ITensorTDVP environment** — lives with its own package in the library area:

```bash
julia --project=/Users/kvasaari/Documents/Julia/ITensor_libs/ITensorTDVP.jl -e 'using ITensorTDVP'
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
cd /Users/kvasaari/Documents/Julia/ITensor_libs/ITensor && make -j 1
```

Already built: `lib/libitensor.a` (10.8 MB) and `lib/libitensor-g.a` (debug), plus a
working `sample/dmrg` binary. A standalone test program compiled against the library
and ran correctly. The Makefile build is relocatable — moving the directory does not
require a rebuild.

To build your own program (put the source **here**, in the working folder):

```bash
LIB=/Users/kvasaari/Documents/Julia/ITensor_libs/ITensor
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

**Required extension.** `julialang.language-julia` is the one this machine does
**not** have yet (the Python, Jupyter and C/C++ extensions are already installed).
Install it from the Extensions view (search `julia`), or:

```bash
"/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code" \
  --install-extension julialang.language-julia
```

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
  `/Users/kvasaari/Documents/Julia/ITensor_libs/ITensor` (that absolute path is
  machine-specific), plus `-std=c++17 -fPIC -Wno-gcc-compat -DNDEBUG` to match
  `test/Makefile`.

**Tasks** (`Terminal → Run Task`; `Cmd+Shift+B` runs the default build):

| Task | Command |
|---|---|
| Julia: run DMRG benchmark (N=8) | `julia --project=. test/heisenberg_dmrg.jl 8` |
| Julia: instantiate environment | `julia --project=. -e 'using Pkg; Pkg.instantiate()'` |
| Julia: package status | `julia --project=. -e 'using Pkg; Pkg.status()'` |
| C++: build benchmark | `make` in `test/` |
| C++: run benchmark (N=8) | `./heisenberg_dmrg 8` (depends on the build) |
| C++: clean | `make clean` in `test/` |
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
using Pkg; Pkg.activate("/Users/kvasaari/Documents/Julia/ITensor_proj")
using ITensors, ITensorMPS
```

**`code` on the command line** is not installed. Add it with `Cmd+Shift+P` →
`Shell Command: Install 'code' command in PATH`, after which `code .` opens this
folder directly.

## DMRG benchmark (`test/`)

`test/` holds a verified Heisenberg-model DMRG benchmark for **N = 8** sites, in
both Julia and C++ — see [test/README.md](test/README.md). Since 2^8 = 256, the
exact ground-state energy is obtained by dense diagonalization, and both
implementations reproduce it (`-3.374932598688`) to machine precision.

```bash
julia --project=. test/heisenberg_dmrg.jl 8     # Julia / ITensorMPS
cd test && make && ./heisenberg_dmrg 8          # C++ / ITensor
```

## Known system gotcha

`~/.tcshrc` is owned by `root` and cannot be written by your user. The juliaup
installer treats any un-editable shell profile as fatal and **aborts the entire
install silently** — it prints a success-looking message but installs nothing. The
fix used here was `--add-to-path no`, then adding the PATH line to the writable
profiles manually. Fixing ownership (`sudo chown $(whoami) ~/.tcshrc`) would make
future installers work unaided.

## Quick status check

```bash
LIBS=/Users/kvasaari/Documents/Julia/ITensor_libs
for r in ITensor ITensorTDVP.jl; do
  printf '%-20s %s dirty=%s\n' "$r" \
    "$(git -C "$LIBS/$r" rev-parse --short HEAD)" \
    "$(git -C "$LIBS/$r" status --porcelain | wc -l | tr -d ' ')"
done

cd /Users/kvasaari/Documents/Julia/ITensor_proj
julia --project=. -e 'using Pkg; Pkg.status()'                    # Julia (registry)
julia --project=. test/heisenberg_dmrg.jl 8                       # DMRG benchmark
uv run python -c "import numpy, scipy, h5py, matplotlib; print('python ok')"
```
