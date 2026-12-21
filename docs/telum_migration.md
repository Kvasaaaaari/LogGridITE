# Porting guide: ITensors.jl / ITensorMPS.jl → Telum.jl

**Status:** planning document & Milestone M4 source capability audit, verified against the sources on 2026-12-05;
TELUM-1 Phase 0 runtime gate (T0–T3) passed on the Mac on 2026-12-21, T4 counts and kng timings (job `18821172`) recorded (§9).
**No production code has been ported yet** (test and `ref/` code only).
The superseded Chinese first draft (`ref/telum_migration_zh.md`) has been removed
(preserved in git history); §8 lists what was corrected relative to it.

**Sources checked**

| Source | Version / commit | Notes |
|---|---|---|
| `ssblee/Telum.jl` (GitHub, MIT) | `version = "0.2.0"`, commit `1e3109c` (2026-07-01; HEAD unchanged 2026-12-05 and 2026-12-21), pinned in `env/telum` | `Project.toml`, `src/`, `test/`, `TELUM_QUICK_REFERENCE.md`, `docs/example_line_by_line_tutorial.md` |
| `LurCGT.jl` (GitHub, MIT) | `version = "1.0.0"`, commit `1375987` (2026-06-25), pinned in `env/telum` | `Project.toml` (`Nemo 0.54`, `TensorOperations 4`, `julia >= 1.10`), `src/sqlite_io.jl` |
| `MKL.jl` (GitHub) | `master` | `src/MKL.jl` (`MKL_jll.is_available()` fallback check) |
| `lurlurlurrrrr/Telum_docs` | `master`, shallow clone | notebooks `1_basic` … `5_advanced_tips` (section headings only) |
| this repository | working tree of 2026-12-05 | `src/*.jl`, `ref/custom_linsolver.jl`, `ref/telum_symmetry_comparison.md`, `ref/opsum_mpo_design.md`, `test/mps_bench/heisenberg_common.jl` |

Every statement about Telum below that is marked **[src]** was checked against
the Telum source tree. Statements marked **[unverified]** are plausible but
still need to be confirmed by running code.

---

## 1. Why port

- ITensors only has **Abelian** symmetries (`QN`: U(1) and Z_n,
  see [`ref/itensor_symmetry.md`](../ref/itensor_symmetry.md) §0). For a
  source-level comparison of ITensors and Telum symmetry protection internals,
  see [`ref/telum_symmetry_comparison.md`](../ref/telum_symmetry_comparison.md).
  For the spin-1/2 Heisenberg chain this means conserving S^z only.
- Telum is a **non-Abelian** symmetric tensor library. At commit `1e3109c`
  (`src/TLArray.jl:454-541`; see
  [`ref/telum_symmetry_comparison.md`](../ref/telum_symmetry_comparison.md) §2.1),
  its tensor type `TLArray{T,QD,N,RD,QT,PS,M,RMT} <: AbstractArray{T,QD}`
  uses a **Structure-of-Arrays (SoA)** layout (`qlabels`, `wmatdata`/`wmatinfo`
  allocated only for non-Abelian factors, `RMTs`, `isdefined`, `iszero`,
  `inds`, `spaces`) together with lazy `TLArrayView` wrappers (superseding the
  older `rows::Vector{row}` layout still shown in `TELUM_QUICK_REFERENCE.md`)
  **[src: `src/TLArray.jl`]**.
  Clebsch–Gordan data come from `LurCGT.jl`; Telum re-exports the symmetry
  types `Z`, `U1`, `SU`, `SO`, `Sp` **[src: `src/Telum.jl` exports]**.
- With full SU(2) the bond dimension counts **multiplets**, not states, and
  the state is restricted to a fixed total-spin sector. How much smaller the
  bond dimension gets for our runs is **[unverified]**: it has to be measured
  (see §6). The draft's figures ("D ≈ χ/3", "50 ↔ 200–300") are not backed by
  any measurement and have been removed.

---

## 2. What this repository does (current baseline)

Environment: ITensors 0.9.32, ITensorMPS 0.4.2, KrylovKit 0.10.4, Julia 1.13.2
(see [`README.md`](../README.md)). Model: spin-1/2 Heisenberg chain with open
boundaries, `H = Σ_j S_j · S_{j+1}`, built with `OpSum`
(`test/mps_bench/heisenberg_common.jl`).

| Method | File | Library calls it depends on |
|---|---|---|
| Implicit trapezoid, Zima et al. Eq. (4) | [`src/trapezoid.jl`](../src/trapezoid.jl) | `apply(H, ψ; alg="densitymatrix")`, `+(…; alg="directsum"/"densitymatrix")` (with `add_cutoff` dynamic-range scaling when `shift != 0`), `truncate`, **`ITensorMPS.linsolve`**, `init_guess = :auto` + `spectral_width` guard, `normalize!`, `maxlinkdim` |
| Spectral Gauss–Legendre collocation | [`src/spectral.jl`](../src/spectral.jl) | `ITensorMPS.linsolve` on an `L+1`-site dense or $U(1)$ QN MPS/MPO (`Index([QN() => p], "Stage")`), `:coupled` and `:schur` solvers, `nsweeps_1site` polish, `tol_sweep1`, `init_guess = :auto`, endpoints `:quadrature`/`:modal`/`:hw`/`:auto`/`:hw_auto` (`p6-hw-auto` M3 Fig. 1 default), `apply`, `+`, `orthogonalize!`, `onehot`, element-wise `ITensor` assembly of `combined_mpo` |
| Explicit Heun | [`src/heun.jl`](../src/heun.jl) | `apply`, `+`, `truncate`, `normalize!` |
| Hand-written 2-site/1-site DMRG-GMRES solver (reference) | [`ref/custom_linsolver.jl`](../ref/custom_linsolver.jl) | only `*`, `dag`, `prime`, `mapprime`, `svd`, `factorize`, `orthogonalize!`, `inner`, `norm` (verified to machine precision against `ITensorMPS.linsolve` on dense, QN, stiff, complex, and spectral-stage Heisenberg problems) |
| Benchmarks / ED checks | `test/mps_bench/`, `scripts/` | `OpSum` (including distributed pre-shifted `H_s` via `heisenberg_mpo(sites; shift=E0)`), `dmrg`, `tdvp`, `MPS(sites, states)`, dense ED |

The equations, for reference:

- Trapezoid: $(I + \tfrac{\Delta\tau}{2}(H - sI))\,|\psi_k\rangle = (I - \tfrac{\Delta\tau}{2}(H - sI))\,|\psi_{k-1}\rangle$,
  solved as $(a_0 I + a_1 H)|x\rangle = |b\rangle$ with $a_0 = 1 - \tfrac{\Delta\tau}{2}s$, $a_1 = \tfrac{\Delta\tau}{2}$, and stiffness-guarded initial guess `init_guess = :auto` (`|b⟩` in the non-stiff regime, falling back to `|ψ⟩` on stiff steps via `spectral_width` or `shift`; production QN runs also pre-shift the MPO via $\hat H_s$).
- Spectral: $((I_p - \tfrac{h}{2}s\,S_{\rm leg}) \otimes I + \tfrac{h}{2} S_{\rm leg} \otimes H)\,c = e_1 \otimes |\psi_a\rangle$,
  with Legendre preconditioning `S_leg = V \ S`, stiffness-guarded `init_guess = :auto`, `:coupled` or real-`schur` solver, optional `tol_sweep1` / `nsweeps_1site`, and endpoint update `:quadrature` ($|\psi_b\rangle = |\psi_a\rangle + h s |c_0\rangle - h H |c_0\rangle$), `:modal` ($|\psi_b\rangle = \sum_{\mu=0}^{p-1}|c_\mu\rangle$), Hairer–Wanner `:hw` ($|\psi_b\rangle = |\psi_a\rangle + \sum_{\mu=0}^{p-1} w^{\mathrm{HW}}_\mu \Delta c_\mu$), `:auto`, or `:hw_auto` (M3 Fig. 1 default; `Telum` port must carry over `:auto` init and `:modal`/`:hw_auto` endpoints, or replace Gauss–Legendre with an L-stable Radau IIA stage scheme).
- Heun: $|\tilde\psi\rangle = (I - hA)|\psi\rangle$, $|\psi_{\rm new}\rangle = |\psi\rangle - \tfrac{h}{2}A(|\psi\rangle + |\tilde\psi\rangle)$, $A = H - sI$.

Full derivations: [`docs/trapezoid.md`](trapezoid.md),
[`docs/spectral.md`](spectral.md), [`docs/heun.md`](heun.md),
[`ref/custom_linsolver.md`](../ref/custom_linsolver.md).

---

## 3. What Telum provides and what it does not

### 3.0 Capability Matrix (Milestone M4; roadmap in [`STATUS.md`](../STATUS.md))

| # | Capability | Required for | Status (`1e3109c` source audit) | Porting action / guard |
|---|---|---|---|---|
| 1 | Index / arrow / QN or non-Abelian symmetry | all methods | **Supported [src]** | `ProductSymm` (`Z`, `U1`, `SU`, `SO`, `Sp`), `legflip`/`get1jtensor`; **no unique `id`** and **no `setindex!`** (`ref/telum_symmetry_comparison.md` §2.2–2.5). Enforce strict tag/lock hygiene. |
| 2 | MPS / MPO construction and canonical form | all methods | **Missing [src]** | Chains are plain `Vector{TLArray}`; no `MPS`/`MPO` structs, no `OpSum`, and **no `qr`** on `TLArray`. Write thin chain helpers + Tier A site-heterogeneous `build_mpo` (`ref/opsum_mpo_design.md` §4.1); canonicalize via untruncated `svd`. **Phase 0 (§9):** `build_mpo`, Heisenberg SU(2)/U(1) and Hubbard U(1)×SU(2)/U(1)×U(1) MPOs, product-state MPS and `canonicalize!` (with `legflip`, §3.4 #10) in `test/telum/support/`, checked against ED. |
| 3 | MPO–MPS application and MPS sums | RHS construction | **Missing [src]** | No MPS-level `apply` or compressed `+`; tensor-level `oplus` merges equal sectors. Implement zip-up/density-matrix `apply` and `oplus` + sweep compression (§5.2). |
| 4 | Two-site / one-site DMRG-style sweep | trapezoid, spectral | **Test-only [src]** | Only unexported `test/support/dmrg.jl` (`DMRG_GS_2site!`, `DMRG_GS_1site!`, `getHrl`). Port the 2-site/1-site sweep engine from `ref/custom_linsolver.jl`. **Phase 0 (§9):** two-site `dmrg2!` adapted from it reaches ED to ≤ 1e-13 (Heisenberg L = 8) and ≤ 1e-14 (Hubbard L = 4–6). |
| 5 | Linear solve / GMRES or equivalent | trapezoid, spectral | **Missing [src]** | None in Telum. Prefer `KrylovKit.linsolve` + explicit `VectorInterface` shim overriding `AbstractArray` fallbacks on `AbstractTLArray` (§5.1); fallback: port `CustomLinsolver.gmres_solve`. **Phase 0 T3 (§9):** works — `linsolve` (GMRES) and `eigsolve` on a two-site block match dense solves to ≤ 1e-10 (`KrylovKit 0.8.3`, §3.4 #9). |
| 6 | SVD / QR, truncation, bond-dimension control | every step | **Partial [src]** | `svd` (`CGTSVD`) + `eigen`/`discard_eigen` exist; **no `qr`**. Telum `cutoff` is $\sigma/\sigma_{\max}$ and `Nkeep` counts multiplets; `get_lists=true` exposes `(sv, degeneracy, sector, full_index)` for an exact discarded-weight adapter. Upstream TODO in `src/svd.jl:44` requires validation. **Phase 0 T1 (§9):** truncated `svd` validated against dense SVD (per-state singular values, `Nkeep` reconstruction error = discarded weight) for real and complex tensors; adapter `svd_truncate` gives ITensor's discarded-weight truncation. |
| 7 | Complex tensors and complex MPS | spectral diag., tanTRG | **Partial / Untested upstream [src]** | `ComplexF64`/`ComplexF32` RMT plumbing exists in `contract.jl` (`zTensorTranspose`), `svd.jl`, `io_hdf5.jl`; partial tests in `test_eigen.jl` (1), `test_oplus.jl` (6), `test_hdf5_io.jl` (2), **0 complex tests in `test_contraction.jl` and `test_factorization.jl`**. Run complex contraction/SVD smoke tests before M7/M8. **Phase 0 T1/T3 (§9):** `ComplexF64` (and mixed real × complex) contraction, `+`, `inner`, `norm`, `oplus`, truncated `svd` and a complex local `linsolve` agree with dense arrays. |
| 8 | Checkpointing and threaded / parallel execution | HPC | **Supported [src]** | `save_tlarray`/`load_tlarray` HDF5 schema v1.0 (`src/io_hdf5.jl`); `Threads.nthreads()` passed to `HPTT_jll` + BLAS/MKL (`contract.jl`, `svd.jl`), no block-level Julia task scheduler. Runtime scaling check pending. |

### 3.1 Provided (exported) **[src: `src/Telum.jl` lines 55–73]**

Tensors and indices (`TLArray`, `TLIndex`, `Itag`), local spaces
(`SpinOptions`, `FermionOptions`, `FermionSOptions`, `getLocalSpace`),
`getIdentity`, `get1jtensor`, `legflip`, `contract`, `getvac`, `zero_qlabels`,
`addSingleton` / `deleteSingleton`, `⊗`, `oplus`, `getsub`, leg selection
(`findleg(s)`, `matching(s)`, `contractable(s)`, …), `prime` / `setprime` /
`noprime`, `lock` / `lockp` / `unlock`, tag editing (`additag`, `removeitag`,
`replaceitag`, `setitag`), `discard_eigen`, `svd_cgtsvd`, HDF5 I/O
(`save_tlarray`, `load_tlarray`), and cost counters.
`svd`, `eigen`, `norm`, `+`, `*`, `'` are methods added to `LinearAlgebra` /
`Base`, so `using LinearAlgebra` is needed for `svd` and `eigen`.

### 3.2 Not provided

| Needed by this repo | In Telum? | Consequence |
|---|---|---|
| `MPS` / `MPO` types, `siteinds`, `MPS(sites, states)`, `random_mps` | no: chains are plain `Vector{TLArray}` (see `test/support/dmrg.jl`) | write a thin helper layer |
| `OpSum` / AutoMPO | no: MPOs are assembled from local operators with `oplus` | hand-build site-wise MPO factory (Tier A); see [`ref/opsum_mpo_design.md`](../ref/opsum_mpo_design.md) |
| `apply(H, ψ)` (MPO × MPS with compression) | no | implement (§5.2) |
| compressed MPS sum (`+` with `alg`) | no MPS-level sum; tensor-level `oplus` exists | implement via `oplus` on bond legs + sweep compression |
| `linsolve` | no | port the solver (§5.1) |
| `dmrg` (ground state, needed for `E0`) | only as **test support code**, `test/support/dmrg.jl` (not exported, not part of the package) | copy and adapt; cannot be `using`-ed |
| `tdvp` (Fig. 1/2 comparison arm) | no | keep the TDVP arm in ITensors, or drop it from the Telum runs |
| `orthogonalize!`, `normalize!`, `inner`, `maxlinkdim` | no | small helpers |
| dense conversion for ED checks | `to_sparse_array` exists only in `test/test_utils.jl` (not exported) | copy into our test helpers |

> [!NOTE]
> The tutorial `docs/example_line_by_line_tutorial.md` refers to
> `example/MPO.jl`, `example/DMRG_GS.jl` and `example/DMRG_central.jl`; at
> commit `1e3109c` `example/` contains only `NRG.jl` and `benchmark_contract.jl`.
> The DMRG code those examples described now lives in `test/support/dmrg.jl`.
> Some tutorial snippets are stale (see §3.4).

### 3.3 Concept and API mapping

| Concept | ITensors | Telum | Notes |
|---|---|---|---|
| Tensor | `ITensor` (dense or block-sparse) | `TLArray` (SoA: `qlabels`, `wmatdata`/`wmatinfo`, `RMTs`, `spaces`) + `TLArrayView` **[src]** | |
| Index identity | `Index` with unique `id`, tags, plev, dir | `TLIndex(itags, dir, plev, lock, dual)`, **no id** **[src]** | legs are matched by tags + plev + dual with **opposite** `dir`; equality ignores `lock` |
| Arrow | `In` / `Out` | `'+'` incoming / `'-'` outgoing **[src]** | |
| Conjugate | `dag(T)`: conjugates and flips arrows (no transpose) | `q'` / `conj(q)`: conjugates RMTs, flips leg directions, updates CGR **[src]** | |
| Contract | `A * B` over common index ids | `A * B` over matching `(itags, plev, dual, opposite dir, lock==0, matching spaces)`; `contract(q1, legs1, q2, legs2; verify_legs=true)` for explicit legs **[src]** | `A * B` **silently skips** legs whose `spaces` differ (`src/contract.jl:1011-1015`); `lock > 0` blocks `*` and decrements by 1 on contraction (`reduce_lock=true`, `src/contract.jl:1839-1850`) **[src]** |
| Priming | `prime`, `setprime`, `noprime`, `mapprime` | `prime`, `setprime`, `noprime` **[src]** | no `mapprime`; use `setprime` with selectors |
| Tags | `addtags`, `removetags`, `replacetags`, `settags` | `additag`, `removeitag`, `replaceitag`, `setitag` **[src]** | comma-separated tag strings, e.g. `"SB,3"` |
| Scalar of a rank-0 result | `scalar(T)` | `T[]` (used as `(A' * B)[]` in `test/support/dmrg.jl`) **[src]** | |
| Norm | `norm(T)` | `norm(q)` (from RMTs + CGT normalization) **[src]** | |
| Sum | `A + B` | `q1 + q2` for compatible tensors (second operand permuted to match) **[src]** | same legs/spaces; not a direct sum |
| Direct sum | `directsum` (not usable for QN MPS here) | `oplus(qs, dims)`, `oplus(mat, (row_dims, col_dims))` **[src]** | |
| SVD | `svd(T, linds...; maxdim, cutoff)` | `svd(q, left_legs, left_tag, right_tag; cutoff, Nkeep, get_lists)` → `SVDResult(U, S, Vd, kept_list, trunc_list)` **[src]** | **truncation semantics differ, see §3.4** |
| Eigen | `eigen(T, …)` | `eigen(q, eig_tag; hermitian)` + `discard_eigen` **[src]** | rank-2 `TLArray` only |

### 3.4 Pitfalls found during verification

1. **`cutoff` means something different.** ITensor's `cutoff` is the relative
   discarded weight $\sum_{\rm disc} s^2 / \sum s^2$ (our convention, see
   `AGENTS.md`). Telum's `svd` keeps singular values with
   $\sigma > \text{cutoff}\cdot\sigma_{\max}$ **[src: `src/svd.jl` header and
   `thresh = cutoff * sv_global_max`]**. Calling `svd(...; get_lists=true)`
   populates `kept_list` and `trunc_list` with 4-tuples
   `(sv::Float64, degeneracy::Int, sector::QT, full_index::Int)`
   **[src: `src/svd.jl:1738-1748`]**, where `sv` is already the per-state
   singular value $\sigma_j$ (`F.S ./ sqrt(dimq)` at `src/svd.jl:1588-1595`,
   while `S` RMTs store $\sigma_j \sqrt{d_q}$ at `src/svd.jl:1806-1808` so
   `norm(q)` matches the dense Frobenius norm). An exact ITensor-equivalent
   discarded-weight adapter can therefore select the kept set using
   $\epsilon_{\mathrm{disc}} = \frac{\sum_{(s, d, \cdot, \cdot) \in \mathrm{trunc}} d\, s^2}{\sum_{(s, d, \cdot, \cdot) \in \mathrm{kept} \cup \mathrm{trunc}} d\, s^2}$.
2. **`Nkeep` is not `maxdim`.** Telum's `Nkeep` keeps the `Nkeep` largest
   singular values "globally, ignoring degeneracy" **[src]**, i.e. it counts
   reduced (multiplet) values, not states. Bond-dimension parameters therefore
   cannot be copied 1:1 from ITensor runs; report both multiplet and state
   dimensions.
3. **SVD truncation TODO & no `qr` method:**
   `src/svd.jl:44` carries `# TODO: Test svd with trunction for TLArray object (This is not rigorous yet)`
   **[src]**, and `TLArray` implements no `LinearAlgebra.qr` method
   **[src: `src/TLArray.jl`]**. Truncated SVD needs its own validation before
   production use, and canonicalization must use untruncated `svd`.
4. **`SpinOptions` signature.** The struct is
   `SpinOptions(symmetry::Union{Symbol,Nothing}, spin::Int)` with
   `symmetry ∈ {:SU2, :U1, nothing}` and **`spin = 2S`** **[src:
   `src/localspaces/options.jl`, `Spin.jl`]**. Spin-1/2 with SU(2) is
   `SpinOptions(:SU2, 1)`. The calls `SpinOptions(SU{2}, 1//2)` in
   `test/support/dmrg.jl` (`MajumdarGhoshMPO`) and in the tutorial do not match
   this signature (that helper is not exercised by the test suite). With
   `:SU2` the local space exposes `q.S` (spin multiplet operator) and `q.I`;
   with `:U1` it exposes `q.Sp`, `q.Sz`, `q.Sm`, `q.I` **[src: `Spin.jl`]**.
5. **`getsub` takes a predicate**, e.g.
   `getsub(t, 3, x -> x == zq ? -1 : nothing)` **[src: `TLArray.jl`, `test/support/dmrg.jl`]**;
   the tutorial form `getsub(t, 3, [(zq, -1)])` is stale.
6. **`MKL` / `HPTT_jll` / `LurCGT` platform behavior.** `src/Telum.jl` runs
   `using MKL` and `using HPTT_jll` **[src]**. Verified against upstream
   sources: `MKL.jl/src/MKL.jl:39-43` checks `MKL_jll.is_available()` and
   returns gracefully on `aarch64-apple-darwin` (falling back to OpenBLAS with
   only an interactive `@warn`), `HPTT_jll` ships native `aarch64-apple-darwin`
   wrappers, and `LurCGT.jl` (`v1.0.0`, `julia >= 1.10`, `Nemo 0.54`) has no
   x86-only binary dependencies. Even if `using Telum` loads on Apple Silicon
   with OpenBLAS, MKL-backed performance benchmarks and M4–M6 `x86_64 + MKL`
   workloads remain routed to LMU `kng` (`AGENTS.md`), and workstation loading must still be smoke-tested.
   **Runtime (Phase 0 T0, 2026-12-21):** `using Telum` loads on the Mac
   (Apple M4, `aarch64-apple-darwin`, Julia 1.13.2) and BLAS stays Julia's
   OpenBLAS (`libopenblas64_` 0.3.30); no warning in batch mode.  On `x86_64`
   `using Telum` switches the process to MKL, so the kng T4 job (§9) times the
   Telum arms with MKL and again with OpenBLAS (`T4_BLAS=openblas`) next to
   the ITensor arm, which uses OpenBLAS.
7. **Not registry-installable.** Neither `Telum` nor `LurCGT` is in the Julia
   General registry (checked 2026-11-12); Telum's own README installs with
   `Pkg.add(url=…)` / `Pkg.develop(path=…)` **[src]**. Per decision D1 in
   [`STATUS.md`](../STATUS.md), Telum's non-registry dependencies are isolated in
   `env/telum/` so the root `Project.toml` remains registry-only.
8. **No unique index ids & silent `Base.:*` space filter.** Two legs with the
   same `(itags, plev, dual)` and opposite `dir` **will contract** when `*` is
   used and their `spaces` match; worse, because `spaces1[i] == spaces2[j]`
   is inside the candidate filter of `q1 * q2` **[src: `src/contract.jl:1011-1015`]**,
   two legs with identical tags/plev/dual and opposite `dir` but **different**
   `spaces` are **silently skipped** by `*` (only erroring if no other legs
   match). MPS/MPO tag conventions, `lock`, and explicit `contract(...;
   verify_legs=true)` must prevent both accidental contractions and silent
   skips (e.g., bra/ket bond legs in environments; RHS `b` and iterate `x`).
9. **KrylovKit version in `env/telum`.** `LurCGT 1.0.0` requires
   `TensorOperations = "4"` on every upstream branch (checked 2026-12-21),
   which pins `VectorInterface 0.4`; `KrylovKit 0.10.x` (root environment:
   0.10.4) needs `VectorInterface >= 0.5`.  `env/telum` therefore uses
   `KrylovKit 0.8.3` with `VectorInterface 0.4.9`; KrylovKit 0.8.3 runs the
   generic `VectorInterface` path for any non-`Array` vector, so the shim
   (`test/telum/support/vi_shim.jl`) is all it needs.  M5/M6 parity tests then
   compare two KrylovKit versions (0.8.3 in `env/telum`, 0.10.4 at the root).
10. **Right-to-left SVD splits flip the bond.**  Telum's `S` has two incoming
   legs, so `U * S` ends with an incoming bond and `Vd` starts with an
   outgoing one: after a right-to-left sweep the right half of the chain has
   the reversed orientation.  DMRG does not care (a left-to-right half-sweep
   restores it), but helpers that assume "left bond and site in, right bond
   out" do: flip the new bond on both tensors with `legflip`, which leaves the
   product unchanged (checked to 1e-15 for SU(2) and U(1)×SU(2) chains;
   `canonicalize!` in `test/telum/support/dmrg.jl`).
11. **`to_sparse_array` (Telum test utility) rejects all-incoming tensors**
   (`BoundsError` in `LurCGT.getNsave_omlist`); with the orientation of #10 a
   two-site block is all-incoming.  Test code keeps the standard orientation
   rather than padding a dummy leg.
12. **Spinful-fermion local spaces.**  `FermionSOptions(1, :U1, :SU2, nothing)`
   gives the spinor annihilator `q.F`; `FermionSOptions(1, :U1, :U1, nothing)`
   gives `q.Fu`, `q.Fd` instead (no `q.F`), so the U(1)×U(1) Hubbard MPO has
   D = 6 rather than 4.  Site labels: charge `n - 1`, `SU2` label `2S`, `U1`
   spin label `2S^z`.  `q.Z` gives the correct fermionic signs (Hubbard
   L = 4–6 against ED to 1e-14).
13. **Discarded-weight truncation costs a second SVD when it truncates.**
   `cutoff` (σ/σ_max) and `Nkeep` (multiplets) cannot express a
   discarded-weight cutoff, so the adapter `svd_truncate` runs
   `svd(...; get_lists=true)` and, when it must truncate, again with
   `Nkeep = k`.  T4 counts these second passes (`npass2`) and Telum's SVD
   cost counter includes them.

---

## 4. Physics-level changes forced by SU(2)

1. **Initial state.** The benchmarks start from a **Néel state**
   (`neel_mps` in `test/mps_bench/heisenberg_common.jl`). The Néel state is
   not an S_tot eigenstate and **cannot be represented** in an SU(2)-symmetric
   MPS. Options: a dimer (singlet-product) state, or a Néel state projected
   onto S_tot = 0 (via the U(1) path). Either choice changes the imaginary-time
   trajectory, so SU(2) results **cannot be compared step-by-step with the
   existing ITensor CSVs**; the ITensor baseline has to be re-run from the same
   initial state (U(1) ITensor runs can represent a dimer state).
2. **Ground-state sector.** For even L and OBC the Heisenberg ground state is a
   singlet, so restricting to S_tot = 0 loses nothing for E0 or for the
   imaginary-time projection, provided the initial state has nonzero overlap
   with it.
3. **Energy shift.** `shift = E0` still needs a DMRG E0; obtain it either from
   the adapted Telum DMRG (§3.2) or from the existing ITensor DMRG (it is the
   same number).
4. **Heun threshold.** The threshold uses `E_max = (L-1)/4`, attained on the
   ferromagnetic multiplet (S_tot = L/2). In the S_tot = 0 sector the largest
   eigenvalue is smaller, so the effective stability threshold of Heun changes.
   This must be re-derived or measured, not copied.
5. **Spectral stage site.** The stage index carries no spin; in Telum it is a
   leg with a single trivial sector `[(zero_qlabels, p)]` of reduced multiplicity
   `p` and irrep dimension $d_0 = 1$ **[unverified: runtime construction]**.
   Just as `src/spectral.jl` already supports $U(1)$ QN chains via a zero-charge
   `Index([QN() => p], "Stage")`, the stage site is Abelian/trivial in both
   libraries; the difference is that Telum forbids `setindex!`, so `combined_mpo`
   must be built algebraically via `oplus` and `⊗` rather than element-wise
   `ITensor` assignment (`ref/opsum_mpo_design.md` §4.1).

---

## 5. Porting plan per component

### 5.1 Linear solver (`ITensorMPS.linsolve` replacement)

Telum has no linear solver. Two routes, in order of preference under the
"library first" rule of `AGENTS.md`:

1. **KrylovKit for the local solves, own sweep.** KrylovKit is already in
   `Project.toml`. KrylovKit 0.10 works on custom vector types through
   `VectorInterface.jl` (`scale`, `add`, `inner`, `zerovector`, …). Because
   `AbstractTLArray{T,QD,...} <: AbstractArray{T,QD}` **[src:
   `src/TLArray.jl:454`]**, `TLArray` is *not* excluded from `VectorInterface`'s
   default `AbstractArray` fallbacks, which call element-wise `getindex` /
   `setindex!` / `similar` (whereas `q[i]` on `TLArray` indexes sectors and
   `setindex!` is undefined). A dedicated `VectorInterface` shim dispatching on
   `AbstractTLArray` to Telum's scalar `*`, `+`, `(a' * b)[]`, `norm`, and zero
   sector initialization is therefore mandatory (`VectorInterface` must also be
   added explicitly to `env/telum/Project.toml`).
2. **Port `ref/custom_linsolver.jl`'s `gmres_solve`.** It only needs `+`,
   scalar `*`, `norm`, and an inner product, all available on `TLArray`
   **[src]**, and now includes KrylovKit-matched Givens stopping, zero-RHS with
   nonzero `x0` handling, and dynamic complex promotion. Per `AGENTS.md`, a
   hand-written GMRES is acceptable only if route 1 fails, and must document that.

The sweep itself (environments, projected RHS, 2-site/1-site updates — both
needed for `spectral.jl`'s `nsweeps_1site` polish — and SVD split) follows
`ref/custom_linsolver.jl` one-to-one, using the environment pattern of
`test/support/dmrg.jl`:

```julia
# MPO environment (pattern from Telum test/support/dmrg.jl, getHrl)
L[k+1] = x[k]' * lock(L[k] * H[k] * x[k]; itag = "SB,$k")
# overlap environment for the projected RHS: give b distinct bond tags
# ("BB,$k", "BLeft", "BRight") or plev=1 so b and x never collide/skip under *
# and validate legs explicitly:
Lb[k+1] = contract_overlap_left(Lb[k], x[k], b[k]')   # explicit contract(...; verify_legs=true)
```

Because `b` and `x` have different bond spaces, sharing `"SB,$k"` on both
causes `Base.:*` either to miscontract or silently skip the bond leg (§3.4 #8);
giving `b` distinct bond tags (`"BB,$k"`) and using `contract(...; verify_legs=true)`
in environment updates keeps the overlap projection unambiguous.

Two-site split, from `DMRG_GS_2site!` **[src]**:

```julia
lids = [findleg(Θ; itag = t) for t in (j == 1 ? ("SLeft", "S,1") : ("SB,$(j-1)", "S,$j"))]
r = svd(Θ, lids, "SB,$j,left", "SB,$j,right"; Nkeep, cutoff)   # see §3.4 (1)–(3)
x[j], x[j+1] = removeitag(r.U, "left"), removeitag(r.S * r.Vd, "left")   # forward sweep
```

### 5.2 MPO × MPS (`apply`) and compressed sums

- Implement a zip-up (or density-matrix) MPO×MPS product from `*` and `svd`.
- Compressed sum `α|ψ⟩ + β|φ⟩`: `oplus` the bond legs site by site, then a
  compression sweep. Telum's `oplus` on QN-like sectors removes the reason the
  ITensor code switches to `"densitymatrix"` for QN states.
- For the trapezoid RHS a cleaner option is to apply the single MPO
  $(1 + c s)I - cH$ (bond dimension D+1, built with `oplus`) once, avoiding
  the separate `Hψ` + sum truncations. This changes the truncation sequence
  relative to the ITensor code, so it must be validated as a separate variant.

### 5.3 Heisenberg MPO

Pattern from `MajumdarGhoshMPO` / `build_MPO` in `test/support/dmrg.jl`,
reduced to nearest-neighbour coupling, with the corrected `SpinOptions` call
and optional distributed spectral shift `-(shift / L) * i4d` (keeping bond
dimension $D = 3$, see `ref/opsum_mpo_design.md` §4.1):

```julia
q    = getLocalSpace(SpinOptions(:SU2, 1), ("site", "site", "op"))
i4d  = addSingleton(q.I; nlegs = 2, itag = ("left", "right"), dir = ('+', '-'))
s4d  = setitag(addSingleton(q.S, 3; itag = "left", dir = '+'), 4, "right")
sc4d = permutedims(setitag(addSingleton(q.S'; itag = "right", dir = '-'), 3, "left"), (2, 1, 3, 4))

qss = Matrix{AbstractTLArray{Float64, 4}}(undef, 3, 3)   # undefined entries filled with zeros by oplus
qss[1, 1] = qss[3, 3] = i4d
qss[2, 1] = sc4d
qss[3, 1] = -(shift / L) * i4d                           # omit when shift == 0
qss[3, 2] = J * s4d
H = build_MPO(qss, L)   # oplus(qss, (3, 4)) + boundary getsub with zero_qlabels
```

From `src/localspaces/Spin.jl` (`get_SU2_symmops`), `q.S` uses spherical
components `sp = -S^+/√2`, `sz = S^z`, `sm = S^-/√2` scaled via `sqrt(S*(S+1))`
so `S'·S` corresponds to unit-normalized $\mathbf{S}_i\cdot\mathbf{S}_j$
**[src]**; confirmed numerically: $|E_0 - (-3.374932598688)| = 1.1\times10^{-13}$
at $L = 8$ (Phase 0 T2, §9.1).

### 5.4 Methods

| File to port | Depends on | Remarks |
|---|---|---|
| `heun.jl` | §5.2 only | easiest; port first to validate apply/sum |
| `trapezoid.jl` | §5.1, §5.2 | keep the same keyword interface; translate `maxdim`/`cutoff` (§3.4) |
| `spectral.jl` | §5.1, §5.2, stage-site MPO | `combined_mpo` is written with element-wise `ITensor` assignment; in Telum it must be rebuilt with `oplus`/`⊗` |

---

## 6. Verification plan

Items 1–3 and the counts of item 5 ran in TELUM-1 Phase 0 (§9), the timings
of item 5 in the kng job `18821172` (§9.2); items 4 and 6 belong to M5/M6.

1. **Environment smoke test:** `using Telum` on `x86_64 + MKL` (Colab High-RAM
   CPU / `kng`) and (optionally) OpenBLAS fallback check on `aarch64-darwin`.
2. **Primitives & complex ops:** inner product, norm, `+`, `oplus`, truncated
   `svd` with the discarded-weight adapter (`get_lists=true`), plus
   `ComplexF64` contraction and `svd` (addressing Capability #7 upstream test
   gap), against dense arrays via a copied `to_sparse_array`.
3. **Model:** Heisenberg MPO for L = 8 with Telum DMRG must give
   E0 = −3.374932598688 (the existing ITensor/ED reference).
4. **Methods, small L (8–12):** each step compared with dense ED propagation
   from the **same SU(2)-compatible initial state** (§4.1); overlap error
   below the current tolerances in `test/mps_bench/README.md`.
5. **Cross-library:** ITensor U(1) and Telum SU(2) runs from the same dimer
   initial state, same discarded-weight cutoff; compare energies and record
   multiplet vs state bond dimensions and wall time.
6. **Paper scale:** only after 1–5 pass, re-run the Fig. 1/Fig. 2 pipeline;
   TDVP stays an ITensor arm unless a Telum TDVP is written.

---

## 7. Decisions

| # | Decision | Status / Options |
|---|---|---|
| 1 | Environment | **Decided ([`STATUS.md`](../STATUS.md) D1):** isolated Julia project at `env/telum/` (`MKL`, `HPTT_jll`, non-registry deps; root `Project.toml` stays registry-only) |
| 2 | Code location | **Decided ([`STATUS.md`](../STATUS.md) D2):** `src/telum/` during M4–M6 migration gate, promoting to `src/` at M6 cutover, and `test/telum/` |
| 3 | Local solver | **Works (Phase 0 T3, §9):** `KrylovKit.linsolve`/`eigsolve` + the `VectorInterface` shim `test/telum/support/vi_shim.jl` on `AbstractTLArray`; no port of `CustomLinsolver.gmres_solve` needed.  `env/telum` pins `KrylovKit 0.8.3` (`LurCGT` → `VectorInterface 0.4`, §3.4 #9) — **user to confirm** |
| 4 | Initial state | **Default (TELUM-1, cc):** dimer product state (`dimer_mps`); Hubbard: doubly-occupied/empty product state in the target sector |
| 5 | Truncation parameters | **Default (TELUM-1, cc):** reports use the discarded weight (ITensor `cutoff` semantics, adapter `svd_truncate`) as the truncation parameter and list both the multiplet count D and the state count χ |
| 6 | Scope | **Default (TELUM-1, cc):** SU(2) plus a Telum `:U1` like-for-like arm (T2, T4) |
| 7 | Telum version (`STATUS.md` Q3) | **Pinned:** `1e3109c` (Telum) and `1375987` (LurCGT 1.0.0) in `env/telum/Project.toml` `[sources]` — **user to confirm** |

---

## 8. Corrections relative to the Chinese draft

| Draft claim | Status |
|---|---|
| `SpinOptions(SU{2}, 1//2)` | wrong signature; use `SpinOptions(:SU2, 1)` (spin given as 2S) |
| ITensor `cutoff` maps directly onto Telum `cutoff` | wrong: Telum cuts at `cutoff·σ_max`; ITensor uses discarded weight (`get_lists=true` provides exact conversion) |
| `Nkeep = maxdim` | not equivalent (multiplet count vs state count) |
| Spectral + symmetry "impossible in ITensors, first time possible in Telum" | overstated; `src/spectral.jl` now supports $U(1)$ QN chains via a zero-charge `Stage` index |
| "D_multiplet ≈ χ/3", "50 ↔ 200–300" | unsupported numbers; removed, to be measured |
| `⟨S_tot²⟩ = 0` to 1e-15 as a test | holds by construction in an SU(2) singlet-sector MPS; not a meaningful test, removed |
| `dag(A)` "transposes" | wrong; `dag` conjugates and flips arrows only |
| Authors/affiliations (SNU, LMU, named people) | unverified; `Project.toml` lists only Kiyeon Kim; removed |
| LurCGT supports G₂ | `LurCGT.G2` appears in `LurCGT` and `Telum/src/io_hdf5.jl:42`, but `Telum.jl` only re-exports `Z, U1, SU, SO, Sp`; removed from draft |
| Same Néel initial state for both libraries | impossible under SU(2); §4.1 |
| Heun threshold carries over unchanged | no; the S_tot = 0 spectrum is narrower; §4.4 |
| Telum example files `MPO.jl`, `DMRG_GS.jl` exist | not at commit `1e3109c`; DMRG is in `test/support/dmrg.jl` |
| Missing items: MKL dependency, non-registry install, truncation TODO upstream, missing `tdvp`/`OpSum`/`qr`, no index ids | added (§3.0, §3.2, §3.4) |
| Folder name `src_telum/` | superseded; [`STATUS.md`](../STATUS.md) D1/D2 fix `src/telum/` during M4–M6 and `env/telum/` for dependencies |

---

## 9. TELUM-1 Phase 0 results (M4 gate, 2026-12-21)

Ticket TELUM-1 (`agent-bridge` thread `t-98f5be76`), branch `claude/telum-m4`.
Platform: Mac (Apple M4, `aarch64-apple-darwin`), Julia 1.13.2, `env/telum`
(Telum `1e3109c`, LurCGT `1375987`, `KrylovKit 0.8.3`, `VectorInterface
0.4.9`; `MKL_jll` is not available on this platform, so BLAS is OpenBLAS).
The Mac numbers below are values or operation counts; no Mac walltime is used.
Walltimes (§9.2) come from the kng job `18821172` only.

```bash
julia --project=env/telum -e 'using Pkg; Pkg.instantiate()'   # once
julia --project=env/telum test/telum/runtests.jl              # T1-T3, 250 tests
```

### 9.1 Gate T0–T3: pass

| Item | Check | Result |
|---|---|---|
| T0 | `env/telum` with Telum and LurCGT at full commit SHAs (`[sources]`), KrylovKit, VectorInterface; `using Telum` on aarch64 | **pass**: loads, OpenBLAS fallback (§3.4 #6); Telum and LurCGT are MIT, (c) 2025-2026 Kiyeon Kim; root `Project.toml` unchanged.  Deviation: `KrylovKit 0.8.3`, not the root 0.10.4 (§3.4 #9) |
| T1 | primitives against dense arrays (`to_sparse_array` copied from Telum `test/test_utils.jl`): `+` (also with permuted legs), scalar `*`, `inner`, `norm`, contraction (real, complex, mixed), `oplus`, truncated `svd` with `get_lists=true` | **pass**: all agree with dense arrays (`isapprox`, relative 1.5e-8; untruncated SVD reconstruction ≤ 1e-10); `Σ d s² = ‖Θ‖²`; per-state singular values equal dense `svdvals`; reconstruction error with `Nkeep = k` equals the discarded weight of `trunc_list`; `svd_truncate` meets `cutoff`/`maxdim` |
| T2 | Heisenberg L = 8 SU(2) MPO (Tier A, D = 3) + two-site DMRG adapted from Telum `test/support/dmrg.jl`, dimer start | **pass**: \|E − (−3.374932598688)\| = 1.1e-13 (gate 1e-10); bond energies vs ED ≤ 1e-9; U(1) MPO (D = 5) from Néel also ≤ 1e-10 |
| T2 | Hubbard U(1)_N×SU(2)_S (D = 4) vs ED: (L, U, μ) = (4, 4, 2), (4, 4, 0.5), (5, 2, 1), (6, 4, 2), (6, 8, 1); U(1)×U(1) (D = 6) for the first three; sector N = L, S = 0 from a product state at L = 6 | **pass**: E within 1e-10 (measured ≤ 7e-15 at L = 4–5), ⟨n_i⟩ and ⟨n_i↑ n_i↓⟩ within 1e-8; `q.Z` signs correct, including odd-N sectors |
| T3 | one two-site block (centre of the L = 8 SU(2) ground state, mixed canonical form): `(a0 I + a1 H_eff) x = b` with `KrylovKit.linsolve` (GMRES) through the `VectorInterface` shim, Float64 and ComplexF64, (a0, a1) ∈ {(1, 0.1), (0.4, 0.25)} | **pass**: converged, residual ≤ 1e-11, solution vs dense solve ≤ 1e-10; `eigsolve` gives the dense lowest eigenvalue and the DMRG energy |

T0–T3 pass, so the gate to Phase 1 (`claude/telum-core`) is open.

### 9.2 T4 payoff record (counts and kng timings)

Open Heisenberg L = 32 (dimer / Néel start) and open Hubbard L = 8, t = 1,
U = 4, μ = U/2 (N = 8, S = 0 / S^z = 0; ED E0 = −20.235806999130), two-site
DMRG at equal discarded weight `cutoff`, up to 16 sweeps, stop at
\|ΔE\| < 1e-10, Lanczos with 10 vectors.  Arms: Telum SU(2) (`telum_su2`,
whole multiplets), Telum U(1) (`telum_u1`, NDTensors' rule for a
near-degenerate pair at the cut, `truncation_rank(...; rule = :itensor)`)
and ITensor U(1) (`itensor_u1`, `ITensorMPS.dmrg`).  D = multiplets, χ =
states; `D_c/χ_c` at the central bond, `max` over all bonds; cost columns are
Telum's counters per sweep in the last sweep: contraction = Σ m·n·k over
reduced-block GEMMs, SVD = Σ (4 max(m, n) k² + 8 k³), second SVD passes
included.  `max disc` is the weight actually discarded for the Telum arms
and ITensor's reported truncation error for `itensor_u1`.  All rows:
[`ref/telum_t4_mac.csv`](../ref/telum_t4_mac.csv) (per sweep).

| system | cutoff | arm | E | max disc | D_c / χ_c | max D / max χ | contraction | SVD |
|---|---|---|---|---|---|---|---|---|
| heis32 | 1e-6 | telum_su2 | −13.99728932751 | 6.2e-7 | 7 / 19 | 7 / 19 | 2.16e6 | 3.01e5 |
| heis32 | 1e-6 | telum_u1 | −13.99726803395 | 9.7e-7 | 19 / 19 | 19 / 19 | 1.14e7 | 2.85e6 |
| heis32 | 1e-6 | itensor_u1 | −13.99726803395 | 9.7e-7 | – / 19 | – / 19 | – | – |
| heis32 | 1e-8 | telum_su2 | −13.99731512010 | 9.5e-9 | 11 / 29 | 12 / 34 | 6.34e6 | 1.23e6 |
| heis32 | 1e-8 | telum_u1 | −13.99731490119 | 1.2e-8 | 29 / 29 | 34 / 34 | 4.22e7 | 1.28e7 |
| heis32 | 1e-8 | itensor_u1 | −13.99731490119 | 1.0e-8 | – / 29 | – / 34 | – | – |
| heis32 | 1e-10 | telum_su2 | −13.99731561294 | 9.4e-11 | 18 / 50 | 18 / 50 | 1.47e7 | 3.34e6 |
| heis32 | 1e-10 | telum_u1 | −13.99731560930 | 1.8e-10 | 49 / 49 | 49 / 49 | 1.18e8 | 4.00e7 |
| heis32 | 1e-10 | itensor_u1 | −13.99731560930 | 9.8e-11 | – / 49 | – / 49 | – | – |
| hub8 | 1e-6 | telum_su2 | −20.23579951129 | 7.7e-7 | 20 / 42 | 20 / 42 | 1.39e6 | 2.69e5 |
| hub8 | 1e-6 | telum_u1 | −20.23579548076 | 1.3e-6 | 36 / 36 | 36 / 36 | 4.15e6 | 1.15e6 |
| hub8 | 1e-6 | itensor_u1 | −20.23579548076 | 9.4e-7 | – / 36 | – / 36 | – | – |
| hub8 | 1e-8 | telum_su2 | −20.23580688223 | 3.7e-9 | 32 / 72 | 32 / 72 | 2.48e6 | 5.47e5 |
| hub8 | 1e-8 | telum_u1 | −20.23580670232 | 1.2e-8 | 68 / 68 | 68 / 68 | 8.31e6 | 2.21e6 |
| hub8 | 1e-8 | itensor_u1 | −20.23580670232 | 9.5e-9 | – / 68 | – / 68 | – | – |
| hub8 | 1e-10 | telum_su2 | −20.23580699635 | 8.6e-11 | 47 / 103 | 47 / 103 | 4.34e6 | 1.04e6 |
| hub8 | 1e-10 | telum_u1 | −20.23580699597 | 1.1e-10 | 99 / 99 | 99 / 99 | 1.45e7 | 4.40e6 |
| hub8 | 1e-10 | itensor_u1 | −20.23580699597 | 9.3e-11 | – / 99 | – / 99 | – | – |

Findings:

1. **Telum U(1) reproduces ITensor U(1).**  Same χ at every bond maximum
   and centre, energies equal to ≤ 5e-14 at all six points: MPO, DMRG and
   truncation agree across libraries.  With the splitting rule (`:exact`)
   instead, Telum U(1) kept up to 4 more states (hub8: 40 vs 36 at 1e-6).
2. **ITensor under-reports the discarded weight when it drops a
   near-degenerate pair** (NDTensors `truncate!` raises the threshold past
   the pair but reports the weight before that step): at identical χ the
   weight actually discarded is up to 1.9× the reported one (heis32 1e-10:
   1.8e-10 vs 9.8e-11).
3. **χ/D at equal discarded weight:** 2.7–2.8 for heis32 (19/7, 34/12,
   50/18) and 2.1–2.2 for hub8 (42/20, 72/32, 103/47).  SU(2) keeps whole
   multiplets, so it discards less than the cutoff and ends lower in energy
   (hub8 1e-6: 7.5e-6 above ED vs 1.15e-5 for U(1)).
4. **Arithmetic per sweep, U(1)/SU(2):** contraction 5.3, 6.7, 8.1 (heis32)
   and 3.0, 3.4, 3.3 (hub8); SVD 9.5, 10.4, 12.0 and 4.3, 4.0, 4.2.  The
   counters see only reduced blocks, not LurCGT's Clebsch-Gordan and
   X-symbol work, permutations or allocation; the walltimes below show no
   matvec gain at these sizes.
5. **Second SVD passes** (adapter, §3.4 #13): 42–50 of 62 updates per sweep
   for heis32 and 6 of 14 for hub8.

#### Timings (kng job `18821172`)

Stage `telumt4` of `hpc/paper_samenode.sbatch` on `th-cl-rome05n4` (EPYC 7352),
`commit = 5c1260f`, `dirty = 0`, COMPLETED 0:0 in 00:54:22, Julia 1.13.1, 1 thread,
BLAS 1 thread; data in
[`cluster_results/telum-t4-kng/`](../cluster_results/telum-t4-kng/).  One process
per arm: ITensor (OpenBLAS), Telum with MKL, Telum with OpenBLAS (vendor from the
`BLAS` line of each log).  The recorded `telum_manifest_sha256` matches
`env/telum/Manifest.toml` at that commit.

**Consistency with the Mac run** (all 144 rows of the three kng CSVs against
`ref/telum_t4_mac.csv`): D, χ, matvec, second-pass and SVD-cost columns are
identical, energies agree to 1e-13.  The contraction counter differs by at most
1.5 % in sweep 1, 4.4e-4 in sweep 2 and 7.2e-5 from sweep 3 on, also between the MKL and OpenBLAS runs on the same node.  Telum skips a
block only if it is exactly zero (`iszero(sum(abs2, rmt))`, `src/TLArray.jl:437`
**[src]**), so roundoff can decide whether a block that cancels by symmetry is
counted; this explanation is inferred from the source, not traced block by block.
ITensor's `maxdisc` differs only in sweep-1 rows at the 1e-15 level.

**Table 9.2a** [kng] — times in ms.  "update" is `t_update_s`, the mean over all
bonds of one two-site update in the last sweep, with the lowest sweep from
sweep 3 on in parentheses; matvec and SVD are medians of 5 repetitions after a
warm-up call at the central bond (median ≤ 1.11 × minimum).

| system | cutoff | arm | D_c / χ_c | update, OpenBLAS | update, MKL | matvec, OpenBLAS / MKL | SVD, OpenBLAS / MKL |
|---|---|---|---|---|---|---|---|
| heis32 | 1e-6 | itensor_u1 | – / 19 | 9.6 (9.6) | – | 0.53 / – | 0.30 / – |
| heis32 | 1e-6 | telum_u1 | 19 / 19 | 70.4 (11.9) | 12.0 (12.0) | 0.38 / 0.39 | 0.42 / 0.43 |
| heis32 | 1e-6 | telum_su2 | 7 / 19 | 197.8 (197.8) | 121.5 (121.5) | 0.88 / 0.91 | 0.39 / 0.29 |
| heis32 | 1e-8 | itensor_u1 | – / 29 | 11.5 (10.9) | – | 0.55 / – | 0.43 / – |
| heis32 | 1e-8 | telum_u1 | 29 / 29 | 127.7 (86.2) | 88.9 (13.4) | 0.53 / 0.58 | 1.13 / 1.09 |
| heis32 | 1e-8 | telum_su2 | 11 / 29 | 212.6 (212.6) | 388.1 (215.9) | 0.81 / 0.97 | 0.57 / 0.66 |
| heis32 | 1e-10 | itensor_u1 | – / 49 | 13.4 (12.6) | – | 0.78 / – | 0.60 / – |
| heis32 | 1e-10 | telum_u1 | 49 / 49 | 15.5 (15.5) | 86.7 (86.7) | 0.73 / 0.76 | 1.46 / 1.61 |
| heis32 | 1e-10 | telum_su2 | 18 / 50 | 154.2 (123.4) | 119.8 (119.8) | 1.96 / 2.07 | 0.83 / 0.78 |
| hub8 | 1e-6 | itensor_u1 | – / 36 | 42.9 (42.9) | – | 4.81 / – | 1.23 / – |
| hub8 | 1e-6 | telum_u1 | 36 / 36 | 616.3 (616.3) | 294.4 (294.4) | 4.19 / 3.93 | 7.64 / 6.72 |
| hub8 | 1e-6 | telum_su2 | 20 / 42 | 977.8 (732.9) | 1309.0 (1283.7) | 7.85 / 9.67 | 5.41 / 4.83 |
| hub8 | 1e-8 | itensor_u1 | – / 68 | 47.8 (45.8) | – | 5.31 / – | 1.46 / – |
| hub8 | 1e-8 | telum_u1 | 68 / 68 | 434.6 (63.5) | 159.5 (61.9) | 4.82 / 4.78 | 10.53 / 9.48 |
| hub8 | 1e-8 | telum_su2 | 32 / 72 | 1144.6 (1144.6) | 120.3 (120.3) | 9.32 / 9.67 | 6.57 / 5.43 |
| hub8 | 1e-10 | itensor_u1 | – / 99 | 52.7 (52.7) | – | 6.20 / – | 1.82 / – |
| hub8 | 1e-10 | telum_u1 | 99 / 99 | 424.4 (67.1) | 75.9 (75.9) | 5.92 / 5.68 | 11.65 / 11.12 |
| hub8 | 1e-10 | telum_su2 | 47 / 103 | 480.7 (480.7) | 601.9 (601.9) | 10.78 / 11.05 | 7.67 / 8.27 |

**`t_update_s` of the Telum arms is not a steady-state cost.**  Sweeps whose
contraction counts agree within 2 % differ by up to 25× (heis32 1e-6 `telum_u1`,
OpenBLAS: 303 ms in sweep 4, 11.9 ms in sweep 5), against at most 1.4× for
ITensor.  The cause is not identified:

- The MKL and OpenBLAS runs do the same work, but their slow sweeps differ.
  Compilation and cache misses are set by types and sectors, so on their own
  they would hit both runs alike.
- `telum_u1` is affected too, and Abelian symmetries skip the Clebsch-Gordan
  code (Telum `src/contract.jl:1285-1361`, LurCGT `src/CGTSVD.jl:88` **[src]**),
  so LurCGT is not the cause there.
- A replay of the 12 Telum points on the Mac (Julia 1.13.2, OpenBLAS; script and
  output in the PR description) does not reproduce it: from sweep 3 on, the
  slowest sweep of a point is at most 1.51× the fastest, and no last sweep
  compiles anything.  This does not exclude a cause specific to the kng node or
  its Julia 1.13.1.
- Waiting (I/O, preemption) alone does not explain it.  If the rest of the job
  used at most 2 CPUs (precompilation runs 2 workers), `sacct`'s TotalCPU of
  57:18 leaves at most about 350 s off the CPU in the two Telum runs.  Without
  the cold sweeps 1–2 at 1e-6, their sweeps take about 830 s more than
  `n_mv * t_matvec + t_svd` per update; part of that is regular vector and
  environment work.  GC or compilation inside the process stays possible.

The stage records only sweep means, so the slow updates cannot be removed
afterwards.  The analysis below rests on the micro-benchmarks; the `update` rows
of Table 9.2b are listed for completeness and support no conclusion on Telum.

**Table 9.2b** [kng] — ratios of the times in Table 9.2a (> 1: the second arm is
faster).  *Library*: both OpenBLAS, same χ.  *Symmetry*: same BLAS.  *Net*:
ITensor always OpenBLAS, SU(2) with OpenBLAS / MKL.  *Counts* are the per-sweep
operation-count ratios of finding 4 (all bonds), the times are at the central bond.

| system | cutoff | χ_c, U(1) / SU(2) | quantity | library, U(1) / ITensor | symmetry, U(1) / SU(2), OpenBLAS / MKL | counts, U(1) / SU(2) | net, ITensor / SU(2), OpenBLAS / MKL |
|---|---|---|---|---|---|---|---|
| heis32 | 1e-6 | 19 / 19 | matvec | 0.70 | 0.43 / 0.43 | 5.3 | 0.61 / 0.59 |
| heis32 | 1e-6 | 19 / 19 | SVD | 1.44 | 1.08 / 1.48 | 9.5 | 0.75 / 1.01 |
| heis32 | 1e-6 | 19 / 19 | update (not usable) | 7.31 | 0.36 / 0.10 | – | 0.05 / 0.08 |
| heis32 | 1e-8 | 29 / 29 | matvec | 0.96 | 0.65 / 0.60 | 6.7 | 0.68 / 0.57 |
| heis32 | 1e-8 | 29 / 29 | SVD | 2.66 | 1.99 / 1.66 | 10.4 | 0.75 / 0.65 |
| heis32 | 1e-8 | 29 / 29 | update (not usable) | 11.07 | 0.60 / 0.23 | – | 0.05 / 0.03 |
| heis32 | 1e-10 | 49 / 50 | matvec | 0.94 | 0.37 / 0.37 | 8.1 | 0.40 / 0.37 |
| heis32 | 1e-10 | 49 / 50 | SVD | 2.45 | 1.77 / 2.05 | 12.0 | 0.72 / 0.76 |
| heis32 | 1e-10 | 49 / 50 | update (not usable) | 1.16 | 0.10 / 0.72 | – | 0.09 / 0.11 |
| hub8 | 1e-6 | 36 / 42 | matvec | 0.87 | 0.53 / 0.41 | 3.0 | 0.61 / 0.50 |
| hub8 | 1e-6 | 36 / 42 | SVD | 6.20 | 1.41 / 1.39 | 4.3 | 0.23 / 0.25 |
| hub8 | 1e-6 | 36 / 42 | update (not usable) | 14.38 | 0.63 / 0.22 | – | 0.04 / 0.03 |
| hub8 | 1e-8 | 68 / 72 | matvec | 0.91 | 0.52 / 0.49 | 3.4 | 0.57 / 0.55 |
| hub8 | 1e-8 | 68 / 72 | SVD | 7.22 | 1.60 / 1.75 | 4.0 | 0.22 / 0.27 |
| hub8 | 1e-8 | 68 / 72 | update (not usable) | 9.09 | 0.38 / 1.33 | – | 0.04 / 0.40 |
| hub8 | 1e-10 | 99 / 103 | matvec | 0.95 | 0.55 / 0.51 | 3.3 | 0.58 / 0.56 |
| hub8 | 1e-10 | 99 / 103 | SVD | 6.42 | 1.52 / 1.34 | 4.2 | 0.24 / 0.22 |
| hub8 | 1e-10 | 99 / 103 | update (not usable) | 8.06 | 0.88 / 0.13 | – | 0.11 / 0.09 |

Timing findings:

1. **Library overhead (same χ, OpenBLAS).**  The Telum U(1) matvec takes
   0.70–0.96 of the ITensor time.  The Telum U(1) SVD is slower: 1.4–2.7×
   (heis32) and 6.2–7.2× (hub8).  The second pass can account for at most about
   2× of this, so hub8 has at least a factor 3 from another source.
2. **Symmetry gain (same BLAS).**  The SU(2) matvec is *slower* than the U(1) one
   at every point, 1.5–2.7×, although its operation count is 3.0–8.1× lower.
   The SU(2) SVD is 1.1–2.1× faster, against 4.0–12× in counts.
3. **Net.**  ITensor U(1) is faster than Telum SU(2): matvec 1.5–2.7×, SVD
   1.3–1.5× (heis32) and 3.7–4.6× (hub8).  The one exception is the heis32 1e-6
   SVD with MKL, a tie (1.01).
4. **Trend with χ.**  There is no consistent one.  The net matvec ratio
   (OpenBLAS / MKL) goes 0.61 / 0.59, 0.68 / 0.57, 0.40 / 0.37 for heis32
   (χ_c = 19, 29, 49), away from SU(2), and 0.61 / 0.50, 0.57 / 0.55,
   0.58 / 0.56 for hub8 (36, 68, 99), flat or slightly towards it.  The SU(2)
   SVD gain over U(1) goes 1.08, 1.99, 1.77 (OpenBLAS) and 1.48, 1.66, 2.05 (MKL)
   for heis32 and peaks at 1e-8 for hub8.  The data do not bracket a crossover,
   so none is quoted, and nothing here extrapolates to χ = 100–200 or M8 sizes.
5. **MKL against OpenBLAS** on this EPYC node: matvec 0.94–1.23, SVD 0.74–1.15
   (MKL / OpenBLAS), no consistent winner.
6. **Cold start.**  Only the first cutoff (1e-6) of each system and arm starts
   cold; `telum_su2` runs before `telum_u1` and pays for the code they share.  Its
   sweep 1 takes per update 1.04 s (ITensor), 1.67–1.76 s (`telum_u1`) and
   1.88–1.93 s (`telum_su2`) for heis32; for hub8 0.015 s (ITensor, mostly
   compiled by heis32), 4.3–4.8 s and 5.9–7.3 s.  It contains Julia compilation
   and, for `telum_su2`, the empty LurCGT cache, which this data cannot separate.
   At 1e-8 and 1e-10 sweep 1 takes 3–42 ms, except 0.50 s for hub8 1e-10
   `telum_su2` with MKL.

**The SVD rows compare `svd` with `svd`, not with what ITensor's sweeps run.**
`ITensorMPS.dmrg` and `linsolve` split bonds with `factorize`, which uses `eigen`
of the density matrix when `cutoff > 1e-12` and `svd` otherwise (ITensors 0.9.32,
`matrix_decomposition.jl` **[src]**; call counts on the Mac, Heisenberg L = 10:
36 of 36 updates use `eigen` at cutoff 1e-6, 1e-10 and 1e-11, 36 of 36 use `svd`
at 1e-13).  The ITensor sweeps of T4 therefore used `eigen`, which was not
benchmarked, and the SVD ratios do not measure ITensor's actual truncation cost.
The matvec rows are not affected.

Caveats: the Telum SVD benchmark times `svd_truncate` (two passes when it
truncates, §3.4 #13) against one ITensor `svd`; the micro-benchmarks are at the
central bond while `t_update_s` averages over all bonds, so
`t_update - n_mv * t_matvec - t_svd` is not a clean measure of the
vector-operation cost; Telum uses the hand-written `lanczos_ground` with two
Gram-Schmidt passes, ITensor uses KrylovKit; Telum's cost counters stay on in
the timed sweeps; one job on one node.

### 9.3 Files and notes for Phase 1

- `env/telum/` (`Project.toml`, `Manifest.toml`); `test/telum/runtests.jl`,
  `test_primitives.jl` (T1), `test_models.jl` (T2), `test_local_linsolve.jl`
  (T3); `test/telum/support/`: `dense.jl` (copied `to_sparse_array`, dense
  ED references), `mpo.jl` (`build_mpo`, Heisenberg and Hubbard MPOs),
  `dmrg.jl` (`svd_truncate`, `truncation_rank`, product MPS, environments,
  `canonicalize!`, Lanczos, `dmrg2!`), `vi_shim.jl` (`VectorInterface` on
  `AbstractTLArray`); `ref/telum_t4_payoff.jl`, `ref/telum_t4_itensor.jl`,
  `ref/telum_t4_mac.csv`.
- MPS convention for the helper layer: left bond and site incoming, right
  bond outgoing; keep it with `legflip` after right-to-left splits (§3.4 #10).
- `test/check_repo_hygiene.py` checks `src/**/*.jl` imports against the root
  `Project.toml` only, so `src/telum/` code that imports Telum (declared in
  `env/telum` by D1) will fail it until the check also reads
  `env/telum/Project.toml` for `src/telum/`.
- The root test suite does not run `test/telum/`; CI or the verify list in
  `AGENTS.md` needs the `env/telum` command above once Phase 1 code lands.

### 9.4 What T4 means for the `linsolve` port

T4 is DMRG, so it covers `linsolve` only in part.

**Table 9.4a** [kng] — walltime shares of the ITensor steppers (not FLOP counts)
and what T4 measured.  L = 100: Heisenberg with QN, cutoff 1e-10, job `18760409`
(EPYC 7352, the CPU model of the T4 job); trapezoid n = 4 (χ ≤ 108); spectral
p = 6 `hw_auto` / p = 4 `fast-v2` (stage χ ≤ 165).  Dense-X: METTS replay, dense
tensors, χ ≤ 200, cutoff 1e-11, production arm of job `18760390`, both tasks
(Xeon E5-2650L).  Shares are from the `*_solverdiag.csv` and `*_substeps.csv` files
([`reports/m7-cost-audit-2026-12-17.md`](../reports/m7-cost-audit-2026-12-17.md)
§3, §4 items 6–7).

| part of a step | trapezoid, L = 100 | trapezoid, Dense-X | spectral, L = 100 | measured in T4 |
|---|---|---|---|---|
| operator application (matvec) | 48 % | 51–52 % | 66 / 67 % | yes, central bond, `Float64` |
| GMRES remainder (`inner`, `add`, orthogonalisation) | 21 % | 9 % | 25 / 20 % | no: T4 uses Lanczos, its vector operations only inside `t_update_s` |
| right-hand side (`apply` + compressed sum) or spectral setup | 18 % | 30 % | < 1 % | no |
| factorisation and truncation | 8 % | 6 % | 4 / 5 % | partly: `svd`, while ITensor uses `eigen` at these cutoffs (§9.2) |
| environments | 5 % | 4–5 % | 3 / 4 % | no: only inside `t_update_s`, unusable for Telum |

- For the L = 100 trapezoid, 44 % of the walltime (GMRES remainder, right-hand
  side, environments) has no usable T4 measurement.
- A faster matvec alone is not enough: even a free matvec would make the L = 100
  trapezoid only about 1.9× faster, and spectral about 3×.
- The two steppers differ: the right-hand side matters for the trapezoid only,
  spectral spends about 90 % in matvec and GMRES remainder.
- The spectral stage index, the `:schur` solver and one-site sweeps are not in T4.
- The shares are those of ITensor.  Telum's will differ, since its kernels do not
  slow down or speed up by one common factor (Table 9.2b).

For χ ≤ 103, neither kernel of Telum SU(2) beats ITensor U(1) (§9.2, findings
2–3; one tie), and the SU(2) matvec is slower than Telum's own U(1) one.  The
paper runs use larger bonds (χ = 100–200), where T4 has no data.  Whether SU(2)
pays there is open.

Candidate Phase 1 measurements and optimisations.  These are proposals, not
approved work:

| # | Candidate | Evidence | Status |
|---|---|---|---|
| 1 | Kernel benchmark at χ = 100–200: matvec, `inner`, `add`, environment update, and truncation by `svd` and by `eigen`, for ITensor U(1), Telum U(1) and SU(2) | Table 9.2b: SU(2) matvec slower at every χ measured, no consistent trend | [kng] up to χ = 103; larger χ not measured |
| 2 | Time `apply` + compressed sum early, also with the single-MPO right-hand side of §5.2 | 18 % (L = 100) and 30 % (Dense-X) of the ITensor trapezoid (Table 9.4a); Telum has neither `apply` nor a compressed sum (§3.0 #3) | [kng] for ITensor; not measured for Telum |
| 3 | Record time, GC and compile time per update (median, not sweep mean) | `t_update_s` unusable for Telum (§9.2) | needed before any sweep-level timing |
| 4 | One-pass truncation: cut the first pass's `U, S, Vd` instead of a second `svd` | second pass in 42–50 of 62 (heis32) and 6 of 14 (hub8) updates per sweep; saves at most about 2× in the SVD | [theory] for the gain |
| 4b | Truncate through `eigen` of the density matrix, as ITensor does at cutoff > 1e-12 | Telum has `eigen` for rank-2 tensors (`src/eig.jl:487` **[src]**) and its eigenvalue list gives the discarded weight before the cut (each value times its multiplet dimension, which the list also holds); `discard_eigen` keeps the *smallest* eigenvalues and may shift the cut (`tol = 0.1` by default), so it needs $-\rho$ and `tol = 0`, with roundoff of the wrong sign clamped to zero.  The two-site tensor must first be fused to a rank-2 $\rho$ (`getIdentity`) and the kept vectors unfused, which adds to the cost | [theory]; not tested.  Less accurate than `svd` for small singular values, hence ITensor's 1e-12 limit |
| 5 | Find the rest of the hub8 SVD overhead | 6.2–7.2× ITensor at equal χ, of which the second pass explains at most about 2× | [kng]; cause unknown |
| 6 | Block-wise `inner` and fused `add` in `vi_shim.jl`, instead of `(x' * y)[]` and out-of-place sums | GMRES remainder 21 % (trapezoid) and 20–25 % (spectral) at L = 100 in ITensor (Table 9.4a); GMRES with $m_K$ vectors needs $O(m_K^2)$ of them per local solve; today each `inner` is a full tensor contraction and each `add` allocates | [theory], from the code; not timed in T4 |
| 7 | CG instead of GMRES for the trapezoid | with `shift = E0` (or lower) the operator is Hermitian with eigenvalues $1 + \tfrac{\Delta\tau}{2}\lambda \ge 1$ ([`trapezoid.md`](trapezoid.md) §3), and so is its projection on an orthonormal local basis; CG keeps a fixed number of vectors; KrylovKit 0.8.3 selects it with `isposdef = true` | [theory]; CG does not minimise the residual, and at the late-panel condition numbers (up to about 4.4e3, `m7-cost-audit` §4 item 7) it may lose orthogonality, so parity with GMRES needs its own test.  Not for spectral, whose stage matrix is not symmetric |
