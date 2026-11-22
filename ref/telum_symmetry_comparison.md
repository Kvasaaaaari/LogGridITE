# Symmetry Protection Comparison: ITensors.jl vs. Telum.jl

Source-verified audit of [`ref/itensor_symmetry.md`](itensor_symmetry.md) followed
by a line-by-line analysis of symmetry protection in **Telum.jl** and a
side-by-side comparison with **ITensors.jl / NDTensors.jl / ITensorMPS.jl**.
This note complements the high-level porting roadmap in
[`docs/telum_migration.md`](../docs/telum_migration.md).

**Sources verified (2026-11-21)**

| Library | Version / commit | Inspected path |
|---|---|---|
| `ITensors.jl` | `0.9.32` | `~/.julia/packages/ITensors/rRwEF/` (`src/`, `docs/src/`) + `docs.itensor.org` |
| `NDTensors.jl` | `0.4.32` | `~/.julia/packages/NDTensors/9ENPn/` (`src/blocksparse/`, `src/NDTensors.jl`) |
| `ITensorMPS.jl` | `0.4.2` | `~/.julia/packages/ITensorMPS/Ebt09/` (`src/`) |
| `Telum.jl` | `0.2.0` (`1e3109c`, 2026-07-01) | `ssblee/Telum.jl` (`src/TLArray.jl`, `contract.jl`, `sum_tlarray.jl`, `svd.jl`, `eig.jl`, `get1jtensor.jl`, `getIdentity.jl`, `localspaces/*.jl`, `test/`) |

---

## 0. Executive Summary

Both libraries enforce symmetry **structurally** rather than by post-hoc
numerical projection, but they do so through fundamentally different
architectures:

- **ITensors.jl** enforces **Abelian flux conservation** ($U(1)$, $Z_n$, up to 4
  named charges) via block-sparse storage (`BlockSparseTensor`), unique index
  IDs, runtime arrow checks, and element-level `setindex!` flux guards.
- **Telum.jl** enforces **product Abelian + non-Abelian representation theory**
  (`ProductSymm` over $Z_n, U(1), SU(N), SO(N), Sp(2N)$) via a **Wigner–Eckart
  Structure-of-Arrays (SoA) container** (`TLArray`) separating Clebsch–Gordan
  mixing matrices (`wmatdata`/`wmatinfo`, allocated **only** for non-Abelian
  factors) from reduced matrix tensors (`RMTs`).  Element-level `setindex!` does
  not exist: symmetry validity is maintained by **algebraic closure** from
  validated generators (`getLocalSpace`, `getvac`, `getIdentity`, `get1jtensor`)
  coupled to `LurCGT.jl` (`getNsave_Xsymbol`, `getNsave_CGTSVD`,
  `getNsave_validout`, `get_dualq`).

---

## 1. Verification Audit of `ref/itensor_symmetry.md`

Every major claim in [`ref/itensor_symmetry.md`](itensor_symmetry.md) — `QN` /
`QNVal` (`maxQNs = 4`, negative modulus for fermions), `Index` equality ignoring
`dir`, arrow rules in contraction/addition/`directsum`, `setindex!` flux guard,
block-sparse SVD/QR/eigen, `combiner`, `random_mps` state requirement,
`using_auto_fermion()`, `removeqns(::MPS)` namespace bug, and §8.2–8.3 project
benchmarks — was verified against installed sources and ITensor documentation.
Five subtle inaccuracies or drifts were found and corrected directly in
[`ref/itensor_symmetry.md`](itensor_symmetry.md):

| Section | Original statement | Verified ground truth | Source |
|---|---|---|---|
| Header | `NDTensors.jl` path listed as `ITensors/rRwEF/NDTensors/` | Active package resolved by `Manifest.toml` is standalone `~/.julia/packages/NDTensors/9ENPn/` (the monorepo copy also exists) | `Manifest.toml` |
| §1.4 | Only described `ITensor(QN(), inds...)` | `ITensor(QN(), inds...)` pre-allocates all zero-flux blocks and errors if none exist; `ITensor(inds::QNIndices)` returns `emptyITensor` (`flux === nothing`) whose flux is set by the first `setindex!` | `ITensors/src/qn/qnitensor.jl:158-190` |
| §2.2 | Said `A + B`, `A - B`, `α*A` require matching arrows | Unary `α*A` has only one tensor; the `_map!!` arrow check applies to binary `A + B`, `A - B`, `map!`, `axpy!` | `ITensors/src/itensor.jl:1971-1975` |
| §2.3 | Implied `+(ψ₁, ψ₂; alg="directsum")` always fails for QN MPSs | It works when both QN MPSs have identical bond arrow directions; it fails in `trapezoid_rhs` because `ψ` and `apply(H, ψ)` can carry opposite link arrows | `ITensorMPS/src/abstractmps.jl:1463-1495` |
| §4.2 | "every tensor has `flux(T_j) = QN()`" | True only when total state charge $Q_{\mathrm{tot}} = 0$. In `MPS(sites, states)`, sites `1..N-1` have `flux = QN()` while **site `N`** (or the orthogonality center after `orthogonalize!`) carries $Q_{\mathrm{tot}}$ | `ITensorMPS/src/mps.jl:347-370`, `abstractmps.jl:2362-2369` |
| §3.2 (confirmed) | Block-sparse `factorize` chooses `"qr"` when untruncated | Confirmed in code (`matrix_decomposition.jl:815-822` + `NDTensors.qx` at `blocksparse/linearalgebra.jl:358`); ITensor's own docstring (`lines 740-742`) is stale | `matrix_decomposition.jl:740-822` |
| §8.2 | Cited `src/spectral.jl:182-297, 357` | Updated to `src/spectral.jl:182-302, 499-639` after the spectral refactor | `src/spectral.jl` |

---

## 2. Telum.jl Symmetry Protection Internals

### 2.1 Compile-Time Symmetry Type (`ProductSymm`) and SoA Layout (`TLArray`)

> [!NOTE]
> `Telum.jl`'s own `TELUM_QUICK_REFERENCE.md` still describes an older
> `rows::Vector{row}` layout.  In actual source at commit `1e3109c`
> (`src/TLArray.jl:454-541`), `TLArray` uses a **Structure-of-Arrays (SoA)**
> layout and subtypes `AbstractArray{T, QD}`:

```julia
abstract type ProductSymm{Syms<:Tuple{Vararg{Symmetry}}} <: Symmetry end

abstract type AbstractTLArray{T, QD, N, RD, QT, PS<:ProductSymm, M, RMT<:AbstractArray{T, RD}} <:
              AbstractArray{T, QD} end

struct TLArray{T, QD, N, RD, QT, PS<:ProductSymm, M, RMT<:AbstractArray{T, RD}} <:
       AbstractTLArray{T, QD, N, RD, QT, PS, M, RMT}
    qlabels::Vector{NTuple{QD, QT}}                 # physical leg irrep labels per sector
    wmatdata::Vector{Float64}                       # flat arena of non-Abelian outer-multiplicity w-matrices
    wmatinfo::Vector{WMatInfo{M}}                   # M = n_nonabelian_symmetries(PS) slices per sector
    RMTs::Vector{RMT}                               # rank RD = QD + N reduced matrix tensors
    isdefined::BitVector                            # lazy-evaluation / assigned-sector mask
    iszero::BitVector                               # zero-RMT mask
    inds::NTuple{QD, TLIndex}                       # leg metadata (no unique ID)
    spaces::NTuple{QD, Vector{Tuple{QT, Int}}}      # cached sorted (qlabel, RMT_dim) per leg
end
```

Key architectural protection properties:

1. **Compile-time symmetry group safety:** `PS<:ProductSymm`, `N` (number of
   symmetry factors), `QT` (sector label tuple type), and `M` (count of
   non-Abelian factors) are **type parameters**.  Contracting or adding tensors
   with incompatible symmetries fails immediately at Julia method dispatch or
   explicit symmetry-tuple checks (`sum_tlarray.jl:659-663`,
   `contract.jl:1646`).
2. **Zero w-matrix overhead for Abelian factors:** `M = n_nonabelian_symmetries(PS)`
   (`TLArray.jl:46-79, 484`).  Abelian factors (`U1`, `Z`) carry trivial 1D
   CGTs and allocate no w-matrix arena slots; `sector_wmat` returns a fixed
   `1×1` unit matrix on demand.
3. **Wigner–Eckart rank invariant:** Every RMT has rank `RD = QD + N`: the first
   `QD` axes are physical reduced-multiplicity dimensions (matching `spaces`),
   and the trailing `N` axes are **outer-multiplicity (OM)** axes (dimension 1
   for Abelian factors, $\ge 1$ when non-Abelian fusion trees have multiplicity
   $>1$, e.g. $SU(3)$).
4. **Unit-Frobenius CGT normalization:** Every Clebsch–Gordan tensor in `LurCGT`
   is normalized to $\|C\|_F = 1$ (QSpace convention) and w-matrix columns are
   orthonormal.  Consequently, for any rank-2 diagonal/identity sector on irrep
   $q$ of dimension $d_q = \prod_n \dim(S_n, q_n)$, Telum multiplies the RMT by
   $\sqrt{d_q}$ (`get1jtensor.jl:66`, `svd.jl:1806-1808`), so
   `norm(q) = sqrt(sum(sum(abs2, rmt) for nonzero sectors))` (`TLArray.jl:2461`)
   equals the dense Frobenius norm identically without re-weighting by $d_q$.
5. **Lazy views (`TLArrayView`):** `conj(q)` / `q'`, scalar multiplication
   `fac * q`, and `permutedims` return a single-layer `TLArrayView` storing
   `(arr, conj, scale, perm, wmatdata, wmatinfo)` (`TLArray.jl:532-541`),
   avoiding RMT copies while eagerly transforming the small w-matrix metadata.

### 2.2 `TLIndex` Metadata and Equality Semantics

```julia
struct TLIndex
    itags::Itag   # sorted comma-separated canonical tag set ("" = untagged)
    dir::Char     # '+' incoming, '-' outgoing
    plev::Int     # prime level (>= 0)
    lock::Int     # 0 = contractable; >0 = decremented on contraction; -1 = permanent lock
    dual::Bool    # distinguishes representation space from its dual (1j-flipped) space
end
Base.:(==)(a::TLIndex, b::TLIndex) =
    a.itags == b.itags && a.dir == b.dir && a.plev == b.plev && a.dual == b.dual
```

Notice the **exact inversion** relative to ITensors:

- ITensor `Index`: has a random `UInt64` `id`; `==` compares `(id, plev, tags)`
  and **ignores `dir`**, so `i == dag(i)` is `true`.
- Telum `TLIndex`: has **no unique `id`**; `==` compares `(itags, dir, plev, dual)`
  and **ignores `lock`**, so opposite arrows are **not** equal
  (`idx != change_dir(idx)`).  Leg identity within a tensor is enforced by
  `_check_unique_inds`: no two legs with non-empty `itags` may satisfy `==`
  (`TLArray.jl:428-435`), and untagged legs must have `lock == 0`
  (`TLArray.jl:418-424`).

### 2.3 No `setindex!`: Symmetry by Algebraic Closure

Telum defines **no `Base.setindex!` on `TLArray`** (verified by grepping the
entire `src/` tree).  You cannot mutate an individual tensor element or inject a
forbidden amplitude:

- **Low-level constructor (`TLArray.jl:469-512`)** validates structural
  invariants (`RD == QD + N`, `M`, arena bounds, `DiagRMT` axes, unique tagged
  indices, empty-tag lock=0, 0D w-matrix normalization, and 1×1 negative
  w-matrix sign orientation), but does **not** re-check Clebsch–Gordan
  admissibility on raw `qlabels` — it is an internal builder.
- **Public symmetry closure:** All user tensors originate from validated
  symmetry generators (`getLocalSpace` via `LurCGT.decompose_space` /
  `decompose_irop`, `getvac`, `getIdentity` via `LurCGT.getNsave_validout`,
  `get1jtensor` via `LurCGT.get_dualq`, `empty_tlarray`), and every operation
  maps valid `TLArray`s to valid `TLArray`s.

### 2.4 Arrow Flipping (`legflip` / `get1jtensor`) vs. Retagging

In ITensors, arrows are Abelian signs ($\pm 1$) and `dag(i)` simply negates
`dir`.  In a non-Abelian library, reversing a single leg arrow replaces irrep
$q$ by its **dual irrep** $q^*$ (`get_dualq`) and introduces Frobenius–Schur
phases (e.g., the antisymmetric $2\times 2$ $\epsilon$-tensor for $SU(2)$
half-integer spins).

Accordingly, Telum enforces a hard barrier:

- `TLArray(q, inds)` (metadata replacement) **forbids changing `dir`** on any
  leg:
  ```julia
  @assert ntuple(l -> inds[l].dir, QD) == ntuple(l -> q.inds[l].dir, QD)
  ```
  (`TLArray.jl:1113`).
- Flipping a single leg requires `legflip(q, leg)`, which contracts that leg
  with the rank-2 **1j tensor** `get1jtensor(q, leg)` (`get1jtensor.jl:43-81`),
  mapping each sector $q \mapsto q^*$ (`dual_splist`), toggling `dual`, flipping
  `dir`, and scaling the diagonal RMT by $\sqrt{d_q}$.
- Flipping **all** legs simultaneously is handled by `conj(q)` / `q'`, which
  conjugates RMTs, flips every `dir`, and transforms w-matrices via
  `LurCGT.getNsave_Conjperm`.

### 2.5 Contraction Protection (`Base.:*` vs. `contract`)

Telum provides two contraction entry points with **subtly different guard
profiles** (`src/contract.jl:994-1035, 1645-1850`):

| Check | `q1 * q2` (`contract.jl:994`) | `contract(q1, legs1, q2, legs2; verify_legs=true)` (`contract.jl:1645`) |
|---|---|---|
| Opposite `dir` (`'+'` vs `'-'`) | Required (`idx1 == change_dir(idx2)`) | `@assert idx1.dir != idx2.dir` |
| Matching `itags` & non-empty | Required (untagged legs skipped) | `@assert idx1.itags == idx2.itags` |
| Matching `dual` | Required (part of `==`) | `@assert idx1.dual == idx2.dual` |
| Matching `plev` | Required (part of `==`) | **Not asserted** in `verify_legs` |
| `lock == 0` | Required (locked legs skipped) | **Not asserted** (allows contracting locked legs explicitly) |
| Matching `spaces` | Filter condition (`spaces1[i] == spaces2[j]`) | `@assert spaces1[legs1[i]] == spaces2[legs2[i]]` |
| Ambiguity check | Errors if >1 leg matches; asserts $\ge 1$ matched leg | Explicit tuples; no ambiguity |
| `reduce_lock=true` | Decrements `lock > 0` by 1 on any free leg whose opposite-dir match existed in the other tensor (`contract.jl:1839-1850`) | Same (default `reduce_lock=true`) |

> [!WARNING]
> **Subtle `Base.:*` gotcha (`contract.jl:1011-1015`):** Because
> `spaces1[i] == spaces2[j]` is inside the candidate filter of `q1 * q2`, two
> legs with identical `(itags, plev, dual)` and opposite `dir` but **different**
> sector space lists will be **silently skipped** by `*` (only erroring if *no*
> other legs match!).  Explicit `contract(...; verify_legs=true)` catches the
> mismatch immediately.

Inside `contract`, non-Abelian symmetry protection runs in two stages:

1. **Sector pairing:** Input sectors are sorted and paired by identical
   contracted `qlabels` (`_possible_pair_table`).
2. **X-symbol contraction & forbidden-sector rejection:** For each Abelian
   factor, `_prepare_contract_interval_for_symmetry(::Type{<:AbelianSymm}, ...)`
   uses a trivial `1×1` factor.  For each non-Abelian factor, it queries
   `LurCGT.getNsave_Xsymbol(S, up1sp, dn1sp, up2sp, dn2sp, ctlegs1, ctlegs2)`
   (`contract.jl:1431`), caches impossible output sector tuples in
   `impossible_sets` (`contract.jl:1340-1365, 1456`), and skips any output
   sector whose CGT fusion vanishes before any RMT matmul occurs.

### 2.6 Addition (`+`, `-`, `sum`) and Direct Sum (`oplus`)

- **Addition (`src/sum_tlarray.jl`):**
  - Verifies identical `(QD, N, RD, QT, PS, M)` across all summands
    (`sum_tlarray.jl:659-663`).
  - Automatically finds the unique leg permutation matching **both**
    `TLIndex` equality (`itags, dir, plev, dual`) **and** `spaces`
    (`_find_leg_permutation`, lines 24-45), erroring if none or $>1$ exists.
  - For sectors present in multiple summands, merges w-matrices via QR
    compression (`_sum_prepare_wmat_slot`) and projects the RMTs into the common
    compressed OM basis so outer-multiplicity spaces never grow redundantly.
  - Scalar shift `q ± x` (`TLArray.jl:2431-2441`) is restricted to rank-2
    operators with one `'+'` leg, one `'-'` leg, and identical `spaces` on both
    legs (auto-inserting `_identity_on_tlarray(q)`).
- **Direct sum (`oplus`, `src/TLArray.jl:2606-2715`):**
  - Requires identical `symm`, rank `QD`, and matching `(itags, dir, plev, lock)`
    across all operands — **note that `dual` is intentionally ignored** when
    matching legs (`_qindex_match_for_oplus`, line 2606), and the result
    inherits `ref.inds`.
  - Non-direct-sum legs must have identical `spaces`
    (`_build_vector_oplus_spaces`, lines 2693-2697).
  - On direct-sum legs, **equal qlabel sectors are merged** by summing their
    reduced multiplicity dimensions `RMT_dim` (`_sum_splists_many`), preserving
    sorted unique-qlabel leg spaces — unlike ITensor's `directsum`, which
    concatenates raw block lists via `vcat` without merging duplicate QNs.

### 2.7 Decompositions (`svd` and `eigen`)

- **CGTSVD (`src/svd.jl`):**
  - Splits `q` across `left_legs` / `right_legs` via `LurCGT.getNsave_CGTSVD`
    into symmetry classes keyed by the bond irrep sector $q$.
  - Within each class, runs dense `svd(mat; full=false)` on the reduced matrix
    and rescales `F.U .* sqrt(dimq)`, `F.S ./ sqrt(dimq)`, `F.Vt .* sqrt(dimq)`
    (`svd.jl:1588-1595`).  Thus `result.S[j]` is the **per-state** singular
    value $\sigma_j$ (shared across all $d_q = \text{dimq}$ degenerate states
    of the multiplet), while `_build_svd_cgtsvd_S` multiplies `svals` back by
    `sqrt(dimq)` when building the `S::TLArray` RMT (`svd.jl:1806-1808`).
  - **Truncation semantics (`svd.jl:1655-1750`):**
    - `cutoff`: drops singular values with $\sigma \le \text{cutoff}\cdot \sigma_{\max}$
      (relative singular-value ratio, **not** ITensor's relative discarded
      weight $\sum_{\text{disc}} s^2 / \sum s^2$).
    - `Nkeep`: caps the global count of kept **multiplets** (`resize!(entries, min(Nkeep, ...))`),
      not total states.
    - When `get_lists=true`, `SVDResult` returns `kept_list` and `trunc_list`
      whose entries are exact 4-tuples `(sv::Float64, degeneracy::Int, sector::QT, full_index::Int)`
      (`svd.jl:1738-1748`).  Therefore, exact **discarded weight** matching
      ITensor's convention can be computed directly as:
      $$\epsilon_{\mathrm{disc}} = \frac{\sum_{(s, d, \cdot, \cdot) \in \mathrm{trunc}} d\, s^2}{\sum_{(s, d, \cdot, \cdot) \in \mathrm{kept} \cup \mathrm{trunc}} d\, s^2}.$$
  - **Bond arrow convention (`svd.jl:1992-2025`):** `U` bond leg is outgoing
    `'-'`, `S` has **two incoming `'+'`** legs (`left_tag`, `right_tag`), and
    `Vd` bond leg is outgoing `'-'` (with `dual_bond_splist`).
  - **Upstream caveat:** `src/svd.jl:44` still carries
    `# TODO: Test svd with trunction for TLArray object (This is not rigorous yet)`.
- **Eigendecomposition (`src/eig.jl`):**
  - Rank-2 only (`_prepare_eigen_input`, lines 137-145): asserts one `'+'` and
    one `'-'` leg with identical `spaces`.
  - For Hermitian mode (`_check_hermitian_eigen_legs`, lines 147-154): asserts
    identical `itags`, `plev`, `lock`, and `dual` on both legs, and enforces
    square per-sector RMTs (`sL == sR`).
  - `discard_eigen` splits kept vs. discarded subspaces per symmetry sector
    without mixing irreps.

### 2.8 Fermionic Statistics and Multithreading

- **Fermions (explicit parity `q.Z`, no auto-fermion):** Unlike ITensor's
  opt-in `enable_auto_fermion()` (which applies graded permutation signs inside
  tensor contractions/permutations based on negative QN modulus), Telum has
  **no automatic fermionic sign layer** anywhere in `src/`.  Instead,
  `Fermion.jl` and `FermionS.jl` export the explicit Jordan–Wigner parity
  operator `q.Z` (`Fermion.jl:254`), which users attach manually when building
  fermionic MPOs (exactly as in `HubbardMPO` in `test/support/dmrg.jl:70-71` and
  QSpace).
- **Multithreading:** Telum has no block-level Julia task scheduler comparable
  to `ITensors.enable_threaded_blocksparse()`.  Instead, `Threads.nthreads()` is
  passed directly to `HPTT_jll` (`dTensorTranspose` / `zTensorTranspose` in
  `contract.jl:15,45` and `svd.jl:1353,1370`), alongside BLAS/MKL threading.
  (On Apple Silicon, `using MKL` is a benign no-op falling back to OpenBLAS,
  while `HPTT_jll` runs natively on `aarch64-apple-darwin`.)

---

## 3. Side-by-Side Comparison Matrix

| Dimension | ITensors.jl 0.9.32 / ITensorMPS 0.4.2 | Telum.jl 0.2.0 (`1e3109c`) |
|---|---|---|
| **Symmetry class** | Abelian only ($U(1)$, $Z_n$; $\le 4$ named charges per `QN`) | Product Abelian + non-Abelian (`Z`, `U1`, `SU`, `SO`, `Sp` via `LurCGT.jl`) |
| **Underlying math** | Additive charge flux $\sum_n \mathrm{dir}(i_n) q_n = \varphi$ | Wigner–Eckart theorem: CGT fusion trees + outer-multiplicity `wmat` + `RMT` |
| **Storage layout** | `BlockSparseTensor` (flat data + `BlockOffsets`) | SoA `TLArray <: AbstractArray{T,QD}` (`qlabels`, `wmatdata`/`wmatinfo` for non-Abelian only, `RMTs`, `iszero`, `spaces`) |
| **Symmetry type checking** | Runtime `SymmetryStyle` (`HasQNs`/`NonQN`) + per-index QN blocks | Compile-time `ProductSymm{Syms}` type parameter (dispatch-enforced) |
| **Index identity** | Unique `UInt64` `id`; `==` compares `(id, plev, tags)`, **ignores `dir`** | **No unique `id`**; `==` compares `(itags, dir, plev, dual)`, **ignores `lock`** |
| **Arrow convention** | `In = -1`, `Out = +1`, `Neither = 0` | `'+'` incoming, `'-'` outgoing (always directed) |
| **Single-leg arrow flip** | Free metadata copy `dag(i)` (`-dir(i)`) | Forbidden in metadata; requires `legflip(q, leg)` contracting with 1j tensor `get1jtensor` ($q \mapsto q^*$) |
| **Full conjugation** | `dag(T)` (conjugates entries + flips all arrows + fermion signs if enabled) | `q'` / `conj(q)` (lazy `TLArrayView`: flips all arrows, conjugates RMTs, updates w-matrices via `getNsave_Conjperm`) |
| **Element mutation (`setindex!`)** | Allowed; guarded by flux check (`_setindex!!`) | **Does not exist**; symmetry maintained by algebraic closure from generators |
| **Contraction guards** | Shared index IDs must have opposite `dir`; errors on arrow mismatch | `A * B` matches `(itags, plev, dual, opposite dir, lock==0, matching spaces)` (**skips** space-mismatched legs!); `contract(...; verify_legs=true)` asserts dir/itags/dual/spaces |
| **Addition (`A + B`)** | Same indices and same arrows (`_map!!`) | Auto-permutes legs to match `(TLIndex, spaces)`; QR-compresses non-Abelian w-matrices |
| **Direct sum** | `directsum(i, j)` requires same `dir`; concatenates blocks via `vcat` without merging duplicate QNs | `oplus` requires same `(itags, dir, plev, lock)` (ignores `dual`), matching non-oplus spaces; **merges** equal qlabel sectors |
| **SVD & truncation** | Per-block dense SVD; global truncation by **discarded weight** (`cutoff`) and **state count** (`maxdim`); block-sparse QR/eigen also supported | Per-class CGTSVD via `LurCGT`; global truncation by **$\sigma > \text{cutoff}\cdot\sigma_{\max}$** and **multiplet count** (`Nkeep`); `kept_list`/`trunc_list` expose `(sv, degeneracy, sector, idx)` |
| **Fermionic statistics** | Opt-in `enable_auto_fermion()` (negative-modulus QN signs in contractions/permutations) | Explicit Jordan–Wigner parity operator `q.Z` (no auto-fermion layer) |
| **MPS / MPO global sector** | `MPS`/`MPO` types; total charge sits on site `N` / ortho center; `flux(M)` sums over ortho region | No built-in `MPS`/`MPO` structs (`Vector{TLArray}`); global sector fixed by trivial boundary leg (`getvac` / `zero_qlabels`) |
| **Multithreading** | Opt-in `enable_threaded_blocksparse()` (slow for $\chi \le 200$ due to task overhead) + Strided + BLAS | `Threads.nthreads()` passed to `HPTT_jll` transpositions + BLAS/MKL (no block-level task scheduler) |

---

## 4. Concrete Implications for Porting `imaginary_time_evo`

1. **No index IDs ⇒ strict tag/lock hygiene in `TelumLinsolver`:**
   In [`ref/custom_linsolver.jl`](../ref/custom_linsolver.jl), `x` and `b`
   distinguish their bond indices automatically via unique `UInt64` IDs (with
   `dag(prime(b[k], "Link"))` separating bra/ket links).  In Telum, `x` and `b`
   will collide if they share `"SB,$k"` tags with opposite directions.  The
   Telum solver should give `b` distinct bond tags (e.g. `"BB,$k"` vs `"SB,$k"`,
   or `prime` level 1 on `b`'s bond legs) and prefer explicit `contract(...)`
   with `verify_legs=true` in environment updates so space mismatches never get
   silently skipped by `Base.:*`.
2. **Exact discarded-weight parity via `get_lists=true`:**
   Because `svd.jl:1738-1748` returns `kept_list`/`trunc_list` with
   `(sv, degeneracy, sector, full_index)` — where `sv` is already the per-state
   singular value $\sigma_j$ — a Telum truncation helper can implement ITensor's
   exact discarded-weight rule $\sum d_q \sigma^2 \le \epsilon_{\mathrm{disc}}
   \sum_{\text{all}} d_q \sigma^2$ without modifying Telum's internals (while
   also watching for the upstream truncation TODO in `svd.jl:44`).
3. **MPS addition becomes cleaner with `oplus`:**
   Unlike ITensor's `directsum` (which fails when `ψ` and `Hψ` have opposing
   link arrows and does not merge equal QN sectors), Telum's `oplus` merges
   equal qlabel sectors automatically once bond directions follow a consistent
   MPS arrow convention (e.g. `'+'` left, `'-'` right on every site tensor).
4. **Singlet-sector boundary & initial state:**
   In ITensor, a product state `MPS(sites, states)` fixes $Q_{\mathrm{tot}}$
   automatically on site `N`, so the Néel state works under $U(1)$.  In Telum
   with `SU{2}`, the MPS boundary legs (`"SLeft"`, `"SRight"`) enforce a
   definite total spin multiplet (trivial `zero_qlabels` = singlet $S_{\mathrm{tot}}=0$),
   so the initial state must itself be an $SU(2)$ singlet (e.g. dimer product
   state) rather than the Néel state.
5. **Spectral stage site (`src/spectral.jl`) in Telum:**
   Just as `src/spectral.jl` now uses `Index([QN() => p], "Stage")` for $U(1)$
   QN chains, in Telum the stage leg simply carries the single trivial sector
   `[(zero_qlabels, p)]` (reduced multiplicity `p`, irrep dimension $d_0 = 1$).
   However, because Telum forbids `setindex!`, `combined_mpo` must be built
   algebraically via `oplus` and `⊗` rather than element-wise index assignment.
6. **`KrylovKit` compatibility note:**
   Because `AbstractTLArray <: AbstractArray{T, QD}` (`TLArray.jl:454`),
   `TLArray` is *not* excluded from `AbstractArray` dispatch — in fact, care is
   needed with `VectorInterface.jl` / `KrylovKit`: default `AbstractArray`
   fallbacks in `VectorInterface` assume element-wise indexing (`getindex` /
   `setindex!` / `similar`), which `TLArray` does **not** implement in the dense
   array sense (`q[i]` slices sector `i`, not tensor entry `i`).  Therefore, a
   dedicated `VectorInterface` implementation dispatching on `AbstractTLArray`
   (or porting `gmres_solve` from [`ref/custom_linsolver.jl`](../ref/custom_linsolver.jl))
   is mandatory.

---

## 5. Source Map (Telum.jl `1e3109c`)

| Topic | File & lines |
|---|---|
| `ProductSymm`, non-Abelian w-matrix slot mapping | `src/TLArray.jl:9-125` |
| `Itag`, `TLIndex`, `==` (ignores `lock`), `change_dir`/`dual` | `src/TLArray.jl:229-349` |
| Invariant checkers (`_check_unique_inds`, `_check_empty_tag_lock`, `_check_tlarray_rmt_storage`) | `src/TLArray.jl:415-448` |
| `AbstractTLArray`, `TLArray` SoA struct, `TLArrayView` | `src/TLArray.jl:454-541` |
| Retagging arrow assertion (`TLArray(q, inds)`) | `src/TLArray.jl:1112-1117` |
| `norm(q)` (unit-Frobenius CGT convention) | `src/TLArray.jl:2461-2470` |
| `oplus` matching (`_qindex_match_for_oplus`, space checks, sector merging) | `src/TLArray.jl:2606-2715` |
| `conj` / `adjoint` / `getsub` | `src/TLArray.jl:2936-3115` |
| `Base.:*` auto-matching & silent space filter | `src/contract.jl:994-1035` |
| Non-Abelian `Xsymbol` & `impossible_sets` pruning | `src/contract.jl:1328-1615` |
| `contract(...; verify_legs, reduce_lock)` | `src/contract.jl:1645-1855` |
| `sum` / `+` leg alignment & OM QR compression | `src/sum_tlarray.jl:24-45, 650-699` |
| CGTSVD (`sqrt(dimq)` scaling, `cutoff`/`Nkeep`, `kept_list`/`trunc_list`, bond arrows) | `src/svd.jl:1-45, 1586-1595, 1655-1812, 1990-2055` |
| `eigen` / `discard_eigen` guards | `src/eig.jl:137-155, 270-340` |
| `get1jtensor` & `legflip` | `src/get1jtensor.jl:43-95` |
| `getIdentity` (`getNsave_validout`) | `src/getIdentity.jl:68-105` |
| Fermionic explicit parity `q.Z` (no auto-fermion) | `src/localspaces/Fermion.jl:254`, `FermionS.jl` |
| `HPTT_jll` multithreading & `MKL` import | `src/Telum.jl:3-4`, `src/contract.jl:11-60`, `src/svd.jl:1349-1370` |
