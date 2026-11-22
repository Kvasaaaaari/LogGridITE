# Symmetry protection in ITensors.jl and ITensorMPS.jl

Investigation of how ITensor represents and protects internal symmetries
(quantum-number conservation) in `Index`, `ITensor`, `MPS`, `MPO` and the
solvers.  The goal is to know exactly which parts of the symmetry machinery
the trapezoid and spectral code rely on, and which rules must be respected when
writing new tensor-network code.

Versions investigated (installed in this project):

| package | version | source |
|---|---|---|
| ITensors.jl | 0.9.32 | `~/.julia/packages/ITensors/rRwEF/` |
| ITensorMPS.jl | 0.4.2 | `~/.julia/packages/ITensorMPS/Ebt09/` |
| NDTensors.jl | 0.4.32 | `~/.julia/packages/NDTensors/9ENPn/` (standalone resolved by `Manifest.toml`; identical copy also exists at `ITensors/rRwEF/NDTensors/`) |

---

## 0. Summary

ITensor's symmetry protection is **exact Abelian quantum-number conservation
enforced by the block-sparse tensor type**, not a runtime "checking layer"
bolted on top:

1. A symmetric `Index` carries a list of QN sectors (blocks), each with a
   charge, and an arrow direction `In`/`Out`.
2. A block-sparse `ITensor` stores only the blocks whose total flux equals the
   tensor's flux; all other entries are identically zero.
3. Tensor contractions, additions and direct sums verify that the arrows of
   the shared/open indices are compatible, and error out otherwise.
4. `setindex!` refuses to write into a block whose flux differs from the
   tensor's flux.
5. Factorizations (SVD, QR, eigen) and truncation are performed per QN block;
   the new bond index inherits exactly the kept QN sectors, so truncation
   cannot mix or break symmetry sectors.
6. The `MPS` constructors build link indices with the QN sectors and arrows
   required for a total-flux-zero state; `random_mps` on QN sites requires an
   initial state precisely to fix the flux sector.
7. Fermionic statistics is an *optional* extra layer (`using_auto_fermion()`)
   that adds permutation signs for QN sectors with negative modulus.

The supported symmetries are Abelian: U(1) charges and Z_n charges via a
modulus, up to four named QN values per index.  There is no non-Abelian
(SU(2) multiplet) symmetry in ITensors.

---

## 1. The QN data model

### 1.1 `QN` and `QNVal`

`ITensors/QN` is a small collection (up to `maxQNs = 4`) of named integer
charges:

```julia
struct QNVal
    name::SmallString
    val::Int
    modulus::Int
end
struct QN
    data::SVector{4, QNVal}
end
```

- `QN("Sz", 1)`, `QN(("N", 1), ("Sz", -1))`, `QN("P", 1, 2)`.
- A modulus `m > 1` means the charge is defined modulo `m` (Z_m symmetry).
- A **negative** modulus marks the charge as fermionic
  (`isfermionic(qv) = modulus(qv) < 0`); e.g. the electron occupation
  `QN("Nf", 1, -1)`.
- Adding/subtracting QNs is element-wise; missing names are zero.

Source: `ITensors/src/lib/QuantumNumbers/src/qn.jl`, `qnval.jl`,
`arrow.jl`.

### 1.2 `Index` and `QNIndex`

```julia
struct Index{T}
    id::UInt64
    space::T          # Int for dense, Vector{Pair{QN,Int}} for QN
    dir::Arrow        # In = -1, Out = +1, Neither = 0
    tags::TagSet
    plev::Int
end
const QNIndex = Index{Vector{Pair{QN,Int}}}
```

A QN index is a collection of blocks

$$
i:\quad \{(\mathrm{QN}_b, d_b)\}_{b=1}^{n_b},
\qquad
\dim i = \sum_b d_b .
$$

- `dir(i)` is the arrow; `dag(i)` is a copy with `-dir(i)` but the **same**
  `id`, tags and prime level.
- `prime(i)` increments `plev` but keeps `dir` and the QN space.
- `Index` equality compares **`id`, `plev`, tags only**, not `dir`:
  `i == dag(i)` is `true`.  Direction is a separate, explicitly checked
  property.

Source: `ITensors/src/index.jl` (`Index`, `dag`, `prime`, `==`),
`ITensors/src/qn/qnindex.jl`.

### 1.3 Flux

The flux of block `b` of an index is

$$
\varphi(i, b) = \mathrm{dir}(i)\; \mathrm{qn}(i, b),
$$

and the flux of a tensor block is the sum over its indices:

$$
\varphi(\mathbf b)
= \sum_{n=1}^{N} \mathrm{dir}(i_n)\; \mathrm{qn}(i_n, b_n).
\tag{1}
$$

A block-sparse ITensor has a **well-defined total flux** `flux(T)`: every
non-zero block of `T` satisfies `φ(b) = flux(T)`.  `checkflux(T)` verifies
this and throws `"Fluxes not all equal"` otherwise.

For a state tensor of an MPS one normally has `flux(T) = QN()` (zero flux);
for a general operator tensor the flux can be non-zero.  A scalar
`ITensor(1.0)` has flux `QN()`.

Source: `ITensors/src/qn/flux.jl` (`flux`, `checkflux`),
`ITensors/src/indexset.jl` (`flux(inds, block)`),
`ITensors/src/qn/qnindex.jl` (`flux(i, b)`).

### 1.4 Block-sparse storage

`ITensor(QN(), inds...)` constructs a block-sparse tensor pre-allocated with
all blocks whose total flux is zero (with respect to the given arrows) and
errors if no such blocks exist (`ITensors/src/qn/qnitensor.jl:158-166`).  By
contrast, `ITensor(inds::QNIndices)` without a flux argument returns an
`emptyITensor` (`flux(T) === nothing`), whose flux is dynamically fixed by the
first `setindex!` write.  All forbidden blocks are structurally absent, not
just numerically zero.  The set of non-zero blocks is `nzblocks(T)`;
`blockview(T, b)` gives a dense view of one block.

This is the core of the protection: a symmetry-forbidden amplitude cannot be
stored, and operations never iterate over forbidden blocks.

---

## 2. The protection rules

| operation | rule | enforced in |
|---|---|---|
| contraction | shared QN indices must have **opposite arrows** | `compute_contraction_labels`, `ITensors/src/indexset.jl` |
| addition / scaling | all indices must have the **same arrows** | `_map!!`, `ITensors/src/itensor.jl` |
| `directsum` of indices | both indices must have the **same direction** | `directsum`, `ITensors/src/qn/qnindex.jl` |
| `setindex!` | element block flux must equal `flux(T)` | `_setindex!!`, `ITensors/src/qn/qnitensor.jl` |
| tensor construction | `ITensor(QN(), inds...)` keeps only zero-flux blocks | `ITensors/src/qn/qnitensor.jl` |
| consistency | all non-zero blocks have equal flux | `checkflux`, `ITensors/src/qn/flux.jl` |
| block iteration | only `nzblocks(T)` is touched | NDTensors block-sparse |

### 2.1 Contraction: opposite arrows

For `A * B`, every shared index is compared:

```julia
if Ais_i == Bis_j
    if have_qns && (dir(Ais_i) ≠ -dir(Bis_j))
        error("... QN indices must have opposite direction to contract ...")
    end
end
```

This is why an MPS tensor and its neighbour store the bond index as `l` in
one tensor and `dag(l)` in the other: `dir(l) = -dir(dag(l))`.

It is also why a bra must be formed with `dag`, not `conj`:

```julia
dag(prime(b[k], "Link"))   # correct for QN: flips arrows, primes links
conj(b[k])                 # dense-only: arrows unchanged, contraction fails
```

Source: `ITensors/src/indexset.jl`, `compute_contraction_labels`.

### 2.2 Addition: same arrows

Binary `A + B`, `A - B`, and in-place `map!` / `axpy!` require matching index
arrows (unary `α * A` has only one tensor, though the shared error string in
`_map!!` mentions scaling):

```
Index arrows must be the same to add, subtract, map, or scale QN ITensors
```

Source: `ITensors/src/itensor.jl`, `_map!!`.

### 2.3 `directsum`: same direction

For QN indices,

```julia
function directsum(i::QNIndex, j::QNIndex; tags = "sum")
    dir(i) ≠ dir(j) && error(
        "To direct sum two indices, they must have the same direction. ..."
    )
    return Index(vcat(space(i), space(j)); dir = dir(i), tags)
end
```

`ITensorMPS`'s `+(ψ₁, ψ₂; alg="directsum")` (`ITensorMPS/src/abstractmps.jl:1463-1495`)
works on QN MPSs **only if** both MPSs happen to have identical bond arrow
directions at every bond `j`; it fails whenever one input carries opposite link
arrows (for example, `Hψ = apply(H, ψ; alg="densitymatrix")` vs. `ψ` in
`trapezoid_rhs`).  The density-matrix addition (`alg="densitymatrix"`) does not
call `directsum` and works regardless of link-arrow orientation; this is why
`trapezoid_rhs` defaults to `"densitymatrix"` for QN MPSs.

Source: `ITensors/src/qn/qnindex.jl`; `ITensorMPS/src/abstractmps.jl`
(`+` with `Algorithm"directsum"`).

### 2.4 `setindex!`: flux check

```julia
fluxT = flux(T)
if !isnothing(fluxT) && fluxT != flux(T, I...)
    error("In `setindex!`, the element ... is in a block with flux ..., which
           is different from the flux ... of the other blocks ...")
end
```

Trying to write a symmetry-forbidden element into a QN tensor is an error,
not a silent zero.

Source: `ITensors/src/qn/qnitensor.jl`, `_setindex!!(::HasQNs, ...)`.

### 2.5 `SymmetryStyle`

ITensors has a trait

```julia
abstract type SymmetryStyle end
struct HasQNs <: SymmetryStyle end
struct NonQN  <: SymmetryStyle end
```

with `symmetrystyle(i::QNIndex) = HasQNs()`, `hasqns(T)`, and MPS/MPO
methods `symmetrystyle(M::AbstractMPS)`.  It is used for dispatch on dense
vs. block-sparse code paths.

Source: `ITensors/src/symmetrystyle.jl`, `ITensors/src/qn/qnindex.jl`,
`ITensorMPS/src/abstractmps.jl`.

---

## 3. Factorizations and truncation

### 3.1 Block-sparse SVD

`svd` on a block-sparse matrix does **not** form the full dense matrix:

1. For each non-zero block `b`, compute a dense SVD
   `T_b = U_b S_b V_b†`.
2. Collect all singular values, square them and sort globally.
3. Apply the truncation criterion globally (`truncate!!` on the squared
   singular values) to find the cutoff `docut`.
4. For each block, `_truncated_blockdim(S_b, docut)` keeps the leading
   singular values above `docut` (at least `min_blockdim`).
5. Blocks whose kept dimension is zero are dropped.
6. The new link indices are built by resizing the original block structure:
   `uind = dag(sim(i1))`, `vind = dag(sim(i2))`, with one block per kept
   block and the kept dimension.

So the new bond QN sectors are exactly the kept sectors; truncation cannot
mix QN sectors.

Source: `NDTensors/src/blocksparse/linearalgebra.jl`, `svd(::BlockSparseTensor)`.

For a block `b`,

$$
T_b = U_b S_b V_b^\dagger,\qquad
S_b = \operatorname{diag}(s_{b,1},\dots,s_{b,d_b}),
$$

and the kept rank per block is

$$
r_b = \#\{k:\; s_{b,k}^2 > \text{docut}\},
$$

with the global cutoff determined from the combined
$\{s_{b,k}^2\}$ spectrum.

### 3.2 `factorize`: QR vs. SVD vs. eigen

`factorize(A, Linds...; cutoff, maxdim, ortho, ...)` chooses:

- `"qr"` when no truncation is requested and `ortho != "none"`;
  block-sparse QR is implemented block by block in `NDTensors.qx`
  (`NDTensors/src/blocksparse/linearalgebra.jl:358`) — note that `factorize`'s
  own docstring (`matrix_decomposition.jl:740-742`) is stale and still says
  block-sparse falls back to `"svd"`, whereas the implementation dispatches
  `"qr"`;
- `"svd"` when `cutoff ≤ 1e-12`;
- `"eigen"` when `cutoff > 1e-12`.

All three operate on the block structure and preserve QN.  `replacebond!`
and `truncate!` call `factorize`, so the MPS gauge transformations and
truncations are symmetry-preserving.

Source: `ITensors/src/tensor_operations/matrix_decomposition.jl`
(`factorize`, `factorize_svd`, `factorize_eigen`, `factorize_qr`);
`NDTensors/src/blocksparse/linearalgebra.jl` (block QR).

### 3.3 `replacebond!` and `truncate!`

```julia
L, R, spec = factorize(phi, indsMb; mindim, maxdim, cutoff, ortho,
                       tags = tags(linkind(M, b)))
M[b], M[b+1] = L, R
```

The new link index inherits the tags of the old bond; its QN space is
whatever the block-sparse factorization returned.  For `ortho="left"`,
`L = U`, `R = S*V`; for `ortho="right"`, `L = U*S`, `R = V`.

Source: `ITensorMPS/src/mps.jl` (`replacebond!`),
`ITensorMPS/src/abstractmps.jl` (`truncate!`, `orthogonalize!`).

### 3.4 `combiner`

For QN indices,

```julia
function combiner(inds::QNIndices; dir = nothing, tags = "CMB,Link")
    is = Tuple(inds)
    new_ind = ⊗(is...; dir, tags)
    comb_ind, perm, comb = combineblocks(new_ind)
    return itensor(Combiner(perm, comb), (comb_ind, dag.(is)...))
end
```

i.e. the tensor product of the QN spaces followed by merging equal QN blocks
into a single combined index.  The block structure (and therefore the
symmetry) is preserved.

Source: `ITensors/src/qn/qnitensor.jl`, `combiner(::QNIndices)`.

---

## 4. MPS

### 4.1 Site indices

```julia
sites = siteinds("S=1/2", N; conserve_qns = true)
```

For `S=1/2`, `space` returns

```julia
[QN("Sz", +1) => 1, QN("Sz", -1) => 1]
```

(optionally also `conserve_szparity = true` adds a Z_2 charge
`QN("SzParity", 1, 2)`).  The Electron site type uses
`QN("Nf", n, -1)` (fermionic) and `QN("Sz", ...)`, with
`conserve_nf`, `conserve_sz`, `conserve_nfparity`.

Source: `ITensors/src/lib/SiteTypes/src/sitetypes/spinhalf.jl`,
`electron.jl`, `boson.jl`, `fermion.jl`, `tj.jl`.

### 4.2 Link indices and arrows

`MPS(T, sites; linkdims)` creates the bond indices and assigns them
alternately to neighbouring tensors:

```julia
l = [Index([QN() => d], "Link,l=$j") for j in 1:N-1]
# site 1:   (s1, l1)
# site j:   (dag(l[j-1]), sj, l[j])
# site N:   (dag(l[N-1]), sN)
```

So a bond index appears as `l` in the tensor on its left and as `dag(l)` in
the tensor on its right; the two arrows are opposite and the contraction is
allowed.  The absolute direction of `l` is a gauge choice that depends on
the constructor; the relative direction is what matters.

A QN MPS tensor then stores only blocks with

$$
\varphi(T_j)
= \mathrm{dir}(a_{j-1})\, qn(a_{j-1})
+ \mathrm{dir}(s_j)\, qn(s_j)
+ \mathrm{dir}(a_j)\, qn(a_j)
= 0 ,
\tag{2}
$$

where $a_{j-1}$ is the left link index **as it appears in $T_j$** (the
dagged copy of the bond index) and $a_j$ is its right link index.  In an
`MPS(sites, states)` (`ITensorMPS/src/mps.jl:347-370`), sites `1..N-1` each
have `flux(T_j) = QN()`, while **site `N`** carries the total state flux
$Q_{\mathrm{tot}} = \sum_{j=1}^N \mathrm{dir}(s_j)\,q_j$ (and after
`orthogonalize!(M, c)`, the orthogonality center `M[c]` carries
$Q_{\mathrm{tot}}$ while all other tensors have `flux = QN()`).  Every site
tensor has `flux(T_j) = QN()` only when $Q_{\mathrm{tot}} = \mathrm{QN}()$
(such as the even-$N$ Néel state in §7.1).

### 4.3 Product states: link QN from the state

`MPS(sites, states)` builds the link QNs from the cumulative charge of the
chosen local states:

```julia
states = [state(sites[j], states_[j]) for j in 1:N]
lflux = sum(flux(states[j]) for j in 1:N-1)
for j in N-1:-1:1
    links[j] = dag(Index(lflux => 1; tags = "Link,l=$j"))
    lflux -= flux(states[j])
end
```

Thus the bond between sites $j$ and $j+1$ carries the total charge of the
left block,

$$
Q_j = \sum_{k=1}^{j} q_k ,
\tag{3}
$$

with the arrow arranged so that each site tensor is flux-zero.  This is why
a product state has a definite total charge sector, and why a superposition
of different total charges is not representable in a single QN MPS.

Source: `ITensorMPS/src/mps.jl`, `MPS(::Type{T}, sites, states)`.

### 4.4 `random_mps` with QN

```julia
random_mps(sites; linkdims = 3)          # error if any(hasqns, sites)
random_mps(sites, state; linkdims = 3)   # needed for QN
```

The error is

```
initial state required to use random_mps with QNs
```

because the initial product state fixes the total flux sector.  The
randomization then applies QN-conserving two-site unitaries (`randomU`, built
from a zero-flux `random_itensor(QN(), ...)` and an SVD) and grows the bond
dimension with block-sparse SVDs.  The resulting link spaces contain the QN
sectors allowed by the chosen sector, e.g. bond 1 of the Néel state has
`[QN("Sz",1) => 1, QN("Sz",-1) => 1]`.

Source: `ITensorMPS/src/mps.jl` (`random_mps`, `randomizeMPS!`,
`randomU`).

### 4.5 MPS operations and solvers

| operation | QN behavior |
|---|---|
| `orthogonalize!` | `factorize` (QR/SVD) per block; link QN preserved, new link gets the old tags |
| `truncate!` / `replacebond!` | block-sparse SVD; truncation only removes whole sectors or shrinks block dimensions |
| `apply(H, ψ)` / `contract` | block-sparse MPO–MPS contraction |
| `inner(ψ', H, ψ)`, `norm`, `normalize!` | contract only matching QN blocks |
| `flux(M)`, `totalqn(M)`, `checkflux(M)` | total charge / consistency |
| `dmrg`, `linsolve`, `tdvp` | generic over QN tensors: `ProjMPO` environments, `replacebond!` and Krylov local solves inherit the block structure |

`flux(M::AbstractMPS)` sums `flux(M[j])` over the orthogonality region;
`checkflux(M)` checks each tensor.  `hasqns(M)` and `symmetrystyle(M)` expose
the trait.

Source: `ITensorMPS/src/abstractmps.jl` (`orthogonalize!`, `truncate!`,
`flux`, `checkflux`), `ITensorMPS/src/mps.jl`, `ITensorMPS/src/mpo.jl`,
`ITensorMPS/src/solvers/`.

---

## 5. MPO

`MPO(T, sites)` uses the site indices `dag(s)` (ket, `In`) and `s'` (bra,
`Out`), and bond indices `l_j`, `dag(l_{j-1})`:

```julia
space_ii = all(hasqns, sites) ? [QN() => 1] : 1
l = [Index(space_ii, "Link,l=$ii") for ii in 1:N-1]
# site 1: (dag(s1), s1', l1)
# site j: (dag(l[j-1]), dag(sj), sj', l[j])
# site N: (dag(l[N-1]), dag(sN), sN')
```

The MPO bond index is a QN index with the zero-charge sector by default; the
actual QN blocks of each MPO tensor are determined by the operator content
(`OpSum`/`MPO` construction).  The contraction `W * ψ` matches the `In`
site index of the MPO with the `Out` site index of the MPS.

For QN operators, `OpSum` and `MPO` produce block-sparse tensors whose
non-zero blocks are exactly the symmetry-allowed matrix elements; e.g. `Sz`
is diagonal in `Sz`, `S+`/`S-` connect `Sz` sectors differing by ±1.

Source: `ITensorMPS/src/mpo.jl` (`MPO(::Type{ElT}, sites)`),
`ITensorMPS/src/opsum_to_mpo/`.

---

## 6. Fermionic symmetry

Fermionic statistics is encoded as a QN charge with **negative modulus**:
`QN("Nf", n, -1)` (electron number) or `QN("NfParity", p, -2)`.  The sign
machinery is separate from the Abelian block structure:

- `isfermionic(qv)` iff `modulus(qv) < 0`;
- `fparity(qn)`: sum of the fermionic charges modulo 2;
- `has_fermionic_subspaces(i::Index)` / `has_fermionic_subspaces(T)`;
- `NDTensors.permfactor(...)`: sign of a permutation restricted to the
  parity-odd positions;
- `using_auto_fermion()` (default **false**), `enable_auto_fermion()`,
  `disable_auto_fermion()`, and the scoped
  `NDTensors.with_auto_fermion() do ... end`.

When auto-fermion is on, `dag`, contractions, permutations and the
combiner apply the fermionic signs block by block (`compute_alpha`,
`right_arrow_sign`/`left_arrow_sign`, `before_combiner_signs`/
`after_combiner_signs`).  Site operators declare their fermionic character
through `has_fermion_string` (e.g. `Cup`, `Cdagup` for the Electron site
type).

Source: `ITensors/src/fermions/fermions.jl`,
`ITensors/src/lib/QuantumNumbers/src/qnval.jl`,
`ITensors/src/lib/SiteTypes/src/sitetypes/electron.jl`,
`NDTensors/src/NDTensors.jl`.

For the spin-1/2 Heisenberg chain this layer is inactive: `conserve_qns`
uses `QN("Sz", ...)` with modulus 1 (non-fermionic), and auto-fermion stays
off.

---

## 7. Verified behavior

The following small checks were run with the installed versions and confirm
the rules above.

### 7.1 Directions and fluxes of a QN MPS

```julia
s = siteinds("S=1/2", 4; conserve_qns = true)
ψ = MPS(s, ["Up", "Dn", "Up", "Dn"])

dir.(s)                 # [Out, Out, Out, Out]
dir.(linkinds(ψ))       # [In, In, In]
space(linkind(ψ, 1))    # [QN("Sz",1) => 1]   (bond 1 of this state)
space(linkind(ψ, 2))    # [QN("Sz",0) => 1]
flux(ψ)                 # QN("Sz",0)
flux.(ψ)                # [QN("Sz",0), QN("Sz",0), QN("Sz",0), QN("Sz",0)]
ITensors.symmetrystyle(ψ)  # HasQNs()
```

The bond index stored in the left tensor and the one stored in the right
tensor are `l` and `dag(l)`; `linkinds` returns one representative, so its
`dir` is the same for all bonds even though the two tensors see opposite
arrows.

### 7.2 Wrong-flux `setindex!` is rejected

```julia
T = random_itensor(QN(), s[1], s[2])
T[1, 1] = 1.0
# ERROR: ... element (1, 1) ... is in a block with flux QN("Sz",2),
#        which is different from the flux QN("Sz",0) of the other blocks ...
```

### 7.3 `random_mps` with QN requires an initial state

```julia
random_mps(s; linkdims = 3)
# ERROR: initial state required to use random_mps with QNs
```

### 7.4 QN `directsum` requires equal directions

This is the error that forced `trapezoid_rhs` to fall back to the
density-matrix addition for QN MPSs:

```
To direct sum two indices, they must have the same direction.
```

---

## 8. Consequences for the trapezoid and spectral code

### 8.1 Trapezoid (`src/trapezoid.jl`) and custom solver (`ref/custom_linsolver.jl`)

- `trapezoid_rhs` uses `apply(H, ψ; alg="densitymatrix")` (QN-safe) and
  `+(ψ₁, ψ₂; alg="densitymatrix", maxdim, cutoff)` for QN MPSs.
  The `"directsum"` path is used only for dense MPSs.
- `trapezoid_step` calls `ITensorMPS.linsolve`, which is QN-generic through
  `ProjMPO` / `ReducedLinearProblem` / `ReducedConstantTerm` /
  `replacebond!`.  The production benchmark was run with both dense and
  `conserve_qns = true` site indices and agreed to roundoff.
- The reference custom solver in `ref/custom_linsolver.jl` uses
  `dag(prime(b[k], "Link"))` for the overlap environments precisely because
  `conj(b[k])` leaves the arrows unchanged; the latter works for dense
  indices but fails the QN contraction check.
- QN is exact: no truncation or gauge transformation can move amplitude
  between sectors.  A `cutoff`/`maxdim` truncation only removes entire blocks
  or reduces block dimensions.

### 8.2 Spectral step (`src/spectral.jl`): zero-charge stage index and `combined_mpo`

`spectral_step` supports both dense and QN-conserving (`hasqns(H) == hasqns(ψ)`)
chains via a zero-charge stage site ([`src/spectral.jl:182-302, 499-639`](../src/spectral.jl#L182-L302)):

- **Zero-charge stage index and links**: Because Legendre time-mode index
  $\mu \in \{0,\dots,p-1\}$ carries no physical symmetry charge, `spectral_step`
  constructs `t = Index([QN() => p], "Stage"; dir = ITensors.Out)` (note that
  `In`/`Out` live in `ITensors` and are not top-level exported) and
  `b0 = Index([QN() => 2], "Link,stage"; dir = ITensors.Out)`.
- **Preserving MPO block layout in `combined_mpo`**: Each extended bond index is
  built as `Index(vcat([QN() => 1], space(aH_r[j])), "Link,spec,l=$j"; dir = dir(aH_r[j]))`
  using `aH_r[j] = commonind(H[j], H[j+1])` and `aH_l[j] = commonind(H[j+1], H[j])`.
  Because `Index(::QNBlocks)` stores blocks in exact insertion order without merging
  (`ITensors/src/qn/qnindex.jl:128-133`), the identity channel occupies index `1`
  and `H` channel `a` occupies `1 + a`. Shared bonds use `dag(b0)` and `dag(b[j])`
  so contraction arrows oppose.
- **Zero-skipping `setindex!`**: Tensor constructors use `ITensor(QN(), inds...)`
  and every scalar assignment from `A`, `B`, `H[n]`, or `v` is guarded with
  `iszero(val) || ...` so `setindex!` never attempts to write into a
  symmetry-forbidden block.
- **Stage MPS construction, slicing, and addition**: `_stage_mps` uses
  `l0 = Index([QN() => 1], "Link,l=0"; dir = ITensors.In)` and
  `ψ[1] * onehot(dag(l0) => 1)`; `_coefficient` slices via `onehot(dag(t) => m)`
  to oppose `t`'s `Out` arrow. Both the Legendre–Euler `init` and the endpoint
  sum use `+(...; alg = "densitymatrix")`.
- **Verified QN-vs-dense parity** (`Test B2` in
  [`test/mps_bench/spectral_heisenberg.jl:156-172`](../test/mps_bench/spectral_heisenberg.jl#L156-L172),
  $N = 8, p = 4, \mathrm{cutoff} = 0.0$): `|ΔE| = 4.40e-14`, overlap difference
  $\sqrt{1 - |\langle\psi_{\mathrm{QN}}|\psi_{\mathrm{dense}}\rangle|^2} = 2.58\times 10^{-8}$
  (infidelity $\sim 10^{-16}$), while block-sparse SVD structurally excludes zero
  symmetry-forbidden singular values (`χ_stage = 28`, `χ_state = 70` vs. dense `128`).

### 8.3 Block-sparse multithreading and `removeqns` gotchas

- **Nested thread contention & small-block overhead (`χ ≤ 200`)**:
  - Block-sparse multithreading (`ITensors.enable_threaded_blocksparse()`)
    dispatches `Algorithm"threaded_threads"` / `Algorithm"threaded_folds"` in
    `NDTensors` across QN blocks. On 1D chains at moderate bond dimensions
    (`χ ≤ 200`, where individual $S^z$ sub-blocks have dimension $\chi_b \lesssim 50$),
    per-contraction task synchronization and buffer overhead dominate and make
    block-sparse threading **dramatically slower** than sequential QN execution.
  - Measured directly on $N = 20$ (`BLAS = 1`, `Strided` disabled):
    - `spectral_step` at $\chi = 51$: sequential QN **`0.808 s`** vs. threaded QN **`9.848 s`** (**12.2× slower**; dense `BLAS=1`: `0.347 s`, `BLAS=4`: `3.7 s`).
    - `trapezoid_step` at $\chi = 150$: sequential QN **`0.423 s`** vs. threaded QN **`13.141 s`** (**31.1× slower**; dense `BLAS=1`: **`1.915 s`**, dense `BLAS=4`: `9.651 s`).
  - Consequently, [`test/fig/compare_heisenberg.jl:171-180`](../test/fig/compare_heisenberg.jl#L171-L180)
    keeps `threaded_blocksparse` **disabled by default** (`ITE_THREADED_BLOCKSPARSE=0`,
    `ITE_BLAS_THREADS=1`, `NDTensors.Strided.disable_threads()`), where QN
    block-sparsity alone is **4.5× faster than dense** at $\chi = 150$. If
    `ITE_THREADED_BLOCKSPARSE=1` is explicitly enabled at large $\chi$,
    `BLAS.set_num_threads(1)` and `NDTensors.Strided.disable_threads()` must be
    set beforehand to avoid thread oversubscription.
- **Incompatible serialization cache**: Deserializing a dense `refs_cache_n*.jls`
  into a QN-enabled run fails because `replace_siteinds` only swaps site indices
  while leaving dense link indices; `compare_heisenberg.jl` checks
  `hasqns(first(values(raw_refs))) != conserve_qns` before reusing cached checkpoints.
- **Upstream `ITensorMPS.removeqns` bug (v0.4.2)**: Calling `removeqns(::MPS)` hits
  a namespace bug in `ITensorMPS/src/abstractmps.jl:2406`
  (`removeqns(M::AbstractMPS) = map(removeqns, M; set_limits = false)` calls
  `ITensorMPS.removeqns` instead of `ITensors.removeqns(::ITensor)`). Convert a QN
  `MPS` to dense tensor-by-tensor via `MPS([dense(T) for T in ψ])`
  (`ITensors.dense(T::ITensor)`, `ITensors/src/itensor.jl:643`).

---

## 9. Limitations

- **Abelian only.**  U(1) and Z_n charges; no SU(2)/non-Abelian multiplet
  structure.  A spin-1/2 SU(2)-symmetric calculation must be run in the
  `Sz`-only (U(1)) sector or without symmetry.
- **At most four QN values** per index (`maxQNs = 4`).
- **Fermionic signs are opt-in**, via `enable_auto_fermion()` or
  `with_auto_fermion`; by default the sign layer is off.
- **QN sectors are fixed by the state.**  A QN MPS lives in a definite total
  charge sector; `random_mps`/`MPS(sites, states)` choose it via the initial
  state.
- **Block-sparse overhead.**  Small or highly fragmented bond spaces can make
  block-sparse code slower than dense; the benefit grows with the number of
  sectors and the bond dimension.

---

## 10. Quick reference

| function / type | role |
|---|---|
| `QN(name, val[, modulus])` | Abelian charge; negative modulus = fermionic |
| `Index(blocks; dir=Out)` | QN index from `QN => dim` pairs |
| `space(i)`, `nblocks(i)`, `blockdim(i, b)`, `qn(i, b)` | block structure |
| `dir(i)` | `In`/`Out`/`Neither` |
| `dag(i)` / `dag(T)` | flip arrows (and fermionic signs) |
| `prime(i)`, `noprime(i)`, `mapprime(T, 1 => 0)` | prime level only; QN unchanged |
| `flux(i, b)`, `flux(inds, b)`, `flux(T)`, `checkflux(T)` | block/tensor flux |
| `ITensor(QN(), inds...)` | block-sparse tensor with zero-flux blocks |
| `random_itensor(QN(), inds...)` | random zero-flux block-sparse tensor |
| `hasqns(T)`, `symmetrystyle(T)` | symmetry trait |
| `siteinds(tag, N; conserve_qns=true)` | QN site indices |
| `MPS(sites, states)` | product state with link QN sectors from the state |
| `random_mps(sites, state; linkdims)` | QN random MPS (state required) |
| `orthogonalize!`, `truncate!`, `replacebond!` | QN-preserving gauge/truncation |
| `svd`, `factorize`, `qr` | block-sparse decompositions |
| `combiner(inds::QNIndices)` | QN-aware index combination |
| `enable_auto_fermion()`, `with_auto_fermion` | fermionic sign layer |
| `dense(T)` | convert QN `ITensor` to dense storage (use per-tensor on QN `MPS`) |
| `ITensors.enable_threaded_blocksparse()` | parallelize QN-block contractions across Julia threads |
| `NDTensors.Strided.disable_threads()` | disable nested Strided.jl threads when block-sparse threading is enabled |

### Source map

| topic | file |
|---|---|
| `QN`, `QNVal`, `Arrow` | `ITensors/src/lib/QuantumNumbers/src/qn.jl`, `qnval.jl`, `arrow.jl` |
| `Index`, `dag`, `prime`, `==` | `ITensors/src/index.jl` |
| QN index, `flux`, `directsum` | `ITensors/src/qn/qnindex.jl` |
| flux of tensors | `ITensors/src/qn/flux.jl` |
| contraction labels | `ITensors/src/indexset.jl` |
| `setindex!` flux check, `combiner` | `ITensors/src/qn/qnitensor.jl` |
| `SymmetryStyle` | `ITensors/src/symmetrystyle.jl` |
| block-sparse threading | `ITensors/src/global_variables.jl`, `NDTensors/src/NDTensors.jl` |
| `factorize`, `svd` | `ITensors/src/tensor_operations/matrix_decomposition.jl` |
| block-sparse SVD/QR | `NDTensors/src/blocksparse/linearalgebra.jl` |
| fermionic signs | `ITensors/src/fermions/fermions.jl` |
| site QN spaces | `ITensors/src/lib/SiteTypes/src/sitetypes/*.jl` |
| MPS constructors, `random_mps` | `ITensorMPS/src/mps.jl` |
| `orthogonalize!`, `truncate!`, `flux` | `ITensorMPS/src/abstractmps.jl` |
| MPO constructor | `ITensorMPS/src/mpo.jl` |
| solvers | `ITensorMPS/src/solvers/` |
