# MPO Construction & `OpSum` Porting Assessment for Telum.jl

Feasibility audit of porting an `OpSum` / AutoMPO symbolic compiler from
`ITensorMPS.jl` to `Telum.jl`, together with a source-verified walkthrough of
ITensorMPS's `svdMPO` / `qn_svdMPO` algorithm, the non-Abelian obstructions
under $SU(2)/SU(N)$, and a tiered engineering recommendation for this project.

**Related notes:**
[`docs/telum_migration.md`](../docs/telum_migration.md) (M4–M6 porting plan),
[`ref/telum_symmetry_comparison.md`](telum_symmetry_comparison.md) (ITensors vs.
Telum symmetry internals),
and the M4–M9 roadmap in [`STATUS.md`](../STATUS.md).

---

## 1. Tiered Feasibility Verdict

Do **not** port a general-purpose ITensor-style `OpSum` compiler into Telum for
M4–M6.  The decision splits cleanly into three tiers by Hamiltonian structure:

| Tier | Target Hamiltonians | Design | Verdict | Quantified boundary |
|---|---|---|---|---|
| **A (M4–M6 immediate)** | 1D nearest-neighbor / short-range models (`heisenberg`, `tfim`, `hubbard`) and single-impurity Wilson-chain or star-geometry `anderson` | Site-heterogeneous transfer-matrix factory on top of `Telum.oplus` (~30–60 LOC/model) | **Viable (Recommended)** | Exact minimal bond dimension ($D = 3$ for $SU(2)$ Heisenberg, $D = 4$ for Hubbard and single-orbital star AIM); zero compiler overhead |
| **B (Conditional, M8+)** | 2D cylinders/ladders or long-range **two-body** couplings $\sum_{i<j} C_{ij}\,\mathbf{A}_i \cdot \mathbf{B}_j$ (power-law Heisenberg, general quadratic baths) | Scalar-matrix SVD `PairOpSum` builder (~200–400 LOC) | **Conditionally Viable** | Trigger only when a model has $>1$ spatial dimension or long-range $C_{ij}$ with $K \gtrsim 50$ distinct bonds; avoids all non-Abelian fusion trees because every crossing bond carries a single IROP irrep $q_\alpha$ |
| **C (General $k$-body non-Abelian `OpSum`)** | Arbitrary $k \ge 3$-body non-local non-Abelian products (e.g., 4-fermion $V_{ijkl} c_i^\dagger c_j^\dagger c_k c_l$, chiral 3-spin $(\mathbf{S}_i \times \mathbf{S}_j) \cdot \mathbf{S}_k$) | Full non-Abelian FSM + CGT recoupling compiler | **Practically Infeasible (for this project)** | Requires symbolic coupling-tree disambiguation, 6j/9j/X-symbol recoupling on MPO bonds, outer-multiplicity compression, and automatic `q.Z` string insertion — an independent package-scale effort outside the roadmap in `STATUS.md` |

---

## 2. How `ITensorMPS.jl`'s `OpSum → MPO` Actually Works

Verified against `~/.julia/packages/ITensorMPS/Ebt09/src/opsum_to_mpo/`
(`opsum_to_mpo.jl`, `opsum_to_mpo_qn.jl`, `opsum_to_mpo_generic.jl`).

### 2.1 Preprocessing (`sorteachterm` & `sortmergeterms`)

1. Each symbolic term $c \prod_r O_{j_r}$ in `OpSum` is sorted into ascending
   site order (`sorteachterm`, `opsum_to_mpo_generic.jl:167-225`), tracking
   fermionic anticommutation signs whenever two fermionic operators swap
   (using `has_fermion_string`).
2. Identical operator strings are merged and their scalar coefficients summed
   (`sortmergeterms`, lines `228-290`).

### 2.2 Bipartite-Cut SVD Factorization (`svdMPO`, `opsum_to_mpo.jl:5-143`)

Rather than building a naive finite-state machine (FSM) of bond dimension
$O(K)$ (where $K$ is the number of terms) and compressing afterward, ITensorMPS
compresses **on the fly** at each bond $(n-1, n)$:

1. **Split every crossing term at site $n$:** Any term with
   $j_{\min} \le n \le j_{\max}$ is partitioned into three pieces:
   $$\text{term} = c \cdot \underbrace{L}_{< n} \cdot \underbrace{O_n}_{= n} \cdot \underbrace{R}_{> n}.$$
   If $O_n$ is empty (pass-through site) and `!using_auto_fermion() && isfermionic(R, sites)`, ITensor inserts the Jordan–Wigner parity operator
   `Op("F", n)`; otherwise it inserts `Op("Id", n)` (`opsum_to_mpo.jl:52-58`).
2. **Build the bond coefficient matrix $M^{(n-1)}$:** Every unique left string
   $L$ is assigned a row index (`leftmap`), and every unique suffix $(O_n, R)$
   is assigned a column index (`rightmaps[n-1]`).  All terms crossing bond
   $(n-1, n)$ populate a sparse scalar matrix $M^{(n-1)}_{\text{row}(L),\,\text{col}(O_n R)} = c$.
3. **Truncated SVD of $M^{(n-1)}$:**
   $$M^{(n-1)} = U\, S\, V^\dagger \approx U_{:,1:r}\, S_{1:r}\, V_{:,1:r}^\dagger,$$
   keeping $r$ singular values with squared weight above `cutoff` (default
   `1e-15`).  Only the right isometry $V^{(n-1)} \in \mathbb{C}^{n_c \times r}$
   is stored (`Vs[n-1]`).  Because $V^{(n-1)\dagger} V^{(n-1)} = I$, inserting
   $V^{(n-1)} V^{(n-1)\dagger}$ across bond $(n-1, n)$ compresses the
   intermediate bond dimension from $n_c$ down to $r$.
4. **Assemble MPO site tensor $W^{[n]}$:** Each bond link has dimension
   $2 + r$ — channel `1` is the "finished" identity state (accumulating
   completed terms), channel `end` is the "ready" identity state (spawning new
   terms), and channels `2:(1+r)` are the active compressed channels.
   - Onsite ($L = R = \emptyset$): placed in `(end, 1)`.
   - Starting ($L = \emptyset, R \neq \emptyset$): projected onto `VR[col, c]` into `(end, 1 + c)`.
   - Ending ($L \neq \emptyset, R = \emptyset$): projected onto `conj(VL[row, r])` into `(1 + r, 1)`.
   - Continuing ($L \neq \emptyset, R \neq \emptyset$): projected onto `conj(VL[row, r]) * VR[col, c]` into `(1 + r, 1 + c)`.
   - Boundary vectors $L_{\text{vec}} = e_{\text{end}}$ and $R_{\text{vec}} = e_1$
     close sites `1` and `N`.

### 2.3 Abelian QN Extension (`qn_svdMPO`, `opsum_to_mpo_qn.jl:5-256`)

For QN-conserving sites, every crossing term has a unique **additive** left QN
charge:
$$q_{\text{left}}(L) = -\sum_{t \in L} \mathrm{flux}(t), \qquad
  q_{\text{right}} = q_{\text{left}} + \mathrm{flux}(O_n).$$
`qn_svdMPO` simply partitions the bond matrix $M^{(n-1)}$ into independent
blocks $M^{(n-1)}_q$ keyed by $q = q_{\text{left}}$ (`q_h_sparse`), runs a
separate scalar SVD on each $M^{(n-1)}_q$, and builds the MPO link `QNIndex`
as `[QN() => 1, (q => r_q for q in sectors)..., Hflux => 1]`.

### 2.4 Known Limitations of `svdMPO` Even in the Abelian Case

- **Local (non-global) optimality:** `svdMPO` applies independent SVDs per bond
  without global canonicalization across the chain (see
  `ITensorMPS/src/mpo.jl:82` comment referencing `ITensors.jl#526`).
- **Literature alternatives:**
  - *Hubig, McCulloch, Schollwöck (2017)*, *"Generic Construction of Efficient
    Matrix Product Operators"* (arXiv:1611.02498): constructs an exact symbolic
    FSM and compresses via **deparallelization** (merging proportional rows/cols)
    and **delinearization** / rescaled SVD.
  - *Parker, Cao, Zaletel (2020)*, *"Local Matrix Product Operators: Canonical
    Form, Compression, & Control Theory"* (arXiv:1909.06341): resolves the
    Jordan-block / extensive-vs-intensive Schmidt scaling problem of local
    Hamiltonians via balanced truncation (generalizing Kung's algorithm) in an
    "almost Schmidt" canonical form.

---

## 3. Why Abelian `qn_svdMPO` Does Not Carry Over to Non-Abelian Telum.jl

Directly porting `qn_svdMPO` to `Telum.jl` hits **four structural obstructions**
rooted in non-Abelian representation theory:

1. **Operators are rank-3 IROPs, not rank-2 charge-shifting matrices:**
   In ITensor, $S^+$ is a rank-2 tensor with a scalar flux shift $+2$.  In
   Telum with `SU{2}`, `q.S` is a **rank-3 irreducible tensor operator (IROP)**
   with legs `(site_in, site_out, op)` where the `"op"` leg carries the $j = 1$
   triplet irrep.  A Heisenberg interaction $\mathbf{S}_i \cdot \mathbf{S}_j$ is
   not a sum of separate scalar products; it is a **single contraction** over
   the $j = 1$ `"op"` leg (`q.S'` with `q.S`).
2. **Non-additive tensor products ($j_1 \otimes j_2 = \bigoplus_J J$):**
   In `qn_svdMPO`, the bond charge after applying $O_n$ is uniquely determined
   by addition: `rqn = sqn + lqn`.  Under $SU(2)$, multiplying two $j=1$ spin
   operators produces **three** distinct irrep channels ($1 \otimes 1 = 0 \oplus 1 \oplus 2$),
   and a 3-site term $(\mathbf{S}_i \times \mathbf{S}_j) \cdot \mathbf{S}_k$ or
   4-fermion term $c_i^\dagger c_j^\dagger c_k c_l$ requires specifying an
   explicit **coupling tree** (intermediate total irrep $J$) plus
   6j/9j/X-symbol recoupling when reordering sites.
3. **No `setindex!` and block-level `oplus` assembly:**
   `qn_svdMPO` constructs each MPO site tensor by summing dense `M * op`
   tensors into `H[n]` using `Index` block offsets.  In Telum, `TLArray` forbids
   `setindex!` and constructs MPO site tensors via `oplus(qss, (3, 4))` over
   properly leg-tagged/locked `TLArray` blocks (including `q.I ⊗ opid` identity
   pass-throughs on every non-trivial operator irrep $q_{\text{op}}$, as seen in
   `MajumdarGhoshMPO`, `test/support/dmrg.jl:56`).
4. **Explicit Jordan–Wigner `q.Z` strings:**
   Because Telum has no `auto_fermion` layer
   ([`ref/telum_symmetry_comparison.md`](telum_symmetry_comparison.md) §2.8),
   every fermionic bond channel must explicitly carry `q.Z ⊗ opid` on
   pass-through sites and `legflip` / `q.Z * q.F` conventions matching the
   chosen ordering (`HubbardMPO`, `test/support/dmrg.jl:70-85`).

---

## 4. Recommended Architecture for This Repository

### 4.1 Tier A (M4–M6): Site-Heterogeneous `build_mpo` Factory

Telum's test helper `build_MPO(qss, N)` (`test/support/dmrg.jl:21-39`) takes a
single homogeneous matrix `qss` and replicates it across sites `1..N`.  A
20-line generalization taking a vector of per-site transfer matrices
`qss_sites::Vector{Matrix{Any}}` immediately covers **every** model in
the M4–M9 roadmap ([`STATUS.md`](../STATUS.md)):

- **1D Heisenberg / XXZ / Majumdar–Ghosh** (homogeneous or site-dependent
  $J_i, h_i$): $D = 3$ ($SU(2)$) or $D = 5$ ($U(1)$).
- **1D TFIM** (no spin symmetry / $Z_2$): $D = 3$.
- **1D Hubbard** ($U(1)_Q \times SU(2)_S$): $D = 4$.
- **Single-orbital Anderson Impurity Model (AIM):**
  - *Wilson chain geometry*: nearest-neighbor inhomogeneous hoppings $t_n$ and
    on-site $\epsilon_n$ — exact $D = 4$!
  - *Star geometry* ($H = H_{\text{imp}} + \sum_{k=1}^{L-1} \epsilon_k n_k + \sum_{k=1}^{L-1} V_k (c_0^\dagger c_k + c_k^\dagger c_0)$):
    placing the impurity at site 1 (or the chain center), the two channels
    $c_0^\dagger$ and $c_0$ propagate across the bath via `q.Z ⊗ opid` and
    terminate at bath site $k$ with amplitude $V_k$ — **still exact $D = 4$**!
- **Spectral shift & combined stage MPO (`src/spectral.jl`):**
  The shifted Hamiltonian $H - sI$ adds only `-(s/L) * i4d` to the onsite
  corner `(D, 1)` of each site (or `-s * i4d` on site 1), keeping bond
  dimension unchanged ($D$).  The spectral combined MPO
  $A \otimes I + B \otimes H$ simply wraps the existing $H$ MPO with one extra
  trivial-sector identity channel (`D + 1`) via `oplus`.

### 4.2 Tier B (Future Trigger Only): Two-Body Non-Abelian `PairOpSum`

If M8/M9 later introduces **2D cylinders** or **long-range two-body
interactions** of the form
$$H = \sum_{i=1}^L h_i + \sum_{\alpha} \sum_{1 \le i < j \le L}
      C^{(\alpha)}_{ij}\, \mathbf{A}^{(\alpha)}_i \cdot \mathbf{B}^{(\alpha)}_j,$$
a compact (~200–400 LOC) non-Abelian MPO compiler becomes cleanly feasible
**without** any 6j/9j recoupling machinery:

1. **Key observation:** Every crossing term of species $\alpha$ carries the
   **exact same single IROP irrep** $q_\alpha$ across bond $(n, n+1)$ (e.g.,
   $j = 1$ for $\mathbf{S}_i^\dagger \cdot \mathbf{S}_j$, or $(Q=+1, S=1/2)$
   for $c_i^\dagger \cdot c_j$).  No two non-trivial IROPs ever fuse on a bond.
2. **Purely scalar SVD compression per species $\alpha$:** At each bond
   $(n, n+1)$, form the scalar coupling submatrix
   $M^{(\alpha, n)}_{i \le n,\, j > n} = C^{(\alpha)}_{ij}$ and compute its
   truncated SVD $M^{(\alpha, n)} \approx U^{(\alpha, n)} S^{(\alpha, n)} V^{(\alpha, n)\dagger}$
   of rank $r_{\alpha, n}$ (or exact Hubig deparallelization / exponential-sum
   fitting for power-law tails).
3. **Lift to `Telum.oplus` transfer matrix:** Each compressed channel
   $c \in \{1,\dots,r_{\alpha,n}\}$ is represented by a `TLArray` block:
   - Spawn at site $i$: $\mathbf{A}^{(\alpha)}_i$ weighted by the left factor.
   - Pass-through at site $k$: `q.I ⊗ opid_α` (bosonic) or `q.Z ⊗ opid_α`
     (fermionic), where `opid_α = TLArray(getIdentity((A_α, 3)), ("left", "right"))`.
   - Terminate at site $j$: $\mathbf{B}^{(\alpha)}_j$ weighted by the right
     factor.
4. **Assemble site-by-site via `oplus(qss_n, (3, 4))`** and project boundaries
   with `zero_qlabels`.

This delivers ITensor-equivalent optimal bond compression for all 1D/2D
two-body spin and quadratic-fermion models while preserving exact non-Abelian
`SU(2)` / `SU(N)` symmetry and avoiding the complexity cliff of Tier C.
