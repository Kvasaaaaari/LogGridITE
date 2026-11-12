> **Superseded (2026-11-12).** This is the original Chinese draft, kept for
> history only. It contains errors found during source verification (wrong
> `SpinOptions` signature, wrong `cutoff` semantics, overstated
> spectral/QN claims, unverified compression figures, Néel initial state
> incompatible with SU(2)). The canonical, verified English version is
> [`docs/telum_migration.md`](../docs/telum_migration.md), §8 of which lists
> every correction.

# Telum.jl 移植设计与对照文档
# (Porting Guide & Architecture Comparison: ITensors.jl → Telum.jl)

本文档针对 `imaginary_time_evo` 仓库（基于 Zima et al., arXiv:2606.02930 的隐式虚时间张量网络演化算法），系统梳理现有工作区使用的方法、与非阿贝尔对称张量网络库 **Telum.jl** 进行全维度对照，并提供完整的迁移设计方案与实施路线图。

---

## 1. 背景与迁移动因 (Motivation & Background)

### 1.1 当前方案现状与局限 (Current ITensors.jl Baseline)
- 当前工作区基于 **ITensors.jl (0.9.32) / ITensorMPS.jl (0.4.2)**。
- **对称性局限**：ITensors 仅原生支持**阿贝尔（Abelian）对称性**（通过 `QN` 结构保存 $U(1)$ 电荷与 $Z_n$ 宇称）。例如在自旋 1/2 反铁磁海森堡链中，只能保留 $S^z$ 守恒（$U(1)$ 对称），无法保持全自旋旋转群 $SU(2)$ 守恒。
- **计算与内存开销**：在阿贝尔群下，属于同一总自旋多重态 $j$ 的 $2j+1$ 个基矢必须作为独立块存储。演化至基态时，不仅无法严格杜绝自旋污染（spin contamination），且有效纠缠截断维度 $\chi$ 随系统规模增大而显著膨胀。

### 1.2 Telum.jl 的核心优势 (Why Telum.jl)
- **非阿贝尔李代数群支持**：Telum.jl 由韩国首尔大学（SNU）及德国慕尼黑大学（LMU）凝聚态理论组（Kiyeon Kim、Seung-Sup B. Lee 等）开发，底层依托 **LurCGT.jl** 引擎，具备处理 $SU(2)$、$SU(N)$、$Sp(2N)$、$SO(N)$ 以及例外李代数 $G_2$ 的精确 Clebsch-Gordan 系数计算与缓存能力。
- **Wigner-Eckart 定理严格降权**：张量内部通过 `TLArray` 结构，将几何对称性元数据（`CGR`）与物理降权矩阵（`RMT`，Reduced Matrix Tensor）彻底解耦。
- **多重态维度（Multiplet Dimension）收益**：在 $SU(2)$ 对称性下，键维度记录的是**多重态数目**而非单个态数。一个 $D_{\mathrm{multiplet}} \sim 50$ 的键维度往往对应传统方法 $\chi \sim 200 \sim 300$ 的有效态空间，演化效率成倍提升，同时天然保证波函数处于严格的总自旋单态（$S_{\mathrm{tot}}=0$）。

---

## 2. 本工作区核心方法与代码架构确认 (Current Workspace Methods)

当前工作区完整实现了论文 J. P. Zima et al., *"Fast Tensor Network Imaginary Time Evolution by Implicit Stepping on Logarithmic Grids"*, arXiv:2606.02930 中的三条主线方法：

```
imaginary_time_evo/
├── src/
│   ├── trapezoid.jl         # 生产核心：隐式梯形步 (Eq. 4)，依赖 ITensorMPS.linsolve
│   ├── spectral.jl          # 高阶核心：Gauss-Legendre 谱配点步 (任意阶 A-stable)
│   └── heun.jl              # 对比基准：显式 Heun 预测-校正步 (条件稳定)
├── ref/
│   ├── custom_linsolver.jl  # 关键资产：从零实现的双点 DMRG-GMRES 线性求解器
│   ├── custom_linsolver.md  # 详细算法推导与投影方程
│   └── itensor_symmetry.md  # ITensor 内部量子数机制调研
└── test/
    ├── mps_bench/           # 小系统基准验证 (对标稠密精确对角化 ED, N=8..12)
    └── fig/                 # 论文级对比基准 (Fig. 1 & Fig. 2 对比实验)
```

### 2.1 隐式梯形步 (`src/trapezoid.jl`)
- **微分方程与离散格式**：
  $$\frac{d|\psi\rangle}{d\tau} = -(H - sI)|\psi\rangle$$
  $$(I + \frac{\Delta\tau}{2}(H - sI)) |\psi^{(k)}\rangle = (I - \frac{\Delta\tau}{2}(H - sI)) |\psi^{(k-1)}\rangle \quad \text{(Zima Eq. 4)}$$
  其中 $s = E_0$ 为能量平移常数，保证算符正定且优化条件数。
- **实施步骤**：
  1. **构建右端项 $|b\rangle$**：调用 `ITensorMPS.apply(H, ψ; alg="densitymatrix")` 得到 $H|\psi\rangle$，再通过直和/压缩加法得到 $|b\rangle = (I - \frac{\Delta\tau}{2}(H - sI))|\psi\rangle$。
  2. **求解线性系统**：$(a_0 I + a_1 H)|x\rangle = |b\rangle$，其中 $a_0 = 1 - \frac{\Delta\tau}{2}s$，$a_1 = \frac{\Delta\tau}{2}$。调用 `ITensorMPS.linsolve`（双点 DMRG 扫描，投影右端项，KrylovKit GMRES 局部求解）。初始解赋为 $|b\rangle$（即前向 Euler 半步）。
  3. **可选后处理**：波函数归一化及平移量自适应更新。

### 2.2 高阶谱配点步 (`src/spectral.jl`)
- **原理**：在时间区间 $[a, a+h]$ 上，将波函数用 $p$ 阶 Legendre 多项式展开：
  $$|\psi(s)\rangle = \sum_{m=0}^{p-1} P_m(x) |c_m\rangle, \quad x = \frac{2(s-a)}{h} - 1$$
- **Legendre 模式预条件**：利用积分矩阵 $S$ 与多项式值矩阵 $V$ 构造预条件矩阵 $S_{\mathrm{leg}} = V^{-1} S$。
- **扩展链 MPO (Length $L+1$)**：
  在物理链头部引入一个维数为 $p$ 的时间配点节点（stage site），构造整体 MPO：
  $$\mathcal{M} = \left( I_p - \frac{h}{2} s S_{\mathrm{leg}} \right) \otimes I + \frac{h}{2} S_{\mathrm{leg}} \otimes H$$
- **求解与端点合成**：求解初态利用一阶 Legendre-Euler 预测态打破对称停滞；调用 `ITensorMPS.linsolve` 求出整个系数 MPS $|\Psi\rangle$；提取第 0 阶多项式系数 $|c_0\rangle$，按积分恒等式精确更新端点：
  $$|\psi(a+h)\rangle = |\psi_a\rangle + h s |c_0\rangle - h H |c_0\rangle$$
- **当前限制**：在 ITensors 下 stage site 为稠密指标（`Index(p)`），因此该模块目前仅支持稠密模式，未开启 QN。

### 2.3 显式 Heun 步 (`src/heun.jl`)
- **格式**：二阶显式 Runge-Kutta 预估-校正法：
  $$|\tilde{\psi}\rangle = (I - h(H - sI))|\psi\rangle$$
  $$|\psi_{\mathrm{new}}\rangle = |\psi\rangle - \frac{h}{2}(H - sI)(|\psi\rangle + |\tilde{\psi}\rangle)$$
- **特点**：无需线性求解，仅做两次 MPO-MPS 乘积与加法压缩。该方法为条件稳定（稳定性边界为 $h \lambda_{\max} \le 2$），在对数大步长下会发生发散，作为论文与基准测试的对照臂。

### 2.4 从零实现的双点 DMRG-GMRES 求解器 (`ref/custom_linsolver.jl`)
- 这是本工作区最关键的储备资产。它不依赖 `ITensorMPS.linsolve`，完整实现了：
  1. 矩阵无关（Matrix-free）的重启 GMRES 局部求解器 `gmres_solve`；
  2. 混合正则规范环境构建：有效 MPO 环境 $L, R$ 与投影右端项交叠环境 $L_b, R_b$；
  3. 双点局部算符 $\mathcal{H}_{\mathrm{eff}}(\Theta)$ 与局部右端项 $b_{\mathrm{eff}}$ 的动态装配；
  4. SVD 截断与规范中心推进。
- **该模块代码直接为迁移至 Telum.jl 提供了现成的算法蓝图。**

---

## 3. Telum.jl 体系架构与对照分析 (Detailed Comparison)

### 3.1 抽象层级与设计理念对照

| 维度 | ITensors.jl / ITensorMPS.jl | Telum.jl | 移植影响与应对 |
| :--- | :--- | :--- | :--- |
| **主打特性** | 通用张量网络框架，生态成熟，API 丰富 | 极致的非阿贝尔李群对称性、精确 Clebsch-Gordan 库 | 算法数学本质相同，但 Telum 需自定义高层 MPS 流程 |
| **核心张量类型** | `ITensor` (稠密或阿贝尔 BlockSparse) | `TLArray` (含 CGR 几何元数据与 RMT 降权矩阵) | 所有基础张量必须构建为 `TLArray` |
| **指标系统** | `Index`（含 id, tags, plev, dir） | `TLIndex`（含 itags, dir, plev, lock, dual） | Telum 的指标收缩基于严格的 tag、plev、lock 及相反 dir 匹配 |
| **MPS / MPO 类型** | 原生 `MPS`, `MPO` 结构体，大量预制方法 | **无独立 MPS/MPO 类型**，以 `Vector{TLArray}` 组织 | 需提供轻量级 `TelumMPS` / `TelumMPO` 封装或函数集 |
| **线性求解器** | 内置 `ITensorMPS.linsolve` | **无内置 linsolve**（仅有基态 Lanczos DMRG 示例） | **核心任务**：将 `ref/custom_linsolver.jl` 移植至 Telum |
| **MPO 算符作用** | 内置 `apply(H, ψ; alg="densitymatrix")` | **无内置 apply** | 需实现 SVD-based Zip-Up 或变分投影乘积 |
| **Hamiltonian 构建** | `OpSum()` / `AutoMPO` 符号级自动生成 | `getLocalSpace` + 矩阵转移 `oplus(qss, (3, 4))` | 需以 MPO 转移矩阵形式构建 Heisenberg 算符 |

---

### 3.2 基础操作与 API 对照表

#### (1) 指标与操作符号对照
| 操作 | ITensors.jl | Telum.jl | 细节说明 |
| :--- | :--- | :--- | :--- |
| **指标方向** | `ITensors.In` / `ITensors.Out` | `'+'` (incoming/ket) / `'-'` (outgoing/bra) | Telum 必须一进一出才能合法收缩 |
| **指标升阶** | `prime(A)`, `prime(A, "Link")` | `prime(q; inc=1, selectors...)` | Telum 包含 `setprime`, `noprime` |
| **标签管理** | `addtags`, `removetags`, `replacetags` | `additag`, `removeitag`, `replaceitag`, `setitag` | Telum 中以逗号隔开字符串（如 `"S,1"`） |
| **张量共轭** | `dag(A)` (转置共轭且翻转箭头) | `A'` 或 `conj(A)` | 自动翻转 legdir、共轭 RMT 并调整 CGR |
| **张量收缩** | `A * B` (按公共 index id 自动配对) | `A * B` (按相同 itag/plev/dual 且相反 dir 收缩) | Telum 中 `lock > 0` 会锁定不收缩 |
| **显式收缩** | `contract(A, B)` | `contract(q1, legs1, q2, legs2)` | 可显式指定腿的编号进行收缩 |
| **方向翻转** | `dag(i)` 并在张量上匹配 | `legflip(q, leg)` (内部缩并 1j 张量) | 处理非阿贝尔群的协变/反变对偶变换 |
| **直和拼接** | `directsum` (仅部分支持) | `oplus(qs, dims)` / `oplus(mat, (r_dims, c_dims))` | Telum 对 MPO 矩阵拼接与张量直和支持极其完善 |
| **SVD 分解** | `svd(T, left_inds...; maxdim, cutoff)` | `svd(q, left_legs, ltag, rtag; Nkeep, cutoff)` | Telum 返回具名元组 `(U=U, S=S, Vd=Vd)` |
| **特征分解** | `eigen(T, ...)` | `eigen(q, eig_tag; hermitian=true)` | 配合 `discard_eigen` 做能谱截断 |

---

### 3.3 局域物理空间与 MPO 构建对照

在 ITensors 中：
```julia
# ITensors: S=1/2 Heisenberg MPO
sites = siteinds("S=1/2", N; conserve_qns=true)
os = OpSum()
for j in 1:N-1
    os += 0.5, "S+", j, "S-", j+1
    os += 0.5, "S-", j, "S+", j+1
    os += 1.0, "Sz", j, "Sz", j+1
end
H = MPO(os, sites)
```

在 Telum.jl 中（完全非阿贝尔 $SU(2)$ 对称，参考 `test/support/dmrg.jl`）：
```julia
# Telum: SU(2) 严格单态 Heisenberg MPO
option = SpinOptions(SU{2}, 1//2)
q = getLocalSpace(option, ("site", "site", "op")) # 包含 q.I, 自旋算符多重态 q.S

# 4维（或紧凑3维）MPO 转移矩阵模板
# 状态转移：[I,  0, 0]
#          [S†, 0, 0]
#          [0,  S, I]
qss = Matrix{AbstractTLArray{Float64, 4}}(undef, 3, 3)
i4d  = addSingleton(q.I; nlegs=2, itag=("left", "right"), dir=('+', '-'))
s4d  = addSingleton(q.S, 3; itag="left", dir='+'); s4d = setitag(s4d, 4, "right")
sc4d = addSingleton(q.S'; itag="right", dir='-'); sc4d = permutedims(setitag(sc4d, 3, "left"), (2, 1, 3, 4))

qss[1, 1] = qss[3, 3] = i4d
qss[2, 1] = sc4d
qss[3, 2] = J * s4d

# 块直和构建全链 MPO，边界利用 zero_qlabels 提取非阿贝尔真空标量通道
t = oplus(qss, (3, 4))
zq = zero_qlabels(t)
# MPO[1] = getsub(t, 3, x -> x == zq ? -1 : nothing)
# MPO[N] = getsub(t, 4, x -> x == zq ? 1 : nothing)
```

---

## 4. 关键迁移难点与技术方案 (Key Technical Challenges & Solutions)

### 4.1 核心难点 1：缺少 `ITensorMPS.linsolve`
**现状**：Telum 仅在 `test/support/dmrg.jl` 中提供了基于 Lanczos 的基态求解器 `eigs_GS`，没有提供变分线性系统求解器 $(a_0 I + a_1 H)|x\rangle = |b\rangle$。

**解决策略**：将本工作区已验证的 `ref/custom_linsolver.jl` 完整移植到 Telum 体系，命名为 `TelumLinsolver.jl`。
- **环境构建**：
  ```julia
  # 左/右 MPO 有效环境:
  L[k+1] = (L[k] * x[k]) * H[k] * lock(x[k]'; itag="SB,$k")
  # 左/右 投影右端项交叠环境:
  Lb[k+1] = Lb[k] * x[k] * lock(b[k]'; itag="SB,$k")
  ```
- **投影右端项组装**：
  利用 $L_b, R_b$ 与 $b_j, b_{j+1}$ 收缩得到两点局域张量 $b_{\mathrm{eff}}$。
- **局域线性求解器 `gmres_solve`**：
  直接在 `TLArray` 上实现 restarted GMRES：
  - 模长计算：`norm(r)`
  - 内积计算：`(V[i]' * w)[]`（利用零阶张量取值提取标量）
  - 线性组合：`w = w - h * V[i]`
- **两点 SVD 截断与移动规范中心**：
  ```julia
  res = svd(Θ, lids, "SB,$j,left", "SB,$j,right"; Nkeep=maxdim, cutoff=cutoff)
  x[j] = removeitag(res.U, "left")
  x[j+1] = removeitag(res.S * res.Vd, "left")
  ```

### 4.2 核心难点 2：MPO-MPS 作用与梯形右端项构建 (`apply`)
**现状**：Telum 未内置 `apply(H, ψ)`。

**解决策略**：
- **方案 A（推荐，Zip-up / 逐格点 SVD 扫描）**：
  从左至右将 $H_i$ 与 $\psi_i$ 收缩为阶数 4 的张量，与上一格点的规范化键收缩后进行 SVD 截断，推向下一格点。这一经典算法完全由基础的 `TLArray` 收缩和 `svd` 构成。
- **方案 B（变分直和法）**：
  由于梯形右端项本质为：
  $$|b\rangle = \left( (1 + \frac{\Delta\tau}{2}s)I - \frac{\Delta\tau}{2}H \right) |\psi\rangle$$
  可以直接将算符 $(1 + c\cdot s)I - c H$ 用一个虚拟键维为 $D+1$ 的 MPO 表达，然后通过变分拟合或 Zip-up 单次作用到 $|\psi\rangle$ 上，避免分别求 $H|\psi\rangle$ 再做 MPS 相加的二次截断误差。

### 4.3 核心难点 3：高阶谱配点法（Spectral Method）在 $SU(2)$ 下的表示
**现状**：在 ITensors 中，谱配点法只能以稠密模式运行（`src/spectral.jl:330` 显式抛错提示不支持 QN），原因是 stage index 是一个纯粹的时间参数自由度，ITensors 无法方便地将非对称 stage 指标与 QN 物理指标混合在同一个 MPO 中。

**Telum 中的突破**：
- 时间配点自由度 $p$ 在自旋空间中是纯粹的**标量（自旋单态 $j=0$）**。
- 在 Telum 中，可通过 `addSingleton` 或定义只包含平凡多重态（trivial irrep sector）的降权空间，直接为 stage site 赋予平凡量子数 $zq = \mathrm{zero\_qlabels}$。
- 从而在 Telum 中，**谱配点法能够破天荒地与全自旋非阿贝尔 $SU(2)$ 对称性无缝融合**，实现高阶时间积分精度与非阿贝尔对称性压缩的双重优势！

---

## 5. 迁移实施路线图 (Migration Roadmap)

```mermaid
flowchart TD
    P1["Phase 1: 基础工具与环境搭建<br/>• 集成 Telum.jl / LurCGT.jl<br/>• 封装 TelumMPS / TelumMPO 基础操作<br/>• 实现 Heisenberg SU(2) MPO 构造"] --> P2
    P2["Phase 2: 核心求解器与 Apply 模块<br/>• 将 ref/custom_linsolver.jl 移植为 TelumLinsolver<br/>• 实现 GMRES 矩阵无关迭代<br/>• 实现 Zip-Up / 变分 MPO-MPS 乘积"] --> P3
    P3["Phase 3: 隐式梯形步与 Heun 步移植<br/>• 编写 TelumTrapezoid.jl<br/>• 编写 TelumHeun.jl<br/>• 对标 N=8..12 稠密 ED 进行精度校验"] --> P4
    P4["Phase 4: SU(2) 谱配点法与论文对比基准<br/>• 实现全对称 stage-MPO 谱配点积分<br/>• 运行 N=16 至 N=100 对数网格测试<br/>• 复现 Fig. 1 & Fig. 2 对比曲线并评估加速比"]
```

### Phase 1: 基础工具与环境搭建
1. 在项目中配置 Telum.jl 与 LurCGT.jl 依赖。
2. 建立轻量级数据容器与实用工具库 `src_telum/mps.jl`：
   - `TelumMPS = Vector{TLArray{Float64, 3}}`
   - `TelumMPO = Vector{TLArray{Float64, 4}}`
   - 提供 `inner(ψ1, ψ2)`、`normalize!(ψ)`、`maxlinkdim(ψ)` 工具。
3. 编写 `src_telum/models.jl`：实现 $SU(2)$ 与 $U(1)$ 海森堡 MPO 生成器。

### Phase 2: 核心求解器与 Apply 模块移植
1. 移植 `ref/custom_linsolver.jl` 为 `src_telum/linsolve.jl`：
   - 验证 `gmres_solve` 在 `TLArray` 上的收敛性与数值稳定性。
   - 调试双点扫描与两点投影右端项 $b_{\mathrm{eff}}$ 的生成。
2. 实现 `src_telum/apply.jl`：
   - 实现 Zip-Up 算法或直和 MPO 压缩。
   - 单步残差测试：对比 $\| (a_0 I + a_1 H)x - b \|$ 与理论容差。

### Phase 3: 隐式梯形步与 Heun 步移植
1. 移植 `src/trapezoid.jl` → `src_telum/trapezoid.jl`：
   - 封装 `trapezoid_step(H, ψ, Δτ; shift, maxdim, cutoff, ...)`。
2. 移植 `src/heun.jl` → `src_telum/heun.jl`。
3. 在小系统（$N = 8, 10, 12$）上，利用 Telum 测试中的 `to_sparse_array` 机制将演化态还原并与精确对角化（ED）基准进行重合度校验：
   $$\epsilon_{\mathrm{overlap}} = \sqrt{1 - |\langle\psi_{\mathrm{ED}}|\psi_{\mathrm{MPS}}\rangle|^2} < 10^{-10}$$

### Phase 4: 高阶谱配点法与大尺度基准复现
1. 移植 `src/spectral.jl` → `src_telum/spectral.jl`：
   - 在 stage site 上赋予标量 $SU(2)$ 单态。
   - 验证 $p=2, 4, 6$ 在对数网格上的高阶收敛性。
2. 运行长链（$N = 16, 50, 100$）对数网格实验，复现论文 Fig. 1 与 Fig. 2：
   - 评估非阿贝尔对称性带来的键维度压缩比（预期 $D_{\mathrm{multiplet}} \approx \chi_{\mathrm{abelian}} / 3$）。
   - 评估运行时间与内存开销节省。

---

## 6. 验证与回归测试策略 (Verification & Regression Strategy)

1. **单点保真度对照**：
   在 $N=8$ 海森堡链上，以相同的初态（Neel 态经自旋投影后或自旋单态直积态），对比 ITensors 结果与 Telum 结果在每一步后的能量期望值 $\langle H \rangle$ 与键维度演化。
2. **非阿贝尔多重态纯度检验**：
   在 Telum 运行中，检验总自旋卡西米尔算符期望值：
   $$\langle \mathbf{S}_{\mathrm{tot}}^2 \rangle = 0 \quad (\text{误差} < 10^{-15})$$
   彻底根除 ITensors 中由于 $U(1)$ 局部投影带来的微小自旋翻转泄漏。
3. **性能基准对比**：
   记录相同物理精度下的耗时与内存峰值，输出迁移前后的性能对照报告。

---

## 7. 结论与总结 (Executive Summary)

将当前虚时间演化代码迁移至 **Telum.jl** 具有清晰的物理必要性与技术可行性：
- **物理收益极大**：获得真正的 $SU(2)$ 非阿贝尔自旋旋转对称性，自旋无污染，键维度成倍压缩；
- **移植路径明确**：本工作区前瞻性储备的 `ref/custom_linsolver.jl` 恰好补齐了 Telum.jl 缺少内置 `linsolve` 的最大技术空缺；
- **扩展性极强**：不仅能完美复现隐式梯形步与显式 Heun 步，还能将原本受制于阿贝尔维数混合的谱配点高阶法拓展为真正的非阿贝尔全对称版本。
