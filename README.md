# AtomMOF：MOF-吸附质结构预测的全原子流匹配<br/>All-Atom Flow Matching for MOF-Adsorbate Structure Prediction

> **这是一个 fork。** 上游仓库是 [nayoung10/AtomMOF](https://github.com/nayoung10/AtomMOF)（MIT，作者 Nayoung Kim 等）。本 fork 把首页改写成中英双语讲解：用公式说明每个部分，配论文到代码对照表与勘误，并完整翻译、保留上游的安装、数据、权重、训练、评测与引用说明。代码在上游 `v1.1.0`（`6062a73`）基础上做了加固：修复缺陷、新增可选的 SDE 得分修正、加入 51 个 CPU 测试与 CI；不打开新选项时数值行为与上游一致，已发布的权重可直接使用。完整清单见 [FORK_CHANGES.md](FORK_CHANGES.md)。
>
> **This is a fork.** Upstream is [nayoung10/AtomMOF](https://github.com/nayoung10/AtomMOF) (MIT, by Nayoung Kim et al.). This fork turns the home page into a bilingual (Chinese / English) explainer: every part is given with formulas, plus a paper-to-code table and errata, while upstream's installation, data, checkpoint, training, evaluation and citation instructions are kept in full and translated. The code is upstream `v1.1.0` (`6062a73`) plus hardening: bug fixes, an optional SDE score correction, and 51 CPU tests with CI. Unless a new option is switched on, it behaves numerically as upstream and the released checkpoints work unchanged. The full list is in [FORK_CHANGES.md](FORK_CHANGES.md).

[![arXiv](https://img.shields.io/badge/arXiv-2602.07351-b31b1b.svg)](https://arxiv.org/abs/2602.07351)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://arxiv.org/abs/2602.07351)
[![Code licence: MIT](https://img.shields.io/badge/code%20licence-MIT-yellow.svg)](LICENSE)
[![Paper licence: arXiv non-exclusive](https://img.shields.io/badge/paper%20licence-arXiv%20non--exclusive-lightgrey.svg)](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)

> 📐 **逐行精读文档 / Line-by-line architecture doc：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**：论文一页、论文到代码映射、一次完整迭代、论文损失与代码损失、各组件，以及 12 条论文与代码不一致、12 个代码缺陷。/ The paper on one page, a paper-to-code map, one iteration end to end, paper loss vs code loss, every component, and 12 paper-vs-code differences plus 12 code bugs.

<p align="center">
  <img src="assets/overview.png" width="70%" alt="Building blocks to MOF-adsorbate structure"/>
</p>

<sub>图 1：给定构件（配体、金属、吸附质），预测带晶胞的 MOF-吸附质结构 $`\mathcal S=(\mathbf A,\mathbf X,\boldsymbol\ell)`$。来源：上游 `assets/overview.png`，MIT，© 2026 Nayoung Kim 等，未改动。论文其余插图采用 arXiv 非独占许可，不允许转载，因此本页不复制。<br/>Figure 1: given the building blocks (linkers, metals, adsorbate), predict the MOF-adsorbate structure with its cell, $`\mathcal S=(\mathbf A,\mathbf X,\boldsymbol\ell)`$. Source: upstream `assets/overview.png`, MIT, © 2026 Nayoung Kim et al., unmodified. The paper's other figures are under the arXiv non-exclusive licence, which does not permit reuse, so they are not copied here.</sub>

## 目录 / Contents

- [讲解 Explainer](#讲解-explainer)
  - [1 问题与表示 Problem and representation](#1-问题与表示-problem-and-representation)
  - [2 变分流匹配 Variational flow matching](#2-变分流匹配-variational-flow-matching)
  - [3 先验 Prior](#3-先验-prior)
  - [4 网络 Network](#4-网络-network)
  - [5 采样 Sampling](#5-采样-sampling)
  - [6 Feynman-Kac steering](#6-feynman-kac-steering)
  - [7 评测指标 Metrics](#7-评测指标-metrics)
  - [8 论文到代码对照 Paper-to-code table](#8-论文到代码对照-paper-to-code-table)
  - [9 勘误摘要 Errata in brief](#9-勘误摘要-errata-in-brief)
- [新闻 News](#新闻-news)
- [安装 Installation](#安装-installation)
  - [克隆仓库 Clone repository](#克隆仓库-clone-repository)
  - [配置环境 Setup environment](#配置环境-setup-environment)
- [数据预处理 Preprocessing data](#数据预处理-preprocessing-data)
- [下载权重 Download checkpoints](#下载权重-download-checkpoints)
- [训练 Training](#训练-training)
  - [预训练 Pretraining](#预训练-pretraining)
  - [微调 Fine-tuning](#微调-fine-tuning)
- [生成预测 Generating predictions](#生成预测-generating-predictions)
- [评测 Evaluation](#评测-evaluation)
  - [BWDB](#bwdb)
  - [ODAC25](#odac25)
- [引用 Citation](#引用-citation)

---

## 讲解 Explainer

### 1 问题与表示 Problem and representation

一个含 $`N`$ 个原子的晶胞写作 $`\mathcal S=(\mathbf A,\mathbf X,\boldsymbol\ell)`$：原子种类 $`\mathbf A\in\mathcal A^N`$，笛卡尔坐标 $`\mathbf X\in\mathbb R^{N\times3}`$（Å），晶格参数 $`\boldsymbol\ell=(\mathbf d,\boldsymbol\phi)`$，其中 $`\mathbf d=(a,b,c)`$ 为边长（Å），$`\boldsymbol\phi=(\alpha,\beta,\gamma)`$ 为夹角（度）。晶格矩阵 $`L=(\mathbf l_1,\mathbf l_2,\mathbf l_3)`$ 的列是晶格矢量，无限周期晶体为：

A unit cell with $`N`$ atoms is $`\mathcal S=(\mathbf A,\mathbf X,\boldsymbol\ell)`$: atom types $`\mathbf A\in\mathcal A^N`$, Cartesian coordinates $`\mathbf X\in\mathbb R^{N\times3}`$ (Å) and lattice parameters $`\boldsymbol\ell=(\mathbf d,\boldsymbol\phi)`$, where $`\mathbf d=(a,b,c)`$ are edge lengths (Å) and $`\boldsymbol\phi=(\alpha,\beta,\gamma)`$ are angles (degrees). The columns of the lattice matrix $`L=(\mathbf l_1,\mathbf l_2,\mathbf l_3)`$ are the lattice vectors, and the infinite periodic crystal is:

```math
\bigl\{(a_n,\ \mathbf x_n+L\mathbf u)\ \mid\ n\in[1,N],\ \mathbf u\in\mathbb Z^3\bigr\}
```

条件是构件分子图集合 $`\mathcal B=\{\mathcal G_i\}_{i=1}^{M}`$：金属节点、有机配体、溶剂，以及可选的吸附质。代码中每个原子带构件编号 $`b_i`$ 与构件类型 $`\mathsf T_i\in`$ {NODE, LINKER, SOLVENT, ADSORBATE}，以及由 RDKit 或节点模板得到的局部参考坐标 $`\mathbf x^{\text{ref}}_i`$。六个晶格参数并不确定晶胞的朝向：BWDB 预处理用 pymatgen 取向（$`c`$ 沿 $`z`$），ODAC25 用 ASE 取向（$`a`$ 沿 $`x`$），见 `src/evaluation/cell.py`（v1.1.0 修复）。

The condition is the set of building-block graphs $`\mathcal B=\{\mathcal G_i\}_{i=1}^{M}`$: metal nodes, organic linkers, solvents and, optionally, adsorbates. In the code every atom carries a block index $`b_i`$, a block type $`\mathsf T_i\in`$ {NODE, LINKER, SOLVENT, ADSORBATE} and local reference coordinates $`\mathbf x^{\text{ref}}_i`$ from RDKit or a node template. The six lattice parameters do not fix the cell's orientation: BWDB preprocessing uses the pymatgen orientation ($`c`$ along $`z`$) and ODAC25 uses ASE's ($`a`$ along $`x`$); see `src/evaluation/cell.py` (the v1.1.0 fix).

### 2 变分流匹配 Variational flow matching

记 $`\mathbf z=(\mathbf X,\boldsymbol\ell)`$。条件概率路径是先验样本 $`\mathbf z_0`$ 与数据 $`\mathbf z_1`$ 之间的直线插值：

Write $`\mathbf z=(\mathbf X,\boldsymbol\ell)`$. The conditional probability path is the straight line between a prior sample $`\mathbf z_0`$ and a data sample $`\mathbf z_1`$:

```math
\mathbf z_t=(1-t)\,\mathbf z_0+t\,\mathbf z_1,\qquad t\sim\mathcal U[0,1]
```

VFM 学习变分后验 $`q^\theta_t(\mathbf z_1\mid\mathbf z_t)`$，最小化负对数似然（论文式 1）：

VFM learns a variational posterior $`q^\theta_t(\mathbf z_1\mid\mathbf z_t)`$ by minimising the negative log-likelihood (paper Eq. 1):

```math
\mathcal L_{\text{VFM}}(\theta)=-\mathbb E_{t,\mathbf z_t,\mathbf z_1}\bigl[\log q^\theta_t(\mathbf z_1\mid\mathbf z_t)\bigr]
```

后验取 Laplace 分布、均值由网络给出 $`(\hat{\mathbf X}_1,\hat{\boldsymbol\ell}_1)=\boldsymbol\mu^\theta_t(\mathbf X_t,\boldsymbol\ell_t\mid\mathcal B)`$ 时，目标退化为 L1 重建（论文式 2）：

With a Laplace posterior whose mean is the network output $`(\hat{\mathbf X}_1,\hat{\boldsymbol\ell}_1)=\boldsymbol\mu^\theta_t(\mathbf X_t,\boldsymbol\ell_t\mid\mathcal B)`$, the objective becomes an L1 reconstruction (paper Eq. 2):

```math
\mathcal L(\theta)=\mathbb E_{\mathcal S_1,\mathcal S_t,t}\Bigl[\lambda_{\text{coord}}\bigl\lVert\hat{\mathbf X}_1-\mathbf X_1\bigr\rVert_1+\lambda_{\text{lattice}}\bigl\lVert\hat{\boldsymbol\ell}_1-\boldsymbol\ell_1\bigr\rVert_1\Bigr]
```

**代码实际优化的损失**（`loss_type: l1`；坐标、长度用 Å，角度用度；详见 [ARCHITECTURE §5](docs/ARCHITECTURE.md#5-论文损失与代码损失-paper-loss-vs-code-loss)）：

**The loss the code actually optimises** (`loss_type: l1`; coordinates and lengths in Å, angles in degrees; details in [ARCHITECTURE §5](docs/ARCHITECTURE.md#5-论文损失与代码损失-paper-loss-vs-code-loss)):

```math
\begin{aligned}
\mathcal L&=1.0\cdot\frac1N\sum_{i=1}^{N}\bigl\lVert\hat{\mathbf X}_{1,i}-\mathbf X_{1,i}\bigr\rVert_1
+1.0\cdot\frac13\bigl\lVert\hat{\mathbf d}_1-\mathbf d_1\bigr\rVert_1
+0.01\cdot\frac13\bigl\lVert\hat{\boldsymbol\phi}_1-\boldsymbol\phi_1\bigr\rVert_1
\end{aligned}
```

论文只写了一个 $`\lambda_{\text{lattice}}`$，代码把长度与角度分开加权（附录 C 表 7）。网络内部以 nm 和弧度工作，损失在 Å 和度上计算。

The paper writes a single $`\lambda_{\text{lattice}}`$; the code weights lengths and angles separately (Appendix C, Table 7). The network works internally in nm and radians, and the loss is computed in Å and degrees.

### 3 先验 Prior

```math
\mathbf X_0=\mathbf P(\sigma\boldsymbol\varepsilon),\ \ \boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\mathbf I),\ \ \mathbf P=\mathbf I-\tfrac1N\mathbf 1\mathbf 1^\top;\qquad
d_k\sim\mathrm{LogNormal}(\mu_k,\omega_k);\qquad \phi_k\sim\mathcal U[60^\circ,120^\circ]
```

代码中 $`\sigma=3`$ Å（论文写的是单位方差，见勘误 E1），$`\boldsymbol\mu=(2.55,2.75,2.96)`$、$`\boldsymbol\omega=(0.37,0.30,0.31)`$，对应边长中位数约 12.8、15.6、19.3 Å；两个数据集共用（`configs/data/prior_sampler/base.yaml`）。

In the code $`\sigma=3`$ Å (the paper writes unit variance; see erratum E1), $`\boldsymbol\mu=(2.55,2.75,2.96)`$ and $`\boldsymbol\omega=(0.37,0.30,0.31)`$, giving median edge lengths of about 12.8, 15.6 and 19.3 Å. Both datasets share these values (`configs/data/prior_sampler/base.yaml`).

### 4 网络 Network

去噪网络是三段式 Diffusion Transformer（DiT）：编码器 3 层 → 主干 24 层 → 解码器 3 层。注意力 logits 上加一项**成对偏置**（受 AlphaFold 3 启发），其中的几何项只在同一构件内开启，键型与单原子投影则作用于所有原子对。每个原子是一个 token。

The denoiser is a three-stage Diffusion Transformer (DiT): encoder 3 layers → trunk 24 layers → decoder 3 layers. A **pair bias** (inspired by AlphaFold 3) is added to the attention logits; its geometric terms are switched on only within a building block, while the bond-type and single-atom projections act on every pair. Every atom is one token.

```mermaid
flowchart TD
    A["构件特征 f_i、局部坐标、键<br/>block features, local coords, bonds"] --> B["成对表示 p_ij（几何项仅同一构件）<br/>pair p_ij (geometry: same block only)"]
    A --> C["q_i = c_i + W_x X_t + W_ℓ ℓ_t"]
    C --> D["DiT 编码器 ×3（偏置 p）<br/>DiT encoder ×3 (bias p)"]
    B --> D
    D --> E["DiT 主干 ×24（偏置 z）<br/>DiT trunk ×24 (bias z)"]
    B --> E
    E --> F["q ← q + ReLU(W s')"]
    D --> F
    F --> G["DiT 解码器 ×3<br/>DiT decoder ×3"]
    G --> H["X̂_1（逐原子）/ per atom"]
    G --> I["ℓ̂_1（原子平均池化）/ mean-pooled"]
```

**编码器 / Encoder**（10 维原子特征：局部坐标、电荷、掩码、原子序数 $`Z_i`$、构件类型独热 / 10-d atom features: local coords, charge, mask, atomic number $`Z_i`$, one-hot block type）：

```math
\begin{aligned}
\mathbf c_i&=W_c\,[\mathbf x^{\text{ref}}_i,\zeta_i,m_i,Z_i,\mathrm{onehot}(\mathsf T_i)],\qquad
\mathbf D_{ij}=\mathbf x^{\text{ref}}_j-\mathbf x^{\text{ref}}_i,\qquad \nu_{ij}=m_im_j\,\mathbb 1[b_i=b_j],\\
\mathbf p_{ij}&=\nu_{ij}\Bigl(W_D\mathbf D_{ij}+\frac{\mathbf w_r}{1+\lVert\mathbf D_{ij}\rVert^2}+\mathbf w_v \nu_{ij}\Bigr)+\mathrm{Emb}_{\text{bond}}[\kappa_{ij}]
+W_q\,\mathrm{ReLU}(\mathbf c_i)+W_k\,\mathrm{ReLU}(\mathbf c_j),\\
\mathbf p_{ij}&\leftarrow\mathbf p_{ij}+\mathrm{MLP}(\mathbf p_{ij}),\qquad
\mathbf q_i=\mathbf c_i+W_x\mathbf X_{t,i}+W_\ell\boldsymbol\ell_t,\qquad
\mathbf q\leftarrow\mathrm{DiT}_{\text{enc}}(\mathbf q,t;\mathbf p).
\end{aligned}
```

**主干 / Trunk：**

```math
\begin{aligned}
\mathbf s^0_i&=W_0\,\mathrm{ReLU}(W_s\mathbf q_i),\qquad
\mathbf z_{ij}=\mathrm{Lin}\bigl(\mathrm{LN}(\mathrm{ReLU}(W_z\mathbf p_{ij})+W_1\mathbf s^0_i+W_2\mathbf s^0_j)\bigr),\\
\mathbf s'&=\mathrm{DiT}_{\text{trunk}}\bigl(\mathrm{Lin}(\mathrm{LN}(\mathbf s^0)),t;\mathbf z\bigr),\qquad
\mathbf q_i\leftarrow\mathbf q_i+\mathrm{ReLU}(W_o\mathbf s'_i).
\end{aligned}
```

**解码器 / Decoder：**

```math
\mathbf y=\mathrm{DiT}_{\text{dec}}(\mathbf q,t),\qquad
\hat{\mathbf X}_{1,i}=W_X\,\mathrm{LN}(\mathbf y_i),\qquad
\hat{\boldsymbol\ell}_1=W_\ell\,\mathrm{LN}\Bigl(\tfrac1N\textstyle\sum_i m_i\mathbf y_i\Bigr)
```

网络内部以 nm 与弧度工作：输入坐标与边长除以 10、角度乘 $`\pi/180`$，输出再换算回 Å 与度。

Internally the network works in nm and radians: input coordinates and edge lengths are divided by 10 and angles multiplied by $`\pi/180`$, and the outputs are converted back to Å and degrees.

**DiT 块（adaLN-Zero）与带对偏置的门控注意力 / DiT block (adaLN-Zero) and gated attention with pair bias：**

```math
\begin{aligned}
(\boldsymbol\eta_1,\boldsymbol\xi_1,\boldsymbol\rho_1,\boldsymbol\eta_2,\boldsymbol\xi_2,\boldsymbol\rho_2)&=\mathrm{Lin}\bigl(\mathrm{SiLU}(\mathrm{MLP}(\mathrm{sinusoid}(t)))\bigr),\\
\mathbf s&\leftarrow\mathbf s+\boldsymbol\rho_1\odot\mathrm{Attn}\bigl(\mathrm{LN}(\mathbf s)\odot(1+\boldsymbol\xi_1)+\boldsymbol\eta_1;\mathbf z\bigr),\\
\mathbf s&\leftarrow\mathbf s+\boldsymbol\rho_2\odot\mathrm{MLP}\bigl(\mathrm{LN}(\mathbf s)\odot(1+\boldsymbol\xi_2)+\boldsymbol\eta_2\bigr),\\
A^h_{ij}&=\mathrm{softmax}_j\Bigl(\tfrac{(W_Q\hat{\mathbf s}_i)^h\cdot(W_K\hat{\mathbf s}_j)^h}{\sqrt{d_h}}+\bigl[W_b\,\mathrm{LN}(\mathbf z_{ij})\bigr]_h-10^6(1-m_j)\Bigr),\\
\mathbf o_i&=W_o\Bigl(\mathrm{sigmoid}(W_g\hat{\mathbf s}_i)\odot\bigl\Vert_h\textstyle\sum_j A^h_{ij}(W_V\hat{\mathbf s}_j)^h\Bigr).
\end{aligned}
```

其中 $`\hat{\mathbf s}=\mathrm{LN}(\mathbf s)`$，$`m_j`$ 为填充掩码，$`\Vert_h`$ 表示拼接各头。

Here $`\hat{\mathbf s}=\mathrm{LN}(\mathbf s)`$, $`m_j`$ is the padding mask and $`\Vert_h`$ concatenates the heads.

| 规模 Size | 主干 单体/对/头 Trunk single/pair/heads | 编码器、解码器 Encoder, decoder | 参数 Params |
|---|---|---|---:|
| AtomMOF-S | 256 / 128 / 8 | 256 / 128 / 4，各 3 层 / 3 layers each | 38.4M |
| AtomMOF-M | 512 / 256 / 8 | 同上 / same | 129M |
| AtomMOF-L | 1024 / 512 / 16 | 同上 / same | 491M |

### 5 采样 Sampling

时间网格 $`t_i=i/T`$（默认 $`T=10`$），每步由预测换算速度并 Euler 积分；每步后填充位清零、坐标重新居中：

The time grid is $`t_i=i/T`$ ($`T=10`$ by default). Each step turns the prediction into a velocity and takes an Euler step; afterwards padding is zeroed and coordinates are re-centred:

```math
\mathbf v_t=\frac{\hat{\mathbf z}_1-\mathbf z_t}{1-t},\qquad \mathbf z_{t+\Delta t}=\mathbf z_t+\mathbf v_t\,\Delta t
```

为了做粒子重采样，坐标可改走 SDE（论文式 4），代码中 $`g(t)^2=(1-t)/2`$，晶格仍走 ODE。代码里的“得分” $`\mathbf s^{\text{code}}_t`$ 用的是单位方差先验下的公式：

For particle resampling, the coordinates can follow an SDE instead (paper Eq. 4). The code uses $`g(t)^2=(1-t)/2`$; the lattice still follows the ODE. The code's "score" $`\mathbf s^{\text{code}}_t`$ uses the formula for a unit-variance prior:

```math
\begin{aligned}
\mathbf s^{\text{code}}_t&=\frac{t\,\mathbf P\mathbf v_t-\mathbf P\mathbf X_t}{1-t},\\
\mathbf X_{t+\Delta t}&=\mathbf X_t+\Bigl(\mathbf v_t+\tfrac12g(t)^2\,\mathbf s^{\text{code}}_t\Bigr)\Delta t+g(t)\sqrt{\Delta t}\;\mathbf P\boldsymbol\varepsilon .
\end{aligned}
```

⚠️ 先验标准差为 $`\sigma`$ 时，真正的得分是 $`\nabla\log p_t=\mathbf s^{\text{code}}_t/\sigma^2`$。代码的 $`\sigma=3`$ Å，所以得分项大了 9 倍，SDE 不再保持 ODE 的边缘分布，而是偏向降温（一维高斯玩具实验：终态标准差 0.727，正确值约 1.0；脚本 [`docs/sde_score_check.py`](docs/sde_score_check.py)）。见勘误 E12。

⚠️ With a prior of standard deviation $`\sigma`$, the true score is $`\nabla\log p_t=\mathbf s^{\text{code}}_t/\sigma^2`$. The code has $`\sigma=3`$ Å, so the score term is 9× too large: the SDE no longer preserves the ODE's marginals and acts colder (1-D Gaussian toy: final std 0.727 where about 1.0 is right; script [`docs/sde_score_check.py`](docs/sde_score_check.py)). See erratum E12.

### 6 Feynman-Kac steering

目标是按 MLIP 能量指数倾斜的分布（论文式 3）：

The target is the distribution tilted by the MLIP energy (paper Eq. 3):

```math
p_{\text{target}}(\mathbf X,\boldsymbol\ell\mid\mathcal B)\propto p_\theta(\mathbf X,\boldsymbol\ell\mid\mathcal B)\,\exp\bigl(-\lambda E(\mathcal S)\bigr)
```

每个输入维护 $`K`$ 个粒子。当 $`t\ge t_{\text{start}}`$ 且步号 $`i`$ 是 $`r`$ 的倍数时，对当前干净预测求能量 $`\mathcal E_t`$（代码中为 eSEN-ODAC25 的**每原子**能量），按 $`w_k\propto\exp(\lambda\log G^{(k)}_t)`$ 多项式重采样：

Each input keeps $`K`$ particles. When $`t\ge t_{\text{start}}`$ and the step index $`i`$ is a multiple of $`r`$, the energy $`\mathcal E_t`$ of the current clean prediction is computed (in the code, the **per-atom** eSEN-ODAC25 energy) and particles are resampled multinomially with $`w_k\propto\exp(\lambda\log G^{(k)}_t)`$:

| 势函数 Potential | $`\log G_t`$ |
|---|---|
| immediate（默认 / default） | $`-\mathcal E_t`$ |
| difference | $`\mathcal E_{\text{prev}}-\mathcal E_t`$ |
| max | $`-\min_{t'\le t}\mathcal E_{t'}`$ |
| sum | $`-\frac1{N_t}\sum_{t'\le t}\mathcal E_{t'}`$ |

默认 $`\lambda=2`$、$`r=5`$、$`t_{\text{start}}=0.8`$。采样结束后，`collate_predictions.py` 对每个（输入, 样本）只保留末态能量最低的粒子。用默认的 10 步采样时，没有一步同时满足 $`t\ge0.8`$ 和 $`i\bmod5=0`$，FK 根本不重采样，所以 steering 要配 200 步左右。ODAC25 还可用重叠惩罚（`energy_fn: atomic_overlap`，$`\tau=0.8`$，周期最近像距离）作为势能：

Defaults are $`\lambda=2`$, $`r=5`$, $`t_{\text{start}}=0.8`$. After sampling, `collate_predictions.py` keeps only the particle with the lowest final energy for each (input, sample). With the default 10 sampling steps no step has both $`t\ge0.8`$ and $`i\bmod5=0`$, so FK never resamples; use about 200 steps for steering. For ODAC25 an overlap penalty can serve as the energy instead (`energy_fn: atomic_overlap`, $`\tau=0.8`$, minimum-image distances):

```math
E_{\text{overlap}}=\sum_{i\lt j}\max\bigl(0,\ \tau(r_i+r_j)-d_{ij}\bigr)^2
```

### 7 评测指标 Metrics

- **匹配率 MR 与 RMSD**：pymatgen `StructureMatcher`，论文用 $`\mathrm{stol}\in\{0.3,0.5\}`$、$`\mathrm{ltol}=0.3`$、$`\mathrm{angle\_tol}=10^\circ`$；多样本时取最好的一个；RMSD 只对匹配成功者平均，并已按 $`(V/N)^{1/3}`$ 归一化（无量纲）。\
  **Match rate (MR) and RMSD:** pymatgen `StructureMatcher`; the paper uses $`\mathrm{stol}\in\{0.3,0.5\}`$, $`\mathrm{ltol}=0.3`$, $`\mathrm{angle\_tol}=10^\circ`$. With several samples, the best one counts. RMSD is averaged over matched structures only and is normalised by $`(V/N)^{1/3}`$ (dimensionless).
- **覆盖率 COV（ODAC25）**：对每个 MOF-吸附质体系计算下式，再对所有体系取平均。\
  **Coverage COV (ODAC25):** the formula below is computed per MOF-adsorbate system and then averaged over systems.

```math
\mathrm{COV}_{\text{sys}}=\frac{1}{\lvert\mathcal D\rvert}\sum_{n=1}^{\lvert\mathcal D\rvert}\mathbb 1\Bigl[\bigl\lvert\hat{\mathcal D}_n\bigr\rvert>0\Bigr],\qquad
\hat{\mathcal D}_n=\bigl\{\hat{\mathcal S}\in\hat{\mathcal D}:\hat{\mathcal S}\ \text{matches}\ \mathcal S^{(n)}\ \text{at}\ \mathrm{stol}=0.5\bigr\}
```

- **结构有效性**：$`\min_{i\ne j}d_{ij}\ge0.5`$ Å 且 $`V\ge0.1`$ Å³。\
  **Structural validity:** $`\min_{i\ne j}d_{ij}\ge0.5`$ Å and $`V\ge0.1`$ Å³.
- **MOFChecker 有效性**：通过 MOFChecker 全部检查（关键元素、无重叠、配位合理、孔隙足够、无孤立分子）。\
  **MOFChecker validity:** passes every MOFChecker check (key elements, no overlaps, reasonable coordination, enough porosity, no isolated molecules).
- **形成能误差**：$`\Delta E_f=E(\hat{\mathcal S})/N-E(\mathcal S)/N`$（eV/atom）。论文说用 held-out eSEN 评估；仓库默认流程中 steering 与评估加载的是同一个 `esen_sm_odac25_full.pt`。\
  **Formation-energy error:** $`\Delta E_f=E(\hat{\mathcal S})/N-E(\mathcal S)/N`$ (eV/atom). The paper says it evaluates with held-out eSEN; in the repo's default pipeline, steering and evaluation load the same `esen_sm_odac25_full.pt`.
- **Zeo++ 性质**：VSA、GSA、AV、UCV、VF、PLD、LCD、密度的 RMSE。\
  **Zeo++ properties:** RMSE of VSA, GSA, AV, UCV, VF, PLD, LCD and density.
- **吸附能成功率（论文 §5.2）**：300 步内弛豫到 $`F_{\max}\lt 0.05`$ eV/Å，且 $`\varepsilon_{\min}=\min_{\hat{\mathcal S}}\Delta E_{\text{ads}}(\hat{\mathcal S})-\min_{\mathcal S}\Delta E_{\text{ads}}(\mathcal S)\le0.1`$ eV。该流程不在仓库中。\
  **Adsorption-energy success rate (paper §5.2):** relaxation converges within 300 steps to $`F_{\max}\lt 0.05`$ eV/Å, and $`\varepsilon_{\min}=\min_{\hat{\mathcal S}}\Delta E_{\text{ads}}(\hat{\mathcal S})-\min_{\mathcal S}\Delta E_{\text{ads}}(\mathcal S)\le0.1`$ eV. This pipeline is not in the repository.

### 8 论文到代码对照 Paper-to-code table

| 论文 Paper | 代码 Code |
|---|---|
| §3.1 表示 / representation | `src/data/types.py`, `src/data/feature/featurizer.py` |
| §3.2 插值、损失 / interpolation, loss | `src/models/simple/flow.py` · `AtomFlowMatching.forward`, `compute_loss` |
| §3.2 先验 / prior | `src/data/prior/prior_sampler.py`, `configs/data/prior_sampler/base.yaml` |
| §3.3 编码器 / encoder (Alg. 2) | `src/models/simple/layers.py` · `AtomAttentionEncoder` |
| §3.3 主干 / trunk (Alg. 3) | `layers.py` · `TokenTransformer`, `flow.py` · `FlowModule` |
| §3.3 解码器 / decoder (Alg. 4) | `layers.py` · `AtomAttentionDecoder` |
| Alg. 5–6 DiT、对偏置注意力 / pair-bias attention | `src/models/simple/transformers.py`, `src/models/simple/attention.py` |
| §3.4 ODE / SDE / FK | `flow.py` · `AtomFlowMatching.sample` |
| 附录 B MLIP / App. B MLIP | `src/models/energy/mlip.py` |
| §5.2 重叠惩罚 / overlap penalty | `src/models/energy/atomic_overlap.py`, `src/models/loss/mic_dist.py` |
| 附录 C 训练 / App. C training | `configs/model/simple.yaml`, `scripts/*_train.sh`, `src/data/sampler/dynamic.py` |
| §4.2 MR、RMSD | `src/evaluation/rmsd.py` |
| §4.3 性质 / properties | `src/evaluation/property.py`, `src/utils/zeopp_utils.py` |
| §4.5 有效性、能量 / validity, energy | `src/evaluation/{validity,structure_validity,mlip_energy}.py` |
| §5.1 覆盖率 / coverage | `src/evaluation/odac25/system_rmsd.py` |
| 晶胞取向 / cell orientation (v1.1.0) | `src/evaluation/cell.py` |

更细的逐函数映射见 [ARCHITECTURE §2](docs/ARCHITECTURE.md#2-论文到代码映射-paper-to-code-map)。

A finer, per-function map is in [ARCHITECTURE §2](docs/ARCHITECTURE.md#2-论文到代码映射-paper-to-code-map).

### 9 勘误摘要 Errata in brief

完整列表见 [ARCHITECTURE §7](docs/ARCHITECTURE.md#7-细读发现与勘误-careful-read-findings-and-errata)。最需要注意的几条：

The full list is in [ARCHITECTURE §7](docs/ARCHITECTURE.md#7-细读发现与勘误-careful-read-findings-and-errata). The ones that matter most:

- **上游 README 的 FK steering 命令无效**：续行中间有一行注释，导致后续参数全部丢失、steering 实际未开启。下文 [Feynman-Kac Steering](#feynman-kac-steering) 一节已改正。\
  **Upstream's FK steering command does not work:** a comment inside the line continuation drops every later argument, so steering is never switched on. It is corrected in the [Feynman-Kac Steering](#feynman-kac-steering) section below.
- 上游评测脚本的 `--keep_solvent` 实际控制的是**吸附质**（`block_type == 3` 为 ADSORBATE）；本 fork 改名为 `--keep_adsorbate`，旧名保留为别名。\
  Upstream's `--keep_solvent` flag in the evaluation scripts actually controls **adsorbates** (`block_type == 3` is ADSORBATE); this fork renames it `--keep_adsorbate` and keeps the old name as an alias.
- 先验坐标标准差为 3 Å，但 SDE 的得分公式仍按 1 Å 计算，得分项偏大 9 倍（E12）；FK 用的是每原子能量，并在最后另选能量最低的粒子。\
  The coordinate prior has a 3 Å standard deviation, but the SDE's score formula still assumes 1 Å, so the score term is 9× too large (E12); FK uses per-atom energy and then keeps the lowest-energy particle.
- **本 fork 已修复** B1–B12 中的代码缺陷（B6 只加了警告），E12 提供开关 `predict_args.correct_sde_score`（默认关，保持论文行为），见 [FORK_CHANGES.md](FORK_CHANGES.md)。\
  **This fork fixes** the code bugs B1–B12 (B6 only gets a warning), and E12 gets a switch, `predict_args.correct_sde_score` (off by default, keeping the paper's behaviour); see [FORK_CHANGES.md](FORK_CHANGES.md).
- 本 fork 不加 Rust 扩展：没有值得加速的 CPU 热点，见 [ARCHITECTURE §8](docs/ARCHITECTURE.md#8-性能剖析与-rust-结论-profiling-and-the-rust-decision)。\
  This fork adds no Rust extension because there is no CPU hot path worth it; see [ARCHITECTURE §8](docs/ARCHITECTURE.md#8-性能剖析与-rust-结论-profiling-and-the-rust-decision).

---

## 新闻 News

- **2026-11-06（v1.1.0）：** 修正了 BWDB 评测中使用的晶胞取向。BWDB 匹配率高于 arXiv v1 中的报告（例如 AtomMOF-L 在 stol 0.3 时由 12.97% 升至 15.22%）。评测脚本现在需要 `--data` 参数。感谢 Tin Hadži Veljković（[@stases](https://github.com/stases)）报告此问题。详见 [发布说明](https://github.com/nayoung10/AtomMOF/releases/tag/v1.1.0)。

- **2026-11-06 (v1.1.0):** Fixed the unit-cell orientation used in BWDB evaluation. BWDB match rates are higher than reported in arXiv v1 (e.g., AtomMOF-L 12.97% → 15.22% at stol 0.3). Evaluation scripts now require `--data`. Thanks to Tin Hadži Veljković ([@stases](https://github.com/stases)) for reporting it. See the [release notes](https://github.com/nayoung10/AtomMOF/releases/tag/v1.1.0).

## 安装 Installation

### 克隆仓库 Clone repository

```bash
git clone https://github.com/nayoung10/AtomMOF.git
cd AtomMOF
```

本 fork：/ This fork:

```bash
git clone https://github.com/FelixJiashengFu/AtomMOF.git
cd AtomMOF
```

### 配置环境 Setup environment

我们使用 [`uv`](https://github.com/astral-sh/uv) 做快速、可复现的依赖管理。

We use [`uv`](https://github.com/astral-sh/uv) for fast, reproducible dependency management.

**安装 `uv` / Install `uv`:**

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

**创建并激活环境 / Create and activate the environment:**（上游写作 `source atommof /bin/activate`，多了一个空格 / upstream writes `source atommof /bin/activate` with a stray space）

```bash
uv venv atommof --python 3.10.12
source atommof/bin/activate
```

**安装依赖 / Install dependencies:**

```bash
# 安装 PyTorch（CUDA 12.6）/ Install PyTorch (CUDA 12.6)
uv pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126

# 安装其余依赖 / Install remaining dependencies
uv pip install -r requirements.txt
```

上游的 `requirements.txt` 漏了 `p_tqdm`（性质评测与 ODAC25 预处理要用），`lmdb` 也只是间接依赖；本 fork 已把两者写进 `requirements.txt`。

Upstream's `requirements.txt` misses `p_tqdm` (needed by property evaluation and ODAC25 preprocessing), and `lmdb` is only a transitive dependency; this fork adds both to `requirements.txt`.

<details>
<summary><b>Blackwell 及更新的 GPU（CUDA 12.8+）/ Blackwell and newer GPU support (CUDA 12.8+)</b></summary>

把 PyTorch 安装一步换成：

Replace the PyTorch installation step with:

```bash
uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

</details>

<details>
<summary><b>故障排查：<code>pyeqeq</code> 编译错误 / Troubleshooting: <code>pyeqeq</code> build error</b></summary>

如果 `pyeqeq` 编译失败，安装前设置 C++ 标准头文件参数：

If you encounter a compilation error with the `pyeqeq` package, set the C++ standard header flag before installing:

```bash
CXXFLAGS="-include cstdint" uv pip install -r requirements.txt
```

</details>

## 数据预处理 Preprocessing data

准备数据集有两种方式：

There are two options for preparing the dataset:

1. 使用我们预处理好的数据集。/ Use our preprocessed dataset.
2. 自行预处理：先下载原始数据（上游这里是占位链接，本 fork 换成了预处理步骤中给出的来源：BWDB 来自 [MOFDiff Zenodo](https://zenodo.org/records/10806179)，ODAC25 来自 [Hugging Face](https://huggingface.co/facebook/ODAC25)），再运行我们的脚本。/ Preprocess it yourself: download the raw data first (upstream has a placeholder link here; this fork substitutes the sources named in the preprocessing steps: BWDB from [MOFDiff Zenodo](https://zenodo.org/records/10806179), ODAC25 from [Hugging Face](https://huggingface.co/facebook/ODAC25)), then run our scripts.

### 方式 1：使用预处理数据 Option 1: use preprocessed data

从 [Hugging Face（`nayoung10/AtomMOF-data`）](https://huggingface.co/datasets/nayoung10/AtomMOF-data) 下载到 `data/` 目录：

Download the preprocessed dataset from [Hugging Face (`nayoung10/AtomMOF-data`)](https://huggingface.co/datasets/nayoung10/AtomMOF-data) into the `data/` directory:

```bash
mkdir -p data
hf download nayoung10/AtomMOF-data \
  --repo-type dataset \
  --include "bwdb/**" \
  --include "odac25/**" \
  --local-dir data
```

下载后目录结构应如下：

After download, the directory structure should look as follows:

```
data/
├── bwdb/
│   ├── metal/
│   │   └── metal_lib_csp.pkl
│   ├── bwdb_test_metadata.pkl
│   ├── bwdb_test.lmdb
│   ├── bwdb_train_metadata.pkl
│   ├── bwdb_train.lmdb
│   ├── bwdb_val_metadata.pkl
│   └── bwdb_val.lmdb
└── odac25/
    ├── metal/
    │   └── metal_dict_train.pkl
    ├── odac25_test_metadata.pkl
    ├── odac25_test.lmdb
    ├── odac25_train_metadata.pkl
    ├── odac25_train.lmdb
    ├── odac25_val_metadata.pkl
    ├── odac25_val.lmdb
    └── test_system_indices.pkl
```

### 方式 2：自行预处理 Option 2: preprocess data yourself

<details>
<summary><b>展开原始数据预处理步骤（BWDB 与 ODAC25）/ Expand raw-data preprocessing steps (BWDB and ODAC25)</b></summary>

预处理脚本位于 `src/preprocess/`。两个数据集的总体流程相同：把 MOF 分解为构件、建立金属库、提取特征、生成最终 LMDB 文件。但由于原始数据格式不同，脚本也不同。例如 BWDB 原始数据已经用 MOFid 分解过，而 ODAC25 原始数据已经划分好，并用 MOFChecker 过滤过有效性。

Preprocessing scripts are located in `src/preprocess/`. The overall pipeline is the same for both datasets (decompose MOFs into building blocks, build a metal library, extract features and produce the final LMDB files), but the scripts differ because the raw source datasets are formatted differently. For example, the BWDB raw dataset is already decomposed with MOFid, whereas the ODAC25 raw dataset is already split and has been filtered with MOFChecker for validity.

> **用于自己的数据集：** 建议以 ODAC25 的预处理为参考，因为它包含 MOFid 提取步骤，更有帮助。
>
> **Adapting to your own dataset:** If you want to apply this pipeline to a custom dataset, we recommend following the ODAC25 preprocessing as a reference, since it covers the MOFid extraction and could be more helpful.

#### BWDB

1. 从 [MOFDiff Zenodo](https://zenodo.org/records/10806179) 下载并解压原始 BWDB 数据（`bw_db.tar.gz`）。/ Download and extract the raw BWDB dataset (`bw_db.tar.gz`) from [MOFDiff Zenodo](https://zenodo.org/records/10806179).

2. **过滤并划分** train/val/test（按 MOF 大小过滤）/ **Filter and split** into train/val/test sets (filters MOFs by size):

```bash
python -m src.preprocess.bwdb.filter_and_split
```

3. **检查 MOF 有效性**（用 `MOFChecker` 过滤无效 MOF）/ **Check MOF validity** (filters out invalid MOFs using `MOFChecker`):

```bash
python -m src.preprocess.bwdb.valid_mofs
```

4. **提取特征 / Extract features:**

```bash
python -m src.preprocess.bwdb.extract_feats
```

5. **建立金属库**并生成最终 LMDB / **Build metal library** and produce the final LMDB files:

```bash
python -m src.preprocess.bwdb.metal_library
```

6. **把原始数据转换为 `Structure` 格式 / Convert raw data to `Structure` format:**

```bash
python -m src.preprocess.bwdb.convert_data_to_structure \
  --lmdb_path <path/to/raw_lmdb> \
  --num_cpus <num_cpus>
```

第 2–5 步使用 [Hydra](https://hydra.cc/)，从 `configs/preprocess.yaml` 读取设置，可在命令行覆盖（如 `preprocess.filter_and_split.num_cpus=32`）。

Steps 2–5 use [Hydra](https://hydra.cc/) and read settings from `configs/preprocess.yaml`. You can override parameters from the command line (e.g., `preprocess.filter_and_split.num_cpus=32`).

#### ODAC25

1. 从 [ODAC25 Hugging Face](https://huggingface.co/facebook/ODAC25) 下载并解压 `odac25_filtered_train.tar.gz` 与 `odac25_filtered_val.tar.gz`。/ Download and extract `odac25_filtered_train.tar.gz` and `odac25_filtered_val.tar.gz` from [ODAC25 Hugging Face](https://huggingface.co/facebook/ODAC25).

2. **从每条轨迹提取最后一帧 / Extract final frames** from each trajectory:

```bash
python -m src.preprocess.odac25.extract_final_frames -i data/odac25/train/mof_plus_adsorbate
python -m src.preprocess.odac25.extract_final_frames -i data/odac25/val/mof_plus_adsorbate
```

3. **提取 MOFid**（需要 [`MOFid`](https://github.com/snurr-group/mofid)）/ **Extract MOFid** (requires [`MOFid`](https://github.com/snurr-group/mofid)):

```bash
python -m src.preprocess.odac25.extract_mofid --dataset_dir data/odac25/train/mof_plus_adsorbate
python -m src.preprocess.odac25.extract_mofid --dataset_dir data/odac25/val/mof_plus_adsorbate
```

4. **提取构件 / Extract building blocks:**

```bash
python -m src.preprocess.odac25.extract_blocks --dataset_dir data/odac25/train/mof_plus_adsorbate --num_workers <num_workers>
python -m src.preprocess.odac25.extract_blocks --dataset_dir data/odac25/val/mof_plus_adsorbate --num_workers <num_workers>
```

5. **构建金属库 / Construct metal library:**

```bash
python -m src.preprocess.odac25.metal_library --block_lmdb_dir data/odac25/train/mof_plus_adsorbate/blocks --num_workers <num_workers>
python -m src.preprocess.odac25.metal_library --block_lmdb_dir data/odac25/val/mof_plus_adsorbate/blocks --num_workers <num_workers>
```

6. **重建 MOF（提取特征）/ Reconstruct MOF** (extract features):

```bash
python -m src.preprocess.odac25.extract_feats --dataset_dir data/odac25/train/mof_plus_adsorbate --num_workers <num_workers>
python -m src.preprocess.odac25.extract_feats --dataset_dir data/odac25/val/mof_plus_adsorbate --num_workers <num_workers>
```

7. **划分 train/val / Create train/val split:**

```bash
python -m src.preprocess.odac25.split_dataset_random --dataset_dir data/odac25 --val_split 0.02
```

如果有指定的验证集键，也可以：

Alternatively, if you have specific keys for the validation split:

```bash
python -m src.preprocess.odac25.split_dataset --dataset_dir data/odac25 --val_keys_path <path/to/val_keys>
```

8. **为测试集替换节点**（换成模板金属结构）/ **Replace nodes for test set** (substitute template metal structures):

```bash
python -m src.preprocess.odac25.replace_nodes
```

</details>

## 下载权重 Download checkpoints

从 [Hugging Face（`nayoung10/AtomMOF-ckpt`）](https://huggingface.co/nayoung10/AtomMOF-ckpt) 下载发布的模型权重。

Download released model checkpoints from [Hugging Face (`nayoung10/AtomMOF-ckpt`)](https://huggingface.co/nayoung10/AtomMOF-ckpt).

发布的权重目录结构：

Published checkpoint layout:

```text
├── bwdb/
│   ├── small.ckpt
│   ├── medium.ckpt
│   └── large.ckpt
└── odac25/
    └── large.ckpt
```

下载全部权重：

Download all checkpoints:

```bash
mkdir -p logs
hf download nayoung10/AtomMOF-ckpt \
  --repo-type model \
  --include "bwdb/*.ckpt" \
  --include "odac25/*.ckpt" \
  --local-dir logs
```

下载单个权重（例：BWDB medium）：

Download a single checkpoint (example: BWDB medium):

```bash
hf download nayoung10/AtomMOF-ckpt \
  --repo-type model \
  --include "bwdb/medium.ckpt" \
  --local-dir logs
```

Python 示例：

Python example:

```python
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="nayoung10/AtomMOF-ckpt",
    filename="bwdb/medium.ckpt",
    repo_type="model",
)
print(ckpt_path)
```

## 训练 Training

课程训练请用 `scripts/bwdb_train.sh` 或 `scripts/odac25_train.sh`。需要按模型规模设置模型维度（`TOKEN_S`、`TOKEN_Z`、`TOKEN_HEAD`）和批上限 `MAX_ATOMS_SQUARE`（$`=N_{\max}^2`$）。下表数值针对 **8× B200（约 180 GB）** 与 **8× NVIDIA RTX Pro 6000 Blackwell Max-Q（96 GB）** 调好。上游脚本写死了 `/home/jovyan/...` 路径；本 fork 的脚本可在任意目录运行，检查点默认写到仓库内 `logs/`，所有设置都可用环境变量覆盖，例如 `GPUS=4 TOKEN_S=1024 TOKEN_Z=512 TOKEN_HEAD=16 bash scripts/bwdb_train.sh`，`START_STAGE=2` 表示从第 2 阶段开始。

To run curriculum training, use `scripts/bwdb_train.sh` or `scripts/odac25_train.sh`. You must set the model dimensions (`TOKEN_S`, `TOKEN_Z`, `TOKEN_HEAD`) and the batch limit `MAX_ATOMS_SQUARE` ($`=N_{\max}^2`$) based on the model size. The values below are tuned for **8× B200 (~180 GB)** and **8× NVIDIA RTX Pro 6000 Blackwell Max-Q (96 GB)** GPUs. Upstream's scripts hard-code `/home/jovyan/...` paths; this fork's scripts run from any directory, write checkpoints to the repo's `logs/` by default, and take every setting from the environment, e.g. `GPUS=4 TOKEN_S=1024 TOKEN_Z=512 TOKEN_HEAD=16 bash scripts/bwdb_train.sh`; `START_STAGE=2` starts from stage 2.

| 参数 Parameter | AtomMOF-S（小 / Small） | AtomMOF-M（中 / Medium） | AtomMOF-L（大 / Large） |
| --- | ---: | ---: | ---: |
| `TOKEN_S` | 256 | 512 | 1024 |
| `TOKEN_Z` | 128 | 256 | 512 |
| `TOKEN_HEAD` | 8 | 8 | 16 |
| `MAX_ATOMS_SQUARE`（阶段 1：预训练 / Stage 1: pretraining） | 3,000,000 | 1,000,000 | 1,000,000 |
| `MAX_ATOMS_SQUARE`（阶段 2：微调 1 / Stage 2: fine-tuning 1） | 3,000,000 | 1,000,000 | 1,000,000 |
| `MAX_ATOMS_SQUARE`（阶段 3：微调 2 / Stage 3: fine-tuning 2） | 2,500,000 | 800,000 | 800,000 |
| **所用 GPU / GPU setup used** | 8× B200 (~180 GB) | 8× RTX Pro 6000 Blackwell Max-Q (96 GB) | 8× B200 (~180 GB) |

**说明 / Notes:**

- `MAX_ATOMS_SQUARE` 通过 $`N_{\max}^2`$ 控制动态批上限。OOM 时调小，显存有余时调大。\
  `MAX_ATOMS_SQUARE` controls the dynamic batch cap via $`N_{\max}^2`$. Decrease it if you hit OOM; increase it if you have memory headroom.
- **B200 上的 AtomMOF-M：** 更高的 `MAX_ATOMS_SQUARE`（阶段 1、2、3 依次为 **2,000,000、2,000,000、1,800,000**）可能可行。*目前只在阶段 1 测试过。*\
  **AtomMOF-M on B200:** a higher `MAX_ATOMS_SQUARE` of **(2,000,000; 2,000,000; 1,800,000)** for **(Stage 1; Stage 2; Stage 3)** may work. *So far, this has only been tested for Stage 1.*
- `bwdb_train.sh` 第 3 阶段为 100 epoch，论文附录 C 表 8 写的是 500（`odac25_train.sh` 为 500）。\
  `bwdb_train.sh` uses 100 epochs for stage 3; the paper's Appendix C, Table 8 says 500 (`odac25_train.sh` uses 500).
- 上游 `odac25_train.sh` 末尾第 1、2 阶段的 `run_stage` 被注释掉了，只会跑第 3 阶段；本 fork 默认跑完整的三个阶段。\
  Upstream's `odac25_train.sh` has the `run_stage` lines for stages 1 and 2 commented out, so only stage 3 runs; this fork runs all three stages by default.

如果想设计自己的课程表，或分阶段单独运行，底层命令如下：

If you'd like to design your own curriculum learning schedule or run each stage separately, the underlying commands are provided below:

<details>
<summary><b>单独的预训练与微调命令 / Standalone pretraining and fine-tuning commands</b></summary>

### 预训练 Pretraining

```bash
python src/train.py \
  data=<data_name> \
  trainer.devices=<num_gpus> \
  task_name=<task_name> \
  logger=wandb \
  +trainer.num_sanity_val_steps=0 \
  data.max_num_atoms=<max_atoms> \
  data.dynamic.max_num_atoms_square=<max_atoms_square> \
  model.training_args.lr_scheduler=af3
```

### 微调 Fine-tuning

```bash
python src/train.py \
  data=<data_name> \
  trainer.devices=<num_gpus> \
  task_name=<task_name> \
  logger=wandb \
  +trainer.num_sanity_val_steps=0 \
  pretrained_ckpt_path=<ckpt_path> \
  data.max_num_atoms=<max_atoms> \
  data.dynamic.max_num_atoms_square=<max_atoms_square> \
  model.training_args.lr_scheduler=af3
```

</details>

## 生成预测 Generating predictions

生成样本并整理预测。两个数据集共用这一流程：

Generate samples and collate predictions. This pipeline is shared across both datasets:

```bash
# 生成样本 / Generate samples
python src/predict.py \
  data=<data_name> \
  ckpt_path=<path/to/ckpt.pt> \
  trainer.devices=<num_devices> \
  predict_args.num_samples=<num_samples> \
  predict_args.sampling_steps=<num_sampling_steps> \
  data.predict_split=<data_split> \
  data.max_num_atoms=<max_num_atoms>

# 整理预测 / Collate predictions
python src/evaluation/collate_predictions.py --pred_dir <path/to/pred_dir>
```

## 评测 Evaluation

### BWDB

#### 匹配率与 RMSD Match rate and RMSD

```bash
python -m src.evaluation.rmsd \
  --pred_dir <path/to/pred_dir> \
  --data bwdb \
  --num_cpus <num_cpus> \
  --stol <stol> \
  --ltol <ltol> \
  --angle_tol <angle_tol>
```

**参数 / Arguments:**

- `--pred_dir`：包含 `collated_predictions.pt`（`collate_predictions.py` 的输出）的预测目录。\
  `--pred_dir`: Path to the prediction directory containing `collated_predictions.pt` (output of `collate_predictions.py`).
- `--data`：预测所属的数据集（`bwdb` 或 `odac25`），决定存储坐标所用的晶胞取向。下面每个评测脚本都必需；输出文件名包含它（如 `rmsd_results_bwdb_stol-0.5_ltol-0.3_angle-10.csv`）。\
  `--data`: Dataset the predictions come from (`bwdb` or `odac25`); sets the unit-cell orientation of the stored coordinates. Required by every evaluation script below; output files are named with it (e.g., `rmsd_results_bwdb_stol-0.5_ltol-0.3_angle-10.csv`).
- `--num_cpus`：并行 CPU 数（默认 1）。/ Number of CPUs for parallel computation (default: 1).
- `--stol`：结构匹配的位点容差（默认 0.5）。/ Site tolerance for structure matching (default: 0.5).
- `--ltol`：长度容差（默认 0.3）。/ Length tolerance for structure matching (default: 0.3).
- `--angle_tol`：角度容差，单位度（默认 10）。/ Angle tolerance in degrees for structure matching (default: 10).
- `--keep_adsorbate`（本 fork；上游叫 `--keep_solvent`，仍可用）：默认会去掉吸附质原子（`block_type == 3`，即 ADSORBATE），加上此参数则保留。\
  `--keep_adsorbate` (this fork; upstream's `--keep_solvent` still works): adsorbate atoms (`block_type == 3`, ADSORBATE) are dropped by default; pass this flag to keep them.

#### 性质评测 Property evaluation

性质评测需要 [`zeo++`](https://www.zeoplusplus.org/download.html)。安装后把 `ZEO_PATH` 环境变量设为 `network` 可执行文件：

Property evaluation requires [`zeo++`](https://www.zeoplusplus.org/download.html). After installing, set the `ZEO_PATH` environment variable to the `network` binary:

```bash
export ZEO_PATH=<path/to/zeo++/network>
python -m src.evaluation.property \
  --pred_dir <path/to/pred_dir> \
  --data bwdb \
  --num_cpus <num_cpus>
```

#### Feynman-Kac Steering

FK steering 需要预训练 MLIP 权重。从 [Hugging Face（facebook/ODAC25）](https://huggingface.co/facebook/ODAC25) 下载 `esen_sm_odac25_full.pt` 放到 `logs/` 目录。想换用其他 MLIP，请看 `src/models/energy/mlip.py`。

Feynman-Kac steering requires a pretrained MLIP checkpoint. Download `esen_sm_odac25_full.pt` from [Hugging Face (facebook/ODAC25)](https://huggingface.co/facebook/ODAC25) and place it in the `logs/` directory. To use a different MLIP, see `src/models/energy/mlip.py`.

用 steering 生成结构时，打开 steering 参数运行预测脚本。**已修正**：上游命令在续行中间夹了一行 `# Steering arguments` 注释，会截断后面的所有参数，steering 实际不会生效。下面把注释移到了命令之前：

To generate structures with Feynman-Kac steering, run the prediction script with steering arguments enabled. **Corrected here:** upstream's command has a `# Steering arguments` comment inside the line continuation, which cuts off every later argument, so steering never takes effect. The comment has been moved above the command:

```bash
# 最后 6 个参数为 steering 设置（论文所用设置；predict.yaml 默认 fk_steering=false、8 个粒子）
# The last six arguments are the steering settings (the paper's; predict.yaml defaults to fk_steering=false and 8 particles)
python src/predict.py \
  data=bwdb \
  ckpt_path=<path/to/ckpt.pt> \
  trainer.devices=<num_devices> \
  predict_args.num_samples=1 \
  predict_args.sampling_steps=200 \
  data.predict_split=test \
  predict_args.use_sde_coords=true \
  predict_args.steering_args.fk_steering=true \
  predict_args.steering_args.num_particles=16 \
  predict_args.steering_args.fk_lambda=2.0 \
  predict_args.steering_args.fk_resampling_interval=5 \
  predict_args.steering_args.fk_start_time=0.80 \
  predict_args.steering_args.potential_mode=immediate
```

本 fork 的两个可选参数：`predict_args.steering_args.mlip_ckpt_path=<path>` 指定 MLIP 权重（也可设 `$ATOMMOF_MLIP_CKPT`）；`predict_args.correct_sde_score=true` 把 SDE 得分除以先验方差（见勘误 E12，默认关以复现论文）。步数太少导致 FK 不会重采样时会给出警告。

Two optional settings in this fork: `predict_args.steering_args.mlip_ckpt_path=<path>` points to the MLIP checkpoint (or set `$ATOMMOF_MLIP_CKPT`); `predict_args.correct_sde_score=true` divides the SDE score by the prior variance (see erratum E12; off by default to reproduce the paper). A warning is printed when there are too few steps for FK to resample.

**注意：** 根据显存调整 `data.dynamic.max_num_atoms_square`（例如 medium 用 `5e5`，large 用 `2e5`）。

**Note:** Adjust `data.dynamic.max_num_atoms_square` based on GPU memory (e.g., `5e5` for medium, `2e5` for large models).

生成 steering 结构后，用以下指标评测：

After generating steered structures, evaluate them with the following metrics:

##### 有效性（MOFChecker）Validity (with `MOFChecker`)

MOF 通过 `MOFChecker` 的全部检查才算有效，包括：存在关键元素（如 C/H 与金属）、无原子重叠、配位环境化学合理、孔隙足够、无孤立分子。结果写入预测目录下的 `validity_results_<data>.csv`。需要 `zeo++` 在 `PATH` 上。

An MOF is considered valid if it passes all `MOFChecker` checks, including the presence of key elements (e.g., C/H and a metal), no atomic overlaps, chemically reasonable coordination environments, sufficient porosity, and no isolated molecules. Generates `validity_results_<data>.csv` in the prediction directory. Requires `zeo++` on your `PATH`.

```bash
export PATH="<path/to/zeo++>:$PATH"
python -m src.evaluation.validity --pred_dir <path/to/pred_dir> --data bwdb --num_cpus <num_cpus>
```

##### 结构有效性 Structure validity

预测晶体结构有效的条件是：(i) 所有原子对距离至少 0.5 Å，(ii) 晶胞体积至少 0.1 Å³。结果写入预测目录下的 `structure_validity_results_<data>.csv`。

A predicted crystal structure is considered valid if (i) all pairwise interatomic distances are at least 0.5 Å, and (ii) the unit-cell volume is at least 0.1 Å³. Generates `structure_validity_results_<data>.csv` in the prediction directory.

```bash
python -m src.evaluation.structure_validity --pred_dir <path/to/pred_dir> --data bwdb --num_cpus <num_cpus>
```

##### 能量评测 Energy evaluation

计算预测结构与真实结构的 MLIP 能量，可据此算出形成能误差（eV/atom）。结果写入 `<pred_dir>/mlip_energy_<model_name>_<data>/energy_results.csv`。

Computes the MLIP energy levels for both predicted and ground-truth structures, which can then be used to compute the formation energy error (eV/atom). Generates `energy_results.csv` in `<pred_dir>/mlip_energy_<model_name>_<data>/`.

```bash
python -m src.evaluation.mlip_energy \
  --pred_dir <path/to/pred_dir> \
  --data bwdb \
  --mlip_model esen \
  --mlip_ckpt_dir <path/to/mlip_ckpt_dir>
```

### ODAC25

#### 覆盖率 Coverage

按体系计算预测与真实结构之间的 RMSD。论文报告的主要指标是**覆盖召回率**（`cov_recall`）。

Computes per-system RMSD between predicted and ground-truth structures. The primary metric reported in the paper is **coverage recall** (`cov_recall`).

```bash
python -m src.evaluation.odac25.system_rmsd \
  --system_index_path data/odac25/test_system_indices.pkl \
  --model_pred_path <path/to/collated_predictions.pt> \
  --num_cpus <num_cpus>
```

## 引用 Citation

如果这项工作对你有帮助，请考虑引用：

If you find our work useful, please consider citing the following:

```bibtex
@article{kim2026atommof,
  title={AtomMOF: All-Atom Flow Matching for MOF-Adsorbate Structure Prediction},
  author={Kim, Nayoung and Kim, Honghui and Yu, Sihyun and Kim, Minkyu and Kim, Seongsu and Ahn, Sungsoo},
  journal={arXiv preprint arXiv:2602.07351},
  year={2026}
}
```
