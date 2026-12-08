# AtomMOF 架构与代码精读 / Architecture and careful read

> 本文对照论文 *AtomMOF: All-Atom Flow Matching for MOF-Adsorbate Structure Prediction*（[arXiv:2602.07351 v3](https://arxiv.org/abs/2602.07351)，NeurIPS 2026）逐行阅读本仓库代码（上游提交 `6062a73`，v1.1.0）。凡论文与代码不一致之处，以代码实际行为为准，并在 [第 7 节](#7-细读发现与勘误-careful-read-findings-and-errata) 标注。
>
> This document reads the code of this repository (upstream commit `6062a73`, v1.1.0) line by line against the paper *AtomMOF: All-Atom Flow Matching for MOF-Adsorbate Structure Prediction* ([arXiv:2602.07351 v3](https://arxiv.org/abs/2602.07351), NeurIPS 2026). Wherever the paper and the code disagree, the code's actual behaviour is described and the difference is flagged in [Section 7](#7-细读发现与勘误-careful-read-findings-and-errata).

## 目录 / Contents

1. [论文一页 Paper on one page](#1-论文一页-paper-on-one-page)
2. [论文到代码映射 Paper-to-code map](#2-论文到代码映射-paper-to-code-map)
3. [仓库结构 Repository layout](#3-仓库结构-repository-layout)
4. [一次完整迭代 One iteration end to end](#4-一次完整迭代-one-iteration-end-to-end)
5. [论文损失与代码损失 Paper loss vs code loss](#5-论文损失与代码损失-paper-loss-vs-code-loss)
6. [组件逐一 Components](#6-组件逐一-components)
7. [细读发现与勘误 Careful-read findings and errata](#7-细读发现与勘误-careful-read-findings-and-errata)
8. [性能剖析与 Rust 结论 Profiling and the Rust decision](#8-性能剖析与-rust-结论-profiling-and-the-rust-decision)

---

## 1 论文一页 Paper on one page

<p align="center"><img src="../assets/overview.png" width="80%" alt="AtomMOF task overview: building blocks to MOF-adsorbate structure"/></p>

<sub>图源：上游仓库 `assets/overview.png`（即论文图 1），MIT 许可证，© 2026 Nayoung Kim 等，未改动。论文其余插图以 arXiv 非独占许可发布，不允许转载，因此本文只用文字描述它们，并配自绘示意图。<br/>Figure source: upstream `assets/overview.png` (paper Figure 1), MIT licence, © 2026 Nayoung Kim et al., unmodified. The paper's other figures are under the arXiv non-exclusive licence, which does not permit reuse, so they are described in words here, with diagrams drawn for this document.</sub>

**任务。** 只给定构件的分子图 $`\mathcal{B}`$（有机配体、金属节点，可选吸附质如 CO₂、H₂O、N₂），一次性预测整个晶胞 $`\mathcal{S}=(\mathbf{A},\mathbf{X},\boldsymbol{\ell})`$。原子种类 $`\mathbf A`$ 由构件给定，模型生成的是每个原子的笛卡尔坐标 $`\mathbf X`$ 和六个晶格参数 $`\boldsymbol\ell`$。与 MOFFlow / MOF-BFN 等“刚体构件 + 旋转平移”的方法不同，AtomMOF 直接在**全原子、无约束**的坐标空间里生成，键长、键角、配位几何都可以随化学环境变化；框架与吸附质联合生成。

**Task.** Given only the molecular graphs $`\mathcal{B}`$ of the building blocks (organic linkers, metal nodes and, optionally, adsorbates such as CO₂, H₂O or N₂), predict the whole unit cell $`\mathcal{S}=(\mathbf{A},\mathbf{X},\boldsymbol{\ell})`$ in one go. The atom types $`\mathbf A`$ are fixed by the building blocks; the model generates every atom's Cartesian coordinates $`\mathbf X`$ and the six lattice parameters $`\boldsymbol\ell`$. Unlike MOFFlow or MOF-BFN, which move rigid building blocks by rotations and translations, AtomMOF generates in an **unconstrained all-atom** coordinate space, so bond lengths, bond angles and coordination geometry can adapt to their chemical environment. Framework and adsorbates are generated jointly.

**三个要点 / Three ideas**

1. **变分流匹配（VFM）**：网络直接预测干净结构 $`\hat{\mathbf{X}}_1,\hat{\boldsymbol\ell}_1`$，Laplace 后验使训练目标退化为 L1 重建损失；采样时由预测换算出速度场再做 Euler 积分（默认 10 步）。\
   **Variational flow matching (VFM):** the network predicts the clean structure $`\hat{\mathbf{X}}_1,\hat{\boldsymbol\ell}_1`$ directly. A Laplace posterior turns the objective into an L1 reconstruction loss. At sampling time the prediction is turned into a velocity and integrated with Euler steps (10 by default).
2. **带构件对偏置的 DiT**：受 AlphaFold 3 启发，用“同一构件内”的局部几何、键型构造成对表示，作为注意力 logits 的加性偏置。编码器 3 层 → 主干 24 层 → 解码器 3 层。\
   **A DiT with a building-block pair bias:** inspired by AlphaFold 3, a pairwise representation built from local geometry and bond types *within each building block* is added to the attention logits. Encoder 3 layers → trunk 24 layers → decoder 3 layers.
3. **MLIP 引导的 Feynman–Kac（FK）steering**：推理时把 ODE 改写为 SDE，维护 $`K`$ 个粒子，用机器学习势能（默认 eSEN-ODAC25）给中间预测打分并重采样，无需重新训练即可提升有效性、降低形成能误差。\
   **MLIP-guided Feynman–Kac (FK) steering:** at inference the ODE is rewritten as an SDE, $`K`$ particles are kept, and a machine-learned interatomic potential (eSEN-ODAC25 by default) scores intermediate predictions for resampling. Validity improves and formation-energy error drops without retraining.

**论文插图逐一说明 / Each paper figure, explained**（图号对应 [arXiv HTML v3](https://arxiv.org/html/2602.07351v3) / numbers follow the arXiv HTML v3）

| 图 Fig. | 内容（中文） | Content (EN) |
|---|---|---|
| 1 | 任务示意，即上图：构件 → MOF-吸附质晶胞。 | The task, shown above: building blocks → MOF-adsorbate unit cell. |
| 2 | BW 测试集 2×2×2 超胞可视化：MOFFlow-2 在金属节点附近有原子碰撞，AtomMOF-M 更接近参考结构。 | 2×2×2 supercells from the BW test set: MOFFlow-2 shows clashes near metal nodes; AtomMOF-M is closer to the reference. |
| 3 | 参数规模缩放：38.4M→129M→491M，匹配率上升、RMSD 下降，Pearson 约 ±0.9，优于 MOFFlow-2 的缩放。 | Parameter scaling 38.4M→129M→491M: match rate rises and RMSD falls, Pearson about ±0.9, scaling better than MOFFlow-2. |
| 4 | 推理效率：匹配率对 ODE 步数和墙钟时间作图；约 3 步即超过 MOFFlow-2 的峰值，10 步基本饱和。 | Inference efficiency: match rate against ODE steps and wall-clock time; it passes MOFFlow-2's peak in about 3 steps and saturates by 10. |
| 5 | S/M/L 三种模型的定性对比：模型越大，拓扑越正确、碰撞越少。 | Qualitative S/M/L comparison: larger models recover the topology better and clash less. |
| 6 | FK steering 敏感性：粒子数、$`\lambda`$、重采样间隔、起始时间、势函数类型；越晚开始 steering 越好。 | FK sensitivity: particle count, $`\lambda`$, resampling interval, start time and potential type; starting later works best. |
| 7 | ODAC25 覆盖率对墙钟时间（对数轴）：AtomMOF 不到 1 s 达到 23.11%，GCMC 约 $`10^4`$ s 才到 21.06%。 | ODAC25 coverage against wall-clock time (log axis): AtomMOF reaches 23.11% in under 1 s; GCMC needs about $`10^4`$ s for 21.06%. |
| 8 | 每个体系最低吸附能直方图（1 / 10 个样本），分布与参考集吻合。 | Histogram of per-system minimum adsorption energy (1 / 10 samples); it matches the reference distribution. |
| 9 | H₂O、CO₂、N₂ 吸附构型示例，吸附质以青色高亮。 | Example H₂O, CO₂ and N₂ configurations, adsorbates in teal. |
| 10 | 网络总览（附录 A）：编码器 → 主干 → 解码器；本文 [第 6 节](#6-组件逐一-components) 的 Mermaid 图按代码重画。 | Network overview (Appendix A): encoder → trunk → decoder; the Mermaid diagram in [Section 6](#6-组件逐一-components) redraws it from the code. |

**关键数字 / Headline numbers**（论文表 1、3，BW，1 个样本，$`\mathrm{stol}=0.3`$ / paper Tables 1 and 3, BW, 1 sample, $`\mathrm{stol}=0.3`$）

| 模型 Model | 参数 Params | MR (%) ↑ | RMSD ↓ |
|---|---:|---:|---:|
| MOFFlow-2 | 146M | 8.20 | 0.1894 |
| AtomMOF-M | 129M | 14.33 | 0.1308 |
| AtomMOF-L | 491M | 15.22 | 0.1244 |

FK steering（AtomMOF，BW）：MOFChecker 有效率 34.16% → 37.87–43.98%，结构有效率 81.70% → 91.70–95.80%，形成能误差 0.126 → 0.017–0.047 eV/atom（随 MLIP 而变）。

FK steering (AtomMOF, BW): MOFChecker validity 34.16% → 37.87–43.98%, structural validity 81.70% → 91.70–95.80%, formation-energy error 0.126 → 0.017–0.047 eV/atom, depending on the MLIP.

---

## 2 论文到代码映射 Paper-to-code map

| 论文 Paper | 内容 Content | 代码 Code |
|---|---|---|
| §3.1 | 晶体表示 $`\mathcal{S}=(\mathbf{A},\mathbf{X},\boldsymbol\ell)`$ / crystal representation | `src/data/types.py` (`Structure`, `Block`), `src/data/feature/featurizer.py` (`Featurizer.process`) |
| §3.1 | 构件分子图 $`\mathcal{B}`$ / building-block graphs | `src/preprocess/{bwdb,odac25}/`, `src/data/generator/{node,linker}.py` |
| §3.2, Eq. (1) | 线性插值路径 / linear interpolation path | `src/models/simple/flow.py` · `AtomFlowMatching.forward` |
| §3.2, Eq. (2) | L1 重建损失 / L1 reconstruction loss | `AtomFlowMatching.compute_loss`; weights in `configs/model/simple.yaml`; sum in `src/models/simplemof_module.py` · `_compute_and_log_loss` |
| §3.2 | 先验 / prior | `src/data/prior/prior_sampler.py`; values in `configs/data/prior_sampler/base.yaml` |
| §3.2 | ODE 速度 $`(\hat{\mathbf z}_1-\mathbf z_t)/(1-t)`$ / ODE velocity | `AtomFlowMatching.sample` (Euler loop) |
| §3.3, Alg. 1–2 | 编码器 / encoder | `src/models/simple/layers.py` · `AtomAttentionEncoder` |
| §3.3, Alg. 3 | 主干 / trunk | `layers.py` · `TokenTransformer`; projections in `flow.py` · `FlowModule.forward` |
| §3.3, Alg. 4 | 解码器 / decoder | `layers.py` · `AtomAttentionDecoder` |
| Alg. 5 | DiT 块 adaLN-Zero / DiT block | `src/models/simple/transformers.py` · `DiTBlock`, `DiT`, `TimestepEmbedder` |
| Alg. 6 | 带对偏置的注意力 / attention with pair bias | `src/models/simple/attention.py` · `AttentionPairBias` |
| §3.4, Eq. (3) | 指数倾斜目标分布 / tilted target | `flow.py` · `sample` (FK block, `F.softmax(log_G * fk_lambda)`) |
| §3.4, Eq. (4) | ODE → SDE | `flow.py` · `sample` (`use_sde_coords`), `get_score_from_velocity` |
| App. B, Table 5 | 四种势函数 / four potentials | `flow.py` · `potential_mode` in `immediate` / `difference` / `max` / `sum` |
| App. B | MLIP 能量 / MLIP energy | `src/models/energy/mlip.py` · `MLIPEnergy` |
| §5.2 | 重叠惩罚 $`E_{\text{overlap}}`$ / overlap penalty | `src/models/energy/atomic_overlap.py` · `AtomicOverlapEnergy`, `src/models/loss/mic_dist.py` |
| App. C | 课程学习、动态批 / curriculum, dynamic batches | `scripts/{bwdb,odac25}_train.sh`, `src/data/sampler/dynamic.py` |
| App. C | AdamW + 预热 / AdamW + warm-up | `simplemof_module.py` · `configure_optimizers`, `src/models/optim/scheduler.py` |
| §4.2 | MR、RMSD | `src/evaluation/rmsd.py`; validation-time version `src/models/loss/validation.py` |
| §4.3 | Zeo++ 性质 / Zeo++ properties | `src/evaluation/property.py`, `src/utils/zeopp_utils.py` |
| §4.5, App. E | MOFChecker、结构有效性、$`\Delta E_f`$ / validity metrics | `src/evaluation/validity.py`, `structure_validity.py`, `mlip_energy.py` |
| §5.1 | 覆盖率 COV / coverage | `src/evaluation/odac25/system_rmsd.py` (`cov_recall`) |
| §5.2 | 吸附能成功率 / adsorption-energy success rate | **不在仓库中 / not in the repository** |
| v1.1.0 | 晶胞取向 / cell orientation | `src/evaluation/cell.py` · `cell_matrix` |

---

## 3 仓库结构 Repository layout

```text
AtomMOF/
├── configs/                 Hydra 配置 / Hydra configs
│   ├── train.yaml, predict.yaml, preprocess.yaml
│   ├── model/simple.yaml    网络规模、损失权重、优化器 / model size, loss weights, optimiser
│   ├── data/{bwdb,odac25}.yaml, data/prior_sampler/base.yaml
│   └── trainer/, callbacks/, logger/, …   (lightning-hydra-template)
├── scripts/{bwdb,odac25}_train.sh   三阶段课程训练 / three-stage curriculum
├── src/
│   ├── train.py, predict.py           入口 / entry points
│   ├── data/                          LMDB 数据集、特征化、先验、动态批 / dataset, featuriser, prior, batching
│   ├── models/
│   │   ├── simplemof_module.py        LightningModule
│   │   ├── simple/{flow,layers,transformers,attention}.py   流匹配 + 网络 / flow + network
│   │   ├── energy/{mlip,atomic_overlap}.py                  FK 势能 / FK energies
│   │   ├── loss/{mic_dist,validation,utils}.py
│   │   └── optim/{ema,scheduler}.py
│   ├── evaluation/                    评测脚本 / evaluation scripts
│   ├── preprocess/{bwdb,odac25}/      原始数据 → LMDB / raw data → LMDB
│   └── callbacks/, utils/
└── assets/overview.png
```

---

## 4 一次完整迭代 One iteration end to end

### 4.1 训练 / Training

```mermaid
flowchart TD
    A[LMDB 中的 Structure<br/>Structure in LMDB] --> B[Featurizer.process<br/>每个构件局部坐标随机旋转<br/>per-block local coords randomly rotated]
    B --> C[居中真实坐标，采样先验<br/>center true coords, sample prior]
    C --> D[DynamicBatchSampler<br/>按 N² 分桶 / bucket by N²]
    D --> E[collate_fn<br/>补零 + 键矩阵 / pad + bond matrices]
    E --> F["t ~ U[0,1]<br/>z_t = (1-t) z_0 + t z_1"]
    F --> G[单位换算 Å→nm, 度→弧度<br/>Å→nm, degrees→radians]
    G --> H[FlowModule<br/>编码器→主干→解码器<br/>encoder→trunk→decoder]
    H --> I[还原单位<br/>rescale back]
    I --> J[L1 损失 坐标+长度+0.01 角度<br/>L1 loss coords + lengths + 0.01 angles]
    J --> K[AdamW 步 / AdamW step]
```

逐步说明：

1. `BWDBDataset.__getitem__` 从 LMDB 读一个 `Structure`，`Featurizer.process` 拼接所有构件的 RDKit 局部坐标 `ref_pos`、原子序数、形式电荷、构件编号与类型、键，并对**每个构件**的局部坐标单独随机旋转平移（`_apply_augmentations`）。
2. 真实笛卡尔坐标被居中（不做随机旋转，因为 `random_transform=False`）；`PriorSampler` 在 DataLoader worker 里采样 $`\mathbf{X}_0,\boldsymbol\ell_0`$。
3. `DynamicBatchSampler` 按 $`N^2`$ 分桶，使每批 $`\sum N^2 \le`$ `max_num_atoms_square`。
4. `AtomFlowMatching.forward` 采样 $`t\sim\mathcal U[0,1]`$，线性插值，调用网络，得到 $`\hat{\mathbf X}_1,\hat{\boldsymbol\ell}_1`$。
5. `compute_loss` 计算各项逐样本损失，`SimpleMOFModule` 加权求和。

Step by step:

1. `BWDBDataset.__getitem__` reads one `Structure` from LMDB. `Featurizer.process` concatenates every block's RDKit local coordinates `ref_pos`, atomic numbers, formal charges, block index and type, and bonds, and randomly rotates and translates **each block's** local coordinates on its own (`_apply_augmentations`).
2. The true Cartesian coordinates are centred (not randomly rotated, since `random_transform=False`). `PriorSampler` draws $`\mathbf{X}_0,\boldsymbol\ell_0`$ inside the DataLoader worker.
3. `DynamicBatchSampler` buckets by $`N^2`$ so that each batch has $`\sum N^2 \le`$ `max_num_atoms_square`.
4. `AtomFlowMatching.forward` draws $`t\sim\mathcal U[0,1]`$, interpolates, calls the network and gets $`\hat{\mathbf X}_1,\hat{\boldsymbol\ell}_1`$.
5. `compute_loss` returns per-sample loss terms; `SimpleMOFModule` sums them with weights.

### 4.2 采样 / Sampling

```mermaid
flowchart TD
    P["先验 / prior<br/>X_0 = P(3ε), ℓ_0"] --> L{"i = 0 … T-1<br/>t_i = i/T"}
    L --> N["网络预测 / predict<br/>X̂_1, ℓ̂_1"]
    N --> S{"FK 开启 且 t ≥ t_start<br/>且 i mod r = 0 ?<br/>FK on, t ≥ t_start,<br/>i mod r = 0 ?"}
    S -- 是 yes --> R["MLIP 能量 → softmax(λ log G)<br/>多项式重采样粒子<br/>MLIP energy → softmax(λ log G)<br/>multinomial resampling"]
    S -- 否 no --> V
    R --> V["v = (X̂_1 - X_t)/(1 - t)"]
    V --> U["ODE: X += v Δt<br/>SDE: X += (v + g²s/2)Δt + g√Δt·Pε<br/>ℓ += v_ℓ Δt"]
    U --> C[补零位清零，重新居中<br/>zero padding, re-centre]
    C --> L
    L -- 结束 done --> O["输出 X_1, ℓ_1<br/>FK: 选末态能量最低粒子<br/>FK: keep lowest-energy particle"]
```

---

## 5 论文损失与代码损失 Paper loss vs code loss

论文式 (2)：

Paper Eq. (2):

```math
\mathcal L(\theta)=\mathbb E_{\mathcal S_1,\mathcal S_t,t}\Big[\lambda_{\text{coord}}\lVert\hat{\mathbf X}_1-\mathbf X_1\rVert_1+\lambda_{\text{lattice}}\lVert\hat{\boldsymbol\ell}_1-\boldsymbol\ell_1\rVert_1\Big]
```

代码实际优化的（`loss_type: l1`，`use_dist_loss: false`）。记一个样本有 $`N`$ 个真实原子，坐标以 Å 计，长度以 Å 计，角度以**度**计：

What the code actually optimises (`loss_type: l1`, `use_dist_loss: false`). For one sample with $`N`$ real atoms, coordinates and lengths in Å and angles in **degrees**:

```math
\begin{aligned}
\mathcal L_{\text{coord}} &= \frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{3}\bigl\lvert\hat X_{1,ik}-X_{1,ik}\bigr\rvert,\\
\mathcal L_{\text{len}} &= \frac13\sum_{k=1}^{3}\bigl\lvert\hat d_{k}-d_{k}\bigr\rvert,\qquad
\mathcal L_{\text{ang}} = \frac13\sum_{k=1}^{3}\bigl\lvert\hat \phi_{k}-\phi_{k}\bigr\rvert,\\
\mathcal L &= \mathrm{mean}_{\text{batch}}\bigl(1.0\,\mathcal L_{\text{coord}}+1.0\,\mathcal L_{\text{len}}+0.01\,\mathcal L_{\text{ang}}\bigr).
\end{aligned}
```

差异 / Differences:

- 论文只有一个 $`\lambda_{\text{lattice}}`$；代码把长度（权重 1.0）与角度（权重 0.01，单位为度）分开加权。附录 C 表 7 给出了这三项权重，正文式 (2) 没有。\
  The paper has a single $`\lambda_{\text{lattice}}`$; the code weights lengths (1.0) and angles (0.01, in degrees) separately. Appendix C, Table 7 lists the three weights; Eq. (2) in the main text does not.
- 坐标项对 xyz 三个分量**求和**再对原子取平均，长度项与角度项对三个分量**取平均**，所以坐标项的有效尺度约为长度项的 3 倍。\
  The coordinate term **sums** over x, y, z and averages over atoms, while the length and angle terms **average** over their three components, so the coordinate term is effectively about 3× the scale of the length term.
- 网络内部以 nm 和弧度工作（`preconditioned_network_forward`），但损失在 Å 和度上计算。\
  Internally the network works in nm and radians (`preconditioned_network_forward`), but the loss is computed in Å and degrees.
- 可选的 MIC 距离损失（默认关闭）：截断 15 Å 内所有原子对的周期最近像距离 L1 误差，并乘时间权重 $`w(t)=1+8\,\mathrm{ReLU}(t-0.5)`$。\
  An optional MIC distance loss (off by default): the L1 error of minimum-image distances over all pairs within 15 Å, multiplied by the time weight $`w(t)=1+8\,\mathrm{ReLU}(t-0.5)`$.

```math
\mathcal L_{\text{dist}}=w(t)\,\frac{\sum_{i\ne j}M_{ij}\,\bigl\lvert\hat d^{\,\text{MIC}}_{ij}-d^{\,\text{MIC}}_{ij}\bigr\rvert}{\sum_{i\ne j}M_{ij}},\qquad M_{ij}=\mathbb 1\bigl[d^{\,\text{MIC}}_{ij}\lt 15\,\text{Å}\bigr]
```

---

## 6 组件逐一 Components

### 6.1 网络总览 / Network overview

```mermaid
flowchart TD
    F["原子特征 f_i ∈ R^10<br/>atom features"] --> C["c_i = W f_i"]
    R["局部坐标 x_ref<br/>local coords"] --> P0["对表示 p_ij（几何项仅同一构件）<br/>pair p_ij (geometry: same block only)"]
    B["键型 / bond types"] --> P0
    C --> P0
    C --> Q0["q_i = c_i + W_x X̃_t + W_ℓ ℓ̃_t"]
    X["含噪输入 X_t, ℓ_t<br/>noisy X_t, ℓ_t"] --> Q0
    Q0 --> E["DiT 编码器 3 层，偏置 p<br/>DiT encoder ×3, bias p"]
    P0 --> E
    E --> T0["s = ReLU(W q), z = ReLU(W p)"]
    P0 --> T0
    T0 --> T["主干 DiT 24 层，偏置 z<br/>trunk DiT ×24, bias z"]
    T --> Q1["q ← q + ReLU(W s')"]
    E --> Q1
    Q1 --> D["DiT 解码器 3 层，无对偏置<br/>DiT decoder ×3, no pair bias"]
    D --> HX["坐标头 / coord head<br/>X̂_1 = 10 · W LN(h_i)"]
    D --> HL["晶格头 / lattice head<br/>ℓ̂_1 = W LN(mean h)"]
```

规模（附录 C 表 6，代码 `configs/model/simple.yaml` 与训练脚本）：编码器/解码器单体维度 256、对维度 128、3 层、4 头，三种规模相同；主干单体/对维度与头数为 S 256/128/8、M 512/256/8、L 1024/512/16，均 24 层。

Sizes (Appendix C, Table 6; code in `configs/model/simple.yaml` and the training scripts): encoder and decoder use single dim 256, pair dim 128, 3 layers and 4 heads for all sizes. The trunk's single/pair dims and heads are S 256/128/8, M 512/256/8, L 1024/512/16, all with 24 layers.

### 6.2 编码器 / Encoder (`AtomAttentionEncoder`)

单原子特征是 10 维拼接：局部坐标 3、形式电荷 1、填充掩码 1、**原子序数作为一个实数** 1、构件类型独热 4（NODE / LINKER / SOLVENT / ADSORBATE）：

Each atom's feature is a 10-d concatenation: local coordinates 3, formal charge 1, padding mask 1, **atomic number as one real number** 1, and a one-hot block type 4 (NODE / LINKER / SOLVENT / ADSORBATE):

```math
\mathbf f_i=\bigl[\mathbf x^{\text{ref}}_i,\;\zeta_i,\;m_i,\;Z_i,\;\mathrm{onehot}(\mathsf T_i)\bigr]\in\mathbb R^{10},\qquad \mathbf c_i=W_c\,\mathbf f_i
```

几何项（位移、距离、掩码嵌入）只在同一构件、且双方都不是填充位时开启；键嵌入、$`\mathbf c_i,\mathbf c_j`$ 投影和 MLP 则加到**所有**原子对上（包括跨构件对）。代码中的距离特征是 $`1/(1+\lVert\mathbf D_{ij}\rVert^2)`$，不是论文写的 $`\lVert\mathbf D_{ij}\rVert`$：

The geometric terms (displacement, distance, mask embedding) are switched on only for two real atoms in the same block; the bond embedding, the $`\mathbf c_i,\mathbf c_j`$ projections and the MLP are added to **every** pair, cross-block pairs included. The code's distance feature is $`1/(1+\lVert\mathbf D_{ij}\rVert^2)`$, not $`\lVert\mathbf D_{ij}\rVert`$ as the paper writes:

```math
\begin{aligned}
\mathbf D_{ij}&=\mathbf x^{\text{ref}}_j-\mathbf x^{\text{ref}}_i,\qquad
\nu_{ij}=m_i\,m_j\,\mathbb 1[b_i=b_j],\\
\mathbf p_{ij}&=\nu_{ij}\Bigl(W_D\mathbf D_{ij}+\frac{\mathbf w_r}{1+\lVert\mathbf D_{ij}\rVert^2}+\mathbf w_v\,\nu_{ij}\Bigr)+\mathrm{Emb}_{\text{bond}}[\kappa_{ij}],\\
\mathbf p_{ij}&\leftarrow\mathbf p_{ij}+W_q\,\mathrm{ReLU}(\mathbf c_i)+W_k\,\mathrm{ReLU}(\mathbf c_j),\qquad
\mathbf p_{ij}\leftarrow\mathbf p_{ij}+\mathrm{MLP}(\mathbf p_{ij}).
\end{aligned}
```

其中 $`\kappa_{ij}`$ 是键型（0 = OTHER，同时也用作“无键”和填充）。含噪输入以 nm 与弧度注入单原子表示：

Here $`\kappa_{ij}`$ is the bond type (0 = OTHER, which also stands for "no bond" and padding). The noisy inputs enter the single representation in nm and radians:

```math
\mathbf q_i=\mathbf c_i+W_x\,\tfrac{1}{10}\mathbf X_{t,i}+W_\ell\,\tilde{\boldsymbol\ell}_t,\qquad
\tilde{\boldsymbol\ell}_t=\bigl(\tfrac{a}{10},\tfrac{b}{10},\tfrac{c}{10},\tfrac{\pi\alpha}{180},\tfrac{\pi\beta}{180},\tfrac{\pi\gamma}{180}\bigr)
```

然后 $`\mathbf q\leftarrow\mathrm{DiT}_{\text{enc}}(\mathbf q,t;\mathbf p)`$。编码器**不更新** $`\mathbf p`$。

Then $`\mathbf q\leftarrow\mathrm{DiT}_{\text{enc}}(\mathbf q,t;\mathbf p)`$. The encoder does **not** update $`\mathbf p`$.

### 6.3 主干 / Trunk (`FlowModule` + `TokenTransformer`)

“token”就是原子（`atom_to_token` 是单位阵，聚合函数未被调用）：

A "token" is just an atom (`atom_to_token` is the identity and the aggregation helpers are never called):

```math
\begin{aligned}
\mathbf s_i&=\mathrm{ReLU}(W_s\mathbf q_i),\qquad \mathbf z_{ij}=\mathrm{ReLU}(W_z\mathbf p_{ij}),\qquad \mathbf s^0_i=W_0\mathbf s_i,\\
\mathbf z_{ij}&\leftarrow \mathrm{Lin}\bigl(\mathrm{LN}(\mathbf z_{ij}+W_1\mathbf s^0_i+W_2\mathbf s^0_j)\bigr),\qquad
\mathbf s_i\leftarrow\mathrm{Lin}\bigl(\mathrm{LN}(\mathbf s^0_i)\bigr),\\
\mathbf s'&=\mathrm{DiT}_{\text{trunk}}(\mathbf s,t;\mathbf z),\qquad
\mathbf q_i\leftarrow\mathbf q_i+\mathrm{ReLU}(W_o\mathbf s'_i).
\end{aligned}
```

### 6.4 解码器 / Decoder (`AtomAttentionDecoder`)

```math
\mathbf y=\mathrm{DiT}_{\text{dec}}(\mathbf q,t),\qquad
\hat{\mathbf X}_{1,i}=10\,W_X\,\mathrm{LN}(\mathbf y_i),\qquad
\hat{\boldsymbol\ell}_1=\mathrm{unscale}\Bigl(W_\ell\,\mathrm{LN}\bigl(\tfrac{1}{N}\textstyle\sum_i m_i\mathbf y_i\bigr)\Bigr)
```

`unscale` 把长度乘 10（nm→Å），角度乘 $`180/\pi`$（弧度→度）。输出头最后一层零初始化（`final_init_`）。

`unscale` multiplies lengths by 10 (nm→Å) and angles by $`180/\pi`$ (radians→degrees). The last layer of each head is zero-initialised (`final_init_`).

### 6.5 DiT 块与带对偏置的注意力 / DiT block and attention with pair bias

每个 `DiT` 堆栈有自己的时间嵌入 $`\mathbf e_t=\mathrm{MLP}(\mathrm{sinusoid}(t))`$（编码器、主干、解码器各一个）。adaLN-Zero 调制（代码中 `chunk` 的顺序是 shift、scale、gate）：

Each `DiT` stack has its own time embedding $`\mathbf e_t=\mathrm{MLP}(\mathrm{sinusoid}(t))`$ (one each for encoder, trunk and decoder). adaLN-Zero modulation (the code's `chunk` order is shift, scale, gate):

```math
\begin{aligned}
(\boldsymbol\eta_1,\boldsymbol\xi_1,\boldsymbol\rho_1,\boldsymbol\eta_2,\boldsymbol\xi_2,\boldsymbol\rho_2)&=\mathrm{Lin}\bigl(\mathrm{SiLU}(\mathbf e_t)\bigr),\\
\mathbf s&\leftarrow\mathbf s+\boldsymbol\rho_1\odot\mathrm{Attn}\bigl(\mathrm{LN}(\mathbf s)\odot(1+\boldsymbol\xi_1)+\boldsymbol\eta_1;\ \mathbf z\bigr),\\
\mathbf s&\leftarrow\mathbf s+\boldsymbol\rho_2\odot\mathrm{MLP}\bigl(\mathrm{LN}(\mathbf s)\odot(1+\boldsymbol\xi_2)+\boldsymbol\eta_2\bigr).
\end{aligned}
```

注意力内部还有一层 LayerNorm 和 sigmoid 门控（AF3 风格）；填充位用 $`-10^6`$ 屏蔽：

Inside the attention there is one more LayerNorm and a sigmoid gate (AF3 style). Padding is masked with $`-10^6`$:

```math
\begin{aligned}
\hat{\mathbf s}&=\mathrm{LN}(\mathbf s),\\
A^h_{ij}&=\mathrm{softmax}_j\Bigl(\frac{(W_Q\hat{\mathbf s}_i)^h\cdot(W_K\hat{\mathbf s}_j)^h}{\sqrt{d_h}}+\bigl[W_b\,\mathrm{LN}(\mathbf z_{ij})\bigr]_h-10^6(1-m_j)\Bigr),\\
\mathbf o_i&=W_o\Bigl(\mathrm{sigmoid}(W_g\hat{\mathbf s}_i)\odot\bigl\Vert_h\textstyle\sum_j A^h_{ij}(W_V\hat{\mathbf s}_j)^h\Bigr).
\end{aligned}
```

注意力是稠密的 $`O(N^2)`$，对表示张量形状为 $`B\times N\times N\times d_z`$，这就是训练用 $`N^2`$ 上限做动态批的原因。

Attention is dense, $`O(N^2)`$, and the pair tensor has shape $`B\times N\times N\times d_z`$. That is why training batches are capped by $`N^2`$.

### 6.6 先验 / Prior (`PriorSampler`)

```math
\mathbf X_0=\mathbf P\,(\sigma\boldsymbol\varepsilon),\ \ \sigma=3\,\text{Å},\qquad
d_k\sim\mathrm{LogNormal}(\mu_k,\omega_k),\qquad \phi_k\sim\mathcal U[60^\circ,120^\circ]
```

$`\mathbf P=\mathbf I-\tfrac1N\mathbf 1\mathbf 1^\top`$ 去质心（仅对真实原子）。$`\boldsymbol\mu=(2.55,2.75,2.96)`$、$`\boldsymbol\omega=(0.37,0.30,0.31)`$（对 ln Å），对应中位数约 12.8、15.6、19.3 Å。BWDB 与 ODAC25 共用这一组参数（`configs/data/prior_sampler/base.yaml`）。配置项名为 `variance: 3.0`，但代码用它乘标准正态，实为**标准差**。

$`\mathbf P=\mathbf I-\tfrac1N\mathbf 1\mathbf 1^\top`$ removes the centre of mass (over real atoms). $`\boldsymbol\mu=(2.55,2.75,2.96)`$ and $`\boldsymbol\omega=(0.37,0.30,0.31)`$ (on ln Å) give medians of about 12.8, 15.6 and 19.3 Å. BWDB and ODAC25 share these values (`configs/data/prior_sampler/base.yaml`). The config key is called `variance: 3.0`, but the code multiplies a standard normal by it, so it is the **standard deviation**.

### 6.7 ODE 与 SDE 采样 / ODE and SDE sampling (`AtomFlowMatching.sample`)

时间网格 $`t_i=i/T`$，$`i=0,\dots,T-1`$，默认 $`T=10`$。速度（分母加 $`10^{-5}`$）：

Time grid $`t_i=i/T`$, $`i=0,\dots,T-1`$, default $`T=10`$. Velocity (with $`10^{-5}`$ added to the denominator):

```math
\mathbf v_t=\frac{\hat{\mathbf X}_1-\mathbf X_t}{1-t},\qquad \mathbf v^{\ell}_t=\frac{\hat{\boldsymbol\ell}_1-\boldsymbol\ell_t}{1-t}
```

ODE：$`\mathbf X_{t+\Delta t}=\mathbf X_t+\mathbf v_t\Delta t`$。SDE（仅坐标；晶格始终走 ODE），代码取 $`g(t)^2=(1-t)/2`$，与附录 B 的 $`g(t)=\sqrt{(1-t)/2}`$ 一致。代码里的“得分” $`\mathbf s^{\text{code}}_t`$ 由去质心后的速度换算，用的是**单位方差先验**下的公式：

ODE: $`\mathbf X_{t+\Delta t}=\mathbf X_t+\mathbf v_t\Delta t`$. SDE (coordinates only; the lattice always follows the ODE). The code uses $`g(t)^2=(1-t)/2`$, matching $`g(t)=\sqrt{(1-t)/2}`$ in Appendix B. The code's "score" $`\mathbf s^{\text{code}}_t`$ comes from the centred velocity, using the formula for a **unit-variance prior**:

```math
\begin{aligned}
\mathbf s^{\text{code}}_t&=\frac{t\,\mathbf P\mathbf v_t-\mathbf P\mathbf X_t}{1-t},\\
\mathbf X_{t+\Delta t}&=\mathbf X_t+\Bigl(\mathbf v_t+\tfrac12 g(t)^2\,\mathbf s^{\text{code}}_t\Bigr)\Delta t+g(t)\sqrt{\Delta t}\;\mathbf P\boldsymbol\varepsilon .
\end{aligned}
```

对线性路径 $`\mathbf X_t=(1-t)\mathbf X_0+t\mathbf X_1`$、先验 $`\mathbf X_0\sim\mathcal N(0,\sigma^2\mathbf I)`$，真正的得分是

For the linear path $`\mathbf X_t=(1-t)\mathbf X_0+t\mathbf X_1`$ with prior $`\mathbf X_0\sim\mathcal N(0,\sigma^2\mathbf I)`$, the true score is

```math
\nabla\log p_t(\mathbf X_t)=\frac{t\,\mathbf v_t-\mathbf X_t}{(1-t)\,\sigma^2}=\frac{\mathbf s^{\text{code}}_t}{\sigma^2}
```

论文写 $`\sigma=1`$，两者一致；但代码的先验是 $`\sigma=3`$ Å，所以漂移里的得分项大了 $`\sigma^2=9`$ 倍，SDE 不再保持 ODE 的边缘分布，而是额外把样本拉向预测 $`\hat{\mathbf X}_1`$（相当于降温）。一维高斯玩具实验（数据标准差 1，先验标准差 3，200 步）：ODE 终态标准差 0.992，按 $`\sigma^2`$ 修正的 SDE 为 0.993，代码的 SDE 为 0.727。见勘误 E12。

The paper writes $`\sigma=1`$, where the two agree; but the code's prior has $`\sigma=3`$ Å, so the score term in the drift is $`\sigma^2=9`$ times too large. The SDE then no longer preserves the ODE's marginals and pulls samples further towards the prediction $`\hat{\mathbf X}_1`$ (like lowering the temperature). A 1-D Gaussian toy (data std 1, prior std 3, 200 steps) ends with std 0.992 for the ODE, 0.993 for the SDE with the $`\sigma^2`$ correction, and 0.727 for the code's SDE. See erratum E12.

每一步之后，填充原子清零并重新居中。`refine_final`（默认关）会在 $`t=1`$ 再调用一次网络。

After every step, padding atoms are zeroed and the structure is re-centred. `refine_final` (off by default) calls the network once more at $`t=1`$.

### 6.8 Feynman–Kac steering

目标分布（论文式 3）/ Target distribution (paper Eq. 3):

```math
p_{\text{target}}(\mathbf X,\boldsymbol\ell\mid\mathcal B)\;\propto\;p_\theta(\mathbf X,\boldsymbol\ell\mid\mathcal B)\,\exp\bigl(-\lambda\,E(\mathcal S)\bigr)
```

代码中 $`E`$ 是 MLIP **每原子**能量 $`\mathcal E=E_{\text{tot}}/N`$（eV/atom），作用于当前步的干净预测 $`\hat{\mathcal S}_1`$。每 $`r`$ 步（且 $`t\ge t_{\text{start}}`$）在同一输入的 $`K`$ 个粒子之间重采样：

In the code, $`E`$ is the MLIP **per-atom** energy $`\mathcal E=E_{\text{tot}}/N`$ (eV/atom), evaluated on the current clean prediction $`\hat{\mathcal S}_1`$. Every $`r`$ steps (once $`t\ge t_{\text{start}}`$), the $`K`$ particles of the same input are resampled:

```math
w_k=\frac{\exp\bigl(\lambda\log G^{(k)}_t\bigr)}{\sum_{k'}\exp\bigl(\lambda\log G^{(k')}_t\bigr)},\qquad j_k\sim\mathrm{Multinomial}(w_1,\dots,w_K)
```

| 模式 mode | $`\log G_t`$（代码 / code） |
|---|---|
| `immediate`（默认 / default） | $`-\mathcal E_t`$ |
| `difference` | $`\mathcal E_{\text{prev}}-\mathcal E_t`$；首次为 0 / 0 at the first resampling |
| `max` | $`-\min_{t'\le t}\mathcal E_{t'}`$ |
| `sum` | $`-\tfrac{1}{N_t}\sum_{t'\le t}\mathcal E_{t'}`$ |

默认值（`configs/predict.yaml`）：$`\lambda=2.0`$、$`r=5`$、$`t_{\text{start}}=0.8`$、`immediate`、粒子数 8（README 示例用 16）、`energy_fn: mlip`。README 示例用 200 步 SDE，因此在 $`i=160,165,\dots,195`$ 共重采样 8 次。采样结束后 `collate_predictions.py` 对每个（输入, 样本）**只保留末态能量最低的粒子**（在 FK 重采样之外又做了一次 best-of-$`K`$ 选择）。注意：在 `predict.yaml` 默认的 `sampling_steps: 10` 下，只有 $`i=0,5`$（$`t=0,0.5`$）满足 $`i\bmod 5=0`$，都小于 0.8，**FK 从不重采样**，只剩 best-of-$`K`$；因此 steering 必须配合更多步数（如 200）。

Defaults (`configs/predict.yaml`): $`\lambda=2.0`$, $`r=5`$, $`t_{\text{start}}=0.8`$, `immediate`, 8 particles (the README example uses 16), `energy_fn: mlip`. The README example uses 200 SDE steps, so resampling happens 8 times, at $`i=160,165,\dots,195`$. After sampling, `collate_predictions.py` **keeps only the particle with the lowest final energy** for each (input, sample), a best-of-$`K`$ pick on top of FK resampling. Note: with the default `sampling_steps: 10` in `predict.yaml`, only $`i=0,5`$ ($`t=0,0.5`$) satisfy $`i\bmod 5=0`$, both below 0.8, so **FK never resamples** and only best-of-$`K`$ is left. Steering needs more steps (e.g. 200).

另一种势能 `atomic_overlap`（§5.2 用于 ODAC25）是重叠惩罚，$`\tau=0.8`$，用周期最近像距离：

The other energy, `atomic_overlap` (used for ODAC25 in §5.2), is an overlap penalty with $`\tau=0.8`$ on minimum-image distances:

```math
E_{\text{overlap}}=\sum_{i\lt j}\max\bigl(0,\;\tau(r_i+r_j)-d^{\,\text{MIC}}_{ij}\bigr)^2
```

### 6.9 评测指标 / Metrics

- **MR / RMSD**（`rmsd.py`）：pymatgen `StructureMatcher(stol, ltol, angle_tol)`；对 $`M`$ 个样本取最好的一个；RMSD 只对匹配成功的结构平均。pymatgen 返回的 RMS 已按 $`(V/N)^{1/3}`$ 归一化，因此**无量纲**。\
  **MR / RMSD** (`rmsd.py`): pymatgen `StructureMatcher(stol, ltol, angle_tol)`; the best of $`M`$ samples counts; RMSD is averaged over matched structures only. The RMS that pymatgen returns is normalised by $`(V/N)^{1/3}`$, so it is **dimensionless**.
- **覆盖率**（`system_rmsd.py` 的 `cov_recall`）：先对每个 MOF-吸附质体系计算，再对所有体系取平均。\
  **Coverage** (`cov_recall` in `system_rmsd.py`): computed per MOF-adsorbate system, then averaged over systems.

```math
\mathrm{COV}_{\text{sys}}=\frac{1}{\lvert\mathcal D\rvert}\sum_{n=1}^{\lvert\mathcal D\rvert}\mathbb 1\Bigl[\exists\,\hat{\mathcal S}\in\hat{\mathcal D}:\ \hat{\mathcal S}\ \text{matches}\ \mathcal S^{(n)}\Bigr],\qquad
\mathrm{COV}=\mathrm{mean}_{\text{systems}}\,\mathrm{COV}_{\text{sys}}
```

- **结构有效性 / structural validity**（`structure_validity.py`）：$`\min_{i\ne j}d_{ij}\ge0.5`$ Å 且 $`V\ge0.1`$ Å³。\
  **Structural validity** (`structure_validity.py`): $`\min_{i\ne j}d_{ij}\ge0.5`$ Å and $`V\ge0.1`$ Å³.
- **MOFChecker 有效性**（`validity.py`）与 **Zeo++ 性质**（`property.py`，He 探针半径 1.2755 Å）。\
  **MOFChecker validity** (`validity.py`) and **Zeo++ properties** (`property.py`, He probe radius 1.2755 Å).
- **形成能误差 / formation-energy error**（`mlip_energy.py`）：同一组成下即每原子能量之差 $`\Delta E_f=E(\hat{\mathcal S})/N-E(\mathcal S)/N`$。论文说用 held-out eSEN 评估；仓库默认流程中 steering（`mlip.py`）和评估（`mlip_energy.py --mlip_model esen`）加载的是同一个 `esen_sm_odac25_full.pt`。\
  **Formation-energy error** (`mlip_energy.py`): for the same composition this is the per-atom energy difference $`\Delta E_f=E(\hat{\mathcal S})/N-E(\mathcal S)/N`$. The paper says it evaluates with held-out eSEN; in the repo's default pipeline, steering (`mlip.py`) and evaluation (`mlip_energy.py --mlip_model esen`) load the same `esen_sm_odac25_full.pt`.

### 6.10 训练设置 / Training setup

AdamW，学习率 $`10^{-4}`$，无权重衰减，梯度裁剪 10。`configs/model/simple.yaml` 默认 `lr_scheduler: null`（恒定学习率）；训练脚本和 README 命令传入 `af3` 调度器：10 000 步线性预热后保持（`lr_start_decay_after_n_steps: 1e7`，实际上从不衰减）。三阶段课程（原子数上限）：BW 200 → 300 → 不限；ODAC25 300 → 400 → 不限。EMA 默认关闭。

AdamW, learning rate $`10^{-4}`$, no weight decay, gradient clipping at 10. `configs/model/simple.yaml` defaults to `lr_scheduler: null` (constant learning rate); the training scripts and README commands pass the `af3` scheduler, which warms up linearly for 10,000 steps and then stays flat (`lr_start_decay_after_n_steps: 1e7`, so in practice it never decays). Three-stage curriculum by atom cap: BW 200 → 300 → no limit; ODAC25 300 → 400 → no limit. EMA is off by default.

---

## 7 细读发现与勘误 Careful-read findings and errata

> 本节描述的是**上游**代码（`6062a73`）。本 fork 已修复 B1–B12（B6 只加警告），并为 E12 提供开关 `predict_args.correct_sde_score`，见 [FORK_CHANGES.md](../FORK_CHANGES.md)。
>
> This section describes the **upstream** code (`6062a73`). This fork fixes B1–B12 (B6 only gets a warning) and adds a switch for E12, `predict_args.correct_sde_score`; see [FORK_CHANGES.md](../FORK_CHANGES.md).

### 7.1 论文与代码不一致 / Paper vs code

| # | 论文 Paper | 代码 Code | 影响 Impact |
|---|---|---|---|
| E1 | 先验 $`\mathbf X_0=\mathbf P\boldsymbol\varepsilon`$，$`\boldsymbol\varepsilon\sim\mathcal N(0,\mathbf I)`$ | $`\sigma=3`$ Å（配置名 `variance` 实为标准差） / $`\sigma=3`$ Å (config key `variance` is really a std) | 复现时需用 3 Å / use 3 Å to reproduce |
| E2 | 距离特征 $`\lVert\mathbf D_{ij}\rVert`$ | $`1/(1+\lVert\mathbf D_{ij}\rVert^2)`$ | 表述差异 / wording |
| E3 | 编码器输出 $`\mathbf Q,\mathbf P`$ | 只更新 $`\mathbf Q`$，$`\mathbf P`$ 原样传给主干 / only $`\mathbf Q`$ is updated | 表述差异 / wording |
| E4 | 算法 2：键嵌入乘以掩码 $`v`$（本文记作 $`\nu`$） / Alg. 2: bond embedding times the mask $`v`$ ($`\nu`$ here) | 键嵌入不乘 $`v`$；索引 0 同时表示 OTHER、无键与填充 / not masked; index 0 means OTHER, no bond and padding | 同构件的非键对、跨构件对和填充对都会加上 $`\mathrm{Emb}_{\text{bond}}[0]`$，与真正的 OTHER 键无法区分 / same-block non-bonded, cross-block and padding pairs all get $`\mathrm{Emb}_{\text{bond}}[0]`$, indistinguishable from a real OTHER bond |
| E5 | “原子类型”特征 / "atom types" | 原子序数 $`Z`$ 作为一个实数进入线性层，没有嵌入表 / atomic number as one real input to a linear layer, no embedding table | 元素区分依赖 $`Z`$ 的线性函数 / element identity is a linear function of $`Z`$ |
| E6 | 式 (2) 单一 $`\lambda_{\text{lattice}}`$ / single $`\lambda_{\text{lattice}}`$ | 长度 1.0 + 角度 0.01（度） / lengths 1.0 + angles 0.01 (degrees) | 见第 5 节 / see Section 5 |
| E7 | 式 (3) 中 $`E(\mathcal S)`$ 为能量 / energy | 每原子能量 $`E/N`$ / per-atom energy | 等效 $`\lambda_{\text{tot}}=\lambda/N`$ / effectively $`\lambda_{\text{tot}}=\lambda/N`$ |
| E8 | FK 返回最终样本 / FK returns final samples | 另按末态能量选最低粒子 / additionally keeps the lowest-energy particle | 实为 FK + best-of-$`K`$ / really FK + best-of-$`K`$ |
| E9 | 附录 C 表 8：BW 第 3 阶段 500 epoch / BW stage 3: 500 epochs | `scripts/bwdb_train.sh`：`STAGE_3_EPOCHS=100`（ODAC25 脚本为 500） / (500 in the ODAC25 script) | 需作者确认 / needs author confirmation |
| E10 | 先验参数“由极大似然估计” / "estimated by maximum likelihood" | 两个数据集共用同一组硬编码值 / one hard-coded set shared by both datasets | 无估计脚本 / no estimation script |
| E11 | §5.2 吸附能成功率 / adsorption-energy success rate | 仓库中没有 MLIP 弛豫与成功率脚本，GCMC / RS 基线也没有 / no relaxation, success-rate, GCMC or RS scripts | 无法复现表 4 / Table 4 not reproducible |
| E12 | 式 (4)：$`\mathcal N_C(0,\mathbf I)`$ 先验下的得分 $`(t\mathbf v-\mathbf X_t)/(1-t)`$ / score for an $`\mathcal N_C(0,\mathbf I)`$ prior | 先验 $`\sigma=3`$ Å 却沿用 $`\sigma=1`$ 的得分公式（`flow.py` · `get_score_from_velocity`），得分大 9 倍 / prior has $`\sigma=3`$ Å but the $`\sigma=1`$ score formula is kept, so the score is 9× too large | SDE 不保持边缘分布、偏向降温；影响所有 steering 运行（见 §6.7） / the SDE no longer preserves marginals and acts colder; affects every steered run (see §6.7) |

### 7.2 代码缺陷 / Code bugs

| # | 位置 Where | 问题 Problem |
|---|---|---|
| B1 | `README.md` FK steering 命令 / command | 续行中间的 `# Steering arguments` 注释吞掉后续所有参数：Python 只收到 `use_sde_coords=true`，**steering 没有打开**，下一行报 `command not found`。 / The `# Steering arguments` comment inside the line continuation swallows every later argument: Python only receives `use_sde_coords=true`, **steering stays off**, and the next line fails with `command not found`. |
| B2 | `src/evaluation/{rmsd,validity,structure_validity,property}.py` | `block_type != 3` 的注释和 `--keep_solvent` 参数名写的是 solvent，但 `const.block_types[3]` 是 **ADSORBATE**；实际去掉的是吸附质，保留溶剂。 / The comment and the `--keep_solvent` flag say solvent, but `const.block_types[3]` is **ADSORBATE**: adsorbates are dropped and solvents kept. |
| B3 | `simplemof_module.py` · `on_validation_epoch_end` | `validation_step_outputs.clear()` 只在 rank 0 执行；DDP 下其他 rank 每个验证轮次都在累积 GPU 张量。验证指标也只来自 rank 0 的分片。 / `validation_step_outputs.clear()` runs on rank 0 only; under DDP the other ranks keep accumulating GPU tensors every validation epoch. Validation metrics also come from rank 0's shard only. |
| B4 | `src/models/simple/flow.py` | 顶层 `from src.models.energy import … MLIPEnergy` 让 fairchem 在模块加载时就必须能导入：训练和无 steering 推理也不例外（`fairchem-core` 虽已写进依赖，但它是最重、最容易装失败的一个）。 / The top-level import makes fairchem a load-time requirement, even for training and unsteered inference (`fairchem-core` is in the requirements, but it is the heaviest and most fragile of them). |
| B5 | `src/models/energy/mlip.py` | `device='cuda'` 写死（`flow.py` 也传 `'cuda'`）；检查点路径写死为 `logs/esen_sm_odac25_full.pt`；docstring 是重叠能量的复制粘贴。 / `device='cuda'` is hard-coded (and `flow.py` passes `'cuda'`); the checkpoint path is hard-coded; the docstring is copied from the overlap energy. |
| B6 | `src/data/prior/optimal_transport.py` + `bwdb_dataset.py` | `optimal_transport: true` 时只置换目标坐标，按元素匹配但不区分构件，因此原子 $`i`$ 的目标可能换成另一个构件里的同种原子，而 `ref_pos`、键、构件编号不随之置换。默认关闭。 / With `optimal_transport: true`, only the target coordinates are permuted; matching is per element but not per block, so atom $`i`$ can be given the target of a same-element atom in another block while `ref_pos`, bonds and block index stay put. Off by default. |
| B7 | `requirements.txt` | 缺少 `p_tqdm`（`property.py`、ODAC25 预处理用到）和 `lmdb`（核心数据读取，目前只靠间接依赖装上）；`src/data/generator/linker.py` 有一行无用的 `from nbformat import convert`，`src/utils/data_utils.py` 导入的是旧包 `pytorch_lightning`。 / Missing `p_tqdm` (used by `property.py` and ODAC25 preprocessing) and `lmdb` (core data loading, currently present only through transitive dependencies). `src/data/generator/linker.py` has an unused `from nbformat import convert`, and `src/utils/data_utils.py` imports the legacy `pytorch_lightning` package. |
| B8 | `configs/eval.yaml`, `configs/hparams_search/mnist_optuna.yaml`, `configs/experiment/example.yaml` | lightning-hydra-template 残留，引用不存在的 `mnist` 数据与模型，`src/eval.py` 也不存在。 / Leftovers from lightning-hydra-template that reference non-existent `mnist` data and model; `src/eval.py` does not exist either. |
| B9 | `scripts/*_train.sh` | 写死 `/home/jovyan/...` 路径；`odac25_train.sh` 把第 1、2 阶段的 `run_stage` 注释掉了，只跑第 3 阶段，而它需要第 2 阶段的检查点。 / Hard-coded `/home/jovyan/...` paths; `odac25_train.sh` has the `run_stage` lines for stages 1 and 2 commented out, so only stage 3 runs, and it needs a stage-2 checkpoint. |
| B10 | `README.md` | `source atommof /bin/activate` 多了空格；预处理一节留有占位链接 `https://link-to-raw-data`。 / `source atommof /bin/activate` has a stray space; the preprocessing section keeps the placeholder link `https://link-to-raw-data`. |
| B11 | `src/evaluation/odac25/system_rmsd.py` | 直接把 6 个参数交给 ASE `Atoms(cell=…)`，结果恰好是 ODAC25 的 ASE 取向；没有像 v1.1.0 其他脚本那样经过 `cell_matrix`。该脚本只用于 ODAC25，所以目前不触发；但若用于 BWDB 输出会用错取向。 / Passes the 6 parameters straight to ASE `Atoms(cell=…)`, which happens to give ODAC25's ASE orientation; it does not go through `cell_matrix` as the other v1.1.0 scripts do, It is ODAC25-only today, so this is latent, but it would use the wrong orientation on BWDB output. |
| B12 | 全仓 / whole repo | 没有任何测试（`pytest` 却在依赖中）。 / No tests at all, though `pytest` is a dependency. |

### 7.3 死代码与小问题 / Dead code and quirks

- `FlowModule._atom_to_token_single/_pair`、`_token_to_atom_single`、`token_to_rep_atom`、`ref_chirality`、`use_kernels`、`coordinate_augmentation` 参数都未使用。\
  `FlowModule._atom_to_token_single/_pair`, `_token_to_atom_single`, `token_to_rep_atom`, `ref_chirality`, `use_kernels` and the `coordinate_augmentation` argument are all unused.
- `sample()` 的 docstring 说 `refine_final` 默认 True，实际默认 False；`collate_predictions.py` 注释 `(N, 6)` 应为 `(N, 3)`。\
  `sample()`'s docstring says `refine_final` defaults to True; it defaults to False. A comment in `collate_predictions.py` says `(N, 6)` where it should be `(N, 3)`.
- 模型不具备旋转等变性，训练时也不旋转整体结构，因此依赖数据的规范取向（BWDB 为 pymatgen 取向，ODAC25 为 ASE 取向）。v1.1.0 修复的是评测时用错了取向重建晶胞，两者是同一件事的两面：坐标只在写入时的那个取向下才有意义。\
  The model is not rotation-equivariant and whole structures are not rotated during training, so it relies on the dataset's canonical orientation (pymatgen for BWDB, ASE for ODAC25). The v1.1.0 fix was about evaluation rebuilding the cell in the wrong orientation; both come from the same fact: coordinates only mean something in the orientation they were written in.
- 论文笔误：§5 “combied”；§4.4 “Parameter scaling” 段落引用图 4，应为图 3；§5.1 Results 段落说覆盖率见图 8，应为图 7。\
  Paper typos: "combied" in §5; the "Parameter scaling" paragraph in §4.4 cites Figure 4 where Figure 3 is meant; the §5.1 Results paragraph cites Figure 8 for coverage where Figure 7 is meant.

---

## 8 性能剖析与 Rust 结论 Profiling and the Rust decision

在 CPU 上用迷你模型（单体 64 / 对 32，编码器 1 层、主干 2 层）与合成数据测量（2 核，脚本：[`docs/profile_cpu.py`](profile_cpu.py)）：

Measured on CPU with a tiny model (single 64 / pair 32, 1 encoder and 2 trunk layers) on synthetic data (2 cores; script: [`docs/profile_cpu.py`](profile_cpu.py)):

| N 原子 atoms | collate | 训练前向 train fwd (B=2) | 10 步 ODE / 10 ODE steps | `mic_pairwise_dist` | StructureMatcher（1 对 / 1 pair） |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.2 ms | 26 ms | 114 ms | 3.8 ms | 32 ms |
| 300 | 1.5 ms | 158 ms | 885 ms | 41 ms | 147 ms |

结论：训练与采样的墙钟时间由 GPU 上的稠密 $`O(N^2)`$ 注意力主导（真实模型 129M–491M 参数，比这里大两到三个数量级），数据端 CPU 工作（特征化、补零）在这里只占迷你模型 CPU 前向的约 1%，而且在 8 个 DataLoader worker 里与 GPU 计算重叠执行。评测端的主要 CPU 开销是 pymatgen `StructureMatcher`、Zeo++ 和 MLIP，它们都是外部库，各样本之间天然并行。没有一个值得用 Rust 重写、又能带来可观端到端加速的 CPU 热点，**因此本 fork 不引入 Rust 扩展**。真正有效的加速在 GPU 侧（xformers / FlashAttention 风格的带偏置注意力、`torch.compile`）。

Conclusion: training and sampling wall-clock time is dominated by dense $`O(N^2)`$ attention on the GPU (the real models have 129M–491M parameters, two to three orders of magnitude more than here). Data-side CPU work (featurisation, padding) is about 1% of even the tiny model's CPU forward here, and it runs in 8 DataLoader workers that overlap with GPU compute. On the evaluation side the main CPU costs are pymatgen `StructureMatcher`, Zeo++ and the MLIP, all external libraries and embarrassingly parallel across samples. There is no CPU hot path that a Rust rewrite would speed up end to end by a meaningful amount, **so this fork adds no Rust extension**. Worthwhile speed-ups are on the GPU side (xformers or FlashAttention-style biased attention, `torch.compile`).
