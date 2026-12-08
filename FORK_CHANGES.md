# 本 fork 相对上游的改动 / Changes in this fork

上游：[nayoung10/AtomMOF](https://github.com/nayoung10/AtomMOF) `v1.1.0`（`6062a73`）。以下改动只为加固本 fork：除非显式打开新选项，训练与推理的数值行为与上游一致，已发布的权重可直接使用。

Upstream: [nayoung10/AtomMOF](https://github.com/nayoung10/AtomMOF) `v1.1.0` (`6062a73`). These changes only harden this fork: unless you switch on a new option, training and inference behave numerically as upstream does, and the released checkpoints work unchanged.

## 修复 / Fixes

| 问题 Problem | 改动 Change |
|---|---|
| README 的 FK steering 命令被续行中的注释截断，steering 实际不生效 / README's FK steering command is cut off by a comment inside the line continuation, so steering never takes effect | 改正命令 / command fixed |
| `--keep_solvent` 实际控制吸附质（`block_type == 3` 为 ADSORBATE） / `--keep_solvent` actually controls adsorbates | 新参数 `--keep_adsorbate`，旧名保留为别名；魔数 3 改为 `const.block_type_ids['ADSORBATE']` / new `--keep_adsorbate` flag, old name kept as an alias; magic number replaced by the constant |
| DDP 下非 0 号卡的验证输出从不释放 / Validation outputs never freed on non-zero DDP ranks | 每个 rank 都清空 / cleared on every rank |
| 训练和无 steering 推理也必须能导入 fairchem / fairchem had to import even for training and unsteered inference | 只在 `energy_fn: mlip` 时导入 / imported only for `energy_fn: mlip` |
| MLIP 固定在 `cuda`、检查点路径写死 / MLIP pinned to `cuda`, checkpoint path hard-coded | 跟随模型设备；`steering_args.mlip_ckpt_path` 或 `$ATOMMOF_MLIP_CKPT`；找不到文件时给出明确报错 / follows the model's device; `steering_args.mlip_ckpt_path` or `$ATOMMOF_MLIP_CKPT`; clear error if the file is missing |
| `requirements.txt` 缺 `lmdb`、`p_tqdm`；`linker.py` 有无用的 `nbformat` 导入 / missing `lmdb`, `p_tqdm`; stray `nbformat` import | 补齐，删除 / added, removed |
| ODAC25 覆盖率脚本绕过 `cell_matrix` / ODAC25 coverage script bypassed `cell_matrix` | 走 `cell_matrix`，新增 `--data`（默认 `odac25`，结果不变） / goes through `cell_matrix`; new `--data` (default `odac25`, same results) |
| 训练脚本写死 `/home/jovyan/...`；`odac25_train.sh` 注释掉了第 1、2 阶段 / hard-coded paths; stages 1–2 commented out in `odac25_train.sh` | 所有设置可用环境变量覆盖，默认路径为仓库内 `logs/`，可从任意目录运行；`START_STAGE` 选择起始阶段，默认跑完整课程 / every setting overridable from the environment, default paths inside the repo's `logs/`, runnable from any directory; `START_STAGE` picks the first stage, the full curriculum runs by default |
| `configs/eval.yaml` 等 mnist 模板残留无法使用 / unusable mnist template leftovers | 删除 / removed |

## 新选项 / New options

- **`predict_args.correct_sde_score`**（默认 `false` / default `false`）：上游 SDE 的得分沿用单位方差先验的公式，而坐标先验的标准差是 3 Å，所以得分项偏大 $`\sigma^2=9`$ 倍，SDE 不保持 ODE 的边缘分布。设为 `true` 时除以 $`\sigma^2`$。默认保持原行为，以便复现论文结果。\
  Upstream's SDE uses the unit-variance score while the coordinate prior has a 3 Å standard deviation, so the score term is $`\sigma^2=9`$ times too large and the SDE does not keep the ODE's marginals. `true` divides it by $`\sigma^2`$. The default keeps the original behaviour so the paper's results reproduce.
- **FK 守卫 / FK guard**：如果所给步数下 FK 一次都不会重采样（例如默认 10 步配 $`t_{\text{start}}=0.8`$、间隔 5），会发出警告。\
  Warns when FK steering would never resample with the given number of steps (e.g. the default 10 steps with $`t_{\text{start}}=0.8`$ and interval 5).
- **`optimal_transport: true`** 现在会警告：它只置换目标坐标，可能把原子与其他构件的目标配对。\
  **`optimal_transport: true`** now warns: it permutes only the target coordinates and can pair atoms with targets from another block.

## 测试与 CI / Tests and CI

`tests/` 下 51 个纯 CPU 测试，不需要 GPU、检查点、数据集或 fairchem；GitHub Actions 在 Ubuntu 与 macOS 上运行。

51 CPU-only tests under `tests/` need no GPU, checkpoint, dataset or fairchem; GitHub Actions runs them on Ubuntu and macOS.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "numpy>=2.0,<2.3" einops einx jaxtyping "lightning==2.5.4" torchmetrics \
  "pymatgen==2024.10.22" ase scipy pebble joblib pandas tqdm lmdb \
  "hydra-core==1.3.2" "hydra-colorlog==1.2.0" rich rootutils pytest
python -m pytest -q tests
```
