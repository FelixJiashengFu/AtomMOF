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

## 第二轮全仓加固 / Round 2: full-repo hardening

分支 `harden/round2-full-repo`。原则同上：默认数值行为不变、已发布权重与数据集格式不变；每一处只改有实锤证据的问题，并有回归测试（`tests/test_hardening_round2.py`）。

Branch `harden/round2-full-repo`. Same rule: default numerics, released checkpoints and dataset formats unchanged; every change fixes an evidenced problem and has a regression test.

| 区域 Area | 问题 Problem → 改动 Change |
|---|---|
| 评估脚本加载 / Evaluation loading | 7 处 `torch.load(...)` 无 `weights_only`，伪造的 `.pt` 可在加载时执行代码 → 统一走 `src/evaluation/_io.load_prediction_file`（`weights_only=True` + 明确的缺文件报错）；预测文件本就只含 Tensor/dict/list/标量，实测兼容。/ All 7 `torch.load` sites now go through one loader with `weights_only=True`; prediction files only contain tensors/dicts/lists/scalars, verified compatible. |
| `collate_predictions` | `raw_outputs/` 不存在或为空时旧代码会保存空结果并删掉原始文件 → 先显式报错、拒绝继续。/ Missing or empty `raw_outputs/` now raises instead of saving an empty collation and deleting the raw outputs. |
| 动态批量采样 / Dynamic sampler | 样本数 < `num_buckets` 时 `bucket_size=0` 导致 `range(step=0)` 崩溃；DDP 同步设备写死 `cuda`（CPU/gloo 崩溃）；打散不可复现 → `bucket_size` 下限 1；设备按后端选（NCCL→当前 CUDA 卡，其余→CPU）；新增可选 `seed`（`seed+epoch` 复现，默认关）。/ Small-dataset crash, hard-coded CUDA device, and unseeded shuffling fixed; new optional `seed` (default off). |
| `OverfitSampler` | `dataset_len=0` 时除零崩溃（晦涩报错），无种子选项 → 明确 `ValueError` + 可选 `seed`。/ Clear `ValueError` for an empty dataset, optional `seed`. |
| 种子为 0 / Seed 0 | `train.py`/`predict.py` 用 `if cfg.seed:` 判断，`seed: 0` 被当未设置 → 改为 `is not None`。/ `seed=0` was treated as unset; now honoured. |
| 预测入口 / Predict entry | `assert cfg.ckpt_path` 在优化模式下被剥离，缺检查点时报错晦涩 → 明确的 `ValueError`/`FileNotFoundError`，裸文件名时输出目录不再在 `parents[1]` 崩溃。/ Explicit errors instead of `assert`; bare checkpoint filenames no longer crash on `parents[1]`. |
| Zeo++ 调用 / Zeo++ calls | `subprocess.run` 不查退出码，失败后读到上一个结构残留的输出并静默报错 → 统一 `_run_zeo`：二进制缺失明确报错、`check=True`、失败信息带 stderr。/ Failed Zeo++ runs no longer silently reuse stale output files. |
| LMDB 工具 / LMDB utils | 缺 key 时 `pickle.loads(None)` 报错晦涩；key 编码只支持 ASCII → 明确 `KeyError`；改 UTF-8（ASCII key 不变）。模块文档写明 pickle 的信任边界：只读自己生成/可信来源的数据集。/ Clear `KeyError` for missing keys; UTF-8 keys; pickle trust boundary documented. |
| 训练脚本 / Training scripts | 用 `eval $CMD` 拼命令（路径含空格即坏、不可审计）；`START_STAGE` 非法值（如 9、abc）被静默跳过却打印“成功”；找不到上阶段检查点时仍继续跑（无预训练权重静默退化）→ 改 bash 数组命令；`START_STAGE` 只接受 1/2/3；检查点查找失败即停。/ `eval` string execution replaced by a bash array; invalid `START_STAGE` rejected; missing previous-stage checkpoint now stops the pipeline. |
| 测试依赖与 CI / Test deps & CI | CI 里手写一份与文档重复的依赖清单（容易漂移），只测 Python 3.10 → 新增单一来源 `requirements-test.txt` 供 CI 与本地共用；矩阵扩到 3.10/3.11/3.12。本地与 CI 同跑 `python -m pytest -q tests`。/ Test dependencies now have a single source of truth (`requirements-test.txt`); CI matrix adds Python 3.11 and 3.12. |
| 仓库卫生 / Repo hygiene | `.gitignore` 没挡检查点/预测产物（几百 MB 的 `.pt`/.ckpt 一不留神就进库）→ 补 `*.ckpt/*.pt/*.pth/*.pkl`、`wandb/`、`.env.*`（保留 `.env.example`）。`Makefile clean` 用管道喂 `xargs rm -rf`（输入为空时在某些系统会空跑删除）→ 改 `find -delete/-exec rm -rf {} +`，`clean-logs` 不再依赖 `logs/**` glob。/ Artifact ignores added; `make clean` no longer pipes possibly-empty input into `rm -rf`. |
| 代码细节 / Details | `atomic_overlap.py` 裸 `except:` → `except Exception:`（只跳过未知元素符号的原语义不变）。/ Bare `except:` narrowed to `except Exception`. |

**有意不做（记录在案）/ Deliberately not done:** LMDB 的 pickle 存储格式不变（与已有数据集/缓存兼容），因此仍只能打开可信来源的 LMDB（见 `src/utils/lmdb_utils.py` 文档）；不做全仓格式化（`black` 重排版会制造巨大 diff 且无功能收益）；`requirements.txt` 的训练依赖不逐一锁版本（训练环境按 CUDA 手工安装，锁错版本的风险大于收益，测试依赖已锁关键版本）。

**Deliberately not done:** the pickle-based LMDB storage format is unchanged for compatibility with existing datasets/caches, so only open LMDBs from trusted sources (see `src/utils/lmdb_utils.py`); no whole-repo reformat (huge diff, no functional gain); training requirements stay unpinned except where it matters (test dependencies are pinned where needed), because the training environment is installed manually per CUDA stack.

## 测试与 CI / Tests and CI

`tests/` 下 51 个纯 CPU 测试，不需要 GPU、检查点、数据集或 fairchem；GitHub Actions 在 Ubuntu 与 macOS 上运行。

51 CPU-only tests under `tests/` need no GPU, checkpoint, dataset or fairchem; GitHub Actions runs them on Ubuntu and macOS. Round 2 adds `tests/test_hardening_round2.py` on top.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-test.txt
python -m pytest -q tests
```
