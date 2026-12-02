# iml_project：早期草图识别

基于 Quick, Draw! 的 15 类逐笔草图识别。包含 **预训练 ConvNeXt-Tiny → 未来差分预测 → 因果 Transformer 分类** 的 A/B/C 训练流程，以及首笔优先的多候选空间续画 V2。

仓库提供代码、固定配置、父画作 ID 划分、环境版本、已完成实验的训练历史和聚合指标。**原始数据、增广数据、模型权重和本地输出不上传**。准备原项目同一份 30,000 幅教学子集后，可按下面的流程重新训练和评估。

详细口径见 [复现说明](docs/REPRODUCIBILITY.md)，原实验记录见 [参考结果](experiments/reference_abc_20261202/README.md)。

## 1. 安装环境

参考环境：Windows、Python **3.12.14**、PyTorch **2.9.1+cu128**、torchvision **0.24.1+cu128**、NumPy **2.3.5**、Pillow **13.0.0**，单张 NVIDIA GeForce RTX 3060，FP32。

```bash
git clone https://github.com/maaaark-creator/iml_project.git
cd iml_project
python -m venv .venv
```

激活：Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`；Linux/macOS 执行 `source .venv/bin/activate`。以下 `python` 指此环境的解释器。

Windows/Linux NVIDIA CUDA 12.8 环境：

```bash
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CUDA wheel 说明见 [PyTorch 官方历史版本页](https://pytorch.org/get-started/previous-versions/)。锁定文件记录原 Windows 环境版本；其他平台的额外依赖由 pip 解析。CPU 检查环境见 [复现说明](docs/REPRODUCIBILITY.md#环境与随机性)。首次 `warmup` 会由 torchvision 下载官方 ImageNet 权重 `convnext_tiny-983f1562.pth`，不需要作者训练权重。

## 2. 数据集与固定划分

将 15 个原始压缩 NDJSON 放在仓库根目录 `data_all/`，文件名为 `类别名.ndjson.gz`：

```text
airplane    banana      bicycle     butterfly  cactus
fish        flower      guitar      house      ice cream
key         scissors    toothbrush  umbrella   wristwatch
```

每类 **2,000 幅**，共 **30,000 个唯一 key_id**；固定类别顺序见 [selected_categories.txt](selected_categories.txt)，行号减 1 为 `label_id`。文件 `ice cream.ndjson.gz` 含空格。

原教学子集按官方 simplified NDJSON 原始顺序取每类前 2,000 条 `recognized=true`、非空、类内 ID 唯一记录。**任取每类 2,000 张无法复现本实验。** 源文件 SHA-256 见 [数据审计](docs/dataset_selection_audit.json)。读取器严格核对压缩文件字节和源行号，重新压缩也会改变哈希。

在每类内部按 `SHA256("2026:" + str(key_id))` 的十六进制字符串升序排列，按下表顺序切片：

| 集合 | 每类 | 合计 | 实际用途 |
|---|---:|---:|---|
| `model_train` | 1,200 | 18,000 | A/B/C、V2 参数训练；B/C、V2 可增广 |
| `confidence_train` | 200 | 3,000 | 置信度模块预留，当前实验未使用 |
| `val_cal` | 100 | 1,500 | 校准预留，当前实验未使用 |
| `val_select` | 200 | 3,000 | 验证、早停、保存最佳权重 |
| `test` | 300 | 4,500 | 冻结模型后的最终评估 |

先按完整父画作划分，再生成前缀和增广。同一 ID 的所有视图始终在同一集合，五个集合两两互斥。`manifests/*.ndjson` **只含 ID、标签、源行号和哈希，不含笔画或图像**；克隆后直接使用，无需重新抽样。

```bash
python scripts/verify_dataset.py --output results/dataset_verification.json
```

校验覆盖全部 30,000 条原记录、15 个源文件、五份清单及其冻结指纹，不修改数据。数据来源为 Google 的 [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset)，数据许可为 CC BY 4.0，数据本体需自行准备。

## 3. 训练配置与命令

配置：[数据/增广](configs/dataset.json)、[模型](configs/model.json)、[A/B/C 训练](configs/training.json)、[V2 训练](configs/spatial_imagination.json)。

正式模型使用 **128×128** 单通道累计图，固定 `[0,255]` 画布、边距 4、线宽 3、4 倍抗锯齿。`dataset.json` 的 64×64 是示例配置；训练读取器按 `model.json.image_size=128` 等比例调整边距/线宽后从矢量直接重绘。

通用配置：seed **2026**，batch **4 幅父画作**，梯度累积 **8** 次，有效 batch **32**；AdamW，weight decay **0.01**，梯度裁剪 **1.0**，patience **5**，`num_workers=0`，无学习率调度或 AMP，关闭 TF32。主干每 8 帧分块并启用激活重计算。

| 阶段 | 目标/视图 | 最大 epoch | 学习率 | 选模指标（val_select） |
|---|---|---:|---|---|
| A `warmup` | 干净前缀图像分类，结束后固定目标编码器和训练集标准化统计 | 20 | 主干 `3e-5`，新投影/图像头 `3e-4` | 分类 loss 最小 |
| B `pretrain` | 未来 1/2/3 笔特征差分；干净＋0.5 倍增广预测 | 20 | 主干 `3e-5`，其他训练层 `3e-4` | 干净总 loss 最小 |
| C `finetune` | 时序分类＋0.1 倍预测＋0.5 倍增广分类 | 30 | 主干 `1e-5`，投影/Transformer `1e-4`，头/decoder `3e-4` | 1/2/3/5 笔准确率均值最大 |

训练增广仅用于 `model_train`：每画每 epoch 一视图，约删 35% 整笔且第一笔必留；同一轨迹共享旋转 ±10°、平移各轴 ±5%、缩放 0.9–1.1。A 和非训练集合始终使用干净轨迹。损失、mask 和归一化详见 [复现说明](docs/REPRODUCIBILITY.md)。

按顺序执行完整 A/B/C：

```bash
python scripts/train.py warmup
python scripts/train.py pretrain --init-checkpoint checkpoints/convnext_tiny/warmup/best.pt
python scripts/train.py finetune --init-checkpoint checkpoints/convnext_tiny/pretrain/best.pt
python scripts/evaluate_final.py --output results/reproduced_abc
```

每阶段从上一阶段完成后的 `best.pt` 初始化。恢复同一阶段使用其 `last.pt`，保留优化器、随机数和 shuffle 状态，恢复粒度为完整 epoch：

```bash
python scripts/train.py pretrain --resume checkpoints/convnext_tiny/pretrain/last.pt
```

恢复时数据/配置应一致；`--epochs` 是包含已完成轮数的总数。`--max-steps` / `--limit-per-class` 仅供调试，会标记 `debug_run=true`，不可用于正式复现。

## 4. 已完成实验的参考结果

以下为冻结 A/C 模型在 **4,500 幅 test 画作**上的结果。预算 k 使用前 `min(k,T)` 笔，四档均值只平均 1/2/3/5 笔。

| 观察预算 | A：图像模型 | C：最终时序模型 |
|---|---:|---:|
| 1 笔 | 82.0000% | 80.8444% |
| 2 笔 | 92.4444% | 92.4444% |
| 3 笔 | 95.4444% | 95.9778% |
| 5 笔 | 97.2667% | 97.6889% |
| 四档均值 | 91.7889% | 91.7389% |
| 完整图 | 97.7556% | 98.0889% |

A/B/C 实际完成 **8/20/7** 轮，最佳轮次 **3/19/2**；复现应保留最大轮数及早停规则，不能只训练最佳轮数。配置快照、历史、聚合指标和原权重哈希均在 [冻结实验记录](experiments/reference_abc_20261202/README.md)。

C 四档均值较 A 低 **0.05 个百分点**，按类别分层的整幅画配对 bootstrap 95% 区间约 **[-0.4333, 0.3222] 个百分点**，不能据此声称整体早期识别显著提升。固定种子便于重现实验；原实现未强制所有 CUDA 算子逐位确定，跨 GPU/驱动/系统重训不保证权重字节、最佳轮次或准确率完全相同。

## 5. 首笔优先的空间续画 V2

从同一个 A 阶段 `best.pt` 起步，比较 `baseline`（图像分类）、`auxiliary`（空间辅助监督）、`imagination`（空间候选参与分类）。预算权重 **0.70/0.20/0.07/0.03**，最多 20 轮、patience 5，以 `val_select` **首笔准确率**选模。

```bash
# 完成 A 阶段后依次训练三版本
python scripts/run_imagination_ablation.py
# 中断后恢复时使用
python scripts/run_imagination_ablation.py --resume-existing
# 每版本训练完成并冻结后评估；替换路径可评估其他版本
python scripts/evaluate_imagination.py checkpoints/spatial_imagination_v2/imagination/best.pt --split test --output results/imagination_test.json
```

本次发布时三版本尚未全部训练完，未发布 V2 最终 test 成绩；上表属于已完成 A/B/C 实验。模型与损失详见 [V2 说明](docs/首笔空间想象模型V2.md) 和 [复现说明](docs/REPRODUCIBILITY.md#v2-空间续画对照)。

## 6. 检查与目录

准备好原数据后：

```bash
python -m pip check
python scripts/verify_dataset.py
python -m unittest discover -s tests -v
```

官方预训练检查需要联网或已有缓存；数据连接测试需要原教学子集。

```text
configs/                              数据、模型、训练参数
manifests/                            固定父 ID 划分，无笔画数据
src/                                  数据、模型、损失和训练循环
scripts/                              准备、检查、训练、评估、诊断
tests/                                行为测试
experiments/reference_abc_20261202/    已完成实验配置、历史与聚合指标
docs/REPRODUCIBILITY.md                复现细节
data_all/                             自行提供，Git 忽略
checkpoints/                          本地训练生成，Git 忽略
results/                              本地评估生成，Git 忽略
```

其余文档保留项目设计和历史验收记录，可能提及本机路径、未上传的调试输出或旧方案。执行复现以本 README、`docs/REPRODUCIBILITY.md` 及冻结实验配置为准。
