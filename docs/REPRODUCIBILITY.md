# 复现说明

本文的基准是 `experiments/reference_abc_20261202/` 中已完成的 ConvNeXt-Tiny A/B/C 实验。V2 是另一条训练路线，不能将旧实验的测试成绩当作 V2 成绩。

## 数据版本与目录

数据来自 Google 的 [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) simplified NDJSON，数据许可为 CC BY 4.0。原教学子集按官方原顺序取每类前 2,000 条 `recognized=true`、非空、类内 `key_id` 唯一的画作，再保留 `selected_categories.txt` 的 15 类。

本仓库不提供下载或重分配数据。将原项目同一份 15 个 `.ndjson.gz` 放在根目录 `data_all/`，包括文件名含空格的 `ice cream.ndjson.gz`。每行应保留原始 `key_id`、`word`、`recognized`、`drawing` 等字段；`drawing[j]=[x序列,y序列]` 是第 j+1 笔，坐标位于 `[0,255]`。

`docs/dataset_selection_audit.json` 记录每类数据量、源文件 SHA-256、笔画统计与类别映射。该文件是初始数据审计，内含的 `split_plan_only` 仅为历史方案；最终划分以 `manifests/label_map.json` 和五个 manifest 为准。源文件 SHA-256 校验的是**压缩后的完整字节**；重压缩、改变行序或重新抽取另一份 2,000 张均会校验失败。

`manifests/*.ndjson` 无 `drawing`，仅保留父 ID、类别、所属集合、源文件相对路径、1 起始源行号、源压缩文件哈希与笔数。每个源记录的所有前缀和增广共享父 `key_id`，不跨集合。

## 固定划分算法

类别 ID 为 `selected_categories.txt` 的非空行号减 1。对每类全部 2,000 幅画：

```python
records.sort(key=lambda row: hashlib.sha256(
    f"2026:{str(row['key_id'])}".encode("utf-8")
).hexdigest())
model_train      = records[0:1200]
confidence_train = records[1200:1400]
val_cal          = records[1400:1500]
val_select       = records[1500:1700]
test             = records[1700:2000]
```

顺序不能交换。总量分别为 18,000、3,000、1,500、3,000、4,500，五个集合两两互斥。当前 A/B/C 与 V2 只用 `model_train` 更新参数，用 `val_select` 早停；`confidence_train` 和 `val_cal` 是预留集合，未参与这些实验的训练、统计校准或选模。

直接使用仓库提供的固定清单并运行：

```bash
python scripts/verify_dataset.py --output results/dataset_verification.json
```

该命令读取全部 30,000 条原始记录，检查 15 个源文件哈希、类别顺序、坐标、识别标记和 ID 唯一性；按原算法重算五份清单，再逐条核对现有 manifest（包括源行号）、集合隔离和冻结文件指纹。它不修改数据和划分。

如需重建原始 manifest 与 epoch 0 的增广展示，可执行 `python scripts/prepare_dataset.py --epoch 0`；这会写入 `manifests/`、`data_augmented/`、`results/`、`figures/`。正式训练不依赖这些离线增广文件，而是按 epoch 在线生成；**复现原结果不要修改 seed、划分或增广参数**。`.gitattributes` 保留配置与 manifest 的原始字节，避免跨平台换行符改变实验指纹，尤其是原 `configs/dataset.json` 使用 CRLF。

## 渲染与因果输入

每幅画从第一笔开始生成所有累计前缀：`I_t=max(I_(t-1),render(s_t))`。正式 ConvNeXt 模型使用固定画布 `[0,255]` 直接重绘成 **128×128** 单通道图，边距 **4**、线宽 **3**、抗锯齿倍数 **4**。背景 0、墨迹 1；进入 ConvNeXt 时反色、复制成 3 通道，并使用 ImageNet mean/std 标准化。

`configs/dataset.json` 的 size/margin/line_width 为 64/2/1.5，供数据示例使用；`SketchPrefixDataset(..., image_size=128)` 按比例将边距/线宽变为 4/3，再从矢量重绘。不要将 64 像素 PNG 放大后当成等价输入。

不用完整画作或当前前缀的包围盒重新缩放、居中。A 仅用当前累计图分类，B/C 使用严格因果的历史前缀。总笔数只用于数据管理、padding mask 和离线评估索引，不作为在线的类别预测特征。所有序列 padding 都有有效步掩码。

## 训练增广

只对 `model_train` 增广。每父画作每 epoch 产生一个视图；删笔数 `min(T-1, floor(0.35*T+0.5))`，第一笔必留，从其余笔中抽取并保留剩余笔的相对顺序。单笔画不删空。随机性由固定 seed、epoch 和父 ID 决定，同 epoch 可复现，跨 epoch 重采样。

每条增广轨迹独立抽取旋转 `[-10°,10°]`、横纵平移各 `[-0.05,0.05]` 画布比例、等比例缩放 `[0.9,1.1]`；中心 `(127.5,127.5)` 固定，所有前缀沿用同一个几何变换，超出画布部分裁剪。没有镜像或逐帧独立抖动。

A 不增广。B 的干净与增广轨迹分别重算前缀和未来差分目标，增广预测损失相对权重 0.5。C 保留干净分类并加入 0.5 倍增广分类，增广标签平滑 0.05；未来预测权重 0.1，沿用干净分支。非训练集合始终不增广。

## 环境与随机性

原环境：Windows、Python 3.12.14、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128、NumPy 2.3.5、Pillow 13.0.0，RTX 3060；完整已安装包版本见根目录 `requirements-lock.txt`。安装参考 [官方 PyTorch 历史版本页](https://pytorch.org/get-started/previous-versions/)。

```bash
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

如果只在 CPU 检查代码和小规模运行，Windows/Linux 可安装：

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 Pillow==13.0.0
```

CPU 版不是原 GPU 训练环境，不提供相同运行时间或逐位一致保证。正式训练会下载官方 ImageNet 权重，默认缓存于 `torch.hub.get_dir()/checkpoints/convnext_tiny-983f1562.pth`。该官方文件的原 SHA-256 为 `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`。

Python、NumPy、PyTorch CPU/CUDA 和 DataLoader shuffle 的 seed 均为 2026。关闭 cuDNN 和 matmul TF32，训练为 FP32，无 AMP；未调用 `torch.use_deterministic_algorithms(True)`，因此跨驱动、GPU、系统重训不保证逐位一致。不要为追求“完全一致”悄悄更改原训练算法后仍标作原实验。

## A/B/C 配置与选模

配置由 `configs/model.json` 和 `configs/training.json` 控制。正式模型是官方预训练 ConvNeXt-Tiny，768→32 的空间投影、4×4 网格得到 512 维帧特征；3 层、4 头、128 维因果 Transformer，feedforward 512、dropout 0.1；decoder hidden 256，horizon embedding 32，15 类输出。

通用参数为 batch_size 4 幅画作、accumulation_steps 8、有效 batch 32、num_workers 0；AdamW 默认 betas=(0.9,0.999)、eps=1e-8，weight_decay=0.01，梯度裁剪范数 1.0，没有学习率调度。ConvNeXt 每 8 帧分块并启用激活重计算。

| 阶段 | 最大 epoch | 主干学习率 | 其余学习率 | 最佳权重 |
|---|---:|---:|---|---|
| A warmup | 20 | 3e-5 | 新空间投影和图像头 3e-4 | val_select loss 最小 |
| B pretrain | 20 | 3e-5 | 投影、时序模块、decoder、读出头 3e-4 | 干净 val_select 总 loss 最小 |
| C finetune | 30 | 1e-5 | 投影/Transformer 1e-4；分类头/decoder/读出头 3e-4 | val_select 的 1/2/3/5 笔准确率均值最大 |

三个阶段均连续 5 轮无严格改善早停。A 训练后加载其最佳权重，将目标编码器从图像编码器复制并冻结，仅用 18,000 幅干净训练画作校准通道标准化统计；B/C 继承相同固定目标空间，未使用验证或测试数据计算该统计量。

B/C 的连续性项由 `temporal_regularization` 控制：状态对齐 0.1、变化匹配 0.1、证据门控平滑 0.01、温度 0.25；未来 horizon 为 1/2/3，采用 Huber 差分损失。分类和预测都按父画作归一化，避免长画作仅因前缀更多而占据更高权重。具体有效未来 mask、单笔画边界见 `src/train/losses.py` 和 `src/train/engine.py`。

```bash
python scripts/train.py warmup
python scripts/train.py pretrain --init-checkpoint checkpoints/convnext_tiny/warmup/best.pt
python scripts/train.py finetune --init-checkpoint checkpoints/convnext_tiny/pretrain/best.pt
```

原实验实际完成轮数 **8/20/7**，保存的最佳轮数 **3/19/2**。以最大轮数和原早停规则重跑，不要手动将 `--epochs` 改成最佳轮数；A 的结束和目标校准会影响后续阶段。

`--init-checkpoint` 表示开始新阶段；`--resume .../last.pt` 表示恢复同阶段。`last.pt` 包含优化器、CPU/CUDA/Python/NumPy RNG 和 shuffle 状态；恢复粒度为完整 epoch。默认拒绝覆盖已有权重。恢复时配置、数据指纹、调试限制必须一致，`--epochs` 是总轮数，不是额外轮数。正式复现不得使用 `--max-steps` 或 `--limit-per-class`，调试产物带 `debug_run=true`。

## 最终评估与结果口径

训练完成后：

```bash
python scripts/evaluate_final.py --output results/reproduced_abc
```

脚本先在 `val_select` 重现两个 checkpoint 内记录的五项准确率，再在 `test` 评估；默认加载 A/C 的 `best.pt`，可通过 `--baseline-checkpoint`、`--final-checkpoint` 指定另一轮同结构实验。它拒绝调试或未完成权重，并核对数据配置指纹。`--device cpu` 可用；可加 `--galleries` 额外渲染验证集错例，指标计算不依赖系统中文字体。

输出 `final_report.json`、`{val_select,test}_summary.json`、逐画作索引和前缀概率，全部在本地 `results/`，不入 Git。聚合指标包括每预算准确率、完整图准确率、macro-F1、混淆矩阵和四档均值。

对预算 k 使用每幅画作前 `min(k,T)` 笔累计图；即短画在预算达到其总笔数后使用完整图。四档均值为 **(acc@1+acc@2+acc@3+acc@5)/4**，不包含 full。样本单位为独立父画作；配对 bootstrap 在每类内部重采样完整画作并同时保留其全部预算，seed=20261202、2,000 次。它只描述画作抽样差异，不代表多训练种子不确定性。

参考 test：A/C 四档均值 0.9178888889 / 0.9173888889，首笔 0.8200000000 / 0.8084444444，完整图 0.9775555556 / 0.9808888889。C−A 的四档均值差为 -0.05 个百分点，95% 区间 [-0.4333333,0.3222222] 个百分点。A 和 C 选模指标不同；这些结果不足以声称严格公平对照下的整体早期收益。

冻结记录在 `experiments/reference_abc_20261202/`：原始阶段配置、summary、全 epoch 训练历史、聚合验证/测试指标以及权重 SHA-256。权重本体未上传；原权重 SHA 是来源标识，**不是要求另一台机器重训后得到相同的 `.pt` 文件字节**。

## V2 空间续画对照

入口 `scripts/run_imagination_ablation.py`，配置 `configs/spatial_imagination.json`，详见 `docs/首笔空间想象模型V2.md`。先完成 A 并得到 `warmup/best.pt`，再依次运行三版本：

```bash
python scripts/run_imagination_ablation.py
python scripts/run_imagination_ablation.py --resume-existing
```

第一条开始新对照，第二条用于中断恢复，按实际情况选择。版本分别为图像分类 `baseline`、空间预测辅助训练 `auxiliary`、候选布局参与推理 `imagination`。三个版本共用同一个 A 权重、父 ID 划分、随机种子和首笔权重。

参数：6 个候选、3 个未来笔画、每笔 16 点、候选栅格 32×32；prefix_budgets=[1,2,3,5]，prefix_weights=[0.7,0.2,0.07,0.03]，增广相对权重 0.5，prediction_weight=0.2，count_weight=0.1。AdamW 的主干/已有投影及分类头/新增层学习率为 3e-6 / 1e-5 / 3e-4；batch 4、累积 8、最大 20 轮、patience 5，以干净 `val_select` 的首笔准确率选模。

每个版本正式训练完成并冻结后可评估：

```bash
python scripts/evaluate_imagination.py checkpoints/spatial_imagination_v2/imagination/best.pt --split test --output results/imagination_test.json
```

替换路径可评估其他版本；`--split val_select` 可核对已记录的验证指标。该入口读取 checkpoint 内的 V2 配置，不根据 test 指标挑选 epoch。发布时三版本尚未全部训练完，仓库不报告 V2 最终 test 成绩。

## 验证与常见问题

```bash
python -m pip check
python scripts/verify_dataset.py
python -m unittest discover -s tests -v
```

模型测试会检查官方预训练权重、前缀因果性、padding、梯度累积、RNG 恢复、删笔/几何一致性、未来 mask 和空间候选分类路径。数据连接测试需要原子集；首次预训练测试需要联网或已有官方权重缓存。

- 源文件哈希不一致：确认取得原项目同一份压缩子集，未重新压缩、改行序或换取样本；不要删除校验后混报为原实验。
- 找不到 A 阶段权重：从 `warmup` 开始训练；本仓库未分发作者 checkpoint。
- 提示目录有权重：用同阶段 `--resume`，或为新实验指定独立 `--output-dir`。
- 显存不足：正式参考配置为单卡 batch 4、累积 8、分块 8、激活重计算；改 batch/累积可运行新实验，但需报告变化，不能承诺完全相同重训轨迹。
