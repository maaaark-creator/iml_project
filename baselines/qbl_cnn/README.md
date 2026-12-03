# Quick, Draw! Early-Stroke Recognition Baseline

这是 CS182 Project 1 的基础实验版本。任务是在一幅 Quick, Draw! 草图尚未画完时，根据当前已经出现的笔画预测其类别。当前方法把累计笔画前缀渲染为图像，再交给一个从头训练的轻量 CNN 分类；不使用预训练模型、RNN、Transformer 或未来笔画信息。

本文档记录了当前正式实验的完整配置与结果，便于组员在相同条件下比较不同方法。数据处理的逐函数说明见 [`docs/数据处理代码讲解.md`](docs/数据处理代码讲解.md)，流程图见 [`docs/数据处理流程图.md`](docs/数据处理流程图.md)。

## 1. 实验摘要

| 项目 | 当前配置 |
|---|---|
| 数据集 | Google Quick, Draw!，从 345 类原始压缩包中选取 15 类 |
| 有效草图数 | 30,000，每类 2,000 |
| 正式训练集 | 18,000，每类 1,200 |
| 模型选择集 | 3,000，每类 200 |
| 测试集 | 4,500，每类 300 |
| 模型输入 | 当前累计笔画渲染成的 `1 x 64 x 64` 灰度图 |
| Encoder | 3-stage CNN，通道数 `32 -> 64 -> 128`，从头训练 |
| 分类头 | Global Average Pooling + Dropout(0.2) + Linear(128, 15) |
| 参数量 | 288,815 个可训练参数 |
| 训练策略 | 每张训练草图在每个 epoch 随机采样一个自然笔画前缀 |
| 优化器 | AdamW，学习率 `1e-3`，weight decay `1e-4` |
| 损失函数 | Cross-Entropy Loss |
| 正式训练 | 最多 20 epochs，batch size 256，seed 2026 |
| 最佳 checkpoint | 第 19 epoch，验证预算平均准确率 83.22% |
| 完整草图测试准确率 | 87.60% |
| 动态提前停止 | 阈值 0.60，准确率 85.36%，平均使用 2.04 笔 |

当前结果来自一次随机种子为 `2026` 的正式训练，而不是多个随机种子的均值。正式横向比较时，所有方法应尽量使用相同的 manifest、测试集和评价代码。

## 2. 数据集与划分

### 2.1 选取类别

当前使用以下 15 类，顺序同时决定标签编号 `0-14`：

```text
airplane, banana, bicycle, butterfly, cactus,
fish, flower, guitar, house, ice cream,
key, scissors, toothbrush, umbrella, wristwatch
```

类别列表保存在 [`selected_categories.txt`](selected_categories.txt)。原始 345 类压缩包位于 `data/archive/01-quickdraw-345.zip`，项目只解出上述 15 个 `.ndjson.gz` 文件。每个类别使用 2,000 张被 Quick, Draw! 标记为 `recognized=true` 的非空草图，共 30,000 张。

### 2.2 数据校验

`quickdraw.prepare_data` 在划分前检查：

- 类别名与源文件是否一致；
- `recognized` 是否为 `true`；
- 草图和笔画是否非空、坐标数组是否合法；
- `key_id` 是否跨类别重复。

项目不预先导出 30,000 个图片文件。训练时根据 manifest 从压缩的 NDJSON 中读取坐标，并在线渲染需要的笔画前缀。

### 2.3 确定性划分

每类 2,000 张草图按照以下数量划分：

| Split | 每类数量 | 总数量 | 当前用途 |
|---|---:|---:|---|
| `model_train` | 1,200 | 18,000 | 训练 CNN |
| `confidence_train` | 200 | 3,000 | 预留给后续置信度模型，当前未使用 |
| `val_cal` | 100 | 1,500 | 预留给后续概率校准，当前未使用 |
| `val_select` | 200 | 3,000 | 选择最佳 epoch 和动态停止阈值 |
| `test` | 300 | 4,500 | 只用于最终测试 |

划分单位是完整草图的 `key_id`，因此同一幅草图的所有前缀一定属于同一个 split，不会出现前缀泄漏。划分过程使用：

```text
SHA256("2026:<key_id>")
```

对每一类内部排序后依次分配到各 split。当前 manifest 的 SHA-256 为：

```text
8978a5eb7dd2a87579def73ac8a4191dd6fba81beb28781f0593f4737de29442
```

如果组员需要进行严格可比实验，应直接使用 [`data/manifests/manifest.csv`](data/manifests/manifest.csv)，或至少确认 manifest hash 相同。

## 3. 前缀生成与图像渲染

对于包含 `T` 笔的草图，第 `t` 个自然前缀只包含原始绘制顺序中的前 `t` 笔：

```text
prefix(t) = stroke 1 + stroke 2 + ... + stroke t
```

渲染配置如下：

| 配置 | 数值 |
|---|---:|
| 输出尺寸 | `64 x 64` |
| 通道数 | 1 |
| 像素范围 | `[0, 1]` |
| 线宽 | 3 pixels |
| 边距 | 2 pixels |
| 超采样倍率 | 4 |

渲染时先在 `256 x 256` 画布上绘制，再使用 LANCZOS 缩小到 `64 x 64`。坐标直接按照官方固定的 `[0, 255]` 坐标系映射，不使用完整草图的包围盒做归一化。因此，渲染第 `t` 个前缀时不会读取未来笔画，也不会通过未来包围盒泄漏信息。

当前没有旋转、平移、缩放、笔画删除等数据增广。唯一的训练期随机性来自前缀长度采样和 DataLoader shuffle。

## 4. 训练方法

### 4.1 随机前缀训练

训练集包含 18,000 张完整草图，但 CNN 的输入是随机前缀。对于一张共有 `T` 笔的草图，每个 epoch 均匀随机采样：

```text
t ~ Uniform({1, 2, ..., T})
```

随后只渲染前 `t` 笔，监督标签仍然是完整草图的类别。因此，每张草图每个 epoch 只产生一个训练样本，但在不同 epoch 中通常会产生不同长度的前缀。这个策略让同一个 CNN 同时学习早期草图和完整草图，而不需要单独训练多个模型。

需要注意：采样是对每张草图的前缀长度均匀，而不是把所有可能前缀展开后统一采样。每张原始草图在一个 epoch 中权重相同。

### 4.2 网络结构

当前 encoder 是一个从头训练的轻量 CNN：

```text
Input: 1 x 64 x 64
  |
  +-- ConvBlock(1, 32)    -> 32 x 32 x 32
  +-- ConvBlock(32, 64)   -> 64 x 16 x 16
  +-- ConvBlock(64, 128)  -> 128 x 8 x 8
  +-- AdaptiveAvgPool2d   -> 128 x 1 x 1
  +-- Flatten             -> 128
  +-- Dropout(0.20)
  +-- Linear(128, 15)     -> 15 logits
```

每个 `ConvBlock` 的内部结构为：

```text
Conv3x3 -> GroupNorm -> ReLU
-> Conv3x3 -> GroupNorm -> ReLU
-> MaxPool2x2
```

卷积层不使用 bias，归一化使用最多 8 组的 GroupNorm。模型共包含 288,815 个可训练参数。没有使用 ImageNet 或其他外部预训练权重，也没有直接编码原始坐标序列。

### 4.3 优化配置

| 超参数 | 数值 |
|---|---:|
| Epochs | 20 |
| Batch size | 256 |
| Optimizer | AdamW |
| Learning rate | `0.001` |
| Weight decay | `0.0001` |
| Loss | CrossEntropyLoss |
| LR scheduler | 无 |
| Early-stopping patience | 5 epochs |
| DataLoader workers | 4 |
| Random seed | 2026 |
| Device | `cuda:0` |
| Mixed precision | CUDA AMP |

每个 epoch 处理 18,000 个随机前缀样本。正式训练共运行 20 个 epoch，没有触发 early stopping，耗时约 212 秒（RTX 5090）。

### 4.4 模型选择

每个 epoch 结束后，模型分别在 `val_select` 上观察前 `1、3、5、8、12` 笔时的准确率。若草图实际笔画数少于预算 `b`，则使用完整草图，即观察 `min(b, T)` 笔。

模型选择分数是这五个准确率的算术平均：

```text
selection_score = mean(acc@1, acc@3, acc@5, acc@8, acc@12)
```

因此，checkpoint 不是只按照完整草图准确率选择，而是兼顾不同绘制阶段。第 19 epoch 得到最高验证分数 83.22%，故最终测试使用本地生成的 `checkpoints/baseline_best.pt`，而不是第 20 epoch 的权重。模型权重不提交到 Git。

第 19 epoch 的验证结果为：

| 笔画预算 | 验证准确率 |
|---:|---:|
| 1 | 69.70% |
| 3 | 84.70% |
| 5 | 86.83% |
| 8 | 87.30% |
| 12 | 87.57% |
| 五项平均 | **83.22%** |

## 5. 评测协议

正式评测对测试集中的每张草图生成从第 1 笔到完整图的所有自然前缀，并采用三种方式报告结果。

### 5.1 固定笔画预算

预算设置为：

```text
b in {1, 2, 3, 4, 5, 8, 12}
```

对包含 `T` 笔的草图，使用第 `min(b, T)` 个前缀预测。

### 5.2 完整草图

使用每张草图的全部 `T` 笔，作为分类性能上限参考。它和固定 12 笔不同，因为少量草图包含 12 笔以上。

### 5.3 动态提前停止

对每个前缀计算最大 softmax 概率：

```text
confidence(t) = max softmax(logits(t))
```

从第 1 笔开始，首次满足 `confidence(t) >= threshold` 时立即输出；如果直到最后一笔仍未达到阈值，则使用完整草图的预测。

阈值候选为 `0.50, 0.55, ..., 0.95`。在 `val_select` 上，先将目标准确率设为该 split 完整图准确率的 95%，再从达到目标的候选中选择平均笔画数最少者。本次选出的阈值为 `0.60`，阈值随后冻结并应用到测试集。

报告指标包括 accuracy、macro F1、每类 recall、平均观察笔画数和平均观察笔画比例。测试集不参与 checkpoint 或阈值选择。

## 6. 正式测试结果

### 6.1 固定预算与完整草图

测试集包含 4,500 张草图，每类恰好 300 张。

| 输入策略 | Accuracy | Macro F1 | 平均观察笔画 | 平均观察比例 |
|---|---:|---:|---:|---:|
| 固定预算 1 | 71.04% | 70.90% | 1.00 | 35.02% |
| 固定预算 2 | 81.04% | 80.80% | 1.88 | 58.35% |
| 固定预算 3 | 84.89% | 84.81% | 2.60 | 73.50% |
| 固定预算 4 | 86.53% | 86.47% | 3.15 | 83.00% |
| 固定预算 5 | 86.91% | 86.87% | 3.57 | 89.11% |
| 固定预算 8 | 87.76% | 87.79% | 4.23 | 96.70% |
| 固定预算 12 | 87.71% | 87.74% | 4.54 | 99.17% |
| 完整草图 | **87.60%** | **87.64%** | 4.68 | 100.00% |

主要观察：

- 第一笔已经达到 71.04%，明显高于 15 类随机猜测的 6.67%。
- 前三笔达到 84.89%，只比完整草图低 2.71 个百分点。
- 4-5 笔以后准确率进入平台期，说明主要类别信息通常已经出现。
- 8 笔结果比完整图高 0.16 个百分点。逐样本比较中，8 笔正确但完整图错误有 40 张，完整图正确但 8 笔错误有 33 张；这个微小差异不应解释为 8 笔必然优于完整图。

### 6.2 动态提前停止

| Threshold | Accuracy | Macro F1 | 平均观察笔画 | 平均观察比例 |
|---:|---:|---:|---:|---:|
| 0.60 | **85.36%** | **85.30%** | **2.04** | **53.36%** |

与完整草图相比，动态策略：

- 准确率下降 2.24 个百分点；
- 平均笔画数从 4.68 降到 2.04，按平均笔画数计算减少约 56.4%；
- 57.1% 的测试草图在第 1 笔停止，77.8% 在前 2 笔内停止；
- 91.44% 的草图最终达到 0.60 阈值，这部分样本准确率为 89.04%；
- 385 张草图从未达到阈值，只能回退到完整图，这部分困难样本准确率为 45.97%。

“平均观察比例”是先计算每张图的 `strokes_seen / total_strokes` 再取平均，因此不等于 `2.04 / 4.68`。

### 6.3 各类别表现

完整草图下表现最好的类别是：

| 类别 | Recall |
|---|---:|
| flower | 97.67% |
| umbrella | 97.33% |
| airplane | 93.00% |
| toothbrush | 92.33% |
| cactus | 92.00% |

相对困难的类别是：

| 类别 | Recall |
|---|---:|
| wristwatch | 66.33% |
| scissors | 74.67% |
| key | 76.00% |
| bicycle | 84.67% |

完整草图最常见的有向混淆包括：`key -> guitar` 29 张、`bicycle -> butterfly` 27 张、`scissors -> butterfly` 25 张、`house -> umbrella` 23 张、`scissors -> flower` 21 张。动态停止对 `guitar` 的影响最大，其 recall 从完整图的 91.33% 降到 80.00%，说明该类别的关键区分笔画往往出现得较晚。

结果文件与图表：

- [`results/baseline/metrics.json`](results/baseline/metrics.json)：所有汇总指标；
- `results/baseline/test_prefix_predictions.csv`：每张测试草图每个前缀的 15 类概率；
- [`figures/baseline/accuracy_by_stroke_budget.png`](figures/baseline/accuracy_by_stroke_budget.png)：准确率-笔画预算曲线；
- [`figures/baseline/confusion_matrix_full.png`](figures/baseline/confusion_matrix_full.png)：完整图归一化混淆矩阵；
- [`figures/baseline/early_prediction_examples.png`](figures/baseline/early_prediction_examples.png)：有效早判与过早错误案例。

## 7. 公平对比时需要统一的条件

组员比较不同模型时，至少应统一以下条件：

1. 使用相同的 15 个类别和标签顺序；
2. 使用相同的 `manifest.csv`，尤其是完全相同的 4,500 张测试草图；
3. 使用相同的固定坐标渲染方式和 `64 x 64` 输入；
4. 前缀必须按照真实笔画顺序累计，不能使用未来笔画或完整图包围盒；
5. 固定预算使用 `min(b, T)`，预算为 `1,2,3,4,5,8,12`；
6. 同时报告 accuracy、macro F1、平均笔画数和平均观察比例；
7. 动态策略的阈值只能在验证集上选择，不能根据测试结果调节；
8. 明确是否使用预训练、数据增广、额外数据和多个随机种子。

当前基线的已知限制是：只运行了一个随机种子；没有报告置信区间；`val_select` 同时用于 checkpoint 选择和动态阈值选择；未使用预留的 `confidence_train` 与 `val_cal`。因此，它适合作为统一基础线，但最终报告若要做严格结论，建议所有候选方法至少运行 3 个随机种子并报告均值和标准差。

## 8. 项目结构

```text
.
|-- configs/baseline.yaml          # 数据、模型、训练、评测配置
|-- data/
|   |-- archive/                   # 原始 345 类 zip
|   |-- raw/                       # 解出的 15 个 ndjson.gz
|   `-- manifests/                 # key_id 级确定性划分
|-- src/quickdraw/
|   |-- prepare_data.py            # 校验数据并生成 manifest
|   |-- render.py                  # 因果前缀渲染
|   |-- data.py                    # 数据读取与前缀采样
|   |-- model.py                   # 轻量 CNN
|   |-- train.py                   # 训练、验证与 early stopping
|   |-- evaluate.py                # 固定预算、动态停止与图表
|   `-- predict.py                 # 单幅草图逐笔预测
|-- tests/                         # 数据、渲染、模型与停止规则测试
|-- docs/                          # 方案与数据处理说明
|-- checkpoints/                   # checkpoint 与训练历史
|-- results/                       # JSON/CSV 评测结果
`-- figures/                       # 曲线、混淆矩阵与案例图
```

## 9. 环境与复现命令

所有命令均从项目根目录执行。推荐 Python 3.12；当前 CUDA 环境使用 PyTorch CUDA 12.8 wheel。

### 9.1 创建环境

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
```

如果没有 `uv`，可使用标准 venv：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### 9.2 解压选定类别

```bash
bash scripts/extract_selected_data.sh
ls data/raw/*.ndjson.gz | wc -l
```

第二条命令应输出 `15`。

### 9.3 创建确定性划分

```bash
python -m quickdraw.prepare_data --config configs/baseline.yaml
```

生成 `data/manifests/manifest.csv` 与 `data/manifests/manifest.summary.json`。

### 9.4 运行测试

```bash
pytest
```

### 9.5 Smoke run

```bash
python -m quickdraw.train \
  --epochs 1 \
  --max-train-samples 64 \
  --max-val-samples 32 \
  --checkpoint checkpoints/smoke.pt
```

### 9.6 正式训练与评测

```bash
python -m quickdraw.train --config configs/baseline.yaml
python -m quickdraw.evaluate --config configs/baseline.yaml
```

训练输出：

```text
checkpoints/baseline_best.pt
checkpoints/baseline_best.history.json
```

评测输出：

```text
results/baseline/metrics.json
results/baseline/test_prefix_predictions.csv
figures/baseline/accuracy_by_stroke_budget.png
figures/baseline/confusion_matrix_full.png
figures/baseline/early_prediction_examples.png
```

### 9.7 单幅草图预测

输入 JSON 可以是官方完整记录，也可以直接是 `drawing` 数组：

```bash
python -m quickdraw.predict example.json --top-k 3
```

输出包含每个自然前缀的预测类别、置信度和 top-3 类别。
