# 预训练 ConvNeXt + 未来差分 MAE + 因果 Transformer

2026-12-01，按用户最新要求，默认视觉编码器升级为 **ConvNeXt-Tiny + 官方 ImageNet-1K 预训练权重**。保留未来1/2/3笔联合预测、因果 Transformer 及连续性约束。本轮仅做训练前验收与小批量试跑，全量训练由用户在本地启动。最新命令与检查结果见 [本地训练启动说明](./本地训练启动与ConvNeXt验收.md)。

## 1. 已实现结构

```mermaid
flowchart LR
    I["矢量笔画直接渲染 I_t\n1×128×128"] --> CNN["共享 ConvNeXt-Tiny\n官方预训练 + LayerNorm"]
    CNN --> A["空间投影\n32×4×4 → 512维 a_t"]
    A --> X["拼接 a_t 与 a_t-a_(t-1)\n1024 → 128维"]
    X --> P["绝对笔画索引编码"]
    P --> T["3层因果 Transformer\n4头 / FFN 512"]
    T --> H["128维状态 h_t"]
    H --> C["分类头\n15类 logits"]
    H --> F["当前状态 + horizon embedding\n两层MLP → 512维未来差分"]
    H --> R["时序状态读出 r_t\n128→512维"]
    Z["冻结的独立 CNN 副本\n固定通道均值与标准差"] --> D["训练目标 z_(t+k)-z_t"]
    F --> L["逐画作平均的 Huber 损失"]
    D --> L
    R --> REG["当前对齐 + 相邻变化匹配\n按真实证据变化调节平滑"]
    Z --> REG
```

ConvNeXt-Tiny 保留完整官方卷积主干，四个 stage 的 block 数量为 3/3/9/3，使用深度卷积、LayerNorm 和逐位置通道 MLP；它仍是 CNN。官方 1000 类分类器被移除，增加本项目的 1×1 空间投影。主干来自 `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`；新投影、时序网络与项目各头需在本数据上训练。

| 位置 | 张量形状，不含 batch/time |
|---|---|
| 矢量重渲染输入图 | `1×128×128` |
| 反色、复制RGB并标准化 | `3×128×128` |
| ConvNeXt stage 1 | `96×32×32` |
| ConvNeXt stage 2 | `192×16×16` |
| ConvNeXt stage 3 | `384×8×8` |
| ConvNeXt stage 4 | `768×4×4` |
| 1×1 空间投影 | `32×4×4` |
| 展平视觉特征 | `512` |
| 当前特征与相邻差分拼接 | `1024` |
| 时序输入投影 | `128` |
| 3层因果 Transformer 输出 | `128` |
| 分类 logits | `15` |
| 每个 horizon 的预测差分 | `512` |

第 1 步的观测差分是 `E_theta(I_1)-E_theta(空白画布)`，不会把空白画布编码随意替换为零向量。CNN 对有效帧独立处理；没有 BatchNorm，没有视觉 Transformer。空间位置通过固定网格与展平顺序保留。旧的四层小 CNN 仅保留在 `configs/model_small_cnn.json`，用于轻量对照和旧权重读取。

MAE 指实施方案中的“只预测未来后缀的特征差分”训练目标。没有重建过去缺失笔画的目标，没有像素重建头，也不会将真实未来帧送入在线时序状态。

## 2. 输入、补齐与因果性

```python
from src.models import ModelConfig, SketchModel
from src.train.engine import seed_everything

seed_everything(2026)  # 同时固定严格FP32计算，禁用卷积和矩阵乘法的TF32
model = SketchModel(ModelConfig.load("configs/model.json"))
# frames: float32 [B,T,1,128,128]，背景0、墨迹1
# valid_steps: bool [B,T]，真值为从开头连续出现的有效步，其余为右侧padding
output = model(frames, valid_steps)
# output.features:      [B,T,512]
# output.observed_delta:[B,T,512]
# output.states:        [B,T,128]
# output.logits:        [B,T,15]
# output.future_deltas: [B,T,3,512]，索引0/1/2分别代表未来1/2/3笔
# output.state_features:[B,T,512]，当前时序状态在固定目标坐标中的读出
```

时间注意力同时使用上三角禁止访问掩码和补齐掩码；归一化只在当前帧或当前 token 内计算。位置编码为绝对到达索引 `1,2,...` 的正弦编码，不使用 `t/T`、真实剩余长度或结束时刻。无效 padding 图像不会进入 CNN。模型前向函数不接收真实类别。

训练入口固定使用 FP32 并关闭 cuDNN/CUDA matmul 的 TF32。GPU 排查确认，cuDNN 默认 TF32 会使同一帧在不同帧批量大小下出现约 `1e-4` 的特征数值差异；关闭后通过严格前缀等价检查。这是卷积计算精度问题，替换未来帧检查本身没有观察到泄漏；对应 GPU 回归测试已加入。

训练时可以并行输入完整序列，因果遮罩保证每个状态只依赖它之前已经到达的帧。纯分类可调用 `model(frames, valid_steps, predict_future=False)`；读取有效步 logits 并 softmax，所有有效前缀均有分类结果。当前没有实现 KV cache；流式使用时可对截至当前的前缀重算，后续再做等价的缓存加速。

## 3. 目标副本与损失

`FrozenTargetEncoder` 与在线 CNN 是独立参数副本，只有目标分支使用 `no_grad`。预热后复制并冻结目标 CNN，再仅在 `model_train` 的自然前缀上估计每个输出通道的均值、标准差；每幅父画作等权，空间位置在通道内统计，标准差下界 `1e-4`。复制版本、标准化缓冲区和 SHA-256 指纹一同保存。

未来第 k 笔的目标是 `z[t+k]-z[t]`。预测头直接读取当前 `h_t` 与 horizon embedding，输出可正可负的 512 维差分，不输入真实未来。预测 Huber 先在特征维平均，再对各父画作的全部有效 `(t,k)` 对平均，最后对有有效未来的父画作平均。每个 horizon 独立掩码；一笔画跳过未来损失，仍参与分类。

分类损失同样先在单幅画的有效步平均，再在父画作之间平均。分类微调默认：

```text
regularization = 0.1 * state_alignment + 0.1 * temporal_velocity + 0.01 * gated_smoothness
loss_B = future_prediction + 0.5 * augmented_future_prediction + regularization
loss_C = clean_classification + 0.1 * future_prediction + 0.5 * augmented_classification + regularization
augmented_classification 使用 label_smoothing=0.05
```

CNN、时序投影、因果 Transformer 和差分 decoder 都会从未来预测损失中获得梯度。目标副本不进入任何优化器，不随主模型的 `.train()` 切换到训练模式，也不在 B/C 阶段同步更新。

新增的 `state_readout` 将 128 维状态映射为 512 维 $r_t$：先对齐冻结目标 $z_t$，再匹配相邻变化，并在真实证据变化较小时加强平滑，避免单纯把所有特征压成常数。连续性梯度更新 CNN、Transformer 与读出；分类仍读取原始 $h_t$。新增项仅用于干净轨迹，所有系数均为未调优起始值。具体公式、与 SliceWorld 的区别及诊断方式见 [连续性说明](./SliceWorld对照与时序连续性增强.md)。

## 4. 数据连接

`SketchPrefixDataset` 从已有五划分 manifest 读取父画作，核对源文件 SHA-256、ID、类别和笔数，渲染所有逐笔前缀，不裁剪到五笔。

训练根据 `configs/model.json` 直接将矢量笔画渲染为128×128，原64×64示例文件仍可阅读，不会作为放大训练图使用。边距与线宽随分辨率等比例变化。数据仍按黑底白墨迹保存；进入 ConvNeXt 时统一变为白底黑墨迹、复制为 RGB，并采用 ImageNet mean/std 标准化。不使用官方评估流程里的中心裁剪，避免改变固定画布或裁掉草图。

B/C阶段对 `model_train` 在线生成一个增广视图：约35%整笔删除、保留首笔，叠加±10°旋转、±5%平移与0.9–1.1倍缩放。参数按父ID和epoch可复现，同一轨迹共用参数。B同时训练干净与增广的未来差分；C使用增广分类支路。A预热、固定目标统计、验证和测试使用干净轨迹。

B的增广目标为 `target_encoder(I_aug[t+k])-target_encoder(I_aug[t])`，其中 `I_aug` 已按删笔后的新顺序和同一几何参数渲染；使用A阶段固定的同一目标副本和标准化，目标不参与反传。单笔增广轨迹跳过预测，干净支路和分类后续照常使用。当前时序连续性项仍只约束自然干净轨迹，避免同时改变多项设计。

原始和增广序列分别动态右补齐。几何裁剪导致完全没有墨迹的少量增广前缀仍保留在时序中，但通过 `augmented_loss_mask` 排除其增广分类监督；干净分支保留原父图。

## 5. 正式训练命令

在 `E:/iml/proj` 下执行，无需激活环境：

```powershell
# A：预热CNN图像分类；选择验证损失最小的encoder后，冻结目标副本并拟合固定标准化
.venv\Scripts\python.exe scripts/train.py warmup

# B：干净+增广轨迹的未来1/2/3笔预测，加干净轨迹连续性约束
.venv\Scripts\python.exe scripts/train.py pretrain --init-checkpoint checkpoints/convnext_tiny/warmup/best.pt

# C：分类微调；保留小权重预测正则，使用干净与增广两条分类支路
.venv\Scripts\python.exe scripts/train.py finetune --init-checkpoint checkpoints/convnext_tiny/pretrain/best.pt
```

当前 B/C 默认联合监督 `--horizons 1 2 3`。`--horizons 1` 可做单步对照；`--no-temporal-regularization` 可关闭新增的三项约束。两个开关可组合，便于匹配训练预算比较。

B的增广预测权重默认0.5，配置键为 `pretrain.augmentation_prediction_weight`；`--no-pretrain-augmentation` 可关闭。验证仍仅使用自然干净前缀。改变B的配置不影响A恢复检查；同一B运行恢复要求其增广设置保持一致。

`configs/model.json` 定义网络规模；`configs/training.json` 定义训练参数。当前每批4幅画、累积8批，满窗口等效32幅画。A/B的预训练主干学习率3e-5，新层3e-4；C主干1e-5、时序与空间投影1e-4、各头3e-4。A/B/C分别最多20/20/30 epoch，AdamW、weight decay 0.01、梯度裁剪1.0。ConvNeXt每8帧分块，并对在线训练分支启用激活重计算；目标分支不保存反向激活。Windows初始 `num_workers=0`。检测到CUDA自动使用GPU。

A/B 按 `val_select` 对应损失选最佳状态，C 按 1/2/3/5 笔预算的平均分类准确率选最佳状态，并记录完整画作准确率、macro F1。训练与固定目标统计只使用 `model_train`；没有读取测试集用于选择权重或超参数。

每轮原子保存 `best.pt`、`last.pt` 与 `history.json`；阶段完成后生成 `summary.json`。`--init-checkpoint` 用于阶段迁移，`--resume 路径/last.pt` 恢复同一阶段上一个完整epoch的模型、优化器、最佳状态、随机数和shuffle状态。中断的半轮会重跑。A阶段完成校准后的 `best.pt` 才能供B阶段使用；没有校准的中间权重会被拒绝。详见 [本地启动说明](./本地训练启动与ConvNeXt验收.md)。

## 6. 本轮验证与运行环境

- 已通过50项行为检查，涵盖官方权重、输入适配、重计算、恢复、B阶段增广自身目标、有效未来掩码与干净验证等。
- `results/convnext_preflight/` 保存本次ConvNeXt GPU训练前验收记录；旧的 `results/model_smoke/`、`results/temporal_smoke/` 属于之前小CNN的调试产物，不能用作ConvNeXt初始权重。
- 所有验收试跑均标记 `debug_run=true`；入口拒绝用调试权重直接启动全量训练。正式训练从官方预训练的A阶段开始。
- 本地独立环境使用Python 3.12、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128、NumPy 2.3.5、Pillow 13.0.0，见 `requirements-lock.txt`。

复核命令：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

重建同版本环境时，先用 `uv venv --python 3.12 .venv`，再安装官方 CUDA wheel 与其余依赖：

```powershell
uv pip install --python .venv\Scripts\python.exe torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

接口与权重核对：[官方ConvNeXt-Tiny文档](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.convnext_tiny.html)、[MultiheadAttention文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.MultiheadAttention.html)、[官方安装命令](https://pytorch.org/get-started/previous-versions/)。
