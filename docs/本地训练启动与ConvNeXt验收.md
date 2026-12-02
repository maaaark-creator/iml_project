# 本地训练启动：预训练 ConvNeXt-Tiny

更新：2026-12-01。当前默认已改为 `ConvNeXt-Tiny + IMAGENET1K_V1`；全量训练由用户启动，`results/convnext_preflight/` 中只有验收试跑产物。

## 1. 直接启动

在 PowerShell 中执行：

```powershell
Set-Location E:\iml\proj
.venv\Scripts\python.exe scripts/train.py warmup
```

这是正式的A阶段，会加载已经缓存的官方ImageNet权重，使用全部18,000幅 `model_train` 原图的自然前缀进行任务适配。默认最多20个epoch，按 `val_select` 损失早停。结束时选择最佳encoder、复制并冻结独立目标副本，再仅用训练集拟合固定特征标准化。

完成后依次运行：

```powershell
# B：干净与增广轨迹的未来1/2/3笔预测，并施加干净轨迹连续性约束
.venv\Scripts\python.exe scripts/train.py pretrain --init-checkpoint checkpoints/convnext_tiny/warmup/best.pt

# C：分类微调，包含35%删笔与几何增广的分类支路
.venv\Scripts\python.exe scripts/train.py finetune --init-checkpoint checkpoints/convnext_tiny/pretrain/best.pt
```

每个阶段都会打印初始化、epoch开始、训练进度、验证开始与指标。默认不使用测试集来选模型。首轮启动有GPU初始化成本，日志中的短试跑耗时不能直接当作正式每轮耗时承诺。

按用户最新要求，B阶段已默认使用我们确定的35%删笔与几何增广。每轮为每个父画作生成一个新视图，按其保留笔画重新编号，当前与未来目标都由这一视图自身的累计图构成。B总损失为“干净预测 + 0.5×增广预测 + 干净轨迹连续性项”；A和固定目标统计仍只用干净训练画作，验证/测试不增广。日志中的 `augmented_prediction_loss` 与 `augmented_future_pairs` 显示该支路实际参与量；视图仅剩一笔时没有未来目标。`--no-pretrain-augmentation` 可做干净B对照。

## 2. 当前网络与预训练范围

```text
原始矢量笔画
  → 固定画布逐笔累计渲染：1×128×128
  → 统一白底黑线、复制RGB、ImageNet均值/标准差归一化
  → 官方预训练ConvNeXt-Tiny完整卷积主干：768×4×4
  → 新增1×1空间投影：32×4×4，展平512维
  → 拼接当前512维特征与相邻512维差分
  → 1024→128投影 + 绝对笔画位置编码
  → 3层、4头因果Transformer，状态128维
  → 15类分类 / 未来1、2、3笔差分预测 / 训练辅助状态读出
```

预训练只覆盖ConvNeXt卷积主干。空间投影、时序Transformer和各项目头为新增可训练参数。ConvNeXt使用LayerNorm，没有跨帧BatchNorm；当前关闭随机深度，保留时序层dropout=0.1。在线CNN在B/C阶段继续训练，冻结目标副本不更新。

训练输入从矢量直接渲染为128×128，边距4像素、线宽3像素，保留原坐标与笔画顺序。既有64×64示例图和增广矢量文件继续保留；不会把已有小图拉伸后作为训练图。官方权重的RGB归一化在模型内部统一执行，没有中心裁剪或按完整画包围盒重缩放。

权重来源：[Torchvision官方ConvNeXt-Tiny](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.convnext_tiny.html)。本机已缓存：

```text
C:/Users/Dell/.cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth
SHA-256: 983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d
```

测试逐项核对主干参数与该官方权重一致，不是仅配置了预训练名称。新的阶段从checkpoint恢复时不再次下载或覆盖已有任务权重。

## 3. RTX 3060 12GB 的当前设置

| 项目 | 当前值 |
|---|---|
| 单批父画作数 | 4 |
| 梯度累积 | 8批，满窗口等效32幅画 |
| ConvNeXt帧分块 | 每8帧一块 |
| 激活重计算 | 在线CNN训练开启；目标CNN无梯度 |
| 计算精度 | FP32；关闭卷积与矩阵乘法TF32 |
| A/B预训练主干学习率 | 3e-5 |
| A/B新层学习率 | 3e-4 |
| C主干 / 时序与空间投影 / 各头 | 1e-5 / 1e-4 / 3e-4 |
| AdamW weight decay | 0.01 |
| 梯度裁剪 | 1.0 |
| 最大epoch | A/B/C分别20/20/30，patience=5 |
| DataLoader workers | 0，确保Windows与逐epoch在线增广行为明确 |

配置分别位于 `configs/model.json`、`configs/training.json`。长画不截断，额外增广每epoch重新采样；原始与增广轨迹分别补齐。梯度累积窗口按每项损失自身的有效父画作数归一化，保持单笔画、缺少未来目标和尾批次的计权正确。

## 4. 中断与恢复

每个完整epoch结束后会原子保存：

```text
checkpoints/convnext_tiny/<stage>/
  best.pt          当前最佳模型；A阶段完成后包含已校准目标空间
  last.pt          最近完整epoch的模型、优化器、最佳状态、随机数与shuffle状态
  history.json     每轮训练/验证指标
  run_config.json  完整配置、数据指纹、分辨率与输入权重来源
  summary.json     整个阶段正常完成后生成
```

例如恢复A阶段：

```powershell
.venv\Scripts\python.exe scripts/train.py warmup --resume checkpoints/convnext_tiny/warmup/last.pt
```

B/C恢复时使用相同阶段名与对应 `last.pt`。中断在一轮中间时，从最近完整epoch恢复并重跑半轮；若尚未完成第一个epoch，则重新启动该阶段。恢复要求数据、本阶段实际使用的超参数和调试限制不变；仅修改B增广不会使A恢复失效。`--epochs` 可以增加总epoch上限。改变当前阶段实验参数时用新的输出目录启动新的实验。

不同进程GPU浮点运算不保证逐位相同。本次恢复与连续训练的参数最大差异约2.38e-7，随机数与shuffle状态一致；在 `atol=1e-6, rtol=1e-5` 范围内通过比较。详情见 `results/convnext_preflight/resume_verification.json`。

原来的四层小CNN权重不能用于ConvNeXt。小CNN对照配置仍保留在 `configs/model_small_cnn.json`。`results/` 下验收checkpoint标记为 `debug_run=true`，入口会拒绝用它直接启动全量任务；请从上面的正式warmup命令开始。

## 5. 本次检查与修正

当前检查覆盖：

- 50项行为测试：包括预训练参数、灰度/RGB归一化、因果性、目标冻结、未来差分、连续性、重计算、累积、恢复，以及B阶段增广自身目标和边界检查。
- Python编译检查和Ruff静态错误检查通过。
- ConvNeXt A/B/C分别在GPU上完成真实父图小批量更新、验证与checkpoint迁移，使用当前128×128渲染和增广。
- 恢复训练与连续训练进行数值、随机数、shuffle和目标标准化比较。
- 核对全部15类原数据SHA-256、30,000个父ID、五划分互斥；训练与目标统计只使用 `model_train`。
- 最长训练样本的显存、梯度、因果性验收输出到 `results/convnext_preflight/readiness.json`。

最长实测批次的原始笔数为43/43/42/41，增广后为28/28/27/27；完整C阶段损失前向、反向和参数更新通过。该测试的PyTorch已分配张量显存峰值约692MiB，这不是驱动/其他进程占用或缓存保留显存的总和。追加未来、padding及前缀重算的最大输出误差小于1e-6，CNN、时序层、预测头和状态读出梯度均有限且非零，目标副本未更新。

B阶段开启增广后也完成同一最长批次检查，产生483个干净未来预测对和306个增广未来预测对，冻结目标未变。记录见 `results/convnext_preflight/readiness_pretrain_augmented.json`；对应小批量训练记录位于 `results/convnext_preflight/pretrain_augmented/`。

本轮修正了原入口只在阶段结束时保存的缺口，补上逐轮保存与恢复；同时为预训练模型补齐输入适配和参数组学习率，并修正累积窗口与预测验证指标中的有效父图计权。

这些检查用于确认实现和训练流程可运行。尚未做正式全量训练，不能据此判断分类准确率、连续性辅助项收益或最终最优超参数。

复核入口：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe scripts/verify_convnext.py results/convnext_preflight/finetune/best.pt --device cuda
```

依赖版本已写入 `requirements-lock.txt`；本机环境为PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128、NumPy 2.3.5、Pillow 13.0.0。尚未配置独立静态类型检查器或代码覆盖率门槛，验收中的“静态检查”指编译与Ruff错误检查。
