# SliceWorld 对照与时序连续性增强

日期：2026-12-01。保留用户指定的CNN与因果Transformer；当前主干已升级为官方预训练ConvNeXt-Tiny。本文描述可关闭的连续性训练约束；最新模型输入、显存配置、恢复方法见 [本地启动与ConvNeXt验收](./本地训练启动与ConvNeXt验收.md)。尚未完成全量实验或证明分类收益。

## 1. 当前实现是否有时序建模

有。单帧 CNN 产生 $a_t$ 后，时序输入为：

$$
x_t=W[a_t; a_t-a_{t-1}]+p_t,\qquad
h_t=\operatorname{CausalTransformer}(x_1,\ldots,x_t)_t.
$$

其中 $p_t$ 编码绝对笔画到达顺序；$a_0$ 来自同一个CNN对空白画布的编码。模型依靠全部已观察状态的注意力和相邻特征变化更新 $h_t$。当前ConvNeXt使用帧内LayerNorm，时序使用token内LayerNorm；因果遮罩与这些归一化均不混合未来信息。旧小CNN使用GroupNorm。

原结构的不足是：训练配置只监督未来 1 笔，缺少显式的潜在轨迹连续性目标。因果注意力保证“可以利用历史且不能偷看未来”；它本身不能证明训练后模型有效利用了笔画顺序，也不能保证特征变化合理。

## 2. 实际核对的 SliceWorld 设计

参考 [arXiv:2605.24371v1，第2.1/2.3节](https://arxiv.org/html/2605.24371v1) 及 [公开实现](https://github.com/synlp/SliceWorld/tree/bdbef659f7c05b3f6dba77c075a637e1b54efaf9)，代码固定在 commit `bdbef659f7c05b3f6dba77c075a637e1b54efaf9`。本地只读参考副本位于 `references/SliceWorld/`，来源与文件校验值记录在 `references/sliceworld_review.json`；未运行参考项目代码或下载其权重。

| 核对项 | SliceWorld 中的实现 | 对本项目的启发 |
|---|---|---|
| 序列状态 | 位置编码后的切片特征进入单向 Mamba，形成前缀状态 | 目前因果 Transformer 已满足有序前缀建模，保留当前骨干 |
| 未来监督 | 从 hidden state/world token 预测多个 horizon 的未来绝对特征 | 默认改为同时预测未来 1、2、3 笔的特征差分 |
| 连续性 | 平滑相邻位置的 anatomy factor；`losses.py` 使用平方 L2 | 增加时序连续性，但根据草图新增证据调节平滑强度 |
| 因子监督 | lesion factor 还受到病灶存在标签、稀疏等约束 | 草图没有同类因子标注，当前不将新增读出称为已分离的“解剖/病灶因子” |

SliceWorld 的原始平滑项为 $\|a_t-a_{t-1}\|_2^2$，作用于 anatomy factor；这里的记号属于参考论文，不是本项目 CNN 特征 $a_t$。本项目新增的对齐、变化匹配及证据门控是面向草图的改造，并非原论文公式。

CT 切片沿空间轴有解剖连续先验；草图的一笔可以突然补上关键结构。所有步骤强制接近会惩罚合理的新证据，也可能鼓励常数表征。因此连续性不能只靠无条件缩小相邻特征距离。

## 3. 新增的训练分支

```mermaid
flowchart TD
    I["已到达的累计草图"] --> CNN["可训练 CNN"]
    CNN --> T["当前特征 + 相邻差分 + 位置编码\n因果 Transformer"]
    T --> H["时序状态 h_t：128维"]
    H --> C["15类分类头"]
    H --> P["未来1/2/3笔差分预测"]
    H --> R["训练辅助读出 r_t\nLayerNorm + Linear：128→512"]
    Z["冻结目标 CNN\n固定标准化特征 z_t"] --> A["当前特征对齐"]
    R --> A
    R --> V["相邻变化匹配"]
    Z --> V
    R --> S["小证据变化时加强平滑"]
    Z --> S
```

$r_t$ 将时序状态映射到冻结目标的 512 维坐标系。它不是新输入，也不是使用未来更新的状态；只读取当前 $h_t$，训练损失随后回传至读出、Transformer 与在线 CNN。分类仍直接读取 $h_t$，纯分类推理可以省去这个辅助读出。

### 3.1 当前状态对齐

$$
\mathcal L_{\mathrm{align}}
=\operatorname{ParentMean}\!\left[\operatorname{MeanHuber}(r_t,\operatorname{sg}[z_t])\right].
$$

让读出仍能表达当前可见结构，固定其尺度和意义；平滑的同时，不能只靠把所有 $r_t$ 缩成零来规避约束。它仍然是 MAE 未来预测之外的独立辅助项，不重建被删除的过去笔画。

### 3.2 相邻变化匹配

$$
\mathcal L_{\mathrm{velocity}}
=\operatorname{ParentMean}\!\left[
\operatorname{MeanHuber}(r_{t+1}-r_t,\operatorname{sg}[z_{t+1}-z_t])\right].
$$

要求潜在读出的变化方向与幅度跟随真实新增证据。这里 velocity 仅指离散笔画步之间的差分；数据没有逐笔秒数，不代表人的实际画笔速度。

### 3.3 按证据变化加权的平滑

$$
g_t=\operatorname{sg}\!\left[
\exp\!\left(-\frac{\operatorname{Mean}[(z_{t+1}-z_t)^2]}{\tau}\right)\right],
$$

$$
\mathcal L_{\mathrm{smooth}}
=\operatorname{ParentMean}\!\left[g_t\operatorname{Mean}[(r_{t+1}-r_t)^2]\right],
\qquad \tau=0.25.
$$

新证据很少时 $g_t$ 较大，鼓励状态稳定；真实变化大时 $g_t$ 减小，允许合理跳变。权重只由冻结目标计算并停止梯度，不会让模型通过操纵门控来降低损失。平滑项按有效转换数量平均，不除以 $\sum g_t$，避免门控在短序列中被归一化抵消。

三项按父画作等权计算；padding、空转换不参与。一笔画仍可参加当前对齐与分类，但没有虚假的相邻差分和未来预测。新增连续性约束用于干净自然轨迹；增广在B阶段参与自身未来差分预测，在C阶段参与增广分类。

## 4. 默认目标与消融

当前默认联合监督 `horizons=[1,2,3]`，各 horizon 保留独立有效掩码，短画不要求拥有三笔未来。

```text
regularization = 0.1 * state_alignment
               + 0.1 * temporal_velocity
               + 0.01 * gated_smoothness

阶段 B：loss = future_prediction + 0.5 * augmented_future_prediction + regularization
阶段 C：loss = classification + 0.1 * future_prediction
             + 0.5 * augmented_classification + regularization
```

这些系数是未调优的起始值，位于 `configs/training.json`。`--no-temporal-regularization` 同时关闭三项，`--horizons 1` 恢复单步监督；两个开关可组合形成匹配对照。还可在配置中单独设某项权重为 0。

B阶段按用户最新要求加入增广未来预测，但连续性项仍只约束干净轨迹。增广的目标需用删笔、几何变换后重新生成的前缀计算，不能使用原始未来。`--no-pretrain-augmentation` 可关闭此支路；增广规则与C分类阶段相同。

```powershell
# 使用现有 A 阶段产物启动增强后的 B 阶段
.venv\Scripts\python.exe scripts/train.py pretrain --init-checkpoint checkpoints/convnext_tiny/warmup/best.pt

# 原始目标对照：单步预测 + 关闭新增连续性项
.venv\Scripts\python.exe scripts/train.py pretrain --horizons 1 --no-temporal-regularization --init-checkpoint checkpoints/convnext_tiny/warmup/best.pt --output-dir checkpoints/convnext_tiny/pretrain_single_step_baseline

# 检查状态连续性、历史顺序依赖、因果性和各horizon的零差分基线
.venv\Scripts\python.exe scripts/inspect_temporal.py checkpoints/convnext_tiny/pretrain/best.pt --output results/temporal_diagnostics.json
```

同架构的A阶段/目标空间权重可直接加载；若同架构旧checkpoint仅缺少新 `state_readout`，会明确提示重新初始化。四层小CNN的旧权重不能初始化ConvNeXt，其他主干缺失或意外键仍报错。

## 5. 已检查与尚未证明

初版小CNN连续性实现通过33项行为检查。升级ConvNeXt后新增权重、输入适配、显存与恢复检查，最新总数见 [本地验收](./本地训练启动与ConvNeXt验收.md)。连续性测试覆盖真实跳变降低平滑压力、常数状态受对齐和变化项惩罚、变化方向、NaN padding、父画作等权、单笔画和梯度连接。

GPU 小批量运行记录位于 `results/temporal_smoke/`。B/C 阶段及关闭连续性项的 B 对照均运行 30 张训练画、各 1 个优化步。`diagnostics.json` 在 30 张 `val_select` 画作上检查：固定当前累计图，仅反转历史帧，时序状态确实发生变化；附加未来帧、padding 与前缀重算的最大 logits 数值差异约在 $10^{-7}$ 量级。

历史帧反转是输入依赖诊断，并非自然绘画轨迹。诊断只证明结构存在历史依赖且未观察到未来泄漏，不证明已经学会有效的绘制规律；一个优化步也不足以比较新约束的收益。该调试权重的未来预测尚未优于零差分基线，报告保留实际数值，不作为训练成功结论。正式实验需要匹配预算比较单帧基线、因果时序、三步预测、加连续性约束的分类与预测结果。
