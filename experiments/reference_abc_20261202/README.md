# 已完成 A/B/C 实验记录

这些文件从作者本地已完成的正式 ConvNeXt-Tiny 实验导出；只包含运行配置、训练历史、聚合指标和哈希，不包含原始笔画、图像或权重。

| 文件 | 含义 |
|---|---|
| `artifacts.json` | 原环境、全部数据/配置/划分文件哈希、A/B/C 最佳轮次和权重哈希 |
| `{warmup,pretrain,finetune}/run_config.json` | 每阶段启动时的实际参数快照 |
| `{warmup,pretrain,finetune}/summary.json` | 每阶段完成状态、配置和最佳分数 |
| `{warmup,pretrain,finetune}/history.json` | 8/20/7 轮完整训练/验证历史 |
| `evaluation_metadata.json` | 最终评估时间、模型来源、选模口径和限制 |
| `val_select_summary.json` | 3,000 幅验证画作的聚合评估指标 |
| `test_summary.json` | 4,500 幅 test 画作的聚合评估指标 |
| `key_findings.json` | 主要测试结果的紧凑记录 |

原实验从 A 的 epoch 3、B 的 epoch 19、C 的 epoch 2 取最佳权重，三阶段分别训练至 epoch 8、20、7。A/B 按验证 loss 选模，C 按验证集 1/2/3/5 笔准确率均值选模。`run_config.json` 为启动快照，其中 `stage_complete=false` 不表示实验未完成；完成状态见 `summary.json`。

导出时将作者绝对项目路径改为仓库内相对路径，保留所有数值和参数。训练产生的实际权重、优化器状态和逐样本概率没有上传。`artifacts.json` 内的权重哈希用于标识原结果的来源，不要求不同环境重训产物具有相同字节。

最终 test 的 A/C 四档均值分别为 **91.7889% / 91.7389%**，完整图准确率 **97.7556% / 98.0889%**。首笔 C 低于 A，不能宣称整体早期识别显著提升。此处是已完成 A/B/C 的记录；V2 结果不在此目录。

执行流程见 [项目 README](../../README.md) 与 [复现说明](../../docs/REPRODUCIBILITY.md)。
