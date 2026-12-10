# CS182 Quick, Draw! Early-Stroke Recognition

本项目用已出现的笔画识别 15 类草图，并比较固定笔画预算和自适应停止。当前主模型是残差 CNN 加笔画几何分支，训练后半程使用较低学习率。

## 数据与方法

数据目录包含课程的 15 个 Quick, Draw! 压缩文件，原始数据来自 Google Creative Lab 的 [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。这里使用课程选出的子集，每类 2,000 幅，共 30,000 幅。

`manifests/` 固定类别映射和原画 ID 级数据划分。所有前缀和增广视图继承原画的划分。主训练集有 18,000 幅，选模验证集有 3,000 幅，独立测试集有 4,500 幅。另有 3,000 幅置信度训练预留集和 1,500 幅校准预留集。读取数据时校验文件哈希、草图 ID、源行号和笔画数。

图像分支把已出现的笔画累积渲染成 64×64 灰度图，使用固定坐标映射。几何分支对每一笔提取路径长度、宽高、起终点距离及转角等特征，编码后汇总所有已见笔画和最新一笔。两个分支的类别分数相加。短画在固定预算下最多看到该画最后一笔。

| 文件 | 职责 |
|---|---|
| `data_pipeline.py` | 数据加载、渲染、笔画特征和前缀抽样 |
| `model.py` | 原版 CNN、残差 CNN、几何、轨迹、多尺度架构 |
| `train.py` | 训练、验证、按七个预算的平均验证准确率选模 |
| `evaluate.py` | 固定预算和自适应停止、逐笔预测、准确率曲线与案例图 |
| `compare_stopping.py` | 比较仅用最高概率及同时要求前两名概率差的停止规则 |
| `experiments/` | 两轮残差对照的验证日志与复现说明 |

## 参考环境与安装

正式实验使用 Windows、Python 3.13 系列、CPU 和 FP32。项目依赖 PyTorch、NumPy、Pillow 和 Matplotlib。`requirements.txt` 记录兼容版本下限。正式运行记录未保存依赖包的精确版本号。

解压提交包，在包含 `train.py`、`evaluate.py` 和 `requirements.txt` 的目录打开终端。

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -c "import sys, torch, numpy, PIL, matplotlib; print(sys.version); print('PyTorch', torch.__version__, 'NumPy', numpy.__version__, 'Pillow', PIL.__version__, 'Matplotlib', matplotlib.__version__, 'CUDA available', torch.cuda.is_available())"
```

也可以运行 `.\.venv\Scripts\Activate.ps1` 激活环境，之后用 `python` 执行命令。

### Linux / macOS

在已安装 Python 3.13 的机器上运行：

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

### Windows 训练与评估

```powershell
& $python train.py --architecture geometry --mode baseline --epochs 10 --late-lr 0.0003 --output runs/geometry_lower_lr
& $python evaluate.py --checkpoint runs/geometry_lower_lr/cnn_baseline.pth --output runs/lower_lr_eval
& $python compare_stopping.py --checkpoint runs/geometry_lower_lr/cnn_baseline.pth --output runs/stopping_comparison
```

训练默认用 seed 2026、batch size 128 和 Adam。每轮对每幅训练画均匀抽一个原始前缀。上面的配置从第 6 轮开始把学习率由 0.001 降至 0.0003。程序自动选择可用的 CUDA 或 CPU。每次运行使用新的输出目录。

本次提交附带正式训练权重和评估产物，可直接加载第 9 轮 checkpoint 进行评估：

```powershell
& $python evaluate.py --checkpoint runs/geometry_submit/cnn_baseline.pth --output runs/recheck_eval
```

| 提交目录 | 内容 |
|---|---|
| [geometry_submit](runs/geometry_submit/) | 正式权重、配置、10 轮训练日志 |
| [geometry_submit_eval](runs/geometry_submit_eval/) | 测试指标、逐笔概率、准确率曲线、3 张早判成功图和 3 张过早错误图 |
| [geometry_submit_stopping](runs/geometry_submit_stopping/) | 停止策略对照表及准确率与平均观察笔数曲线 |

正式运行选择第 9 轮，七预算平均验证准确率为 86.80%，前 1、2 笔验证准确率分别为 74.33% 和 84.57%。在验证集上确定置信度阈值 0.96，随后应用于 4,500 幅测试图。下表列出该次测试结果。

快速检查可在训练和评估命令里分别加 `--smoke`，并使用独立输出目录。

## 已记录结果

用七档笔画预算 `1, 2, 3, 4, 5, 8, 12` 的验证准确率平均值选 checkpoint。

| 配置 | 所选轮次 | 七预算验证均值 | 完整图验证准确率 |
|---|---:|---:|---:|
| 原版 CNN | 10 | 84.89% | 89.07% |
| 残差 CNN | 9 | 85.43% | 89.47% |
| 几何分支，固定学习率 | 7 | 86.26% | 89.83% |
| 几何分支，后期降学习率 | 9 | **86.80%** | **90.67%** |
| 多尺度分支，后期降学习率 | 10 | 86.69% | 90.50% |

几何分支降学习率版在 4,500 幅独立测试图上的已记录结果：

| 测试策略 | 准确率 | 平均笔数 |
|---|---:|---:|
| 固定 1 笔 | 75.13% | 1.000 |
| 固定最多 2 笔 | 84.27% | 1.883 |
| 固定最多 3 笔 | 87.33% | 2.603 |
| 自适应停止 | **90.58%** | **2.584** |
| 完整图 | 90.67% | 4.684 |

自适应停止在最大类别概率超过或等于阈值时提交，否则等待下一笔。画完仍未触发时使用最终预测。默认在验证集选择使平均笔数接近固定三笔的阈值，再冻结到测试集，结果见 `test_metrics.csv`。追加的概率差对照在本次阈值搜索范围内几乎没有改善，结果由 `compare_stopping.py` 输出。

## 其他实验配置

通过 `train.py --architecture` 选择 `baseline`、`residual`、`geometry`、`trajectory` 或 `multiscale`。轨迹分支从每笔按弧长采样 32 个点，用 1D CNN 进行编码。多尺度分支让第二个池化层的图像特征也参与分类。两者都支持原来的评估入口。

通过 `--mode` 选择 `baseline`、`early`、`drop`、`pair-clean` 或 `pair-drop`。比较架构时使用相同训练模式和学习率。ConvNeXt 微调和知识蒸馏属于后续实验。
