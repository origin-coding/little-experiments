# 001 — 标签噪声记忆

[English](README.md) | 简体中文

完整报告：[English](REPORT.md) | [简体中文](REPORT.zh-CN.md)

这是一个小型、可复现的研究实验，用于观察卷积神经网络如何从学习可泛化模式，逐渐转向记忆人为制造的错误标签。

实验在 Fashion-MNIST 上使用一个固定的小型 CNN，只改变训练标签中的对称噪声比例。主要目标不是获得最高分类准确率，也不是比较抗噪算法，而是记录训练过程中的以下转变：

```text
模式学习
   ↓
泛化性能达到峰值
   ↓
错误标签记忆
```

## 主要结论

- 在含噪训练中，模型首先学习能够泛化到干净验证集和测试集的视觉模式，之后才越来越多地拟合人为错误标签。
- 噪声比例越高，验证准确率平均越早达到峰值：0%、10%、20% 和 40% 噪声条件下分别约为第 15.0、8.3、7.3 和 6.0 轮。
- 训练继续进行时，错误标签记忆准确率持续上升，而污染样本上的原始标签准确率和干净验证准确率下降。这说明训练目标仍在被优化，但优化方向逐渐偏离了可泛化模式。
- 验证集选择的最佳检查点受到噪声的影响相对温和；训练 30 轮后的验证性能则随噪声明显恶化。40% 噪声下，最佳检查点的官方测试准确率仍为
  89.38%，但最后一轮验证准确率已降至 62.96%。
- 更高噪声并不意味着模型会在固定的 30 轮内更完整地记住每一个错误样本。40%
  噪声下需要拟合的错误样本更多，最终的错误标签准确率反而低于较低噪声条件，但整体泛化损失更加严重。

这些结论仅描述本实验中的 Fashion-MNIST、固定 CNN、对称标签噪声和 30 轮训练设置，不应直接推广为所有数据集与模型的普遍结论。

## 核心图表

图中的实线或点表示三个训练种子的均值，阴影或误差线表示一个样本标准差。

### 整体训练动态

![不同标签噪声比例下的训练动态](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/training_dynamics.png)

所有条件都能较快学习干净样本。对于被污染样本，模型早期仍倾向于预测原始类别；进入训练后期后，错误标签准确率上升，原始标签准确率与验证准确率下降。

### 记忆转换过程

![模式学习、泛化峰值与错误标签记忆](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/memorization_transition.png)

含噪条件呈现出“模式学习 → 泛化峰值 → 错误标签记忆”的连续过程。错误标签准确率超过原始标签准确率平均出现在第 18 至 20
轮左右，明显晚于验证集选择的最佳检查点。

### 泛化性能与检查点时机

![不同噪声比例下的泛化性能与最佳检查点](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/generalization_summary.png)

随着噪声增加，最佳验证准确率和最佳检查点的测试准确率缓慢下降，但最后一轮验证准确率大幅下降。较高噪声也使验证集选择的最佳检查点更早出现。

## 研究问题

主研究问题是：

> 增加合成标签噪声会如何影响神经网络从学习可泛化模式转向记忆错误标签的过程？

具体关注以下问题：

1. 模型学习干净训练样本的速度如何？
2. 模型何时开始明显拟合错误训练标签？
3. 错误标签记忆增强时，干净验证性能如何变化？
4. 噪声比例如何影响泛化峰值的时间和训练后期的性能？
5. 最佳泛化检查点是否早于明显的错误标签记忆？

## 实验设计

| 项目           | 设置                                          |
|----------------|-----------------------------------------------|
| 数据集         | Fashion-MNIST                                 |
| 官方训练集划分 | 50,000 个训练样本 / 10,000 个验证样本         |
| 官方测试集     | 10,000 个干净样本，仅用于最终评估             |
| 标签噪声       | 0%、10%、20%、40% 对称标签噪声                |
| 模型           | 固定两层卷积 `SmallCNN`，421,642 个可训练参数 |
| 优化器         | Adam                                          |
| 学习率         | 0.001                                         |
| Batch size     | 128                                           |
| 正式训练轮数   | 30 epochs                                     |
| 数据种子       | `data_seed = 2025`                            |
| 训练种子       | `train_seed ∈ {0, 1, 2}`                      |
| 正式运行数量   | 4 个噪声条件 × 3 个训练种子 = 12 次           |
| 检查点选择     | 每次运行中验证准确率最高的 epoch              |
| 正式运行设备   | Intel XPU                                     |
| 支持的设备     | Intel XPU，CPU 回退                           |

除了标签噪声比例和用于重复实验的训练种子，数据划分、预处理、模型、优化器、学习率、batch size、训练轮数与评估方法均保持不变。

### 数据划分与测试集隔离

Fashion-MNIST 的官方训练集包含 60,000 个样本，本实验通过 `data_seed` 生成确定性的、互不重叠且覆盖完整训练集的
50,000/10,000 划分：

```text
Fashion-MNIST 官方训练集：60,000
├── 训练集：              50,000
└── 验证集：              10,000

Fashion-MNIST 官方测试集：10,000
```

标签噪声只作用于 50,000 个训练样本。验证集和官方测试集始终保持干净。

正式训练和检查点选择只使用训练集与验证集。官方测试集在实验配置、训练批次和检查点选择方法冻结后，才由单独的 `final-test`
命令读取一次。测试结果没有用于调整模型、学习率、训练轮数或选择 epoch。

### 对称标签噪声

对于噪声比例 \(r\)：

1. 从训练子集中确定性地选出对应比例的样本；
2. 为每个被选中的样本生成一个不同于原始类别的训练标签；
3. 在整个训练过程中保持这些错误标签不变；
4. 同时保留原始标签、实际训练标签和污染标记。

每个训练样本都包含：

```text
original_label   原始干净标签
training_label   实际参与损失计算的标签
is_corrupted     标签是否被污染
```

40% 对称噪声并不等同于接近完全随机的数据：仍有 60% 的训练标签正确；对于一个被污染样本，某个特定错误类别被选中的概率为
\(0.4 / 9 \approx 4.44\%\)。

### 随机种子

数据随机性和训练随机性被显式分离：

- `data_seed` 控制训练/验证划分、污染样本选择和错误标签分配；
- `train_seed` 控制模型初始化、训练数据顺序和训练过程中的随机行为。

因此，改变 `train_seed` 可以重复训练并估计运行间波动，而不会改变数据划分或错误标签本身。

### 固定模型

主实验只使用一个固定的小型卷积网络：

```text
输入：1 × 28 × 28
Conv2d(1, 32, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Conv2d(32, 64, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Flatten
Linear(64 × 7 × 7, 128) → ReLU
Linear(128, 10)
```

模型共有 421,642 个可训练参数。这个容量能够学习 Fashion-MNIST，并能在延长训练后记忆相当一部分错误标签，同时仍适合本地 CPU 和
Intel XPU 实验。模型没有使用 Batch Normalization 或 Dropout，以保持优化动态和随机性来源简单明确。

主实验不进行架构比较；ResNet、MLP、Vision Transformer、预训练模型和模型搜索均不在实验范围内。

### 记录指标

每个 epoch 记录：

- 训练损失；
- 干净训练样本准确率；
- 污染样本的原始标签准确率；
- 污染样本的错误训练标签准确率；
- 干净验证集损失；
- 干净验证集准确率。

污染样本上的两个指标具有不同含义：

- **原始标签准确率**衡量模型是否仍在遵循图像的原始类别；
- **错误标签准确率**衡量模型是否开始复现人为注入的错误训练标签。

0% 噪声条件下不存在污染样本，因此这两个污染样本指标记为 `NaN`，表示“不适用”，而不是计算失败。

## 正式结果

以下结果来自正式批次 [`20260901T125812951478Z_53306c9967c7`](results/formal/20260901T125812951478Z_53306c9967c7)
。每个条件包含三个训练种子，表中不确定性为样本标准差（`ddof=1`），不是置信区间。

| 标签噪声 | 最佳验证准确率 | 官方测试准确率 | 第 30 轮验证准确率 | 最佳 epoch |
|---------:|---------------:|---------------:|-------------------:|-----------:|
|       0% | 92.55% ± 0.17% | 91.81% ± 0.14% |     91.87% ± 0.17% | 15.0 ± 5.6 |
|      10% | 91.56% ± 0.22% | 91.02% ± 0.39% |     85.22% ± 0.55% |  8.3 ± 0.6 |
|      20% | 91.18% ± 0.14% | 90.71% ± 0.06% |     78.04% ± 1.02% |  7.3 ± 0.6 |
|      40% | 90.05% ± 0.47% | 89.38% ± 0.14% |     62.96% ± 0.85% |  6.0 ± 0.0 |

在第 30 轮，10%、20% 和 40% 噪声条件下，污染样本的平均错误标签准确率分别为 87.47%、81.14% 和 73.80%；相应的原始标签准确率已降至
11.12%、15.48% 和 18.39%。这说明模型已经明显转向拟合错误训练目标。

最佳验证检查点与官方测试集之间的变化方向一致。测试集没有改变检查点选择结果，只提供了冻结实验设计后的最终泛化评估。

## 环境要求

- Python 3.14；
- [uv](https://docs.astral.sh/uv/)；
- 支持 Intel XPU 的 PyTorch 与 torchvision；
- Intel XPU 为首选设备，CPU 可作为回退；
- 不需要 NVIDIA CUDA。

正式结果所使用的环境为：

```text
Python       3.14.7
PyTorch      2.13.0+xpu
torchvision  0.28.0+xpu
Device       Intel(R) Arc(TM) 140T GPU (32GB)
```

依赖由 `pyproject.toml` 声明，并由 `uv.lock` 锁定。`.python-version` 固定项目使用 Python 3.14。

## 命令完整说明

以下命令均应在本实验目录中执行：

```powershell
cd experiments/001-label-noise-memorization
```

### 1. 同步锁定依赖

按照已提交的 `uv.lock` 创建或同步环境：

```powershell
uv sync --frozen
```

`--frozen` 保证 uv 不在复现过程中修改锁文件。如果你主动修改了 `pyproject.toml` 中的依赖，应重新生成锁文件并同步：

```powershell
uv lock
uv sync
```

### 2. 查看命令帮助

```powershell
uv run python main.py --help
```

查看某个子命令的参数：

```powershell
uv run python main.py train --help
uv run python main.py formal --help
uv run python main.py final-test --help
uv run python main.py analyze --help
```

所有需要计算设备的命令都支持：

```text
--device auto   XPU 可用时选择 XPU，否则使用 CPU；这是默认行为
--device xpu    明确要求 Intel XPU；不可用时直接报错
--device cpu    明确使用 CPU
```

### 3. 下载原始数据

```powershell
uv run python main.py prepare-data --config configs/development.toml
```

该命令只下载未经修改的 Fashion-MNIST 官方训练集和测试集到 `.data/`。它不会划分数据、生成错误标签或开始训练。

`.data/` 被 Git 忽略，不应提交到仓库。后续训练默认设置 `download = false`，因此应先执行一次 `prepare-data`。

### 4. 真实数据冒烟测试

自动选择设备并执行一个真实 batch 的前向传播、损失、反向传播和参数更新：

```powershell
uv run python main.py smoke --config configs/development.toml --device auto
```

明确验证 CPU：

```powershell
uv run python main.py smoke --config configs/development.toml --device cpu
```

在 Intel XPU 可用时明确验证 XPU：

```powershell
uv run python main.py smoke --config configs/development.toml --device xpu
```

`smoke` 不保存训练结果，也不会读取官方测试集。

### 5. 开发训练

```powershell
uv run python main.py train --config configs/development.toml --device auto
```

开发配置默认运行 5 个 epochs、一个训练种子和 0% 噪声，产物写入 `results/debug/`。可以在本地修改 `configs/development.toml`
进行短运行，但开发结果不得与正式结果混合。

一次训练会生成：

```text
results/debug/<run-id>/
├── metrics.csv      每个 epoch 的训练与验证指标
├── manifest.json    配置、环境、Git 状态与最佳 epoch
├── best.pt          验证准确率最高的模型检查点
└── final.pt         最后一轮模型检查点
```

`results/debug/` 和 `*.pt` 均被 Git 忽略。

### 6. 正式批量训练

正式运行前必须满足：

- 原始数据已经下载；
- 测试、静态检查和真实数据冒烟测试已经通过；
- 实验实现与配置已经提交；
- Git 工作区完全干净。

执行固定的 4 × 3 正式矩阵：

```powershell
uv run python main.py formal --config configs/formal.toml --device auto
```

如果明确使用 Intel XPU：

```powershell
uv run python main.py formal --config configs/formal.toml --device xpu
```

`formal` 会拒绝在脏工作区中启动。它顺序运行 0%、10%、20% 和 40% 噪声条件，每个条件使用训练种子 0、1、2，共 12 次训练，并将所有运行关联到同一个
Git commit。

输出结构为：

```text
results/formal/<batch-id>/
├── batch_manifest.json
├── <run-id>/
│   ├── metrics.csv
│   ├── manifest.json
│   ├── best.pt
│   └── final.pt
└── ... 共 12 个运行目录
```

每次运行的 CSV 和 JSON 是应当保留的小型研究产物。模型检查点用于后续一次性测试，但被 Git 忽略，不应提交。

### 7. 官方测试集最终评估

这一步只应在正式配置、正式训练、检查点选择规则和最终测试实现都冻结之后执行。

对一个新完成的正式批次运行：

```powershell
uv run python main.py final-test --batch results/formal/<batch-id> --device auto
```

例如，若新批次目录为 `results/formal/20260902T010203000000Z_abcdef123456`：

```powershell
uv run python main.py final-test --batch results/formal/20260902T010203000000Z_abcdef123456 --device xpu
```

执行前需要：

- 该批次已完整完成 12 次正式运行；
- 每个运行目录仍保留验证集选择的 `best.pt`；
- 正式训练的 CSV 和 manifest、最终评估代码已经提交；
- Git 工作区完全干净；
- 该批次尚不存在 `test_metrics.csv` 或 `test_manifest.json`。

命令会对 12 个验证集选择的 `best.pt` 各评估一次，并生成：

```text
results/formal/<batch-id>/
├── test_metrics.csv
└── test_manifest.json
```

`final-test` 对同一批次设置了防重复运行保护。仓库中的正式批次已经完成最终测试，因此不要对
`20260901T125812951478Z_53306c9967c7` 再次执行该命令。

由于 `*.pt` 不提交到 Git，克隆仓库后可以直接审阅已提交的最终测试指标，但不能重新评估历史检查点。若要从零复现最终测试，必须先重新完成正式训练以生成新的检查点和批次。

### 8. 生成汇总表和正式图表

从仓库中已保存的正式指标重新生成分析产物：

```powershell
uv run python main.py analyze --batch results/formal/20260901T125812951478Z_53306c9967c7
```

该命令只读取正式运行的 CSV、manifest 和最终测试指标，不读取 Fashion-MNIST 数据集，也不加载模型检查点或使用 XPU。它会验证正式
4 × 3 矩阵、30 个 epochs、最佳验证 epoch 和最终测试检查点之间的一致性，然后生成：

```text
results/formal/20260901T125812951478Z_53306c9967c7/analysis/
├── analysis_manifest.json
├── epoch_summary.csv
├── run_summary.csv
├── condition_summary.csv
└── figures/
    ├── training_dynamics.png
    ├── memorization_transition.png
    └── generalization_summary.png
```

这是审阅者在不重新训练的情况下复现正式表格与图表的最短路径。

### 9. 运行测试

```powershell
uv run pytest
```

测试覆盖关键研究正确性，包括：

- TOML 配置和固定正式矩阵；
- 确定性训练/验证划分；
- 确定性对称标签噪声；
- 被污染标签始终不同于原始标签；
- 原始标签和污染标记的保留；
- 训练与验证指标计算；
- 固定模型容量；
- CPU 基础训练流程；
- XPU 可用时的 XPU 基础训练流程；
- 运行产物、正式批次和最终测试隔离规则。

测试不会执行完整的正式训练，也不会要求 CI 机器具有 XPU。

### 10. 代码质量检查

运行 Ruff 静态检查：

```powershell
uv run ruff check .
```

检查格式但不修改文件：

```powershell
uv run ruff format --check .
```

运行类型检查：

```powershell
uv run ty check
```

需要主动格式化代码时：

```powershell
uv run ruff format .
```

## 两种复现层级

### 复现图表与结论

适合只想审阅研究证据的读者：

```powershell
uv sync --frozen
uv run pytest
uv run python main.py analyze --batch results/formal/20260901T125812951478Z_53306c9967c7
```

这条路径使用已提交的逐 epoch 指标和最终测试指标，不需要数据集、检查点或 GPU。

### 从零复现完整实验

适合希望独立重复训练的读者：

1. `uv sync --frozen`；
2. `prepare-data` 下载官方数据；
3. 运行测试和 CPU/XPU 冒烟测试；
4. 在干净、已提交的代码上运行 `formal`；
5. 保存并提交小型正式 CSV 和 manifest，保持检查点在本地；
6. 在干净工作区中对新批次运行一次 `final-test`；
7. 运行 `analyze` 生成汇总表和图表。

不同硬件和底层算子可能产生轻微数值差异。复现目标是得到相同的数据划分和标签污染，并重现相近指标以及“模式学习—泛化峰值—错误标签记忆”的整体训练动态，而不是要求
CPU 与 XPU 结果逐位一致。

## 正式产物与来源

正式批次：[`results/formal/20260901T125812951478Z_53306c9967c7`](results/formal/20260901T125812951478Z_53306c9967c7)

- 正式训练 Git commit：`53306c9967c701911cbed0287d61f17283e0bd2f`；
- 最终评估 Git commit：`b3735b1c1529f323c476a8b606721f6c72accbbb`；
- 正式训练数量：12；
- 每次正式训练：30 epochs；
- 每个条件的训练种子：3；
- 每个检查点的官方测试样本：10,000；
- 汇总方式：算术平均值和样本标准差（`ddof=1`）。

主要机器可读产物：

- [`batch_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/batch_manifest.json)：正式矩阵、Git
  revision、配置和完成状态；
- [`test_metrics.csv`](results/formal/20260901T125812951478Z_53306c9967c7/test_metrics.csv)：12 个验证集选择检查点的官方测试结果；
- [`test_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/test_manifest.json)：测试集、环境、训练与评估
  revision；
- [`epoch_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/epoch_summary.csv)：按噪声比例和
  epoch 聚合的动态；
- [`run_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/run_summary.csv)：12 次正式运行的摘要；
- [`condition_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/condition_summary.csv)
  ：四个噪声条件的汇总结果；
- [`analysis_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/analysis_manifest.json)
  ：分析输入、聚合方法、来源 revision 和图表清单。

## 项目结构

```text
001-label-noise-memorization/
├── configs/
│   ├── development.toml       开发运行配置
│   └── formal.toml            固定的 4 × 3 正式矩阵
├── label_noise_memorization/
│   ├── analysis.py            正式结果验证、聚合与绘图
│   ├── cli.py                 Typer 命令行入口
│   ├── config.py              类型化 TOML 配置与严格校验
│   ├── data.py                数据划分、标签噪声和 DataLoader
│   ├── device.py              CPU/XPU 设备选择
│   ├── final_test.py          隔离的一次性官方测试评估
│   ├── formal.py              12 次正式训练编排
│   ├── metrics.py             训练与验证指标
│   ├── model.py               固定 SmallCNN
│   └── train.py               训练循环、检查点与运行产物
├── results/formal/            正式 CSV、manifest、汇总表和图表
├── tests/                     关键研究行为的单元测试与冒烟测试
├── main.py                    项目命令入口
├── pyproject.toml             项目与依赖声明
└── uv.lock                    锁定依赖
```

运行时目录 `.data/`、`results/debug/`、缓存和模型检查点不会提交到 Git。

## 局限性

- 只使用 Fashion-MNIST，无法说明其他数据集是否具有相同动态；
- 只使用一个固定的小型 CNN，不进行模型架构或容量比较；
- 标签噪声是人为生成的对称噪声，不能代表真实标注错误的类别相关性和实例相关性；
- 每个条件只有三个训练种子，样本标准差仅用于描述运行间波动；
- 训练时长固定为 30 epochs，更长训练可能继续改变错误标签记忆程度；
- 没有比较鲁棒损失、标签修正或样本选择方法；
- 10% 与 20% 噪声条件之间的细小差异不应被解释为具有普遍统计显著性。

## 结论

本实验观察到了预期的“模式学习—泛化峰值—错误标签记忆”过程。增加对称标签噪声会使验证性能更早达到峰值，并加剧继续训练期间的泛化退化。模型在早期仍能从含有大量错误标签的数据中学习可泛化模式，但随着训练继续，会越来越多地拟合人为错误标签。

更高的噪声比例并未使模型在固定训练时长内更完整地记住每一个错误样本，却造成了更严重的整体泛化损失。验证集选择的早期检查点显著优于训练末期状态，这也表明，在普通交叉熵训练中，训练损失继续下降并不意味着泛化性能继续提高。

实验的主要研究问题已在声明的范围内得到回答。模型容量、其他数据集和更真实的标签噪声可以作为后续独立实验，而不属于本实验的完成条件。
