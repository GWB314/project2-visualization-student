# 项目 2 · 分类器可视化

用 Matplotlib 展示已拟合的分类器在 Iris 数据集上做出的预测。项目提供的 `main.py` 会准备好数据、拟合模型，并调用绘图函数。你需要补全 `tasks.py` 里的四个必做函数，然后自行添加一个有解释说明的扩展。

下面四个任务链接会打开讲座中的原始页面。Iris 数据集随 scikit-learn 一同提供。

| 章节 | 讲座页码 |
| --- | --- |
| 任务 #1 · 比较分类器 | 43–49 |
| 任务 #2 · 绘制 3D 决策边界 | 50–52 |
| 任务 #3 · 绘制 3D 概率 | 53；第 54 页展示了一个可选叠加 |
| 任务 #4 · 解释一个扩展 | 55–57；第 54 页给出了另一个扩展示例 |
| 检查与提交 | 58 |

## 运行起始代码

在 `project2-visualization-student` 中打开终端，然后运行：

```bash
python -m pip install -r requirements.txt
python main.py
```

起始代码通过 scikit-learn 加载 Iris，并运行项目提供的模型流水线。它会报告有六处绘图调用尚未实现，此时还不会生成任何完整作业所需的图。任务 #1 要为两个分类器各调用其两个绘图函数，所以四个必做函数一共会产生六次调用。

完成必做函数后，运行：

```bash
python main.py --completed
```

如果仍有必做的绘图调用抛出 `NotImplementedError`，这个标志会让程序失败。请自己检查生成的图。运行后，对照这些图检查坐标轴、颜色和解释。

## 任务 #1

用两个特征比较**至少两个分类器**在三个物种上的表现。起始代码提供了逻辑回归和随机森林两个分类器。比较时必须保持相同的训练/验证划分、特征坐标和绘图范围。

输入特征是花瓣长度 `x₃` 和花瓣宽度 `x₄`，单位是厘米。`X[:, 0]` 存放花瓣长度，`X[:, 1]` 存放花瓣宽度。项目提供的分层划分使用 105 行训练数据和 45 行验证数据。缩放器用训练行来拟合，之后复用于验证数据和探测坐标。

在 `tasks.py` 中补全以下函数：

- `plot_regions(ax, xx, yy, region, X, y)` 绘制预测类别区域和观测到的花。
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` 为每个物种绘制一个概率面板，使用统一的 0–1 色标和有意义的颜色条。

使用项目提供的这对分类器，输出为 `outputs/logistic_regions.png`、`outputs/logistic_probabilities.png`、`outputs/forest_regions.png` 和 `outputs/forest_probabilities.png`。既要比较可见的预测模式，也要比较验证结果。按模型自身的类别顺序，把概率列对应到物种。

[讲座 · 第 43–49 页](task-sources/Task-1.pdf) · [打开 tasks.py](tasks.py)

## 任务 #2

绘制二分类器的决策边界在三维空间中的视图。补全 `plot_boundary_3d(ax, model, X, y)`，绘出观测到的花，以及满足 `P(virginica) = 0.5` 的平面。

特征顺序是花萼宽度 `x₂`、花瓣长度 `x₃`、花瓣宽度 `x₄`，单位均为厘米。项目提供的二分类模型使用 versicolor 和 virginica，并以原始单位对全部 100 朵非 setosa 的花完成拟合。请用同样的三个特征轴来解释它的几何形状。把这些输出描述为该已拟合模型几何形状的视图。

输出为 `outputs/boundary_3d.png`。

[讲座 · 第 50–52 页](task-sources/Task-2.pdf) · [打开 tasks.py](tasks.py)

## 任务 #3

展示同一个二分类器的概率如何在三个特征构成的空间中变化。补全 `plot_probability_3d(ax, model, X, y)`。

用彩色的三维探测网格是一种可行的做法。按指定物种的概率给每个探测点着色，标注全部三个特征轴，并使用固定的 0–1 概率色标。概率切片可以作为必需的三维视图的补充。该二分类模型的 `classes_` 为 `[1, 2]`，对应 versicolor 和 virginica，所以请按这个顺序读取它的概率列。

输出为 `outputs/probability_3d.png`。第 54 页演示了一个把决策平面和概率探测点组合起来的可选叠加。

[讲座 · 第 53 页](task-sources/Task-3.pdf) · [打开 tasks.py](tasks.py) · [阅读项目提供的模型与数据流水线](main.py)

## 任务 #4

添加一个有解释说明的扩展，帮助读者回答一个关于该分类器的问题。示例包括：把三维边界视图与概率视图结合起来，或者把保存下来的分类器状态重放成动画。

`draw_frame(ax, state, grid, shape, X, y)` 是用于保存状态扩展的可选钩子。请按自己的扩展选择合适的函数和输出文件名。提交它的输出，并解释你实现了什么、它让什么变得可见。

请把你的扩展输出与六张核心图一并提交，并在报告中说明你的贡献。

若要重放保存的状态，请使用[保存的权重与偏置](data/learning_states.npz) 和 [准确率历史](data/learning_history.csv)。历史记录共 301 行，每行记录一个 epoch。在第 `e` 个 epoch，`weights[e]` 的形状为 `(2, 3)`，`biases[e]` 的形状为 `(3,)`。这些状态按 `[花瓣长度, 花瓣宽度]` 的顺序接收标准化后的花瓣测量值。请使用在项目提供的训练划分上拟合的缩放器。

[讲座 · 第 54–57 页](task-sources/Task-4.pdf) · [打开 tasks.py](tasks.py)

## 报告与提交

提交你的实现、任务 #1–3 的图、任务 #4 的输出，以及一份把解释与这些图联系起来的报告。

一份好的报告会说明坐标轴、单位与颜色，陈述评估设置，比较各分类器，讨论一处重叠或错误，解释三维视图，并说明学生的贡献。合成探测点是人为选定的模型输入。三维模型用全部 100 个二分类样本完成拟合，而二维比较评估的是留出的 45 朵花。

评分仍然是**代码 30 分 + 报告 70 分**，并带有约定的面试系数。

## 复现本次提交

上面是课程说明，这一节是本次提交的复现步骤。

**环境。** Python 3.10 以上，建虚拟环境后装依赖：

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

出图用的是 NumPy 2.5.5、Matplotlib 3.11.2、scikit-learn 1.9.1，都在
`requirements.txt` 给定的版本范围内。

**运行。** 三条命令按顺序跑，都在项目根目录：

```bash
.venv/Scripts/python.exe main.py --completed     # 六张必做图，退出码 0
.venv/Scripts/python.exe extension_replay.py     # 任务 #4 的重放图，并做一次自检
.venv/Scripts/python.exe report_figs.py          # 报告插图，输出到 report/figs/
```

`main.py --completed` 只有在所有必做绘图函数都实现后才会正常退出；跑完
会打印未完成调用的数量（应为 0）和两个分类器的验证准确率。整轮大约 5–13 秒，
取决于 import 是否命中缓存。

**产物。**

| 位置 | 内容 |
| --- | --- |
| `outputs/logistic_regions.png` 等六张 | 任务 #1–#3 的必做图 |
| `outputs/replay_states.png` | 任务 #4 的扩展图 |
| `report/figs/fig1…fig5` | 报告里用的五张合成图，由 `report_figs.py` 生成 |

**改动范围。** `main.py`、`data/`、`task-sources/`、`requirements.txt` 一律未动。
我写的部分是 `tasks.py` 里的四个必做函数和 `draw_frame`，另外新增了
`extension_replay.py`（任务 #4）和 `report_figs.py`（只为排版重画，不含新的绘图逻辑）。
