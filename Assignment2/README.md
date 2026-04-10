# 作业2说明

本目录包含数据分析与挖掘课程作业2的完整实现，代码与终端输出均为中文风格。

## 文件结构

- `kmeans.py`：K-Means 算法实现（支持随机初始化与 K-Means++）。
- `random_swap.py`：Random Swap 算法实现。
- `experiments.py`：运行全部实验并生成图表与报告。
- `requirements.txt`：依赖库列表。
- `report.md`：实验报告（运行实验后自动生成/更新）。
- `results/summary.json`：实验结果汇总（运行实验后生成）。
- `figures/`：实验图表（运行实验后生成）。

## 环境准备

在 `Assignment2` 目录下执行：

```bash
pip install -r requirements.txt
```

## 运行实验

```bash
python experiments.py
```

运行完成后将看到中文输出，并在当前目录生成：

- `results/summary.json`
- `figures/runtime_vs_samples.png`
- `figures/runtime_vs_dimensions.png`
- `figures/iris_scatter_compare.png`
- `report.md`

## 说明

1. 代码严格不使用 `sklearn.cluster.KMeans` 等高层聚类实现。
2. 仅使用 `numpy` 进行核心矩阵运算。
3. `sklearn` 仅用于：
   - 加载公开数据集（Iris/Wine/Digits）
   - 标准化与 PCA
   - 计算 Silhouette 指标
