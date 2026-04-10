# 作业3说明

本目录包含数据分析与挖掘课程作业3的完整实现，核心算法均为手写实现，不调用 `sklearn.cluster` 等高层聚类接口。

## 文件结构

- `hierarchical.py`：层次聚类（HAC）实现，支持 `single` 与 `complete` linkage。
- `spectral.py`：谱聚类实现（全连接 RBF 图 + 归一化拉普拉斯）。
- `kmeans.py`：K-Means 基线实现（供谱聚类末端与对比实验使用）。
- `experiments.py`：运行全部实验并生成图表、结果与报告。
- `requirements.txt`：依赖库列表。
- `results/summary.json`：实验汇总结果（运行后生成）。
- `figures/`：实验图像（运行后生成）。
- `report.md` / `report.pdf`：实验报告。

## 环境准备

在 `Assignment3` 目录执行：

```bash
pip install -r requirements.txt
```

## 运行实验

```bash
python experiments.py
```

运行结束后会生成：

- `results/summary.json`
- `figures/dendrogram_iris_complete.png`
- `figures/nonconvex_compare.png`
- `figures/nonconvex_ground_truth.png`
- `figures/spectral_runtime_vs_samples.png`
- `figures/spectral_runtime_vs_dimensions.png`

## 说明

1. HAC 采用确定性执行（每个 linkage 各 1 次）。
2. 第三个真实数据集使用 `Digits` 前 400 个样本（64维，10类）以控制 HAC 运行时间。
3. 谱聚类会在多个 `sigma` 下重复运行 5 次，并自动挑选最佳参数用于对比。
4. 可扩展性实验包含样本量 `[100, 300, 500, 800, 1000]` 与维度变化曲线。
5. 指标包括 Silhouette、ARI 与 Runtime。
