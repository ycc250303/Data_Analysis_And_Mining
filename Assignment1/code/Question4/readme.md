# 问题 4：综合应用

## 问题背景

通过以下 Python 代码调取信用卡审批数据集：

```python
from ucimlrepo import fetch_ucirepo

# 调取数据集
credit_approval = fetch_ucirepo(id=27)

# 数据（以pandas数据框格式存储）
X = credit_approval.data.features
y = credit_approval.data.targets

# 元数据
print(credit_approval.metadata)

# 变量信息
print(credit_approval.variables)
```

## 任务

1. 设计一套完整的数据预处理流程，包含**噪声处理**、**缺失值插补**和**标准化**三个环节。
2. 分析在使用主成分分析（PCA）进行降维时，各预处理步骤对聚类结果的影响。

---

## 解题思路

本题核心是“**流程设计** + **步骤影响分析**”，因此采用“主流程 + 消融实验”两层结构：

1. **主流程**：缺失处理 -> 噪声处理 -> 编码/标准化 -> PCA -> KMeans。
2. **消融实验**：固定聚类算法，逐步加入预处理模块，比较聚类质量变化。

这样既能回答“怎么做”，也能回答“为什么这么做”。

---

## 执行步骤

对应脚本：`Assignment1/Question4/code.py`

### Step 1：数据读取与初探

- 从 UCI 拉取 `Credit Approval (id=27)`；
- 输出 metadata 和变量信息；
- 统计数据规模、字段类型和缺失率。

### Step 2：构建预处理流水线

本题使用 `ColumnTransformer + Pipeline` 搭建统一流程：

1. **缺失值标记统一**
   - 将 `"?"`、`"NA"`、`"N/A"`、空字符串替换为 `NaN`。
2. **字段类型识别**
   - 自动识别可数值化字段（转换成功率阈值 `0.8`）。
3. **噪声处理（数值列）**
   - IQR 截尾（Winsorization）：裁剪到 \([Q1-1.5IQR,\ Q3+1.5IQR]\)。
4. **缺失值插补**
   - 数值列：中位数；
   - 类别列：众数。
5. **编码与标准化**
   - 类别列：One-Hot；
   - 数值列：按实验配置决定是否标准化（`StandardScaler`）。

### Step 3：PCA 降维与聚类

- `A_missing_only`：仅插补（无噪声处理、无标准化）
- `B_missing_plus_noise`：插补 + 噪声处理
- `C_missing_plus_scaling`：插补 + 标准化
- `D_full_pipeline`：插补 + 噪声处理 + 标准化（完整流程）

- PCA：最多保留 10 个主成分（同时受样本数和特征维度约束）；
- 聚类：`KMeans(k=2)`；
- 指标：Silhouette（越高越好）、Davies-Bouldin（越低越好）、Calinski-Harabasz（越高越好）。

### Step 4：影响分析方法

通过比较四组实验在三项指标上的变化，判断：

- 噪声处理是否提升簇内紧凑性（常见表现：DBI 下降）；
- 标准化是否改善 PCA 主成分结构和聚类可分性（常见表现：Silhouette/CH 提升）；
- 完整流程是否在多数指标上更稳健。

---

## 如何运行

在 `Assignment1/Question4` 目录执行：

```bash
# pip install ucimlrepo scikit-learn

python code.py
```

运行后会输出：

- 数据基础信息（数值列/类别列、缺失率）；
- 4 组消融实验结果表；
- 自动生成的简短结论（各指标最优配置）。

---

## 本次执行结果

![image-20260327213510056](D:\GitHub\ycc\Data_Analysis_And_Mining\Assignment1\Question4\image\readme\image-20260327213510056.png)

![image-20260327213527940](D:\GitHub\ycc\Data_Analysis_And_Mining\Assignment1\Question4\image\readme\image-20260327213527940.png)

## 1) 数据与缺失概况

- 样本与特征规模：`X shape = (690, 15)`，`y shape = (690, 1)`。
- 自动识别数值列 6 个：`A15, A14, A11, A8, A3, A2`。
- 自动识别类别列 9 个：`A13, A12, A10, A9, A7, A6, A5, A4, A1`。

缺失率（Top）：

| 字段 | 缺失率 |
| --- | --- |
| A14 | 1.88% |
| A1 | 1.74% |
| A2 | 1.74% |
| A6 | 1.30% |
| A7 | 1.30% |
| A5 | 0.87% |
| A4 | 0.87% |

### 2) PCA + KMeans 消融结果

| setting | n_features_after_preprocess | pca_components | explained_variance_ratio_sum | silhouette | davies_bouldin | calinski_harabasz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A_missing_only | 46 | 10 | 1.000000 | 0.975600 | 0.347775 | 1615.630308 |
| B_missing_plus_noise | 46 | 10 | 0.999989 | 0.721960 | 0.430043 | 2399.647211 |
| C_missing_plus_scaling | 46 | 10 | 0.827746 | 0.286981 | 1.883560 | 130.809195 |
| D_full_pipeline | 46 | 10 | 0.837574 | 0.236849 | 1.809423 | 172.422043 |

### 3) 指标最优配置

- Silhouette 最优：`A_missing_only (0.9756)`  
- Davies-Bouldin 最优（最低）：`A_missing_only (0.3478)`  
- Calinski-Harabasz 最优：`B_missing_plus_noise (2399.65)`  

### 4) 结果分析与结论

1. 从 **Silhouette** 和 **Davies-Bouldin** 两个指标看，`A_missing_only` 最优，说明在本次实验下，“仅插补”已经形成较好的簇内紧凑与簇间分离。
2. `B_missing_plus_noise` 在 **Calinski-Harabasz** 上最佳，说明 IQR 噪声处理有助于增大类间散度，但并未同时提升另外两个指标。
3. 标准化相关方案（`C`、`D`）指标明显下降，可能与该数据集中 One-Hot 后特征结构、PCA 截断方式及 KMeans 距离主导维度共同作用有关。
4. 因此，本次实验不支持“完整流程必然最优”。更稳妥的结论是：**预处理步骤对聚类结果有显著影响，需通过消融实验按指标选择方案**。

---

## 报告可引用总结

在 Credit Approval 数据上，缺失值插补是必要步骤；IQR 噪声处理对部分指标（CH）有正向作用；标准化在本实验设置下未带来整体提升。综合三项聚类指标，推荐将 `A_missing_only` 作为主结果，并将 `B_missing_plus_noise` 作为对照补充，体现不同预处理步骤对 PCA 后聚类质量的差异化影响。
