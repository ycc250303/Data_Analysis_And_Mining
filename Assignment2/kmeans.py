"""K-Means 聚类算法实现（不依赖 sklearn 的聚类实现）。"""

from __future__ import annotations

import numpy as np


def _squared_euclidean_distances(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """计算每个样本到每个中心的平方欧氏距离。"""
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    c_norm = np.sum(centroids * centroids, axis=1, keepdims=True).T
    return x_norm + c_norm - 2.0 * x @ centroids.T


def _init_random_centroids(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """从样本中随机选取 k 个中心。"""
    n = x.shape[0]
    if k > n:
        raise ValueError("k 不能大于样本数。")
    indices = rng.choice(n, size=k, replace=False)
    return x[indices].copy()


def _init_kmeanspp_centroids(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """K-Means++ 初始化。"""
    n, d = x.shape
    if k > n:
        raise ValueError("k 不能大于样本数。")

    centroids = np.empty((k, d), dtype=x.dtype)
    first_idx = rng.integers(0, n)
    centroids[0] = x[first_idx]

    closest_dist_sq = _squared_euclidean_distances(x, centroids[:1]).ravel()
    for i in range(1, k):
        total = closest_dist_sq.sum()
        if total <= 0:
            # 所有点重合时退化为随机采样
            remaining = rng.choice(n, size=1)
            centroids[i] = x[remaining[0]]
            continue
        probs = closest_dist_sq / total
        next_idx = rng.choice(n, p=probs)
        centroids[i] = x[next_idx]
        new_dist_sq = _squared_euclidean_distances(x, centroids[i : i + 1]).ravel()
        closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)
    return centroids


def my_kmeans(
    x: np.ndarray,
    k: int,
    max_iter: int = 300,
    random_seed: int | None = None,
    tol: float = 1e-4,
    init: str = "random",
    init_centroids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """
    K均值主函数。

    参数:
        x: 数据矩阵，形状为 (n, d)。
        k: 聚类数。
        max_iter: 最大迭代轮数。
        random_seed: 随机种子。
        tol: 收敛阈值（中心点移动量）。
        init: 初始化方式，支持 "random" 或 "kmeans++"。
        init_centroids: 指定初始中心；若给定则忽略 init。

    返回:
        centroids: 最终中心点。
        labels: 每个样本的簇标签。
        inertia: 簇内平方和（越小越好）。
        n_iter: 实际迭代次数。
    """
    if x.ndim != 2:
        raise ValueError("输入数据 x 必须是二维矩阵。")
    n, d = x.shape
    if n == 0:
        raise ValueError("输入数据不能为空。")
    if not 1 <= k <= n:
        raise ValueError("k 必须在 [1, n] 范围内。")

    rng = np.random.default_rng(random_seed)
    x = x.astype(float, copy=False)

    if init_centroids is not None:
        centroids = np.array(init_centroids, dtype=float, copy=True)
        if centroids.shape != (k, d):
            raise ValueError("init_centroids 的形状必须为 (k, d)。")
    elif init == "random":
        centroids = _init_random_centroids(x, k, rng)
    elif init == "kmeans++":
        centroids = _init_kmeanspp_centroids(x, k, rng)
    else:
        raise ValueError('init 仅支持 "random" 或 "kmeans++"。')

    labels = np.zeros(n, dtype=int)
    inertia = np.inf

    for it in range(1, max_iter + 1):
        # 分配步骤：将样本分到最近中心
        dist_sq = np.maximum(_squared_euclidean_distances(x, centroids), 0.0)
        new_labels = np.argmin(dist_sq, axis=1)
        row_idx = np.arange(n)
        new_inertia = float(dist_sq[row_idx, new_labels].sum())

        # 更新步骤：重新计算中心；空簇时用离当前中心最远点重置
        new_centroids = np.empty_like(centroids)
        for cluster_id in range(k):
            mask = new_labels == cluster_id
            if np.any(mask):
                new_centroids[cluster_id] = x[mask].mean(axis=0)
            else:
                farthest_idx = int(np.argmax(dist_sq[row_idx, new_labels]))
                new_centroids[cluster_id] = x[farthest_idx]

        movement = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        labels = new_labels
        inertia = new_inertia

        if movement < tol:
            return centroids, labels, inertia, it

    return centroids, labels, inertia, max_iter
