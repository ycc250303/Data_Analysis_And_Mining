"""K-Means 基线实现（不依赖 sklearn.cluster）。"""

from __future__ import annotations

import numpy as np


def _squared_euclidean_distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    c_norm = np.sum(centers * centers, axis=1, keepdims=True).T
    return np.maximum(x_norm + c_norm - 2.0 * x @ centers.T, 0.0)


def my_kmeans(
    x: np.ndarray,
    k: int,
    max_iter: int = 300,
    random_seed: int | None = None,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, float]:
    """返回 (centers, labels, inertia)。"""
    if x.ndim != 2:
        raise ValueError("输入数据 x 必须是二维矩阵。")
    n, d = x.shape
    if not 1 <= k <= n:
        raise ValueError("k 必须在 [1, n] 范围内。")

    rng = np.random.default_rng(random_seed)
    x = x.astype(float, copy=False)
    centers = x[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    inertia = float("inf")

    for _ in range(max_iter):
        dist_sq = _squared_euclidean_distances(x, centers)
        new_labels = np.argmin(dist_sq, axis=1)
        row_idx = np.arange(n)
        new_inertia = float(np.sum(dist_sq[row_idx, new_labels]))

        new_centers = np.empty((k, d), dtype=float)
        for c in range(k):
            mask = new_labels == c
            if np.any(mask):
                new_centers[c] = x[mask].mean(axis=0)
            else:
                # 空簇时用当前最难样本重置中心，避免算法中断。
                farthest_idx = int(np.argmax(dist_sq[row_idx, new_labels]))
                new_centers[c] = x[farthest_idx]

        shift = float(np.linalg.norm(new_centers - centers))
        centers, labels, inertia = new_centers, new_labels, new_inertia
        if shift < tol:
            break

    return centers, labels, inertia
