"""谱聚类实现：全连接 RBF 图 + 归一化对称拉普拉斯。"""

from __future__ import annotations

import numpy as np

from kmeans import my_kmeans


def _rbf_affinity(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("sigma 必须为正数。")
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    dist_sq = np.maximum(x_norm + x_norm.T - 2.0 * x @ x.T, 0.0)
    w = np.exp(-dist_sq / (2.0 * sigma * sigma))
    np.fill_diagonal(w, 0.0)
    return w


def my_spectral(
    x: np.ndarray,
    k: int,
    sigma: float = 1.0,
    random_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    返回:
        labels: 聚类标签
        eigvals: Lsym 的升序特征值
    """
    if x.ndim != 2:
        raise ValueError("输入数据 x 必须是二维矩阵。")
    n, _ = x.shape
    if not 1 <= k <= n:
        raise ValueError("k 必须在 [1, n] 范围内。")

    x = x.astype(float, copy=False)
    w = _rbf_affinity(x, sigma=sigma)

    degree = np.sum(w, axis=1)
    inv_sqrt_degree = np.zeros_like(degree)
    mask = degree > 1e-12
    inv_sqrt_degree[mask] = 1.0 / np.sqrt(degree[mask])

    d_inv_sqrt = np.diag(inv_sqrt_degree)
    l_sym = np.eye(n) - d_inv_sqrt @ w @ d_inv_sqrt

    eigvals, eigvecs = np.linalg.eigh(l_sym)
    u = eigvecs[:, :k]

    row_norm = np.linalg.norm(u, axis=1, keepdims=True)
    row_norm[row_norm < 1e-12] = 1.0
    y = u / row_norm

    _, labels, _ = my_kmeans(y, k, random_seed=random_seed, max_iter=300, tol=1e-4)
    return labels, eigvals
