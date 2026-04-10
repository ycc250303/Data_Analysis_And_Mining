"""层次聚类（HAC）实现：支持 single / complete linkage。"""

from __future__ import annotations

import numpy as np


def _pairwise_distances(x: np.ndarray) -> np.ndarray:
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    dist_sq = np.maximum(x_norm + x_norm.T - 2.0 * x @ x.T, 0.0)
    return np.sqrt(dist_sq)


def my_hierarchical(
    x: np.ndarray,
    k: int,
    linkage: str = "single",
) -> tuple[np.ndarray, np.ndarray]:
    """
    HAC 主函数。

    参数:
        x: 输入矩阵，形状 (n, d)
        k: 目标簇数
        linkage: "single" 或 "complete"

    返回:
        labels: 长度 n 的簇标签
        linkage_matrix: 形状 (n-1, 4)，可直接用于 dendrogram
    """
    if x.ndim != 2:
        raise ValueError("输入数据 x 必须是二维矩阵。")
    n, _ = x.shape
    if not 1 <= k <= n:
        raise ValueError("k 必须在 [1, n] 范围内。")
    if linkage not in {"single", "complete"}:
        raise ValueError("linkage 仅支持 'single' 或 'complete'。")

    x = x.astype(float, copy=False)
    point_dist = _pairwise_distances(x)

    clusters: dict[int, np.ndarray] = {i: np.array([i], dtype=int) for i in range(n)}
    active_ids: list[int] = list(range(n))
    next_cluster_id = n
    z = np.zeros((n - 1, 4), dtype=float)

    for step in range(n - 1):
        best_i = -1
        best_j = -1
        best_d = float("inf")

        for pos_i in range(len(active_ids) - 1):
            ci = active_ids[pos_i]
            idx_i = clusters[ci]
            for pos_j in range(pos_i + 1, len(active_ids)):
                cj = active_ids[pos_j]
                idx_j = clusters[cj]
                block = point_dist[np.ix_(idx_i, idx_j)]
                dij = float(np.min(block) if linkage == "single" else np.max(block))

                if dij < best_d or (
                    np.isclose(dij, best_d) and (ci, cj) < (best_i, best_j)
                ):
                    best_i, best_j, best_d = ci, cj, dij

        merged = np.concatenate([clusters[best_i], clusters[best_j]])
        z[step, 0] = float(best_i)
        z[step, 1] = float(best_j)
        z[step, 2] = best_d
        z[step, 3] = float(merged.size)

        active_ids.remove(best_i)
        active_ids.remove(best_j)
        del clusters[best_i]
        del clusters[best_j]

        clusters[next_cluster_id] = merged
        active_ids.append(next_cluster_id)
        next_cluster_id += 1

    # 从前 n-k 次合并得到目标 k 簇。
    replay_clusters: dict[int, np.ndarray] = {i: np.array([i], dtype=int) for i in range(n)}
    for t in range(n - k):
        a = int(z[t, 0])
        b = int(z[t, 1])
        new_id = n + t
        replay_clusters[new_id] = np.concatenate([replay_clusters[a], replay_clusters[b]])
        del replay_clusters[a]
        del replay_clusters[b]

    labels = np.zeros(n, dtype=int)
    for lb, members in enumerate(replay_clusters.values()):
        labels[members] = lb

    return labels, z
