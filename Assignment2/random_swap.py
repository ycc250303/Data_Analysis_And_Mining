"""随机交换聚类算法实现。"""

from __future__ import annotations

import numpy as np

from kmeans import my_kmeans


def my_random_swap(
    x: np.ndarray,
    k: int,
    max_swaps: int | None = None,
    local_iter_limit: int = 8,
    random_seed: int | None = None,
    tol: float = 1e-4,
    init: str = "random",
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    随机交换算法流程：
    1) 先做一次 K-Means 得到初始中心；
    2) 反复随机替换一个中心并做少量局部迭代；
    3) 若 inertia 变小则接受，否则回退；
    4) 最后从最优中心做一次完整收敛。
    """
    if x.ndim != 2:
        raise ValueError("输入数据 x 必须是二维矩阵。")
    n, d = x.shape
    if not 1 <= k <= n:
        raise ValueError("k 必须在 [1, n] 范围内。")
    if max_swaps is None:
        max_swaps = 100 * k
    if local_iter_limit <= 0:
        raise ValueError("local_iter_limit 必须为正整数。")

    rng = np.random.default_rng(random_seed)
    x = x.astype(float, copy=False)

    best_centroids, best_labels, best_inertia, _ = my_kmeans(
        x,
        k,
        max_iter=300,
        random_seed=random_seed,
        tol=tol,
        init=init,
    )

    for _ in range(max_swaps):
        candidate = best_centroids.copy()
        remove_idx = int(rng.integers(0, k))
        add_idx = int(rng.integers(0, n))
        candidate[remove_idx] = x[add_idx]

        cand_centroids, cand_labels, cand_inertia, _ = my_kmeans(
            x,
            k,
            max_iter=local_iter_limit,
            random_seed=int(rng.integers(0, 10**9)),
            tol=tol,
            init_centroids=candidate,
        )

        if cand_inertia < best_inertia:
            best_centroids = cand_centroids
            best_labels = cand_labels
            best_inertia = cand_inertia

    final_centroids, final_labels, final_inertia, _ = my_kmeans(
        x,
        k,
        max_iter=300,
        random_seed=int(rng.integers(0, 10**9)),
        tol=tol,
        init_centroids=best_centroids,
    )
    return final_centroids, final_labels, final_inertia
