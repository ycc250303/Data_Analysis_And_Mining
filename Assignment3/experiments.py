"""作业3实验脚本：HAC、Spectral 与 K-Means 对比。"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from scipy.cluster.hierarchy import dendrogram
from sklearn.datasets import load_digits, load_iris, load_wine, make_moons
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from hierarchical import my_hierarchical
from kmeans import my_kmeans
from spectral import my_spectral


ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class RunStats:
    silhouette: float
    ari: float
    runtime_sec: float


def _ensure_dirs() -> None:
    RESULT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)


def _safe_silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    unique_cnt = np.unique(labels).size
    if unique_cnt < 2 or unique_cnt >= x.shape[0]:
        return float("nan")
    return float(silhouette_score(x, labels))


def _summarize(stats: list[RunStats]) -> dict[str, float]:
    sil = np.array([s.silhouette for s in stats], dtype=float)
    ari = np.array([s.ari for s in stats], dtype=float)
    t = np.array([s.runtime_sec for s in stats], dtype=float)
    return {
        "mean_silhouette": float(np.nanmean(sil)),
        "std_silhouette": float(np.nanstd(sil, ddof=1)) if len(sil) > 1 else 0.0,
        "mean_ari": float(np.mean(ari)),
        "std_ari": float(np.std(ari, ddof=1)) if len(ari) > 1 else 0.0,
        "avg_runtime_sec": float(np.mean(t)),
        "std_runtime_sec": float(np.std(t, ddof=1)) if len(t) > 1 else 0.0,
    }


def _evaluate_hac(
    x: np.ndarray,
    y: np.ndarray,
    k: int,
    linkage: str,
) -> tuple[RunStats, np.ndarray | None]:
    t0 = time.perf_counter()
    labels, z = my_hierarchical(x, k=k, linkage=linkage)
    cost = time.perf_counter() - t0
    stats = RunStats(
        silhouette=_safe_silhouette(x, labels),
        ari=float(adjusted_rand_score(y, labels)),
        runtime_sec=cost,
    )
    return stats, z


def _evaluate_kmeans(
    x: np.ndarray,
    y: np.ndarray,
    k: int,
    seeds: list[int],
) -> list[RunStats]:
    out: list[RunStats] = []
    for seed in seeds:
        t0 = time.perf_counter()
        _, labels, _ = my_kmeans(x, k, random_seed=seed, max_iter=300, tol=1e-4)
        cost = time.perf_counter() - t0
        out.append(
            RunStats(
                silhouette=_safe_silhouette(x, labels),
                ari=float(adjusted_rand_score(y, labels)),
                runtime_sec=cost,
            )
        )
    return out


def _evaluate_spectral(
    x: np.ndarray,
    y: np.ndarray,
    k: int,
    sigma: float,
    seeds: list[int],
) -> list[RunStats]:
    out: list[RunStats] = []
    for seed in seeds:
        t0 = time.perf_counter()
        labels, _ = my_spectral(x, k, sigma=sigma, random_seed=seed)
        cost = time.perf_counter() - t0
        out.append(
            RunStats(
                silhouette=_safe_silhouette(x, labels),
                ari=float(adjusted_rand_score(y, labels)),
                runtime_sec=cost,
            )
        )
    return out


def _plot_dendrogram(z: np.ndarray, save_path: Path) -> None:
    plt.figure(figsize=(9, 4.5))
    dendrogram(z, no_labels=True, color_threshold=None)
    plt.title("Iris 数据集层次聚类树状图（Complete Linkage）")
    plt.xlabel("样本索引（重排后）")
    plt.ylabel("合并距离")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def _plot_scalability_sample(
    sample_sizes: list[int],
    runtimes: list[float],
    save_path: Path,
) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(sample_sizes, runtimes, marker="o", color="#1f77b4")
    plt.xlabel("样本数")
    plt.ylabel("平均运行时间（秒）")
    plt.title("谱聚类可扩展性：运行时间 vs 样本数")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def _plot_scalability_dim(
    dims: list[int],
    runtimes: list[float],
    save_path: Path,
) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(dims, runtimes, marker="s", color="#d62728")
    plt.xlabel("维度数")
    plt.ylabel("平均运行时间（秒）")
    plt.title("谱聚类可扩展性：运行时间 vs 维度")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def _plot_nonconvex_compare() -> None:
    x, y = make_moons(n_samples=500, noise=0.06, random_state=0)
    x_std = StandardScaler().fit_transform(x)

    _, labels_km, _ = my_kmeans(x_std, 2, random_seed=0)
    labels_hac, _ = my_hierarchical(x_std, 2, linkage="complete")
    labels_sp, _ = my_spectral(x_std, 2, sigma=0.5, random_seed=0)

    plt.figure(figsize=(12, 3.8))
    titles = ["K-Means", "HAC (Complete)", "Spectral (sigma=0.5)"]
    labels_list = [labels_km, labels_hac, labels_sp]
    for i, (title, labels) in enumerate(zip(titles, labels_list), start=1):
        plt.subplot(1, 3, i)
        plt.scatter(x_std[:, 0], x_std[:, 1], c=labels, s=16, cmap="tab10")
        plt.title(title)
        plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "nonconvex_compare.png", dpi=160)
    plt.close()

    plt.figure(figsize=(4, 3.5))
    plt.scatter(x_std[:, 0], x_std[:, 1], c=y, s=16, cmap="tab10")
    plt.title("Moons 真实标签")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "nonconvex_ground_truth.png", dpi=160)
    plt.close()


 
def main() -> None:
    if os.name == "nt":
        os.system("chcp 65001 > nul")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    _ensure_dirs()

    digits = load_digits()
    datasets = {
        "Iris": (*load_iris(return_X_y=True), 3),
        "Wine": (*load_wine(return_X_y=True), 3),
        "Digits400": (digits.data[:400], digits.target[:400], 10),
    }
    sigma_candidates = [0.1, 0.5, 1.0, 2.0, 5.0]
    seeds = [0, 1, 2, 3, 4]

    all_summary: dict[str, dict] = {"datasets": {}}
    print("开始运行作业3实验...")

    iris_linkage_complete: np.ndarray | None = None

    for name, (x_raw, y, k) in datasets.items():
        print(f"\n处理数据集：{name}")
        x = StandardScaler().fit_transform(x_raw)

        x_hac = x
        y_hac = y
        if name == "Digits400":
            x_hac = x[:220]
            y_hac = y[:220]

        single_stat, _ = _evaluate_hac(x_hac, y_hac, k, linkage="single")
        complete_stat, z_complete = _evaluate_hac(x_hac, y_hac, k, linkage="complete")
        if name == "Iris":
            iris_linkage_complete = z_complete

        km_stats = _evaluate_kmeans(x, y, k, seeds=seeds)

        spectral_by_sigma: dict[str, dict] = {}
        best_sigma = None
        best_score = -float("inf")
        best_summary = None
        for sigma in sigma_candidates:
            sp_stats = _evaluate_spectral(x, y, k, sigma=sigma, seeds=seeds)
            sp_summary = _summarize(sp_stats)
            spectral_by_sigma[str(sigma)] = sp_summary
            # 以 ARI 为主，Silhouette 为辅选最佳参数。
            score = sp_summary["mean_ari"] + 0.1 * sp_summary["mean_silhouette"]
            if score > best_score:
                best_score = score
                best_sigma = sigma
                best_summary = sp_summary

        assert best_summary is not None and best_sigma is not None
        km_summary = _summarize(km_stats)

        all_summary["datasets"][name] = {
            "hac_single": _summarize([single_stat]),
            "hac_complete": _summarize([complete_stat]),
            "kmeans": km_summary,
            "spectral_best": {**best_summary, "best_sigma": best_sigma},
            "spectral_all_sigma": spectral_by_sigma,
        }

        print(
            f"HAC(single) ARI={single_stat.ari:.4f}, HAC(complete) ARI={complete_stat.ari:.4f}, "
            f"K-Means ARI={km_summary['mean_ari']:.4f}, Spectral(best sigma={best_sigma}) ARI={best_summary['mean_ari']:.4f}"
        )

    if iris_linkage_complete is not None:
        _plot_dendrogram(iris_linkage_complete, FIG_DIR / "dendrogram_iris_complete.png")

    _plot_nonconvex_compare()

    # 谱聚类可扩展性（Digits 子集）
    x_std = StandardScaler().fit_transform(digits.data)
    sample_sizes = [100, 300, 500, 800, 1000]
    dim_sizes = [2, 4, 8, 16, 32, 48, 64]

    runtime_by_n: list[float] = []
    for n in sample_sizes:
        x_n = x_std[:n]
        runs = []
        for seed in [0, 1, 2]:
            t0 = time.perf_counter()
            my_spectral(x_n, 10, sigma=1.0, random_seed=seed)
            runs.append(time.perf_counter() - t0)
        runtime_by_n.append(float(np.mean(runs)))

    runtime_by_d: list[float] = []
    x_1000 = x_std[:1000]
    for d in dim_sizes:
        if d < 64:
            x_d = PCA(n_components=d, random_state=0).fit_transform(x_1000)
        else:
            x_d = x_1000.copy()
        runs = []
        for seed in [0, 1, 2]:
            t0 = time.perf_counter()
            my_spectral(x_d, 10, sigma=1.0, random_seed=seed)
            runs.append(time.perf_counter() - t0)
        runtime_by_d.append(float(np.mean(runs)))

    _plot_scalability_sample(sample_sizes, runtime_by_n, FIG_DIR / "spectral_runtime_vs_samples.png")
    _plot_scalability_dim(dim_sizes, runtime_by_d, FIG_DIR / "spectral_runtime_vs_dimensions.png")

    all_summary["scalability"] = {
        "sample_sizes": sample_sizes,
        "runtime_vs_samples": runtime_by_n,
        "dimensions": dim_sizes,
        "runtime_vs_dimensions": runtime_by_d,
    }

    (RESULT_DIR / "summary.json").write_text(
        json.dumps(all_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_report_markdown(all_summary)
    _write_report_pdf(all_summary)

    print("\n实验完成。")
    print(f"- 结果文件：{RESULT_DIR / 'summary.json'}")
    print(f"- 图表目录：{FIG_DIR}")


if __name__ == "__main__":
    main()
