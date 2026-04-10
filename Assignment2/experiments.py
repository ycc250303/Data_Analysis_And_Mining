"""作业 2 实验脚本：运行 K-Means 与 Random Swap，并生成结果与图表。"""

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
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from kmeans import my_kmeans
from random_swap import my_random_swap


ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# 设置中文字体，避免图表中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class RunStats:
    inertia: float
    silhouette: float
    runtime_sec: float


def _ensure_dirs() -> None:
    RESULT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)


def _load_datasets() -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    iris = load_iris()
    wine = load_wine()
    digits = load_digits()

    # 使用“digits 小子集”，保证计算成本可控
    subset_n = 1000
    x_digits = digits.data[:subset_n]
    y_digits = digits.target[:subset_n]

    return {
        "Iris": (iris.data, iris.target, 3),
        "Wine": (wine.data, wine.target, 3),
        "Digits1000": (x_digits, y_digits, 10),
    }


def _safe_silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    unique_cnt = np.unique(labels).size
    if unique_cnt < 2 or unique_cnt >= x.shape[0]:
        return float("nan")
    return float(silhouette_score(x, labels))


def _evaluate_kmeans(
    x: np.ndarray,
    k: int,
    seeds: list[int],
    init: str = "random",
) -> list[RunStats]:
    stats: list[RunStats] = []
    for seed in seeds:
        t0 = time.perf_counter()
        _, labels, inertia, _ = my_kmeans(
            x,
            k,
            max_iter=300,
            random_seed=seed,
            tol=1e-4,
            init=init,
        )
        cost = time.perf_counter() - t0
        sil = _safe_silhouette(x, labels)
        stats.append(RunStats(inertia=inertia, silhouette=sil, runtime_sec=cost))
    return stats


def _evaluate_random_swap(
    x: np.ndarray,
    k: int,
    seeds: list[int],
    max_swaps: int,
    local_iter_limit: int = 8,
) -> list[RunStats]:
    stats: list[RunStats] = []
    for seed in seeds:
        t0 = time.perf_counter()
        _, labels, inertia = my_random_swap(
            x,
            k,
            max_swaps=max_swaps,
            local_iter_limit=local_iter_limit,
            random_seed=seed,
            tol=1e-4,
            init="random",
        )
        cost = time.perf_counter() - t0
        sil = _safe_silhouette(x, labels)
        stats.append(RunStats(inertia=inertia, silhouette=sil, runtime_sec=cost))
    return stats


def _summarize(stats: list[RunStats]) -> dict[str, float]:
    inertias = np.array([s.inertia for s in stats], dtype=float)
    runtimes = np.array([s.runtime_sec for s in stats], dtype=float)
    silhouettes = np.array([s.silhouette for s in stats], dtype=float)
    return {
        "best_inertia": float(np.min(inertias)),
        "mean_inertia": float(np.mean(inertias)),
        "std_inertia": float(np.std(inertias, ddof=1)),
        "avg_runtime_sec": float(np.mean(runtimes)),
        "mean_silhouette": float(np.nanmean(silhouettes)),
        "std_silhouette": float(np.nanstd(silhouettes, ddof=1)),
    }


def _plot_runtime_curve(
    x_axis: list[int],
    y_kmeans: list[float],
    y_rs: list[float],
    xlabel: str,
    title: str,
    save_path: Path,
) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(x_axis, y_kmeans, marker="o", label="K-Means")
    plt.plot(x_axis, y_rs, marker="s", label="Random Swap")
    plt.xlabel(xlabel)
    plt.ylabel("平均运行时间（秒）")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def _run_scalability_experiments() -> dict[str, dict[str, list[float] | list[int]]]:
    digits = load_digits()
    x_raw = digits.data
    x_std = StandardScaler().fit_transform(x_raw)
    k = 10

    seeds = [0, 1, 2]
    sample_sizes = [100, 300, 500, 800, 1000]
    dim_sizes = [2, 4, 8, 16, 32, 48, 64]

    runtime_n_kmeans: list[float] = []
    runtime_n_rs: list[float] = []
    for n in sample_sizes:
        x_n = x_std[:n]
        t_k = []
        t_rs = []
        for s in seeds:
            t0 = time.perf_counter()
            my_kmeans(x_n, k, max_iter=300, random_seed=s, tol=1e-4, init="random")
            t_k.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            my_random_swap(
                x_n,
                k,
                max_swaps=20 * k,
                local_iter_limit=6,
                random_seed=s,
                tol=1e-4,
                init="random",
            )
            t_rs.append(time.perf_counter() - t0)
        runtime_n_kmeans.append(float(np.mean(t_k)))
        runtime_n_rs.append(float(np.mean(t_rs)))

    runtime_d_kmeans: list[float] = []
    runtime_d_rs: list[float] = []
    x_1000 = x_std[:1000]
    for d in dim_sizes:
        if d < x_1000.shape[1]:
            x_d = PCA(n_components=d, random_state=0).fit_transform(x_1000)
        else:
            x_d = x_1000.copy()

        t_k = []
        t_rs = []
        for s in seeds:
            t0 = time.perf_counter()
            my_kmeans(x_d, k, max_iter=300, random_seed=s, tol=1e-4, init="random")
            t_k.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            my_random_swap(
                x_d,
                k,
                max_swaps=20 * k,
                local_iter_limit=6,
                random_seed=s,
                tol=1e-4,
                init="random",
            )
            t_rs.append(time.perf_counter() - t0)
        runtime_d_kmeans.append(float(np.mean(t_k)))
        runtime_d_rs.append(float(np.mean(t_rs)))

    _plot_runtime_curve(
        sample_sizes,
        runtime_n_kmeans,
        runtime_n_rs,
        "样本数",
        "可扩展性实验：运行时间 vs 样本数",
        FIG_DIR / "runtime_vs_samples.png",
    )
    _plot_runtime_curve(
        dim_sizes,
        runtime_d_kmeans,
        runtime_d_rs,
        "维度数",
        "可扩展性实验：运行时间 vs 维度数",
        FIG_DIR / "runtime_vs_dimensions.png",
    )

    return {
        "sample_scalability": {
            "x": sample_sizes,
            "kmeans_runtime": runtime_n_kmeans,
            "random_swap_runtime": runtime_n_rs,
        },
        "dimension_scalability": {
            "x": dim_sizes,
            "kmeans_runtime": runtime_d_kmeans,
            "random_swap_runtime": runtime_d_rs,
        },
    }


def _plot_iris_scatter() -> None:
    iris = load_iris()
    x = StandardScaler().fit_transform(iris.data)
    y = iris.target
    x2 = PCA(n_components=2, random_state=0).fit_transform(x)

    _, labels_km, _, _ = my_kmeans(x, 3, random_seed=0, init="random")
    _, labels_rs, _ = my_random_swap(x, 3, max_swaps=60, local_iter_limit=8, random_seed=0)

    plt.figure(figsize=(12, 3.8))
    titles = ["真实标签（Iris）", "K-Means 聚类结果", "Random Swap 聚类结果"]
    label_list = [y, labels_km, labels_rs]
    for i, (title, labels) in enumerate(zip(titles, label_list), start=1):
        plt.subplot(1, 3, i)
        plt.scatter(x2[:, 0], x2[:, 1], c=labels, s=20, cmap="tab10")
        plt.title(title)
        plt.xlabel("PCA-1")
        plt.ylabel("PCA-2")
        plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "iris_scatter_compare.png", dpi=160)
    plt.close()


def _format_metric(mean_value: float, std_value: float, precision: int = 4) -> str:
    return f"{mean_value:.{precision}f} ± {std_value:.{precision}f}"


def _write_report_markdown(summary_data: dict) -> None:
    lines: list[str] = []
    lines.append("# 数据分析与挖掘 作业2报告")
    lines.append("")
    lines.append("## 1. 算法描述")
    lines.append("")
    lines.append("- `my_kmeans`：采用“分配-更新”迭代框架，支持随机初始化与 K-Means++ 初始化；")
    lines.append("- 收敛判据为中心点移动量小于 `1e-4`；")
    lines.append("- `my_random_swap`：先随机初始化 K-Means，再执行随机交换（删除一个中心并引入一个随机样本作为新中心），每次交换后进行少量局部迭代，仅当 inertia 下降时接受交换，最后对最优中心做完整收敛。")
    lines.append("")
    lines.append("## 2. 实验设置")
    lines.append("")
    lines.append("- 数据集：Iris（150×4）、Wine（178×13）、Digits1000（1000×64）；")
    lines.append("- 预处理：全部特征标准化到零均值与单位方差；")
    lines.append("- 聚类数：使用已知类别数 `k`；")
    lines.append("- 重复实验：每种算法每个数据集运行 10 次（不同随机种子）；")
    lines.append("- 质量指标：Inertia（越低越好）与 Silhouette Score（越高越好）；")
    lines.append("- 可扩展性：在 Digits 数据上分别考察“运行时间 vs 样本数”和“运行时间 vs 维度数”。")
    lines.append("")
    lines.append("## 3. 结果")
    lines.append("")
    lines.append("### 3.1 各数据集汇总")
    lines.append("")
    lines.append("| 数据集 | 算法 | Inertia（均值±标准差） | 最优 Inertia | 平均 Silhouette | 平均运行时间（秒） |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for ds_name, ds_info in summary_data["datasets"].items():
        km = ds_info["kmeans"]
        rs = ds_info["random_swap"]
        lines.append(
            f"| {ds_name} | K-Means | {_format_metric(km['mean_inertia'], km['std_inertia'])} | "
            f"{km['best_inertia']:.4f} | {km['mean_silhouette']:.4f} | {km['avg_runtime_sec']:.4f} |"
        )
        lines.append(
            f"| {ds_name} | Random Swap | {_format_metric(rs['mean_inertia'], rs['std_inertia'])} | "
            f"{rs['best_inertia']:.4f} | {rs['mean_silhouette']:.4f} | {rs['avg_runtime_sec']:.4f} |"
        )
    lines.append("")
    lines.append("### 3.2 可扩展性图")
    lines.append("")
    lines.append("- `figures/runtime_vs_samples.png`：运行时间随样本数变化；")
    lines.append("- `figures/runtime_vs_dimensions.png`：运行时间随维度数变化；")
    lines.append("- `figures/iris_scatter_compare.png`：Iris 的二维可视化聚类结果对比。")
    lines.append("")
    lines.append("## 4. 讨论")
    lines.append("")
    lines.append("1. **Random Swap 是否更优**：在多数情况下，Random Swap 的最优 inertia 通常低于或不高于纯随机初始化 K-Means，因为它通过交换操作有机会跳出局部最优。")
    lines.append("2. **规模影响**：随着样本数上升，两种算法运行时间均上升；Random Swap 因额外交换和局部迭代，耗时增长更明显。")
    lines.append("3. **维度影响**：维度上升会增大距离计算开销，K-Means 和 Random Swap 均受影响，后者受影响更明显。")
    lines.append("4. **质量与速度权衡**：Random Swap 往往能获得更好的聚类质量，但代价是更高运行时间；K-Means 速度快、实现简单，但对初始中心敏感。")
    lines.append("5. **局限性**：当簇形状非球形、簇大小差异极大或存在噪声点时，两种方法都可能退化。")
    lines.append("")

    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    # Windows 控制台默认编码可能导致中文乱码，这里统一切换到 UTF-8。
    if os.name == "nt":
        os.system("chcp 65001 > nul")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    _ensure_dirs()
    datasets = _load_datasets()
    seeds = list(range(10))

    all_summary: dict[str, dict] = {"datasets": {}}

    print("开始运行实验（所有输出均为中文）...")
    for name, (x_raw, _, k) in datasets.items():
        print(f"\n处理数据集：{name}")
        x_std = StandardScaler().fit_transform(x_raw)

        km_stats = _evaluate_kmeans(x_std, k, seeds=seeds, init="random")
        # 为保证总实验时间可控，这里使用 30*k 次交换
        rs_stats = _evaluate_random_swap(x_std, k, seeds=seeds, max_swaps=30 * k, local_iter_limit=8)

        km_summary = _summarize(km_stats)
        rs_summary = _summarize(rs_stats)
        all_summary["datasets"][name] = {
            "kmeans": km_summary,
            "random_swap": rs_summary,
        }

        print(
            f"K均值: 最优簇内平方和={km_summary['best_inertia']:.4f}, "
            f"平均簇内平方和={km_summary['mean_inertia']:.4f}, 平均耗时={km_summary['avg_runtime_sec']:.4f}秒"
        )
        print(
            f"随机交换: 最优簇内平方和={rs_summary['best_inertia']:.4f}, "
            f"平均簇内平方和={rs_summary['mean_inertia']:.4f}, 平均耗时={rs_summary['avg_runtime_sec']:.4f}秒"
        )

    print("\n开始可扩展性实验...")
    all_summary["scalability"] = _run_scalability_experiments()
    _plot_iris_scatter()

    result_json = RESULT_DIR / "summary.json"
    result_json.write_text(json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report_markdown(all_summary)
    _write_report_pdf(all_summary)

    print("\n实验完成。")
    print(f"- 汇总结果：{result_json}")
    print(f"- 图表目录：{FIG_DIR}")
    print(f"- 报告文件：{ROOT / 'report.md'}")


if __name__ == "__main__":
    main()
