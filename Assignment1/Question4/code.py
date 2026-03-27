from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ucimlrepo import fetch_ucirepo

warnings.filterwarnings("ignore", category=FutureWarning)


def normalize_missing_markers(df: pd.DataFrame) -> pd.DataFrame:
    """统一常见缺失标记。"""
    return df.replace(["?", "NA", "N/A", ""], np.nan)


def infer_numeric_columns(df: pd.DataFrame, threshold: float = 0.8) -> List[str]:
    """
    自动推断数值列：
    对每列做 to_numeric，若非空转换成功比例 >= threshold，视为数值列。
    """
    numeric_cols: List[str] = []
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        valid = df[col].notna().sum()
        if valid == 0:
            continue
        success_ratio = converted.notna().sum() / valid
        if success_ratio >= threshold:
            numeric_cols.append(col)
    return numeric_cols


def clean_numeric_columns(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """将推断出的数值列转为数值 dtype。"""
    out = df.copy()
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def clip_outliers_iqr(df: pd.DataFrame, numeric_cols: List[str], k: float = 1.5) -> pd.DataFrame:
    """
    噪声处理：IQR 截尾（Winsorization）。
    将超出 [Q1-k*IQR, Q3+k*IQR] 的值裁剪到边界。
    """
    out = df.copy()
    for c in numeric_cols:
        s = out[c]
        if s.notna().sum() < 5:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower, upper = q1 - k * iqr, q3 + k * iqr
        out[c] = s.clip(lower=lower, upper=upper)
    return out


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    use_scaling: bool,
) -> ColumnTransformer:
    """构建缺失值插补 + 编码 + （可选）标准化的预处理器。"""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if use_scaling:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


@dataclass
class ExperimentResult:
    setting: str
    n_features_after_preprocess: int
    pca_components: int
    explained_variance_ratio_sum: float
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float


def run_experiment(
    X: pd.DataFrame,
    numeric_cols: List[str],
    n_clusters: int,
    setting_name: str,
    use_noise_handling: bool,
    use_scaling: bool,
) -> ExperimentResult:
    """单次消融实验：预处理 -> PCA -> KMeans -> 聚类指标。"""
    X_work = X.copy()
    if use_noise_handling:
        X_work = clip_outliers_iqr(X_work, numeric_cols)

    categorical_cols = [c for c in X_work.columns if c not in numeric_cols]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, use_scaling=use_scaling)
    X_pre = preprocessor.fit_transform(X_work)

    # 稀疏矩阵转稠密，便于 PCA
    if hasattr(X_pre, "toarray"):
        X_pre = X_pre.toarray()

    n_features = X_pre.shape[1]
    n_components = int(min(10, n_features, X_pre.shape[0] - 1))
    if n_components < 2:
        n_components = 2

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_pre)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X_pca)

    return ExperimentResult(
        setting=setting_name,
        n_features_after_preprocess=n_features,
        pca_components=n_components,
        explained_variance_ratio_sum=float(np.sum(pca.explained_variance_ratio_)),
        silhouette=float(silhouette_score(X_pca, labels)),
        davies_bouldin=float(davies_bouldin_score(X_pca, labels)),
        calinski_harabasz=float(calinski_harabasz_score(X_pca, labels)),
    )


def main() -> None:
    # 1) 拉取数据
    credit_approval = fetch_ucirepo(id=27)
    X_raw = credit_approval.data.features.copy()
    y = credit_approval.data.targets.copy()

    print("==== Metadata ====")
    print(credit_approval.metadata)
    print("\n==== Variables ====")
    print(credit_approval.variables)

    # 2) 统一缺失标记 + 列类型推断
    X = normalize_missing_markers(X_raw)
    numeric_cols = infer_numeric_columns(X, threshold=0.8)
    X = clean_numeric_columns(X, numeric_cols)
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    print("\n==== Basic Data Info ====")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"numeric cols ({len(numeric_cols)}): {numeric_cols}")
    print(f"categorical cols ({len(categorical_cols)}): {categorical_cols}")

    print("\n==== Missing Rate (Top 10) ====")
    missing_rate = X.isna().mean().sort_values(ascending=False)
    print((missing_rate * 100).head(10).round(2).astype(str) + "%")

    # 3) 预处理消融实验：固定聚类模型，比较步骤影响
    # 为方便解释，取 n_clusters=2（审批通过/不通过的自然二分结构）
    n_clusters = 2
    settings: List[Tuple[str, Dict[str, bool]]] = [
        ("A_missing_only", {"use_noise_handling": False, "use_scaling": False}),
        ("B_missing_plus_noise", {"use_noise_handling": True, "use_scaling": False}),
        ("C_missing_plus_scaling", {"use_noise_handling": False, "use_scaling": True}),
        ("D_full_pipeline", {"use_noise_handling": True, "use_scaling": True}),
    ]

    results: List[ExperimentResult] = []
    for name, cfg in settings:
        res = run_experiment(
            X=X,
            numeric_cols=numeric_cols,
            n_clusters=n_clusters,
            setting_name=name,
            use_noise_handling=cfg["use_noise_handling"],
            use_scaling=cfg["use_scaling"],
        )
        results.append(res)

    result_df = pd.DataFrame([r.__dict__ for r in results]).sort_values("setting")
    print("\n==== PCA + KMeans Ablation Result ====")
    print(result_df.to_string(index=False))

    # 4) 自动生成简要结论（写报告时可直接引用）
    best_sil = result_df.loc[result_df["silhouette"].idxmax()]
    best_db = result_df.loc[result_df["davies_bouldin"].idxmin()]
    best_ch = result_df.loc[result_df["calinski_harabasz"].idxmax()]

    print("\n==== Quick Interpretation ====")
    print(
        f"Silhouette 最优设置: {best_sil['setting']} "
        f"(score={best_sil['silhouette']:.4f})"
    )
    print(
        f"Davies-Bouldin 最优设置: {best_db['setting']} "
        f"(score={best_db['davies_bouldin']:.4f})"
    )
    print(
        f"Calinski-Harabasz 最优设置: {best_ch['setting']} "
        f"(score={best_ch['calinski_harabasz']:.2f})"
    )


if __name__ == "__main__":
    main()