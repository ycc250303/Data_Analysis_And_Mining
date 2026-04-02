from __future__ import annotations

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo


def normalize_missing_markers(df: pd.DataFrame) -> pd.DataFrame:
    """将常见缺失标记统一为 NaN。"""
    out = df.copy()
    out = out.replace(["?", "NA", "N/A", ""], np.nan)
    return out


def print_missing_report(df: pd.DataFrame, cols: list[str]) -> None:
    """输出指定字段的缺失数量与缺失率。"""
    n = len(df)
    print("==== Missing Report ====")
    for c in cols:
        if c not in df.columns:
            print(f"{c}: 列不存在")
            continue
        miss = df[c].isna().sum()
        rate = miss / n if n else 0
        print(f"{c}: missing={miss}, rate={rate:.2%}")


def impute_ca_groupwise_mode(df: pd.DataFrame) -> pd.Series:
    """
    方法1：分层众数插补。
    分层策略：sex + age_bin + cp（若列缺失则自动降级）。
    """
    out = df["ca"].copy()
    work = df.copy()

    if "age" in work.columns:
        work["age_bin"] = pd.cut(
            pd.to_numeric(work["age"], errors="coerce"),
            bins=[0, 40, 55, 70, 120],
            labels=["<=40", "41-55", "56-70", ">70"],
            include_lowest=True,
        )

    group_cols = [c for c in ["sex", "age_bin", "cp"] if c in work.columns]
    global_mode = work["ca"].mode(dropna=True)
    global_fill = global_mode.iloc[0] if not global_mode.empty else 0

    if group_cols:
        grouped_mode = (
            work.groupby(group_cols)["ca"]
            .apply(lambda s: s.mode(dropna=True).iloc[0] if not s.mode(dropna=True).empty else np.nan)
            .rename("ca_mode")
            .reset_index()
        )
        work = work.merge(grouped_mode, on=group_cols, how="left")
        out = out.fillna(work["ca_mode"]).fillna(global_fill)
    else:
        out = out.fillna(global_fill)

    out = pd.to_numeric(out, errors="coerce").fillna(global_fill)
    return out


def impute_ca_knn(df: pd.DataFrame, n_neighbors: int = 5) -> pd.Series:
    """
    方法2：KNN 插补（模型驱动）。
    如果 sklearn 不可用，回退到全局众数插补。
    """
    try:
        from sklearn.impute import KNNImputer
    except Exception:
        fallback_mode = df["ca"].mode(dropna=True)
        fill = fallback_mode.iloc[0] if not fallback_mode.empty else 0
        return pd.to_numeric(df["ca"], errors="coerce").fillna(fill)

    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    features = [c for c in numeric_df.columns if c != "ca"]
    use_cols = ["ca"] + features

    imputer = KNNImputer(n_neighbors=n_neighbors)
    imputed = imputer.fit_transform(numeric_df[use_cols])
    ca_imputed = pd.Series(imputed[:, 0], index=df.index, name="ca_knn")

    # ca 通常是离散计数型，约束到常见合法范围
    ca_imputed = ca_imputed.round().clip(lower=0, upper=3)
    return ca_imputed


def main() -> None:
    # 调取数据集
    heart_disease = fetch_ucirepo(id=45)

    # 数据（以 pandas DataFrame 格式存储）
    X = normalize_missing_markers(heart_disease.data.features)
    y = heart_disease.data.targets

    print("==== Metadata ====")
    print(heart_disease.metadata)
    print("\n==== Variables ====")
    print(heart_disease.variables)
    print("\n==== X Head ====")
    print(X.head())
    print("\n==== y Head ====")
    print(y.head())

    print()
    print_missing_report(X, ["ca", "thal"])

    # 构建两种 ca 插补结果，便于后续比较
    if "ca" in X.columns:
        ca_group = impute_ca_groupwise_mode(X)
        ca_knn = impute_ca_knn(X, n_neighbors=5)

        preview = pd.DataFrame(
            {
                "ca_original": pd.to_numeric(X["ca"], errors="coerce"),
                "ca_group_mode": ca_group,
                "ca_knn": ca_knn,
            }
        )
        print("\n==== CA Imputation Preview (head 15) ====")
        print(preview.head(15))

        print("\n==== Distribution Compare ====")
        print("original(non-null):")
        print(preview["ca_original"].dropna().value_counts().sort_index())
        print("\ngroup-wise mode:")
        print(preview["ca_group_mode"].value_counts().sort_index())
        print("\nknn:")
        print(preview["ca_knn"].value_counts().sort_index())
    else:
        print("\n列 ca 不存在，无法演示插补。")


if __name__ == "__main__":
    main()