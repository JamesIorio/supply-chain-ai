from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.baseline.pca import build_pca_preprocessor
from src.models.baseline.preprocessing import NUMERIC_FEATURES
from src.pipelines.dataco_modeling import (
    DATACO_GROUPS,
    DEFAULT_INPUT,
    RESULTS_DIR,
    load_order_time_data,
    select_order_time_features,
)


def fit_numeric_pca(train_df: pd.DataFrame, feature_columns: list[str]):
    """Fit imputation, scaling, and PCA on the training rows' numeric columns."""
    numeric_columns = [c for c in feature_columns if c in NUMERIC_FEATURES]
    if len(numeric_columns) < 2:
        raise ValueError("PCA needs at least two numeric features.")

    preprocessor = build_pca_preprocessor(
        numeric_columns,
        n_components=len(numeric_columns),
    )
    transformed = preprocessor.fit_transform(train_df[numeric_columns])
    pca = preprocessor.named_transformers_["numeric_pca"].named_steps["pca"]
    return numeric_columns, pca, np.asarray(transformed)


def build_variance_table(pca) -> pd.DataFrame:
    """Per-component and cumulative explained variance."""
    ratios = pca.explained_variance_ratio_
    return pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(ratios))],
            "explained_variance_ratio": ratios,
            "cumulative_explained_variance": np.cumsum(ratios),
        }
    )


def build_loadings_table(pca, numeric_columns: list[str]) -> pd.DataFrame:
    """Long-format loadings: one row per component and original feature."""
    rows = [
        {"component": f"PC{i + 1}", "feature": feature, "loading": float(value)}
        for i, component in enumerate(pca.components_)
        for feature, value in zip(numeric_columns, component)
    ]
    return pd.DataFrame(rows)


def build_projection_table(
        projected: np.ndarray,
        y_train: pd.Series,
        sample_size: int,
        random_state: int,
) -> pd.DataFrame:
    """Sampled PC1/PC2 coordinates with the label, for descriptive plotting only."""
    table = pd.DataFrame(
        {
            "PC1": projected[:, 0],
            "PC2": projected[:, 1],
            "is_late": y_train.to_numpy(),
        }
    )
    if len(table) > sample_size:
        table = table.sample(sample_size, random_state=random_state)
    return table.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export training-fit PCA diagnostics for create_model_diagnostics."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--add-groups",
        nargs="*",
        choices=DATACO_GROUPS,
        default=[],
        help="Optional DataCo feature groups to add to the order-time baseline.",
    )
    parser.add_argument("--exclude-features", nargs="*", default=[])
    parser.add_argument("--sample-size", type=int, default=10000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR / "diagnostics",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df, _validation_df, _manifest = load_order_time_data(args.input.resolve())
    features, _groups, _excluded = select_order_time_features(
        set(train_df.columns),
        args.add_groups,
        args.exclude_features,
    )

    numeric_columns, pca, projected = fit_numeric_pca(train_df, features)
    y_train = pd.to_numeric(train_df["is_late"], errors="raise").astype(int)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "pca_variance.csv": build_variance_table(pca),
        "pca_loadings.csv": build_loadings_table(pca, numeric_columns),
        "pca_projection.csv": build_projection_table(
            projected, y_train, args.sample_size, args.random_state
        ),
    }
    for name, table in outputs.items():
        path = args.output_dir / name
        table.to_csv(path, index=False)
        print(f"Saved {path}")

    print(f"PCA was fit on {len(train_df)} training rows and {len(numeric_columns)} numeric features.")
    print("Validation and test rows were not used.")


if __name__ == "__main__":
    main()
