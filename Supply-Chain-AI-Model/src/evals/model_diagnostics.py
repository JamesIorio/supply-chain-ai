"""Diagnostic plots for K-means, PCA, and Random Forest CV results."""

from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt

def _read_csv(path: Path, required: set[str]) -> pd.DataFrame:
    """Load a diagnostics CSV and check its required columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    frame = pd.read_csv(path)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame

def _safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_")


def plot_kmeans_scores(path: Path, output_dir: Path) -> Path:
    """Plot K-means inertia and silhouette score against k."""
    frame = _read_csv(path, {"k", "inertia", "silhouette_score"})
    """Inerita: within cluster sum of squares"""

    for column in ("k", "inertia", "silhouette_score"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["k", "inertia"]).sort_values("k")
    if frame.empty:
        raise ValueError(f"{path.name} has no numeric k/inertia rows")

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(frame["k"], frame["inertia"], marker="o")
    axes[0].set(
        title="K-means Elbow Curve",
        xlabel="Number of clusters (k)",
        ylabel="Inertia",
    )

    axes[1].plot(
        frame["k"],
        frame["silhouette_score"],
        marker="o",
        color="darkorange",
    )
    axes[1].set(
        title="K-means Silhouette Score",
        xlabel="Number of clusters (k)",
        ylabel="Silhouette score",
    )

    for axis in axes:
        axis.grid(alpha=0.25)

    figure.tight_layout()
    output = output_dir / f"kmeans_scores_{_safe_stem(path)}.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output

def plot_cluster_labels(path: Path, output_dir: Path) -> Path:
    """Plot late/on-time proportions by cluster for interpretation."""
    frame = _read_csv(path, {"cluster", "is_late"})
    frame = frame.dropna(subset=["cluster", "is_late"])
    if frame.empty:
        raise ValueError(f"{path.name} has no labeled cluster assignments")

    table = pd.crosstab(
        frame["cluster"],
        frame["is_late"],
        normalize="index",
    ).reindex(columns=[0, 1], fill_value=0)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    table.rename(columns={0: "On time", 1: "Late"}).plot(
        kind="bar",
        stacked=True,
        color=["steelblue", "tomato"],
        ax=axis,
    )
    axis.set(
        title="Late Shipment Share by K-means Cluster",
        xlabel="Cluster",
        ylabel="Share",
        ylim=(0, 1),
    )
    axis.legend(title="DataCo label")
    axis.tick_params(axis="x", rotation=0)

    figure.tight_layout()
    output = output_dir / f"kmeans_labels_{_safe_stem(path)}.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_pca_variance(path: Path, output_dir: Path) -> Path:
    """Plot per-component and cumulative explained variance."""
    frame = _read_csv(path, {"component", "explained_variance_ratio"})
    frame["explained_variance_ratio"] = pd.to_numeric(
        frame["explained_variance_ratio"],
        errors="coerce",
    )
    frame = frame.dropna(subset=["explained_variance_ratio"]).copy()
    if frame.empty:
        raise ValueError(f"{path.name} has no numeric PCA variance rows")

    if "cumulative_explained_variance" in frame:
        cumulative = pd.to_numeric(
            frame["cumulative_explained_variance"],
            errors="coerce",
        )
    else:
        cumulative = frame["explained_variance_ratio"].cumsum()

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 5))
    positions = range(len(frame))

    axis.bar(
        positions,
        frame["explained_variance_ratio"],
        color="steelblue",
        label="Per component",
    )
    axis.plot(
        positions,
        cumulative,
        color="darkorange",
        marker="o",
        label="Cumulative",
    )
    axis.set(
        title="PCA Explained Variance",
        xlabel="Principal component",
        ylabel="Variance ratio",
        ylim=(0, 1.02),
    )
    axis.set_xticks(
        list(positions),
        frame["component"].astype(str),
        rotation=45,
        ha="right",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()

    figure.tight_layout()
    output = output_dir / f"pca_variance_{_safe_stem(path)}.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output

def plot_pca_loadings(
        path: Path,
        output_dir: Path,
        top_features: int = 12,
) -> Path:
    """Plot the largest absolute feature loadings for each component."""
    frame = _read_csv(path, {"component", "feature", "loading"})
    frame["loading"] = pd.to_numeric(frame["loading"], errors="coerce")
    frame = frame.dropna(subset=["loading"])
    if frame.empty:
        raise ValueError(f"{path.name} has no numeric PCA loadings")

    selected = (
        frame.assign(abs_loading=frame["loading"].abs())
        .sort_values("abs_loading", ascending=False)
        .groupby("component", group_keys=False)
        .head(top_features)
    )
    pivot = selected.pivot(
        index="feature",
        columns="component",
        values="loading",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(
        figsize=(max(7, 1.5 * len(pivot.columns)),
                 max(4, 0.32 * len(pivot.index))),
    )
    bound = max(float(pivot.abs().max().max()), 1e-9)
    image = axis.imshow(
        pivot.fillna(0).to_numpy(),
        aspect="auto",
        cmap="coolwarm",
        vmin=-bound,
        vmax=bound,
    )
    axis.set_xticks(range(len(pivot.columns)), pivot.columns.astype(str))
    axis.set_yticks(range(len(pivot.index)), pivot.index.astype(str))
    axis.set(
        title="PCA Feature Loadings",
        xlabel="Component",
        ylabel="Feature",
    )
    figure.colorbar(image, ax=axis, label="Loading")

    figure.tight_layout()
    output = output_dir / f"pca_loadings_{_safe_stem(path)}.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output

def plot_pca_projection(
    path: Path,
    output_dir: Path,
    sample_size: int = 10000,
) -> Path:
    """Plot a sampled PC1/PC2 projection, optionally colored by is_late."""
    frame = _read_csv(path, {"PC1", "PC2"})
    frame["PC1"] = pd.to_numeric(frame["PC1"], errors="coerce")
    frame["PC2"] = pd.to_numeric(frame["PC2"], errors="coerce")
    frame = frame.dropna(subset=["PC1", "PC2"])

    if frame.empty:
        raise ValueError(f"{path.name} has no numeric projection rows")
    if len(frame) > sample_size:
        frame = frame.sample(sample_size, random_state=42)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 6))

    if "is_late" in frame:
        for value, label, color in [
            (0, "On time", "steelblue"),
            (1, "Late", "tomato"),
        ]:
            subset = frame.loc[frame["is_late"].eq(value)]
            axis.scatter(
                subset["PC1"],
                subset["PC2"],
                s=10,
                alpha=0.45,
                label=label,
                c=color,
            )
        axis.legend(title="DataCo label")
    else:
        axis.scatter(frame["PC1"], frame["PC2"], s=10, alpha=0.45)

    axis.set(
        title="PCA Projection (sampled rows)",
        xlabel="PC1",
        ylabel="PC2",
    )
    axis.grid(alpha=0.2)

    figure.tight_layout()
    output = output_dir / f"pca_projection_{_safe_stem(path)}.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output

def plot_random_forest_cv(
        path: Path,
        output_dir: Path,
        top_n: int = 20,
) -> Path:
    """Plot top CV configurations with their fold-to-fold standard deviation."""
    frame = _read_csv(path, {"mean_test_score", "std_test_score"})

    for column in ("mean_test_score", "std_test_score"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["mean_test_score", "std_test_score"])
    parameter_columns = sorted(
        column for column in frame.columns if column.startswith("param_")
    )
    if frame.empty or not parameter_columns:
        raise ValueError(
            f"{path.name} needs numeric CV scores and at least one param_* column"
        )

    frame = (
        frame.sort_values("mean_test_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    labels = frame[parameter_columns].astype(str).apply(
        lambda row: " | ".join(
            f"{column.removeprefix('param_')}={value}"
            for column, value in row.items()
        ),
        axis=1,
    )

    order = frame["mean_test_score"].argsort()
    frame = frame.iloc[order]
    labels = labels.iloc[order]

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, max(5, 0.42 * len(frame))))
    axis.barh(
        labels,
        frame["mean_test_score"],
        xerr=frame["std_test_score"],
        capsize=3,
        color="slateblue",
    )
    axis.set(
        title="Random Forest Cross-validation: Top Configurations",
        xlabel="Mean CV score (error bars show fold standard deviation)",
        ylabel="Hyperparameters",
    )
    axis.grid(axis="x", alpha=0.25)

    figure.tight_layout()
    output = output_dir / f"random_forest_cv_{_safe_stem(path)}.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output