"""Create K-means, PCA, and Random Forest cross-validation plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.evals.model_diagnostics import (
    plot_cluster_labels,
    plot_kmeans_scores,
    plot_pca_loadings,
    plot_pca_projection,
    plot_pca_variance,
    plot_random_forest_cv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "results" / "figures" / "diagnostics"


def resolve_path(path: Path) -> Path:
    """Resolve relative input paths from the repository root."""
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot saved K-means, PCA, and Random Forest CV diagnostics."
    )

    parser.add_argument("--kmeans-scores", type=Path)
    parser.add_argument("--kmeans-assignments", type=Path)
    parser.add_argument("--pca-variance", type=Path)
    parser.add_argument("--pca-loadings", type=Path)
    parser.add_argument("--pca-projection", type=Path)
    parser.add_argument("--rf-cv-results", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    inputs = [
        args.kmeans_scores,
        args.kmeans_assignments,
        args.pca_variance,
        args.pca_loadings,
        args.pca_projection,
        args.rf_cv_results,
    ]

    if not any(inputs):
        raise SystemExit(
            "Pass at least one diagnostic CSV. Run with --help for options."
        )

    output_root = resolve_path(args.output_dir)
    outputs = []

    if args.kmeans_scores:
        outputs.append(
            plot_kmeans_scores(
                resolve_path(args.kmeans_scores),
                output_root / "kmeans",
            )
        )
    if args.kmeans_assignments:
        outputs.append(
            plot_cluster_labels(
                resolve_path(args.kmeans_assignments),
                output_root / "kmeans",
            )
        )
    if args.pca_variance:
        outputs.append(
            plot_pca_variance(
                resolve_path(args.pca_variance),
                output_root / "pca",
            )
        )
    if args.pca_loadings:
        outputs.append(
            plot_pca_loadings(
                resolve_path(args.pca_loadings),
                output_root / "pca",
            )
        )
    if args.pca_projection:
        outputs.append(
            plot_pca_projection(
                resolve_path(args.pca_projection),
                output_root / "pca",
            )
        )
    if args.rf_cv_results:
        outputs.append(
            plot_random_forest_cv(
                resolve_path(args.rf_cv_results),
                output_root / "random_forest",
            )
        )

    for output in outputs:
        print(f"Saved visualization: {output}")

if __name__ == "__main__":
    main()