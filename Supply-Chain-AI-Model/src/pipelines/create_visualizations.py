from __future__ import annotations

import argparse
import re
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = REPO_ROOT / "results" / "metrics"
PREDICTIONS_DIR = REPO_ROOT / "results" / "predictions"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
DEFAULT_MODELING_TABLE = (
    REPO_ROOT
    / "data"
    / "processed"
    / "DataCo"
    / "dataco_modeling_table.csv"
)

METRICS_TO_PLOT = {
    "validation_accuracy",
    "validtion_balanced_accuracy",
    "validation_f1",
    "validation_roc_auc",
    "validation_average_precision",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create DataCo validation and split visualizations."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_MODELING_TABLE,
        help="DataCo modeling table containing both split columns.",
    )
    parser.add_argument(
        "--metric",
        choices=sorted(METRICS_TO_PLOT),
        default="validation_average_precision", 
        help="Metric used in the model/feature comparison charts.",
    )

    parser.add_argument(
        "--prediction-files",
        nargs="*",
        type=Path,
        default=[],
        help="Optional validation prediction CSVs for a precision-recall plot.",
    )

    return parser.parse_args()

def load_metric_runs() -> pd.DataFrame:
    """Load per-run validation metric files and attach run labels."""
    frames = []

    metric_paths = [
        *METRICS_DIR.glob("dataco_*validation.csv"),
        *METRICS_DIR.glob("dc_*validation.csv"),
    ]
    for path in sorted(metric_paths):
        frame = pd.read_csv(path)

        required = {"model", "validation_average_precision"}
        if not required.issubset(frame.columns):
            continue

        if "prediction_time" not in frame:
            frame["prediction_time"] = "legacy run"
        if "feature_groups" not in frame:
            frame["feature_groups"] = "unspecified"
        if "excluded_features" not in frame:
            frame["excluded_features"] = ""

        frame["source_metrics_file"] = path.name
        match = re.search(r"\d{8}T\d{6}Z", path.name)
        frame["run_timestamp"] = match.group(0)
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(
            f"No usable per-run validation metrics found in {METRICS_DIR}"
        )

    runs = pd.concat(frames, ignore_index=True)
    runs["excluded_features"] = runs["excluded_features"].fillna("")
    return runs

def save_class_balance(table_path: Path) -> list[Path]:

    """Plot late/on-time proportions for the order and dispatch splits."""
    
    df = pd.read_csv(table_path, low_memory=False)
    output_dir = FIGURES_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    split_columns = [
        ("order_time_split", "Order-time split"),
        ("split", "Dispatch-time split"),
    ]

    outputs = []

    for split_column, title in split_columns:
        if split_column not in df.columns:
            print(f"Skipping class balance: missing {split_column}")
            continue

        counts = pd.crosstab(df[split_column], df["is_late"])
        counts = counts.reindex(
            index=["train", "validation", "test"],
            columns=[0, 1],
            fill_value=0,
        )

        proportions = counts.div(counts.sum(axis=1), axis=0)

        figure, axis = plt.subplots(figsize=(7, 5))
        proportions.rename(
            columns={0: "On time", 1: "Late"}
        ).plot(
            kind="bar",
            stacked=True,
            color=["blue", "green"],
            ax=axis,
        )

        axis.set_title(f"Class Balance: {title}", pad=18)
        axis.set_xlabel("Split")
        axis.set_ylabel("Share of rows")
        axis.set_ylim(0, 1.12)
        axis.legend(title="Target")
        axis.tick_params(axis="x", rotation=0)

        for position, split_name in enumerate(counts.index):
            total = int(counts.loc[split_name].sum())
            axis.text(
                position,
                1.025,
                f"n={total:,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        figure.tight_layout()
        output_path = output_dir / f"class_balance{split_column}.png"
        figure.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        outputs.append(output_path)

    return outputs

def save_metric_comparisons(runs: pd.DataFrame, metric: str) -> list[Path]:
    """Plot selected validation metric, keeping prediction times separate."""
    run_stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    output_dir = FIGURES_DIR / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = runs.copy()
    runs[metric] = pd.to_numeric(runs[metric], errors="coerce")
    runs = runs.dropna(subset=[metric])

    if runs.empty:
        raise ValueError(f"No finite values found for metric {metric}")

    runs["plot_label"] = runs.apply(
        lambda row: (
            f"{row['feature_groups']} | {row['model']} | {row['run_timestamp']}"
        ),
        axis=1,
    )

    outputs = []

    for prediction_time, subset in runs.groupby("prediction_time", sort=True):
        subset = subset.sort_values(metric, ascending=True)
        figure_height = max(5, 0.38 * len(subset))
        figure, axis = plt.subplots(figsize=(12, figure_height))

        axis.barh(subset["plot_label"], subset[metric], color="red")
        axis.set_title(
            f"{metric.replace('validation_', '').replace('_', ' ').title()}"
            f" — {prediction_time}"
        )

        axis.set_xlabel(metric.replace("validation_", "").replace("_", " ").title())
        axis.set_ylabel("Feature groups | model | run")
        axis.set_xlim(0, 1)
        axis.grid(axis="x", alpha=0.25)

        axis.tick_params(axis="y", labelsize=8)
        figure.subplots_adjust(left=0.42, right=0.98, top=0.92, bottom=0.08)

        prediction_time_label = str(prediction_time)

        if prediction_time_label == "dispatch (legacy run)":
            safe_time = "dispatch_legacy"
        else:
            safe_time = re.sub(
                r"[^a-zA-Z0-9_-]+",
                "_",
                prediction_time_label,
            ).strip("_")
        output_path = output_dir / f"{metric}_{safe_time}_{run_stamp}.png"
        figure.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        outputs.append(output_path)

    return outputs


def save_precision_recall_curve(prediction_files: list[Path]) -> Path | None:
    """Plot precision-recall curves for explicitly selected validation runs."""
    if not prediction_files:
        return None

    figure, axis = plt.subplots(figsize=(8, 6))

    for path in prediction_files:
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Prediction file not found: {path}")

        predictions = pd.read_csv(path)
        required = {"y_true", "y_score"}
        missing = required - set(predictions.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

        y_true = pd.to_numeric(predictions["y_true"], errors="raise")
        y_score = pd.to_numeric(predictions["y_score"], errors="raise")
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        average_precision = average_precision_score(y_true, y_score)

        axis.plot(
            recall,
            precision,
            label=f"{path.stem} (AP={average_precision:.3f})",
        )

    axis.set_title("Validation Precision-Recall Curves")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")

    output_dir = FIGURES_DIR / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "validation_precision_recall.png"
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path

def main() -> None:
    args = parse_args()

    balance_plots = save_class_balance(args.input)
    metric_runs = load_metric_runs()

    # Save one combined table to make comparisons easy to inspect and reuse.
    summary_path = METRICS_DIR / "validation_experiment_summary.csv"
    metric_runs.to_csv(summary_path, index=False)

    comparison_plots = save_metric_comparisons(
        metric_runs,
        args.metric,
    )

    pr_plot = save_precision_recall_curve(args.prediction_files)

    print(f"Saved metrics summary: {summary_path}")
    for path in [*balance_plots, *comparison_plots]:
        print(f"Saved visualization: {path}")
    if pr_plot:
        print(f"Saved visualization: {pr_plot}")
    else:
        print(
            "Skipped precision-recall plot. Pass selected validation "
            "prediction CSVs with --prediction-files."
        )


if __name__ == "__main__":
    main()