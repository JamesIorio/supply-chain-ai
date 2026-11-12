from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import average_precision_score, precision_recall_curve

def save_confusion_matrix(
        y_true,
        y_pred,
        output_path: Path,
        title: str,
) -> Path:

    """Save a validation confusion matrix with on-time and late labels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["On Time", "Late"],
        values_format="d",
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    return output_path


def save_precision_recall_curve(
        y_true,
        y_score,
        output_path: Path,
        title: str,
        model_label: str = "Model",
) -> Path:
    """Save a precision-recall curve with class prevalence as its baseline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    average_precision = average_precision_score(y_true, y_score)
    prevalence = sum(y_true) / len(y_true)

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(
        recall,
        precision,
        label=f"{model_label} (AP={average_precision:.3f})",
    )
    axis.axhline(
        prevalence,
        color="gray",
        linestyle="--",
        label=f"Late-class prevalence ({prevalence:.3f})",
    )
    axis.set_title(title)
    axis.set_xlabel("Recall (late class)")
    axis.set_ylabel("Precision (late class)")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    return output_path
