from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find XGBoost's validation threshold maximizing min(accuracy, recall)."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.predictions)
    required = {"y_true", "y_score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")

    y_true = pd.to_numeric(frame["y_true"], errors="raise").astype(int).to_numpy()
    y_score = pd.to_numeric(frame["y_score"], errors="raise").to_numpy(dtype=float)

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("y_true must contain both classes, 0 and 1.")
    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains missing or non-finite values.")

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)

    positive_count = int(np.count_nonzero(y_true == 1))
    negative_count = len(y_true) - positive_count
    true_positives = recall[:-1] * positive_count
    false_positives = true_positives * (
        1.0 / np.maximum(precision[:-1], 1e-12) - 1.0
    )
    false_positives = np.clip(false_positives, 0, negative_count)

    accuracy_by_threshold = (
        true_positives + negative_count - false_positives
    ) / len(y_true)
    maximin_score = np.minimum(accuracy_by_threshold, recall[:-1])

    best_index = int(np.argmax(maximin_score))
    threshold = float(thresholds[best_index])
    y_pred = (y_score >= threshold).astype(int)

    print(f"Maximin threshold: {threshold:.6f}")
    print(f"Maximin score: {maximin_score[best_index]:.4f}")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Recall: {recall_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1: {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Average precision: {average_precision_score(y_true, y_score):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_true, y_score):.4f}")


if __name__ == "__main__":
    main()