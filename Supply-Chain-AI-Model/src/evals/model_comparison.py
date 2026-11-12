from __future__ import annotations

from pathlib import Path

import pandas as pd

def save_metric_comparison(
    rows: list[dict],
    output_path: Path,
) -> pd.DataFrame:
    """Save model metrics, ranking validation average precision first."""
    results = pd.DataFrame(rows)

    if "validation_average_precision" in results.columns:
        results = results.sort_values(
            by="validation_average_precision",
            ascending=False,
            na_position="last",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results