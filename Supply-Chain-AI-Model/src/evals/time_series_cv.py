from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def make_order_grouped_time_cv_splits(
    train_df: pd.DataFrame,
    timestamp_column: str,
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create expanding chronological folds, keeping each order together."""
    frame = train_df.reset_index(drop=True)
    timestamps = pd.to_datetime(
        frame[timestamp_column],
        errors="coerce",
        utc=True,
    )
    if timestamps.isna().any():
        raise ValueError(f"{timestamp_column} contains missing or invalid times.")

    group_keys = frame["order_id"].astype("string")
    missing_order = group_keys.isna()
    group_keys.loc[missing_order] = (
        "source:" + frame.loc[missing_order, "source_row_id"].astype(str)
    )

    order_times = (
        pd.DataFrame({"group": group_keys, "timestamp": timestamps})
        .groupby("group", sort=False)["timestamp"]
        .max()
        .sort_values()
    )
    unique_times = np.sort(order_times.unique())
    if len(unique_times) <= n_splits:
        raise ValueError("Not enough distinct order times for the requested CV folds.")

    splits = []
    splitter = TimeSeriesSplit(n_splits=n_splits)
    for train_time_idx, validation_time_idx in splitter.split(unique_times):
        train_times = unique_times[train_time_idx]
        validation_times = unique_times[validation_time_idx]

        train_orders = order_times.index[order_times.isin(train_times)]
        validation_orders = order_times.index[order_times.isin(validation_times)]

        train_rows = np.flatnonzero(group_keys.isin(train_orders).to_numpy())
        validation_rows = np.flatnonzero(
            group_keys.isin(validation_orders).to_numpy()
        )
        splits.append((train_rows, validation_rows))

    return splits
