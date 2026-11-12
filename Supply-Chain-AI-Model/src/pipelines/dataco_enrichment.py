from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATACO_PATH = (
    REPO_ROOT
    / "data"
    / "processed"
    / "DataCo"
    / "dataco_modeling_table.csv"
)
WEATHER_PATH = (
    REPO_ROOT
    / "data"
    / "processed"
    / "NOAA"
    / "weather_shipment_features.csv"
)
GMRID_PATH = (
    REPO_ROOT
    / "data"
    / "processed"
    / "GMRID"
    / "gmrid_shipment_features.csv"
)
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "enriched"


def _load_feature_table(path: Path, name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} features: {path}")

    frame = pd.read_csv(path, low_memory=False)
    if "source_row_id" not in frame.columns:
        raise ValueError(f"{name} feature table lacks source_row_id")
    if frame["source_row_id"].duplicated().any():
        raise ValueError(f"{name} feature table has duplicate source_row_id")
    return frame

def _safe_join(
        base: pd.DataFrame,
        features: pd.DataFrame,
        name: str,
) -> pd.DataFrame:
    overlap = (
        set(base.columns)
        .intersection(features.columns)
        .difference({"source_row_id"})
    )
    if overlap:
        raise ValueError(
            f"{name} features collide with DataCo columns: {sorted(overlap)}"
        )

    result = base.merge(
        features,
        on="source_row_id",
        how="left",
        validate="one_to_one",
    )

    if len(result) != len(base):
        raise ValueError(f"{name} join changed the DataCo row count")

    return result

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATACO_PATH.is_file():
        raise FileNotFoundError(
            f"Run DataCo preprocessing first: {DATACO_PATH}"
        )

    base = pd.read_csv(DATACO_PATH, low_memory=False)
    if "source_row_id" not in base.columns:
        raise ValueError("DataCo modeling table lacks source_row_id")
    if base["source_row_id"].duplicated().any():
        raise ValueError("DataCo modeling table has duplicate source_row_id")

    base.to_csv(OUTPUT_DIR / "dataco_baseline.csv", index=False)

    weather = _load_feature_table(WEATHER_PATH, "NOAA")
    gmrid = _load_feature_table(GMRID_PATH, "GMRID")

    _safe_join(base, weather, "NOAA").to_csv(
        OUTPUT_DIR / "dataco_plus_weather.csv",
        index=False,
    )
    _safe_join(base, gmrid, "GMRID").to_csv(
        OUTPUT_DIR / "dataco_plus_gmrid.csv",
        index=False,
    )

    both = _safe_join(base, weather, "NOAA")
    both = _safe_join(both, gmrid, "GMRID")
    both.to_csv(OUTPUT_DIR / "dataco_plus_weather_gmrid.csv", index=False)

    print(f"Saved enriched datasets to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
