from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = {
    "id",
    "Headline",
    "Details",
    "Region",
    "Datetime",
    "lat",
    "lon",
}

def clean_gmrid(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Normalize GMRID columns and types while retaining source fields."""
    cleaned = df.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]

    missing = sorted(REQUIRED_COLUMNS - set(cleaned.columns))
    if missing:
        raise ValueError(
            f"GMRID is missing required columns: {missing}"
        )

    for column in ("Headline", "Details", "Region"):
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace("", pd.NA)

    original_datetime = cleaned["Datetime"]
    cleaned["Datetime"] = pd.to_datetime(
        original_datetime,
        errors="coerce",
    )

    cleaned["lat"] = pd.to_numeric(cleaned["lat"], errors="coerce")
    cleaned["lon"] = pd.to_numeric(cleaned["lon"], errors="coerce")

    cleaned["region_key"] = (
        cleaned["Region"]
        .astype("string")
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    report: dict[str, object] = {
        "rows": int(len(cleaned)),
        "invalid_datetime": int(
            (original_datetime.notna() & cleaned["Datetime"].isna()).sum()
        ),
        "missing_headline": int(cleaned["Headline"].isna().sum()),
        "missing_details": int(cleaned["Details"].isna().sum()),
        "missing_region": int(cleaned["Region"].isna().sum()),
        "missing_latitude": int(cleaned["lat"].isna().sum()),
        "missing_longitude": int(cleaned["lon"].isna().sum()),
        "duplicate_ids": int(cleaned["id"].duplicated().sum()),
        "region_count": int(cleaned["region_key"].nunique(dropna=True)),
    }

    return cleaned, report
