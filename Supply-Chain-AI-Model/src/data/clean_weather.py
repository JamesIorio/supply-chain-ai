from __future__ import annotations

import pandas as pd

def _first_numeric_component(value: object, scale: float = 1.0) -> float | None:
    if pd.isna(value):
        return None

    first = str(value).split(",", maxsplit=1)[0].strip()
    if first in {"", "+9999", "9999", "99999", "999999"}:
        return None

    try:
        return float(first) / scale
    except ValueError:
        return None


def _wind_speed_mps(value: object) -> float | None:
    if pd.isna(value):
        return None
    parts = str(value).split(",")
    if len(parts) < 4:
        return None

    try: 
        speed_tenths = float(parts[3].strip())
    except ValueError:
        return None

    if speed_tenths == 9999:
        return None
    return speed_tenths / 10.0


def _precipitation_mm(value: object) -> float | None:
    if pd.isna(value):
        return None

    parts = str(value).split(",")
    if len(parts) < 2:
        return None

    try: 
        depth = float(parts[1].strip())

    except ValueError:
        return None

    if depth == 9999:
        return None

    return depth

def clean_weather(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Parse NOAA legacy Global Hourly output into numeric weather fields."""
    cleaned = df.copy()
    cleaned.columns = [str(column).strip().upper() for column in cleaned.columns]

    if "DATE" not in cleaned.columns:
        raise ValueError(
            "NOAA response has no DATE column; inspect its raw CSV format."
        )

    original_date = cleaned["DATE"]
    cleaned["observation_timestamp"] = pd.to_datetime(
        original_date,
        errors="coerce",
        utc=True,
    )

    for source, target in {
        "TMP": "temperature_c",
        "DEW": "dew_point_c",
        "SLP": "sea_level_pressure_hpa",
    }.items():
        if source in cleaned.columns:
            cleaned[target] = cleaned[source].map(
                lambda value: _first_numeric_component(value, scale=10.0)
            )

    if "WND" in cleaned.columns:
        cleaned["wind_speed_mps"] = cleaned["WND"].map(_wind_speed_mps)

    if "AA1" in cleaned.columns:
        cleaned["precipitation_mm"] = cleaned["AA1"].map(_precipitation_mm)

    if "STATION" in cleaned.columns:
        cleaned["station_id"] = cleaned["STATION"].astype("string")

    report = {
        "rows": int(len(cleaned)),
        "invalid_timestamps": int(
            (original_date.notna() & cleaned["observation_timestamp"].isna()).sum()
        ),
        "missing_weather_values": {
            column: int(cleaned[column].isna().sum())
            for column in (
                "temperature_c",
                "dew_point_c",
                "sea_level_pressure_hpa",
                "wind_speed_mps",
                "precipitation_mm",
            )
            if column in cleaned.columns
        },
    }

    return cleaned, report
