from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import requests

ENDPOINT = "https://www.ncei.noaa.gov/access/services/data/v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "NOAA"

def fetch_global_hourly(
    station_ids: str | Sequence[str],
    start_date: str,
    end_date: str,
    output_name: str | None = None,
) -> Path:
    """Fetch legacy NOAA Global Hourly observations for one station batch.

    Dates should be ISO 8601, such as "2017-01-01" and "2017-01-31".
    """
    if isinstance(station_ids, str):
        station_ids = [station_ids]

    station_ids = sorted(
        {
            str(station_id).strip()
            for station_id in station_ids
            if str(station_id).strip()
        }
    )
    if not station_ids:
        raise ValueError("Provide at least one NOAA station ID.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    station_key = hashlib.sha256(
        ",".join(station_ids).encode("utf-8")
    ).hexdigest()[:16]
    filename = output_name or (
        f"global_hourly_{start_date}_{end_date}_{station_key}.csv"
    )
    output_path = RAW_DIR / filename

    if output_path.is_file() and output_path.stat().st_size > 0:
        print(f"Using cached NOAA response: {output_path}")
        return output_path

    params = {
        "dataset": "global-hourly",
        "stations": ",".join(station_ids),
        "startDate": start_date,
        "endDate": end_date,
        "format": "csv",
        "units": "metric",
        "includeAttributes": "true",
        "includeStationLocation": "true",
        "dataTypes": "TMP,DEW,SLP,WND,AA1",
    }

    response = requests.get(ENDPOINT, params=params, timeout=(10, 120))
    response.raise_for_status()

    if not response.content.strip():
        raise ValueError("NOAA returned an empty response.")

    output_path.write_bytes(response.content)
    print(f"Saved NOAA response to {output_path}")
    return output_path

def load_noaa_csv(path: str | Path) -> pd.DataFrame:
    """Load a saved NOAA CSV response and show its columns and row count."""
    df = pd.read_csv(path, low_memory=False, dtype={"STATION": "string"})
    if df.empty:
        raise ValueError(f"NOAA CSV has no rows: {path}")
    print(f"Loaded {len(df):,} rows")
    print("Columns:", df.columns.tolist())
    return df
