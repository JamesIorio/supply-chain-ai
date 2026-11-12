from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.data.clean_weather import clean_weather
from src.data.noaa_client import fetch_global_hourly, load_noaa_csv
from src.features.weather_features import build_weather_features


REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "NOAA"
DATACO_PATH = (
    REPO_ROOT
    / "data"
    / "processed"
    / "DataCo"
    / "dataco_modeling_table.csv"
)
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "NOAA"
STATION_MATCHES_PATH = RAW_DIR / "station_matches.csv"
BATCH_SIZE = 10

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATACO_PATH.is_file():
        raise FileNotFoundError(
            f"Run DataCo preprocessing first: {DATACO_PATH}"
        )
    if not STATION_MATCHES_PATH.is_file():
        raise FileNotFoundError(
            "Station matches are missing. Run "
            "`python -m src.data.build_station_matches` first to create "
            f"{STATION_MATCHES_PATH}."
        )

    shipments = pd.read_csv(DATACO_PATH, low_memory=False)
    station_matches = pd.read_csv(
        STATION_MATCHES_PATH,
        dtype={"station_id": "string"},
    )

    required = {"source_row_id", "dispatch_timestamp"}
    missing = sorted(required - set(shipments.columns))
    if missing:
        raise ValueError(f"DataCo table is missing columns: {missing}")

    station_ids = sorted(
        station_matches["station_id"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )
    if not station_ids:
        raise ValueError("No NOAA station IDs were found in station_matches.csv")

    dispatch = pd.to_datetime(
        shipments["dispatch_timestamp"],
        errors="coerce",
    ).dropna()
    start_date = dispatch.min().date().isoformat()
    end_date = dispatch.max().date().isoformat()

    raw_files = []
    uncached_station_ids = []

    # Reuse single-station responses saved by runs made before batching.
    for station_id in station_ids:
        cached_path = RAW_DIR / f"{station_id}_{start_date}_{end_date}.csv"
        if cached_path.is_file() and cached_path.stat().st_size > 0:
            raw_files.append(cached_path)
        else:
            uncached_station_ids.append(station_id)

    batch_count = (
        len(uncached_station_ids) + BATCH_SIZE - 1
    ) // BATCH_SIZE
    for batch_number, start in enumerate(
        range(0, len(uncached_station_ids), BATCH_SIZE),
        start=1,
    ):
        station_batch = uncached_station_ids[start : start + BATCH_SIZE]
        print(
            f"Fetching NOAA batch {batch_number}/{batch_count} "
            f"({len(station_batch)} stations)...",
            flush=True,
        )
        path = fetch_global_hourly(
            station_ids=station_batch,
            start_date=start_date,
            end_date=end_date,
        )
        raw_files.append(path)

    cleaned_frames = []
    reports = {}

    for path in raw_files:
        raw = load_noaa_csv(path)
        cleaned, report = clean_weather(raw)
        cleaned_frames.append(cleaned)
        reports[path.name] = report

    observations = pd.concat(cleaned_frames, ignore_index=True)
    observations.to_csv(
        OUTPUT_DIR / "noaa_observations_clean.csv",
        index=False,
    )

    features = build_weather_features(
        shipments=shipments,
        observations=observations,
        station_matches=station_matches,
    )
    conversion_status_counts = {
        str(status): int(count)
        for status, count in features["time_conversion_status"]
        .value_counts(dropna=False)
        .items()
    }
    observation_age_stats = {
        str(statistic): float(value)
        for statistic, value in features[
            "weather_observation_age_hours"
        ].dropna().describe().items()
    }
    reports["time_alignment"] = {
        "assumption": (
            "Naive DataCo dispatch timestamps are local to the timezone "
            "derived from each row's latitude/longitude."
        ),
        "timezonefinder_version": version("timezonefinder"),
        "tzdata_version": version("tzdata"),
        "dispatch_time_conversion_status": conversion_status_counts,
        "weather_matched_rows": int(
            features["observation_timestamp"].notna().sum()
        ),
        "weather_match_rate": float(
            features["observation_timestamp"].notna().mean()
        ),
        "weather_match_tolerance_hours": 6,
        "weather_observation_age_hours": observation_age_stats,
    }
    features.to_csv(
        OUTPUT_DIR / "weather_shipment_features.csv",
        index=False,
    )

    report_path = OUTPUT_DIR / "weather_quality_report.json"
    report_path.write_text(
        json.dumps(reports, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"Saved NOAA features to {OUTPUT_DIR / 'weather_shipment_features.csv'}")


if __name__ == "__main__":
    main()
