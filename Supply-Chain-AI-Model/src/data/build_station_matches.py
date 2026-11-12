"""Build a shipment-to-nearest-active-NOAA-station lookup table.

Downloads NOAA's ISD station inventory once, caches it under data/raw/NOAA,
and creates data/raw/NOAA/station_matches.csv for the weather pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree


REPO_ROOT = Path(__file__).resolve().parents[2]
NOAA_RAW_DIR = REPO_ROOT / "data" / "raw" / "NOAA"
STATION_INVENTORY_PATH = NOAA_RAW_DIR / "isd-history.csv"
SHIPMENTS_PATH = (
    REPO_ROOT
    / "data"
    / "processed"
    / "DataCo"
    / "dataco_modeling_table.csv"
)
OUTPUT_PATH = NOAA_RAW_DIR / "station_matches.csv"
STATION_INVENTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
EARTH_RADIUS_KM = 6371.0088


def load_station_inventory(path: Path = STATION_INVENTORY_PATH) -> pd.DataFrame:
    """Load the cached NOAA ISD inventory, downloading it when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        response = requests.get(STATION_INVENTORY_URL, timeout=(10, 120))
        response.raise_for_status()
        path.write_bytes(response.content)

    stations = pd.read_csv(
        path,
        dtype="string",
        low_memory=False,
    )
    required = {"USAF", "WBAN", "LAT", "LON", "BEGIN", "END"}
    missing = sorted(required - set(stations.columns))
    if missing:
        raise ValueError(f"NOAA station inventory is missing columns: {missing}")

    stations = stations.copy()
    usaf = stations["USAF"].str.strip()
    wban = stations["WBAN"].str.strip()
    valid_ids = (
        usaf.str.fullmatch(r"\d{1,6}")
        & wban.str.fullmatch(r"\d{1,5}")
        & usaf.ne("999999")
    )
    stations["station_id"] = usaf.str.zfill(6) + wban.str.zfill(5)
    stations["latitude"] = pd.to_numeric(stations["LAT"], errors="coerce")
    stations["longitude"] = pd.to_numeric(stations["LON"], errors="coerce")
    stations["begin"] = pd.to_datetime(
        stations["BEGIN"], format="%Y%m%d", errors="coerce"
    )
    stations["end"] = pd.to_datetime(
        stations["END"], format="%Y%m%d", errors="coerce"
    )

    valid = (
        valid_ids
        & stations["latitude"].between(-90, 90)
        & stations["longitude"].between(-180, 180)
        & stations["begin"].notna()
        & stations["end"].notna()
        & (stations["begin"] <= stations["end"])
    )
    stations = stations.loc[
        valid,
        ["station_id", "latitude", "longitude", "begin", "end"],
    ].reset_index(drop=True)
    if stations.empty:
        raise ValueError("NOAA station inventory contains no usable station rows")
    return stations


def build_station_matches(
    shipments: pd.DataFrame,
    stations: pd.DataFrame,
) -> pd.DataFrame:
    """Match each shipment to its nearest station active on its dispatch date.

    DataCo's customer coordinates are used as the location proxy. The output
    retains unmatched shipments with null station fields for coverage review.
    """
    required = {
        "source_row_id",
        "dispatch_timestamp",
        "latitude",
        "longitude",
    }
    missing = sorted(required - set(shipments.columns))
    if missing:
        raise ValueError(f"DataCo modeling table is missing columns: {missing}")
    if shipments["source_row_id"].duplicated().any():
        raise ValueError("DataCo source_row_id must be unique")

    result = shipments[
        ["source_row_id", "dispatch_timestamp", "latitude", "longitude"]
    ].copy()
    result["dispatch_date"] = pd.to_datetime(
        result["dispatch_timestamp"], errors="coerce"
    ).dt.normalize()
    result["latitude"] = pd.to_numeric(result["latitude"], errors="coerce")
    result["longitude"] = pd.to_numeric(result["longitude"], errors="coerce")
    valid_coordinates = (
        result["latitude"].between(-90, 90)
        & result["longitude"].between(-180, 180)
    )
    eligible = result.loc[
        valid_coordinates & result["dispatch_date"].notna()
    ].copy()

    result["station_id"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result["station_distance_km"] = np.nan
    if eligible.empty:
        return result[["source_row_id", "station_id", "station_distance_km"]]

    # Query the globally nearest few station records first. If none of those
    # records were active on the dispatch date, use an exact-date station index.
    station_radians = np.radians(stations[["latitude", "longitude"]].astype("float64").to_numpy())
    global_tree = BallTree(station_radians, metric="haversine")
    shipment_radians = np.radians(eligible[["latitude", "longitude"]].astype("float64").to_numpy())
    candidate_count = min(10, len(stations))
    distances, indices = global_tree.query(
        shipment_radians,
        k=candidate_count,
    )
    unresolved_by_date: dict[pd.Timestamp, list[int]] = {}

    station_begins = stations["begin"].to_numpy(dtype="datetime64[ns]")
    station_ends = stations["end"].to_numpy(dtype="datetime64[ns]")
    eligible_dates = eligible["dispatch_date"].to_numpy(dtype="datetime64[ns]")

    for row_position, (original_index, shipment_date) in enumerate(
        zip(eligible.index, eligible_dates, strict=True)
    ):
        candidates = indices[row_position]
        active = [
            candidate
            for candidate in candidates
            if station_begins[candidate] <= shipment_date <= station_ends[candidate]
        ]
        if active:
            chosen = active[0]
            chosen_position = int(np.flatnonzero(candidates == chosen)[0])
            result.loc[original_index, "station_id"] = stations.iloc[chosen]["station_id"]
            result.loc[original_index, "station_distance_km"] = (
                distances[row_position, chosen_position] * EARTH_RADIUS_KM
            )
        else:
            unresolved_by_date.setdefault(pd.Timestamp(shipment_date), []).append(
                original_index
            )

    # Exact-date fallback guarantees that an inactive globally-nearby station
    # cannot hide a more distant station whose inventory period covers the date.
    for shipment_date, row_indices in unresolved_by_date.items():
        active_stations = stations.loc[
            (stations["begin"] <= shipment_date)
            & (stations["end"] >= shipment_date)
        ]
        if active_stations.empty:
            continue

        date_coordinates = active_stations[["latitude", "longitude"]].astype("float64").to_numpy()
        date_tree = BallTree(
            np.radians(active_stations[["latitude", "longitude"]].astype("float64").to_numpy()),
            metric="haversine",
        )
        shipment_rows = result.loc[row_indices, ["latitude", "longitude"]]
        date_distances, date_indices = date_tree.query(
            np.radians(shipment_rows.to_numpy()),
            k=1,
        )
        for local_position, original_index in enumerate(row_indices):
            chosen = active_stations.iloc[date_indices[local_position, 0]]
            result.loc[original_index, "station_id"] = chosen["station_id"]
            result.loc[original_index, "station_distance_km"] = (
                date_distances[local_position, 0] * EARTH_RADIUS_KM
            )

    matches = result[["source_row_id", "station_id", "station_distance_km"]]
    if matches["source_row_id"].duplicated().any():
        raise ValueError("Station match output contains duplicate source_row_id")
    return matches


def main() -> None:
    if not SHIPMENTS_PATH.is_file():
        raise FileNotFoundError(
            f"Run DataCo preprocessing first: {SHIPMENTS_PATH}"
        )
    shipments = pd.read_csv(SHIPMENTS_PATH, low_memory=False)
    stations = load_station_inventory()
    matches = build_station_matches(shipments, stations)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(OUTPUT_PATH, index=False)

    matched = matches["station_id"].notna()
    print(f"Saved station matches to {OUTPUT_PATH}")
    print(f"Matched shipments: {matched.sum():,}/{len(matches):,}")
    if matched.any():
        print(
            "Station distance (km), matched rows:\n"
            f"{matches.loc[matched, 'station_distance_km'].describe()}"
        )


if __name__ == "__main__":
    main()
