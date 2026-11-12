from __future__ import annotations

import pandas as pd
from timezonefinder import TimezoneFinder


WEATHER_COLUMNS = [
    "temperature_c",
    "dew_point_c",
    "sea_level_pressure_hpa",
    "wind_speed_mps",
    "precipitation_mm",
]
WEATHER_MATCH_TOLERANCE = pd.Timedelta("6 hours")


def _localize_dispatch_times(left: pd.DataFrame) -> pd.DataFrame:
    """Interpret naive DataCo times as local at their coordinates, then UTC.

    Ambiguous/nonexistent times at daylight-saving transitions and rows without
    a usable coordinate/timezone remain unmatched and receive a status value.
    Explicitly timezone-aware input is converted directly to UTC.
    """
    result = left.copy()
    parsed = pd.to_datetime(result["dispatch_timestamp"], errors="coerce")

    result["latitude"] = pd.to_numeric(result["latitude"], errors="coerce")
    result["longitude"] = pd.to_numeric(result["longitude"], errors="coerce")
    valid_coordinates = (
        result["latitude"].between(-90, 90).fillna(False)
        & result["longitude"].between(-180, 180).fillna(False)
    )

    result["location_timezone"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="string",
    )
    result["time_conversion_status"] = pd.Series(
        "invalid_dispatch_timestamp",
        index=result.index,
        dtype="string",
    )
    result["dispatch_timestamp_utc"] = pd.Series(
        pd.NaT,
        index=result.index,
        dtype="datetime64[ns, UTC]",
    )

    coordinate_rows = result.loc[
        valid_coordinates,
        ["latitude", "longitude"],
    ].drop_duplicates()
    timezone_by_coordinate: dict[tuple[float, float], str | None] = {}
    if not coordinate_rows.empty:
        with TimezoneFinder() as timezone_finder:
            for latitude, longitude in coordinate_rows.itertuples(
                index=False,
                name=None,
            ):
                coordinate = (float(latitude), float(longitude))
                timezone_by_coordinate[coordinate] = timezone_finder.timezone_at(
                    lng=coordinate[1],
                    lat=coordinate[0],
                )

    timezone_values = [
        timezone_by_coordinate.get((float(latitude), float(longitude)))
        if is_valid
        else None
        for latitude, longitude, is_valid in zip(
            result["latitude"],
            result["longitude"],
            valid_coordinates,
            strict=True,
        )
    ]
    result["location_timezone"] = pd.Series(
        timezone_values,
        index=result.index,
        dtype="string",
    )

    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        result["dispatch_timestamp_utc"] = parsed.dt.tz_convert("UTC")
        result.loc[
            parsed.notna(), "time_conversion_status"
        ] = "timezone_aware_input_converted_to_utc"
        return result

    result.loc[
        parsed.notna() & ~valid_coordinates,
        "time_conversion_status",
    ] = "invalid_coordinates"
    result.loc[
        parsed.notna() & valid_coordinates & result["location_timezone"].isna(),
        "time_conversion_status",
    ] = "timezone_not_found_for_coordinates"

    localizable = parsed.notna() & result["location_timezone"].notna()
    for timezone_name, row_indices in result.loc[localizable].groupby(
        "location_timezone",
        sort=False,
    ).groups.items():
        local_times = parsed.loc[row_indices]
        localized = local_times.dt.tz_localize(
            str(timezone_name),
            ambiguous="NaT",
            nonexistent="NaT",
        )
        utc_times = localized.dt.tz_convert("UTC")
        result.loc[row_indices, "dispatch_timestamp_utc"] = utc_times
        result.loc[
            row_indices, "time_conversion_status"
        ] = "localized_from_coordinates"
        dst_invalid = local_times.notna() & localized.isna()
        if dst_invalid.any():
            result.loc[
                dst_invalid.index[dst_invalid], "time_conversion_status"
            ] = "ambiguous_or_nonexistent_local_time"

    return result


def build_weather_features(
    shipments: pd.DataFrame,
    observations: pd.DataFrame,
    station_matches: pd.DataFrame,
) -> pd.DataFrame:
    """Join each shipment to its station's latest observation before dispatch.

    Naive DataCo dispatch timestamps are assumed to be local at each row's
    coordinate-derived timezone. They are converted to UTC before matching.

    station_matches must contain:
      source_row_id, station_id, station_distance_km

    shipments must contain:
      source_row_id, dispatch_timestamp, latitude, longitude

    observations must contain:
      station_id, observation_timestamp, and available WEATHER_COLUMNS
    """
    required_shipments = {
        "source_row_id",
        "dispatch_timestamp",
        "latitude",
        "longitude",
    }
    required_matches = {
        "source_row_id",
        "station_id",
        "station_distance_km",
    }
    required_observations = {
        "station_id",
        "observation_timestamp",
    }

    for label, frame, required in (
        ("shipments", shipments, required_shipments),
        ("station_matches", station_matches, required_matches),
        ("observations", observations, required_observations),
    ):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing columns: {missing}")

    left = shipments[
        [
            "source_row_id",
            "dispatch_timestamp",
            "latitude",
            "longitude",
        ]
    ].merge(
        station_matches,
        on="source_row_id",
        how="left",
        validate="one_to_one",
    ).reset_index(drop=True)
    left = _localize_dispatch_times(left)
    left["dispatch_timestamp_utc"] = (
        left["dispatch_timestamp_utc"].dt.as_unit("ns")
    )

    right = observations.copy()
    right["observation_timestamp"] = pd.to_datetime(
        right["observation_timestamp"],
        errors="coerce",
        utc=True,
    ).dt.as_unit("ns")

    existing_weather = [
        column for column in WEATHER_COLUMNS if column in right.columns
    ]
    right = right[
        [
            "station_id",
            "observation_timestamp",
            *existing_weather,
        ]
    ].dropna(subset=["observation_timestamp", "station_id"])

    matched_groups = []
    eligible_shipments = left.dropna(
        subset=["station_id", "dispatch_timestamp_utc"]
    )
    for station_id, shipment_group in eligible_shipments.groupby(
        "station_id",
        sort=False,
    ):
        station_observations = right.loc[
            right["station_id"].astype(str) == str(station_id)
        ].sort_values("observation_timestamp")
        if station_observations.empty:
            continue

        group = pd.merge_asof(
            shipment_group.sort_values("dispatch_timestamp_utc"),
            station_observations,
            left_on="dispatch_timestamp_utc",
            right_on="observation_timestamp",
            direction="backward",
            tolerance=WEATHER_MATCH_TOLERANCE,
        )
        matched_groups.append(group)

    if matched_groups:
        matched = pd.concat(matched_groups, ignore_index=True)
        matched = matched[
            [
                "source_row_id",
                "observation_timestamp",
                *existing_weather,
            ]
        ]
    else:
        matched = left[["source_row_id"]].iloc[:0].copy()
        matched["observation_timestamp"] = pd.Series(
            dtype="datetime64[ns, UTC]"
        )
        for column in existing_weather:
            matched[column] = right[column].iloc[:0].reset_index(drop=True)

    result = left[
        [
            "source_row_id",
            "station_id",
            "station_distance_km",
            "location_timezone",
            "time_conversion_status",
            "dispatch_timestamp_utc",
        ]
    ].merge(
        matched,
        on="source_row_id",
        how="left",
        validate="one_to_one",
    )
    result["observation_timestamp"] = pd.to_datetime(
        result["observation_timestamp"],
        errors="coerce",
        utc=True,
    )
    result["weather_observation_age_hours"] = (
        result["dispatch_timestamp_utc"] - result["observation_timestamp"]
    ).dt.total_seconds() / 3600

    if result["source_row_id"].duplicated().any():
        raise ValueError("Weather feature table has duplicate source_row_id values")
    return result
