from __future__ import annotations

import pandas as pd


# DataCo destination-country values are often Spanish, while GMRID uses English
# country names. Normalize the frequent translations before joining the data.
COUNTRY_ALIASES = {
    "afganistan": "afghanistan",
    "alemania": "germany",
    "arabia saudi": "saudi arabia",
    "argelia": "algeria",
    "banglades": "bangladesh",
    "barein": "bahrain",
    "benin": "benin",
    "bielorrusia": "belarus",
    "bolivia": "bolivia plurinational state of",
    "brasil": "brazil",
    "belgica": "belgium",
    "corea del sur": "republic of korea",
    "dinamarca": "denmark",
    "egipto": "egypt",
    "emiratos arabes unidos": "united arab emirates",
    "espana": "spain",
    "estados unidos": "united states",
    "filipinas": "philippines",
    "francia": "france",
    "guinea ecuatorial": "equatorial guinea",
    "iran": "iran islamic republic of",
    "irak": "iraq",
    "italia": "italy",
    "japon": "japan",
    "jordania": "jordan",
    "kenia": "kenya",
    "laos": "lao peoples democratic republic",
    "libano": "lebanon",
    "marruecos": "morocco",
    "mexico": "mexico",
    "nueva zelanda": "new zealand",
    "paises bajos": "netherlands",
    "peru": "peru",
    "reino unido": "united kingdom",
    "rusia": "russia",
    "sudafrica": "south africa",
    "taiwan": "taiwan",
    "tanzania": "united republic of tanzania",
    "tunez": "tunisia",
    "turquia": "turkey",
    "venezuela": "venezuela bolivarian republic of",
    "vietnam": "viet nam",
    "yibuti": "djibouti",
}


def _normalize_country(values: pd.Series) -> pd.Series:
    normalized = (
        values.astype("string")
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
        .str.casefold()
        .str.replace(r"[^a-z0-9]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return normalized.replace(COUNTRY_ALIASES)


def _daily_country_counts(
    events: pd.DataFrame,
    through_day: pd.Timestamp | None = None,
) -> pd.DataFrame:
    usable = events.loc[
        events["country_key"].notna() & events["Datetime"].notna()
    ].copy()

    if usable.empty:
        return pd.DataFrame(
            columns=[
                "country_key",
                "event_day",
                "gmrid_events_7d",
                "gmrid_events_30d",
            ]
        )

    usable["event_day"] = usable["Datetime"].dt.normalize()
    daily = (
        usable.groupby(["country_key", "event_day"])
        .size()
        .rename("event_count")
        .reset_index()
    )

    result_frames = []
    for country_key, group in daily.groupby("country_key", sort=False):
        group = group.sort_values("event_day").set_index("event_day")
        last_day = group.index.max()
        if through_day is not None and pd.notna(through_day):
            last_day = max(last_day, through_day)

        daily_index = pd.date_range(
            group.index.min(),
            last_day,
            freq="D",
        )
        counts = group["event_count"].reindex(daily_index, fill_value=0)
        features = pd.DataFrame(
            {
                "country_key": country_key,
                "event_day": daily_index,
                "gmrid_events_7d": counts.rolling(
                    "7D", min_periods=1
                ).sum().to_numpy(),
                "gmrid_events_30d": counts.rolling(
                    "30D", min_periods=1
                ).sum().to_numpy(),
            }
        )
        result_frames.append(features)

    return pd.concat(result_frames, ignore_index=True)


def build_gmrid_features(
    shipments: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build prior-event count features matched by destination country and date.

    Shipment columns required: source_row_id, dispatch_timestamp, Order Country.
    Event columns required: Region and Datetime. GMRID Region contains country
    names, so it is matched to DataCo Order Country rather than Order Region.
    """
    required_shipments = {
        "source_row_id",
        "dispatch_timestamp",
        "Order Country",
    }
    missing = sorted(required_shipments - set(shipments.columns))
    if missing:
        raise ValueError(f"Shipment table is missing columns: {missing}")

    required_events = {"Region", "Datetime"}
    missing_events = sorted(required_events - set(events.columns))
    if missing_events:
        raise ValueError(f"GMRID event table is missing columns: {missing_events}")

    event_data = events.copy()
    event_data["country_key"] = _normalize_country(event_data["Region"])

    output = shipments[
        ["source_row_id", "dispatch_timestamp", "Order Country"]
    ].copy()
    output["country_key"] = _normalize_country(output["Order Country"])
    output["dispatch_timestamp"] = pd.to_datetime(
        output["dispatch_timestamp"],
        errors="coerce",
    )

    event_tz = event_data["Datetime"].dt.tz
    dispatch_tz = output["dispatch_timestamp"].dt.tz
    if event_tz != dispatch_tz:
        raise ValueError(
            "GMRID Datetime and DataCo dispatch_timestamp must use the same "
            "verified timezone before matching."
        )
    output["dispatch_day"] = output["dispatch_timestamp"].dt.normalize()

    known_countries = set(event_data["country_key"].dropna().unique())
    output["gmrid_country_matched"] = output["country_key"].isin(known_countries)
    output["gmrid_events_7d"] = 0.0
    output["gmrid_events_30d"] = 0.0
    output["gmrid_prior_event_history_available"] = False

    latest_dispatch_day = output["dispatch_day"].max()
    daily = _daily_country_counts(event_data, through_day=latest_dispatch_day)
    if not daily.empty:
        matched_groups = []
        valid_shipments = output.dropna(
            subset=["country_key", "dispatch_day"]
        )

        for country_key, shipment_group in valid_shipments.groupby(
            "country_key", sort=False
        ):
            event_group = daily.loc[daily["country_key"] == country_key]
            if event_group.empty:
                shipment_group = shipment_group.copy()
            else:
                shipment_group = shipment_group.drop(
                    columns=["gmrid_events_7d", "gmrid_events_30d"]
                )
                shipment_group = pd.merge_asof(
                    shipment_group.sort_values("dispatch_day"),
                    event_group[
                        ["event_day", "gmrid_events_7d", "gmrid_events_30d"]
                    ].sort_values("event_day"),
                    left_on="dispatch_day",
                    right_on="event_day",
                    direction="backward",
                    allow_exact_matches=False,
                )
                shipment_group[
                    ["gmrid_events_7d", "gmrid_events_30d"]
                ] = shipment_group[
                    ["gmrid_events_7d", "gmrid_events_30d"]
                ].fillna(0.0)
                shipment_group["gmrid_prior_event_history_available"] = (
                    shipment_group["event_day"].notna()
                )
            matched_groups.append(shipment_group)

        unmatched = output.loc[
            output["country_key"].isna() | output["dispatch_day"].isna()
        ]
        if not unmatched.empty:
            matched_groups.append(unmatched)
        if matched_groups:
            output = pd.concat(matched_groups, ignore_index=True)

    result = output[
        [
            "source_row_id",
            "gmrid_events_7d",
            "gmrid_events_30d",
            "gmrid_country_matched",
            "gmrid_prior_event_history_available",
        ]
    ].copy()

    if result["source_row_id"].duplicated().any():
        raise ValueError("GMRID feature table has duplicate source_row_id values")

    return result
