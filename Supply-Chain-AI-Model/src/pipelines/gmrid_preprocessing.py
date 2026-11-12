from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.clean_gmrid import clean_gmrid
from src.data.download_gmrid import download_gmrid
from src.features.gmrid_features import build_gmrid_features

REPO_ROOT = Path(__file__).resolve().parents[2]
DATACO_PATH = (REPO_ROOT / "data" / "processed" / "DataCo" / "dataco_modeling_table.csv")

OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "GMRID"

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_paths = download_gmrid()
    cleaned_splits = {}
    reports = {}

    for split_name, path in raw_paths.items():
        raw = pd.read_csv(path, low_memory=False)
        cleaned, report = clean_gmrid(raw)
        cleaned_splits[split_name] = cleaned
        reports[split_name] = report

        cleaned.to_csv(
            OUTPUT_DIR / f"gmrid_{split_name}_clean.csv",
            index=False,
        )

    # Retain source split information in the combined incident table.
    events = pd.concat(
        [
            frame.assign(source_split=split_name)
            for split_name, frame in cleaned_splits.items()
        ],
        ignore_index=True,
    )

    events.to_csv(OUTPUT_DIR / "gmrid_events_clean.csv", index=False)

    if not DATACO_PATH.is_file():
        raise FileNotFoundError(
            f"Run the DataCo preprocessing pipeline first: {DATACO_PATH}"
        )

    shipments = pd.read_csv(DATACO_PATH, low_memory=False)
    features = build_gmrid_features(shipments, events)
    features.to_csv(OUTPUT_DIR / "gmrid_shipment_features.csv", index=False)

    reports["shipment_feature_quality"] = {
        "shipment_rows": int(len(features)),
        "country_match_rows": int(features["gmrid_country_matched"].sum()),
        "country_match_rate": float(
            features["gmrid_country_matched"].mean()
        ),
        "prior_event_history_rows": int(
            features["gmrid_prior_event_history_available"].sum()
        ),
        "nonzero_7d_rows": int((features["gmrid_events_7d"] > 0).sum()),
        "nonzero_30d_rows": int((features["gmrid_events_30d"] > 0).sum()),
    }

    report_path = OUTPUT_DIR / "gmrid_quality_report.json"
    report_path.write_text(
        json.dumps(reports, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"Saved cleaned GMRID events to {OUTPUT_DIR}")
    print(f"Saved shipment features to {OUTPUT_DIR / 'gmrid_shipment_features.csv'}")

if __name__ == "__main__":
    main()
