from __future__ import annotations
from pathlib import Path

import pandas as pd

from huggingface_hub import hf_hub_download

REPO_ID = "windchimeran/GMRID"
REPO_TYPE = "dataset"

SPLITS = {
    "train": "GMRID_v3-train.csv",
    "test": "GMRID_v3-test.csv",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "GMRID"

def download_gmrid() -> dict[str, Path]:
    """Download the GMRID train and test CSV files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = {}

    for split_name, filename in SPLITS.items():
        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type=REPO_TYPE,
        )

        output_path = RAW_DIR / filename
        df = pd.read_csv(downloaded_path)
        df.to_csv(output_path, index=False, encoding="utf-8")

        saved_paths[split_name] = output_path
        print(f"{split_name}: {len(df):,} rows saved to {output_path}")

    return saved_paths


if __name__ == "__main__":
    download_gmrid()
