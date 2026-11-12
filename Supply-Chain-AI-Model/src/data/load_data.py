from __future__ import annotations
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "Order Id",
    "Late_delivery_risk",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "order date (DateOrders)",
    "Shipping date (DateOrders)",
}

"""
Prediction Targets:
    Target: Late_delivery_risk": Categorical variable that indicates if sending is late (1), it is not late (0)."
    (potential target? Days for shipment (scheduled):  Days of scheduled delivery of the purchased product - Days for shipping (real): Actual shipping days of the purchased product)

    Shipping date (DateOrders): Exact date and time of shipment
    order date (DateOrders): Date on which the order is made
    Order Id: Order code
"""

def load_dataco(path: Path) -> pd.DataFrame:
    """Load the raw DataCo CSV and check its required columns."""
    if not path.is_file():
        raise FileNotFoundError(f"DataCo CSV no found: {path}")

    # The current DataCo CSV is not UTF-8 so use Latin-1 to corretly decode it.
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)

    # Remove whitespaces around headers while preserving source column names
    df.columns = [str(column).strip() for column in df.columns]

    headline_aliases = {
        "shipping date (dateorders)": "Shipping date (DateOrders)",
    }

    df.columns = [
        headline_aliases.get(column.lower(), column)
        for column in df.columns
    ]

    duplicate_headers = df.columns[df.columns.duplicated()].tolist()
    if duplicate_headers:
        raise ValueError(
            "Column names collide after trimming white spaces:"
            f"{duplicate_headers}"
        )

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(
            "DataCo CSV is missing required columns: "
            f"{missing}. Check the CSV header and selected dataset version."
        )

    # Traceability only
    df.insert(0, "_source_row_id", range(len(df)))

    return df