from __future__ import annotations
import pandas as pd

DATE_COLUMNS = [
    "order date (DateOrders)",
    "Shipping date (DateOrders)",
]

"""
Date Features:
    Shipping date (DateOrders): Exact date and time of shipment
    order date (DateOrders): Date on which the order is made
"""

NUMERIC_COLUMNS = [
    "Late_delivery_risk",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Product Price",
    "Order Item Discount Rate",
    "Order Item Discount",
    "Order Item Total",
    "Sales",
    "Latitude",
    "Longitude",
]

"""
 Target:
    Late_delivery_risk": Categorical variable that indicates if sending is late (1), it is not late (0)."
    Days for shipment (scheduled): Days of scheduled delivery of the purchased product 
    Days for shipping (real): Actual shipping days of the purchased product)

Product:
    Order Item Quantity: Number of products per order

Location:
    Latitude: Latitude corresponding to location of store
    Longitude: Longitude corresponding to location of store 

Transaction Values:
    Order Item Product Price: Price of products without discount
    Product Price: Product Price
    Order Item Discount Rate: Order item discount percentage
    Order Item Discount: Order item discount value 
    Order Item Total: Total amount per order
    Sales: Value in sales
"""

def clean_dataco(df: pd.DataFrame, ) -> tuple[pd.DataFrame, dict[str, object]]:
    """Parse known types, remove exact duplicate rows, and report quality issues."""
    cleaned = df.copy()

    technical_columns = {"_source_row_id"}
    source_columns = [
        column for column in cleaned.columns
        if column not in technical_columns
    ]   

    duplicate_mask = cleaned.duplicated(
        subset=source_columns,
        keep="first",
    )
    exact_duplicate_count = int(duplicate_mask.sum())

    # Exact duplicates can influence the scores so remove them and return the count.
    cleaned = cleaned.loc[~duplicate_mask].copy()

    invalid_dates: dict[str, int] = {}
    missing_dates: dict[str, int] = {}

    for column in DATE_COLUMNS:
        original = cleaned[column]
        parsed = pd.to_datetime(original, errors="coerce")

        invalid_dates[column] = int((original.notna() & parsed.isna()).sum())
        missing_dates[column] = int(original.isna().sum())

        cleaned[column] = parsed

    invalid_numeric: dict[str, int] = {}

    for column in NUMERIC_COLUMNS:
        if column not in cleaned.columns:
            continue

        original = cleaned[column]
        parsed = pd.to_numeric(original, errors="coerce")

        invalid_numeric[column] = int((original.notna() & parsed.isna()).sum())
        cleaned[column] = parsed

    if {"order date (DateOrders)", "Shipping date (DateOrders)"} <= set(cleaned):
        elapsed = (
            cleaned["Shipping date (DateOrders)"]
            - cleaned["order date (DateOrders)"]
        )
        negative_elapsed_count = int((elapsed < pd.Timedelta(0)).sum())
    else:
        negative_elapsed_count = 0

    quality_report: dict[str, object] = {
        "rows_before_exact_deduplication": int(len(df)),
        "exact_duplicate_rows_removed": exact_duplicate_count,
        "rows_after_exact_deduplication": int(len(cleaned)),
        "invalid_dates_by_column": invalid_dates,
        "missing_dates_by_column": missing_dates,
        "invalid_numeric_values_by_column": invalid_numeric,
        "negative_order_to_dispatch_intervals": negative_elapsed_count,
        "missing_values_by_column": {
            str(column): int(count)
            for column, count in cleaned.isna().sum().items()
        },
    }

    return cleaned, quality_report

