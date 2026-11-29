from __future__ import annotations

import pandas as pd
import numpy as np

BASE_FEATURES = [
    "Days for shipment (scheduled)",
    "Shipping Mode",
    "Category Name",
    "Department Name",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Country",
    "Order Region",
    "Market",
]

"""
Days for shipment (scheduled): Days of scheduled delivery of the purchased product 

Shipping Mode:
    Shipping Mode: The following shipping modes are presented : Standard Class , First Class , Second Class , Same Day"

Product: 
    Category Name: Description of the product category
    Department Name: Department name of store
    Order Item Quantity: Number of products per order

Transaction Values:
    Order Item Product Price: Price of products without discount
    
Location: 
    Order Country: Destination country of the order
    Order Region: Region of the world where the order is delivered : Southeast Asia ,South Asia ,Oceania ,Eastern Asia, West Asia , West of USA , US Center , West Africa, Central Africa ,North Africa ,Western Europe ,Northern , Caribbean , South America ,East Africa ,Southern Europe , East of USA ,Canada ,Southern Africa , Central Asia ,  Europe , Central America, Eastern Europe , South of  USA "
    Market: Market to where the order is delivered : Africa , Europe , LATAM , Pacific Asia , USCA" 
"""
DERIVED_FEATURES = [
    "order_month",
    "order_day_of_week",
    "dispatch_month",
    "dispatch_day_of_week",
    "order_to_dispatch_hours",
]

BASELINE_FEATURES = [
    *BASE_FEATURES,
    *DERIVED_FEATURES,
]

EXPERIMENTAL_FEATURE_GROUPS = {
    "order_timing": [
        "order_hour",
    ],
    "destination": [
        "Order State",
        "Order City",
    ],
    "customer_profile": [
        "Customer Country",
        "Customer State",
        "Customer City",
        "Customer Segment",
    ],
    "transactions": [
        "Order Item Discount Rate",
        "Order Item Discount",
        "Order Item Total",
        "Sales",
    ],
    "type": [
        "Category Id",
        "Product Category Id",
    ],
    "engineered": [
        "order_value",
        "shipping_urgency",
        "order_month_sin",
        "order_month_cos",
    ],
}

WEATHER_FEATURES = [
    "temperature_c",
    "dew_point_c",
    "sea_level_pressure_hpa",
    "wind_speed_mps",
    "precipitation_mm",
]



EXPERIMENTAL_FEATURE_GROUPS["weather"] = WEATHER_FEATURES

"""
Location:
    Order City: Destination city of the order
    Order State: State of the region where the order is delivered 

Transaction Values:
    Order Item Discount Rate: Order item discount percentage
    Order Item Discount: Order item discount value 
    Order Item Total: Total amount per order
    Sales: Value in sales

Customer: 
    Customer Segment: Types of Customers: Consumer , Corporate , Home Office"
    Customer Country: Country where the customer made the purchase
    Customer State: State to which the store where the purchase is registered belongs
    Customer City: City where the customer made the purchase

Category Codes:
    Category Id: Product category code
    Product Category Id: Product category code   
"""

COORDINATE_FIELDS = [
    "Latitude",
    "Longitude",
]


def feature_groups(available_columns: set[str]) -> dict[str, list[str]]:
    """Return available features by experiment group."""
    groups: dict[str, list[str]] = {
        "baseline": [
            column for column in BASELINE_FEATURES
            if column in available_columns
        ]
    }

    for group_name, columns in EXPERIMENTAL_FEATURE_GROUPS.items():
        groups[group_name] = [
            column for column in columns
            if column in available_columns
        ]
    return groups

def build_dataco_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Build DataCo features and metadata used for audit and time-based splits."""
    required_columns = [
        *BASE_FEATURES,
        "order date (DateOrders)",
        "Shipping date (DateOrders)",
        "Order Id",
        "_source_row_id",
    ]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Required DataCo feature and metadata columns are missing: {missing_columns}"
        )

    order_date = df["order date (DateOrders)"]
    dispatch_date = df["Shipping date (DateOrders)"]

    features = pd.DataFrame(index=df.index)
    features["order_month"] = order_date.dt.month
    
    # Order value combines quantity and unit price.
    quantity = pd.to_numeric(df["Order Item Quantity"], errors="coerce")
    price = pd.to_numeric(df["Order Item Product Price"], errors="coerce")
    features["order_value"] = quantity * price

    # Flag orders where the shipping mode promises fast delivery.
    shipping_mode = df["Shipping Mode"].astype("string").str.strip().str.casefold()
    scheduled_days = pd.to_numeric(
        df["Days for shipment (scheduled)"],
        errors="coerce",
    )
    fast_mode = shipping_mode.isin({"same day", "first class"})
    features["shipping_urgency"] = (
        fast_mode & scheduled_days.le(2)
    ).astype("int8")

    # Cyclical month encoding keeps December close to January.
    month_angle = 2 * np.pi * (features["order_month"] - 1) / 12
    
    features["order_month_sin"] = np.sin(month_angle)
    features["order_month_cos"] = np.cos(month_angle)
    features["order_day_of_week"] = order_date.dt.dayofweek
    features["order_hour"] = order_date.dt.hour
    features["dispatch_month"] = dispatch_date.dt.month
    features["dispatch_day_of_week"] = dispatch_date.dt.dayofweek

    elapsed_hours = (
        dispatch_date - order_date
    ).dt.total_seconds() / 3600

    # Negative intervals indicate a data issue
    features["order_to_dispatch_hours"] = elapsed_hours.where(elapsed_hours >= 0)

    for column in BASE_FEATURES:
        if column in df.columns and column not in features.columns:
            features[column] = df[column]

    for columns in EXPERIMENTAL_FEATURE_GROUPS.values():
        for column in columns:
            if column in df.columns and column not in features.columns:
                features[column] = df[column]

    groups = feature_groups(set(features.columns))

    metadata_columns = {
        "order_id": df["Order Id"].astype("string"),
        "source_row_id": df["_source_row_id"],
        "order_timestamp": order_date,
        "dispatch_timestamp": dispatch_date
    }

    for column in COORDINATE_FIELDS:
        if column in df.columns:
            metadata_columns[column.lower()] = df[column]

    metadata = pd.DataFrame(metadata_columns, index=df.index)

    return features, metadata, groups
