from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = {
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "order_month",
    "order_day_of_week",
    "dispatch_month",
    "dispatch_day_of_week",
    "order_to_dispatch_hours",
    "Order Item Discount Rate",
    "Order Item Discount",
    "Order Item Total",
    "Sales",
    "order_value",
    "shipping_urgency",
    "order_month_sin",
    "order_month_cos",
    "temperature_c",
    "dew_point_c",
    "sea_level_pressure_hpa",
    "wind_speed_mps",
    "precipitation_mm",
}

def build_preprocessor(
        feature_columns: list[str],
        *,
        scale_numeric: bool,
) -> ColumnTransformer:
    """Build train-fitted imputation and encoding for the selected columns."""

    numeric_columns = [
        column for column in feature_columns
        if column in NUMERIC_FEATURES
    ]

    categorical_columns = [
        column for column in feature_columns
        if column not in NUMERIC_FEATURES
    ]

    transformers = []

    if numeric_columns:
        numeric_steps = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))

        transformers.append(
            (
                "numeric",
                Pipeline(steps=numeric_steps),
                numeric_columns,
            )
        )
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No numeric or categorical feature columns were selected.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )