from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.features.dashboard_features import derive_transaction_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_ROOT = PROJECT_ROOT.parent / "docs"
DASHBOARD_MODELS_ROOT = PROJECT_ROOT / "results" / "dashboard_models"
SUPPORTED_DASHBOARD_MODELS = {
    "random-forest": "random_forest",
    "logistic-regression": "logistic_regression",
    "xgboost": "xgboost",
    "catboost": "catboost",
    "xgboost-logistic-ensemble": "xgboost_logistic_ensemble",
}

app = FastAPI(title="Supply Chain AI Dashboard")

cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

class ShipmentFeatures(BaseModel):
    scheduled_shipping_days: float = Field(gt=0)
    shipping_mode: str = Field(min_length=1)
    category_name: str = Field(min_length=1)
    department_name: str = Field(min_length=1)
    quantity: int = Field(gt=0)
    product_price: float = Field(ge=0)
    discount_rate: float = Field(default=0.0, ge=0, le=1)
    order_country: str = Field(min_length=1)
    order_region: str = Field(min_length=1)
    market: str = Field(min_length=1)
    order_datetime: datetime
    order_state: str = Field(min_length=1)
    order_city: str = Field(min_length=1)

class PredictRequest(BaseModel):
    features: ShipmentFeatures

def find_model_directory() -> Path:
    configured_directory = os.getenv("DASHBOARD_MODEL_DIR")

    if configured_directory:
        model_directory = Path(configured_directory).expanduser().resolve()
        if not model_directory.is_dir():
            raise RuntimeError(
                f"DASHBOARD_MODEL_DIR does not exist: {model_directory}"
            )
        return model_directory

    configured_model = os.getenv("DASHBOARD_MODEL", "xgboost")
    model_key = configured_model.strip().casefold().replace("_", "-")
    if model_key not in SUPPORTED_DASHBOARD_MODELS:
        supported_models = ", ".join(SUPPORTED_DASHBOARD_MODELS)
        raise RuntimeError(
            f"Unsupported DASHBOARD_MODEL '{configured_model}'. "
            f"Choose one of: {supported_models}."
        )

    requested_model_name = SUPPORTED_DASHBOARD_MODELS[model_key]
    candidates: list[Path] = []
    for model_path in DASHBOARD_MODELS_ROOT.glob("*/model.joblib"):
        info_path = model_path.parent / "model_info.json"
        if not info_path.is_file():
            continue
        try:
            with info_path.open(encoding="utf-8") as file:
                model_info = json.load(file)
        except (OSError, json.JSONDecodeError):
            continue
        if model_info.get("model_name") == requested_model_name:
            candidates.append(model_path.parent)

    if not candidates:
        raise RuntimeError(
            f"No exported {configured_model} dashboard model was found. "
            f"Train it with --models {requested_model_name} first, or set "
            "DASHBOARD_MODEL_DIR to an existing model export."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)

def load_model() -> tuple[Any, list[str], float, str]:
    model_directory = find_model_directory()
    model_path = model_directory / "model.joblib"
    info_path = model_directory / "model_info.json"

    if not model_path.is_file() or not info_path.is_file():
        raise RuntimeError(
            f"Model directory must contain model.joblib and model_info.json: "
            f"{model_directory}"
        )
    # Only load model files created by your own training process

    model = joblib.load(model_path)

    with info_path.open(encoding="utf-8") as file:
        model_info = json.load(file)

    selected_features = model_info.get("selected_features")
    if not isinstance(selected_features, list) or not selected_features:
        raise RuntimeError(f"Missing selected_features in {info_path}")

    threshold = float(model_info.get("threshold", 0.5))
    if not 0 < threshold < 1:
        raise RuntimeError(f"Invalid threshold in {info_path}: {threshold}")

    model_name = str(model_info.get("model_name", model_directory.name))
    return model, selected_features, threshold, model_name


MODEL, SELECTED_FEATURES, THRESHOLD, MODEL_NAME = load_model()

@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ready",
        "model_name": MODEL_NAME,
        "target": "is_late",
    }

@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, object]:
    shipment = request.features
    order_time = shipment.order_datetime
    month_angle = 2 * math.pi * (order_time.month - 1) / 12
    shipping_mode = shipment.shipping_mode.strip().casefold()
    fast_mode = shipping_mode in {"same day", "first class"}
    shipping_urgency = (
        fast_mode and shipment.scheduled_shipping_days <= 2
    )
    transaction_features = derive_transaction_features(
        shipment.quantity,
        shipment.product_price,
        shipment.discount_rate,
    )

    available_features: dict[str, object] = {
        "Days for shipment (scheduled)": shipment.scheduled_shipping_days,
        "Shipping Mode": shipment.shipping_mode,
        "Category Name": shipment.category_name,
        "Department Name": shipment.department_name,
        "Order Item Quantity": shipment.quantity,
        "Order Item Product Price": shipment.product_price,
        **transaction_features,
        "shipping_urgency": int(shipping_urgency),
        "order_month_sin": math.sin(month_angle),
        "order_month_cos": math.cos(month_angle),
        "Order Country": shipment.order_country,
        "Order Region": shipment.order_region,
        "Market": shipment.market,
        "order_month": order_time.month,
        "order_day_of_week": order_time.weekday(),
        "order_hour": order_time.hour,
        "Order State": shipment.order_state,
        "Order City": shipment.order_city,
    }

    unsupported_features = [
        feature
        for feature in SELECTED_FEATURES
        if feature not in available_features or available_features[feature] is None
    ]

    if unsupported_features:
        raise HTTPException(
            status_code=503,
            detail=(
                "The loaded model requires features that are missing from "
                "this submission: " + ", ".join(unsupported_features)
            ),
        )

    row = pd.DataFrame(
        [{name: available_features[name] for name in SELECTED_FEATURES}],
        columns=SELECTED_FEATURES,
    )

    classes = list(MODEL.classes_)
    if 1 not in classes:
        raise HTTPException(
            status_code=500,
            detail="The model does not contain the expected positive class 1.",
        )

    positive_class_index = classes.index(1)
    late_probability = float(
        MODEL.predict_proba(row)[0][positive_class_index]
    )

    return {
        "late_probability": late_probability,
        "predicted_is_late": late_probability >= THRESHOLD,
    }

    # Register this after the API routes so it does not intercept /api requests

app.mount(
    "/",
    StaticFiles(directory=str(DOCS_ROOT), html=True), name="website",
)
