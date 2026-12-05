# Dashboard model

The dashboard predicts late delivery from shipment details entered in the web form. Its selected order-time XGBoost model uses baseline, order-timing, destination, transaction, and engineered features. The validation-selected maximin threshold is `0.424053`.

## Train and export the selected model

From the `Supply-Chain-AI-Model` directory and the project Python environment:

```powershell
python -m src.pipelines.train_baselines --prediction-time order --models xgboost --add-groups destination transactions engineered --threshold 0.424053 --test true
```

The threshold was selected on validation data. The held-out test split was evaluated once after model selection; do not use it to retune the threshold or select feature groups. The pipeline prints the dashboard export directory.

## Start the dashboard

To pin the selected export:

```powershell
$env:DASHBOARD_MODEL_DIR = "results\dashboard_models\dc_ord_base_dest_txn_eng_xgboost_20261205T023134Z"
python -m uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/dashboard.html`.

The form collects shipping, product, destination, order-time, and discount-rate details. The API calculates sales as quantity times unit price, discount amount as sales times discount rate, and the net item total as sales minus discount. It also derives order value, shipping urgency, and cyclical order-month features. A blank discount rate is treated as no discount. The API returns the late-delivery probability and classifies an order as late when its probability is greater than or equal to the threshold recorded in the selected model's `model_info.json`.
