# Dashboard model

The dashboard predicts late delivery from shipment details entered in the web form. The API loads the newest exported XGBoost model by default and uses the threshold stored in that model's `model_info.json`.

## Train and export the selected model

From the `Supply-Chain-AI-Model` directory, train the order-time XGBoost model with the baseline and order-timing features and the validation-selected maximin threshold:

```powershell
python -m src.pipelines.train_baselines --prediction-time order --models xgboost --threshold 0.433687 --test true
```

Do not add feature groups to this command: the threshold was selected for this specific feature set. `--test true` evaluates the frozen model configuration once on the held-out test split; do not use that result to retune the threshold or choose another model. The pipeline prints the dashboard export directory.

## Start the dashboard

Run from the same directory and the project's Python environment:

```powershell
$env:DASHBOARD_MODEL = "xgboost"
python -m uvicorn src.api:app --reload
```

The API selects the newest exported XGBoost model. To pin one exact export rather than following the newest XGBoost export, set `DASHBOARD_MODEL_DIR` to the directory printed during training:

```powershell
$env:DASHBOARD_MODEL_DIR = "results\dashboard_models\<export-directory>"
python -m uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/dashboard.html`.

The dashboard sends order details to `/api/predict`. The API returns the late-delivery probability and classifies an order as late when its probability is greater than or equal to the threshold recorded in the selected model's `model_info.json`. If required model features are missing from the submitted form, the API reports an error instead of returning a prediction.
