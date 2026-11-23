Install them in the project’s Python environment:

```powershell
python -m pip install fastapi uvicorn
```

## 5. Train the model and start the dashboard

From the `Supply-Chain-AI-Model` directory, train an order-time Random Forest and export it:

```powershell
python -m src.pipelines.train_baselines --prediction-time order --models random_forest --add-groups destination --rf-n-estimators 85 --cv-folds 5 --test true
```

Then start the API and website:

```powershell
$env:DASHBOARD_MODEL = "random-forest"
python -m uvicorn src.api:app --reload
```

`DASHBOARD_MODEL` selects the model family on the backend. It defaults to `random-forest`; set it to `logistic-regression` to use the newest exported Logistic Regression model instead. The selected model must already have been trained and exported. To pin one exact model export, set `DASHBOARD_MODEL_DIR` to that export folder; it takes precedence over `DASHBOARD_MODEL`.

To train and export a compatible Logistic Regression model from this directory, run:

```powershell
python -m src.pipelines.train_baselines --prediction-time order --models logistic_regression --add-groups destination --test true
```

For example, to switch to Logistic Regression in PowerShell, stop Uvicorn and restart it with:

```powershell
$env:DASHBOARD_MODEL = "logistic-regression"
python -m uvicorn src.api:app --reload
```

Open this URL in your browser:

```text
http://127.0.0.1:8000/dashboard.html
```

The user-entered values are sent to `/api/predict`. The backend constructs the model’s feature row, runs the trained model, and returns the late-label probability and classification. If the model expects features not present in the form, the API reports an error instead of returning an unsupported prediction.
