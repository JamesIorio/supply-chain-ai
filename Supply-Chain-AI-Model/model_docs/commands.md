# Repository Commands

> **AI-generated operating guide:** Written with AI from the project specifications and the current repository code. Review commands and feature-availability assumptions before using results in the report.

Run commands from the repository root in PowerShell with the `supply-chain-ai` Conda environment activated or named with `conda run -n supply-chain-ai`.

See the [project roadmap](project_roadmap.md) for the overall project sequence.

## 1. Install dependencies

Run when creating the environment or after changing `requirements.txt`:

```powershell
conda run -n supply-chain-ai python -m pip install -r requirements.txt
```

## 2. Build or refresh DataCo preprocessing

```powershell
conda run -n supply-chain-ai python -m src.pipelines.dataco_preprocessing
```

Input: `data/raw/DataCo/DataCoSupplyChainDataset.csv`

Outputs include:

- `data/processed/DataCo/dataco_modeling_table.csv`
- `data/processed/DataCo/data_quality_report.json`
- `data/processed/DataCo/run_manifest.json`

The modeling table contains both `split` (chronological by dispatch time) and `order_time_split` (chronological by order time), grouped by order. Rerun this step if either split column or the order-time features are missing. You do not need to rerun NOAA or GMRID preprocessing just to rebuild this DataCo table.

## 3. Optional external-data processing

### GMRID

```powershell
conda run -n supply-chain-ai python -m src.data.download_gmrid
conda run -n supply-chain-ai python -m src.pipelines.gmrid_preprocessing
```

Check `data/processed/GMRID/gmrid_quality_report.json` before modeling with these features. The documented review found no prior-event history in train or validation, so do not interpret a GMRID model as useful until coverage is rechecked.

### NOAA weather

```powershell
conda run -n supply-chain-ai python -m src.data.build_station_matches
conda run -n supply-chain-ai python -m src.pipelines.weather_preprocessing
```

Inspect `data/processed/NOAA/weather_quality_report.json`, including station distance, match coverage, observation age, missingness, and timezone-conversion status. The local-time-at-coordinates assumption is unresolved; see [Assumptions and Ambiguities](assumptions_and_ambiguities.md).

### Enriched tables

After the external feature files are ready:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.dataco_enrichment
```

The enrichment pipeline writes tables under `data/processed/enriched/`. The weather training example below uses `dataco_plus_weather.csv`.

## 4. Train and compare baseline models

By default, `train_baselines` trains every registered classifier: currently the majority-class reference, Logistic Regression, Random Forest, and KNN. Use `--models` to run one or more registered models. Random Forest uses its fixed default tree count unless `--rf-n-estimators` is supplied; then it selects a tree count with chronological, order-grouped CV on the training split and produces the usual baseline outputs for the best candidate. Training reports validation metrics. The test split is not used for model or feature selection.

### Dispatch-time prediction

Dispatch is the default prediction time. It uses the `split` column and the baseline group, which includes order and dispatch calendar features and the order-to-dispatch interval.

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time dispatch
```

Run only Random Forest, or select multiple registered classifiers:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time dispatch --models random_forest
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time dispatch --models logistic_regression random_forest
```

Add one or more groups to baseline in a single run:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time dispatch --add-groups destination transactions
```

For an observed-weather experiment, use the enriched table. NOAA observations matched to dispatch are only allowed in dispatch-time mode:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time dispatch --input data/processed/enriched/dataco_plus_weather.csv --add-groups weather
```

### Order-time prediction

Order mode uses the separate `order_time_split` column. It automatically adds the `order_timing` group (`order_hour`) and excludes dispatch-only features. The baseline still includes order month and day of week.

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order
```

Add multiple groups to the order-time feature set:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --add-groups destination transactions
```

Select one model and feature groups in an order-time run:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --models random_forest --add-groups destination transactions
```

Tune the Random Forest tree count and produce baseline predictions, metrics, and figures in the same run:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --models random_forest --rf-n-estimators 100 200 400 --cv-folds 3 --add-groups destination transactions
```

`--cv-folds` defaults to 3 when tuning and is only accepted with `--rf-n-estimators`. The tuner uses average precision to select the tree count. CV results and a summary are saved under `results/diagnostics/` and logged with the Random Forest run. The same option is available as `--rf_n_estimators`.

After selecting the model configuration and probability threshold using validation, evaluate it on the held-out test split once by adding `--test true`:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --models random_forest --rf-n-estimators 85 --cv-folds 5 --add-groups destination --threshold 0.5 --test true
```

In test mode, the selected pipeline is refit on the combined training and validation rows, then evaluated on test. Test metrics, predictions, a confusion matrix, and a precision-recall curve (with the late-class prevalence baseline) are saved separately under `results/metrics/`, `results/predictions/`, and `results/figures/baselines/`. Do not use test results to select a threshold, features, or model.

Observed NOAA weather matched at dispatch is not available at order time and is rejected by the pipeline. A future-weather forecast would need to be prepared as a separate feature source before it could be used for an order-time model.

### PCA experiment

`pca_logistic_regression`, `pca_knn`, and `pca_random_forest` run PCA before the classifier. PCA is applied to numeric features only (median imputation, scaling, then 95% explained variance); one-hot categoricals pass through. Everything is fit on the training split only. Each classifier uses the same settings as its no-PCA baseline, so compare each PCA model with its baseline on the same split and features.

Compare Logistic Regression with and without PCA:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --models logistic_regression pca_logistic_regression
```

Compare all three classifiers with and without PCA:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --models logistic_regression pca_logistic_regression knn pca_knn random_forest pca_random_forest
```

Export PCA diagnostics (explained variance, loadings, and a sampled PC1/PC2 projection) for the diagnostic plots. PCA is fit on the order-time training split only:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.export_pca_diagnostics
```

Then plot the saved CSVs:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.create_model_diagnostics --pca-variance results/diagnostics/pca_variance.csv --pca-loadings results/diagnostics/pca_loadings.csv --pca-projection results/diagnostics/pca_projection.csv
```

### Feature groups and their columns

`--add-groups` adds the named groups to the default `baseline` group. Separate multiple names with spaces. For order-time runs, `order_timing` is added automatically.

| Group name | Features added |
| --- | --- |
| `baseline` (default) | `Days for shipment (scheduled)`, `Shipping Mode`, `Category Name`, `Department Name`, `Order Item Quantity`, `Order Item Product Price`, `Order Country`, `Order Region`, `Market`, `order_month`, `order_day_of_week`, `dispatch_month`, `dispatch_day_of_week`, `order_to_dispatch_hours` |
| `order_timing` (automatic for order mode) | `order_hour` |
| `destination` | `Order State`, `Order City` |
| `customer_profile` | `Customer Country`, `Customer State`, `Customer City`, `Customer Segment` |
| `transactions` | `Order Item Discount Rate`, `Order Item Discount`, `Order Item Total`, `Sales` |
| `type` | `Category Id`, `Product Category Id` |
| `weather` | `temperature_c`, `dew_point_c`, `sea_level_pressure_hpa`, `wind_speed_mps`, `precipitation_mm` |

### Exclude individual features

Use `--exclude-features` followed by one or more exact column names. Quote a name containing spaces in PowerShell. Exclusions are recorded in the manifest, metrics CSV, and MLflow parameters.

Example: remove the interval feature from a dispatch-time baseline:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time dispatch --exclude-features order_to_dispatch_hours
```

Example: remove all dispatch-only timing features to run an order-time feature ablation. Order mode already removes them automatically; listing them here documents the intended ablation explicitly:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --exclude-features order_to_dispatch_hours dispatch_month dispatch_day_of_week
```

Example: remove the scheduled-shipping promise from an order-time run to test sensitivity to its assumed availability at order confirmation:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.train_baselines --prediction-time order --add-groups destination transactions --exclude-features "Days for shipment (scheduled)" Sales
```

Other selectable feature names that can be excluded when present in the selected groups include: `Shipping Mode`, `Category Name`, `Department Name`, `Order Item Quantity`, `Order Item Product Price`, `Order Country`, `Order Region`, `Market`, `order_month`, `order_day_of_week`, `order_hour`, `Order State`, `Order City`, `Customer Country`, `Customer State`, `Customer City`, `Customer Segment`, `Order Item Discount Rate`, `Order Item Discount`, `Order Item Total`, `Sales`, `Category Id`, `Product Category Id`, `temperature_c`, `dew_point_c`, `sea_level_pressure_hpa`, `wind_speed_mps`, and `precipitation_mm`.

The pipeline checks that requested exclusions belong to the selected feature set. For order-time mode, the dispatch-only features `dispatch_month`, `dispatch_day_of_week`, and `order_to_dispatch_hours` are excluded automatically.

Each invocation runs one feature-group combination; it does not enumerate every possible combination. Run a deliberate, manageable set of combinations and compare their validation results.

## 5. Results and MLflow

The training pipeline writes:

- Validation metric CSVs to `results/metrics/`
- Validation prediction CSVs to `results/predictions/`
- Feature and split manifests to `results/manifests/`
- Confusion matrices to `results/figures/baselines/`
- Runs, model artifacts, parameters, and metrics to local MLflow (`mlflow.db` / `mlruns/`)

Open the MLflow UI in a separate terminal:

```powershell
conda run -n supply-chain-ai mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Choose models and features using validation results. Once choices are fixed, evaluate the selected configuration on test exactly for final reporting; do not compare multiple candidates on test.

## 6. Visualizations

Create class-balance plots and model/feature-group comparison plots from the saved modeling table and validation metric files:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.create_visualizations
```

Choose a different metric for the comparison plots:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.create_visualizations --metric validation_f1
```

Add precision-recall curves for selected validation predictions from the same prediction-time scenario. Use prediction files produced by the same experiment timestamp so the models use the same validation rows and features:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.create_visualizations --prediction-files results/predictions/random_forest_20261108T165425Z_val_predictions.csv results/predictions/logistic_regression_20261108T165425Z_val_predictions.csv
```

Outputs are saved under `results/figures/data/` and `results/figures/model_comparison/`. Confusion matrices are saved by `train_baselines` under `results/figures/baselines/`. Keep order-time and dispatch-time plots separate when interpreting scores.

### K-means, PCA, and Random Forest diagnostic plots

These commands plot CSV outputs from model workflows; they do not fit K-means or PCA. Outputs are written to `results/figures/diagnostics/`.

```powershell
conda run -n supply-chain-ai python -m src.pipelines.create_model_diagnostics --kmeans-scores results/diagnostics/kmeans_scores.csv
conda run -n supply-chain-ai python -m src.pipelines.create_model_diagnostics --kmeans-assignments results/diagnostics/kmeans_assignments.csv
conda run -n supply-chain-ai python -m src.pipelines.create_model_diagnostics --pca-variance results/diagnostics/pca_variance.csv --pca-loadings results/diagnostics/pca_loadings.csv --pca-projection results/diagnostics/pca_projection.csv
```

Once the Random Forest tuner finishes, use the exact timestamped CV-results path it prints:

```powershell
conda run -n supply-chain-ai python -m src.pipelines.create_model_diagnostics --rf-cv-results results/diagnostics/random_forest_cv_order_TIMESTAMP.csv
```

Expected diagnostic CSV columns:

| Input | Required columns |
| --- | --- |
| K-means scores | `k`, `inertia`, `silhouette_score` |
| K-means assignments | `cluster`, `is_late` (for post-fit cluster profiling only) |
| PCA variance | `component`, `explained_variance_ratio` |
| PCA loadings | `component`, `feature`, `loading` |
| PCA projection | `PC1`, `PC2`; `is_late` is optional for coloring |
| Random Forest CV | `mean_test_score`, `std_test_score`, and one or more `param_*` columns from `GridSearchCV.cv_results_` |

The K-means workflow should call `save_fitted_kmeans_metrics` from `src.evals.clustering_metrics` after fitting its candidate models and save the returned rows to `results/diagnostics/kmeans_scores.csv`. That helper evaluates fitted models; it does not fit them. The assignment CSV is optional and should be produced from the selected fitted model after clustering.

## 7. Random Forest tuning and next models

`train_baselines` continues to use the fixed default tree count. The separate `tune_random_forest` pipeline searches tree-count candidates using chronological, order-grouped CV inside the training split, reports validation metrics, saves CV CSV/JSON files under `results/diagnostics/`, and logs the run to MLflow. The test split is not used.

```powershell
conda run -n supply-chain-ai python -m src.pipelines.tune_random_forest --prediction-time order --n-estimators 100 200 400 --cv-folds 3
conda run -n supply-chain-ai python -m src.pipelines.tune_random_forest --prediction-time order --add-groups destination transactions --n-estimators 100 200 400 --cv-folds 3
conda run -n supply-chain-ai python -m src.pipelines.tune_random_forest --prediction-time dispatch --input data/processed/enriched/dataco_plus_weather.csv --add-groups weather --n-estimators 100 200 400 --cv-folds 3
```

`--scoring` accepts `average_precision` (default), `roc_auc`, `balanced_accuracy`, `f1`, or `accuracy`. `--exclude-features` accepts exact selected column names. Use the CV CSV path printed by the command with `create_model_diagnostics --rf-cv-results`.

KNN is implemented and registered in `train_baselines`. The separate DataCo-only tuner evaluates neighbor count and weighting; see the commands below. K-means is an unsupervised clustering model and should use cluster metrics/profiles rather than classifier accuracy. PCA is a dimensionality-reduction experiment, not feature selection; fit it within the training pipeline and compare against a no-PCA model.

## Refresh guidance

- Feature-selection or estimator changes: rerun the relevant `train_baselines` or `tune_random_forest` command.
- DataCo preprocessing or split changes: rerun DataCo preprocessing, then rerun experiments that use the updated modeling table.
- GMRID changes: rerun GMRID preprocessing and enrichment if its joined table is used.
- NOAA matching or weather-feature changes: rerun weather preprocessing and enrichment if the weather table is used. Cached NOAA responses are reused when possible.


## DataCo-only KNN and K-means contribution

Use [the contribution guide](dataco_knn_kmeans.md) for features, selection rules, environment notes, and output schemas. See [measured results](dataco_knn_kmeans_results.md) for the supplied runs. These methods do not require NOAA or GMRID. Run from the repository root after DataCo preprocessing:

```powershell
python -m src.pipelines.tune_knn --add-groups destination transactions --exclude-features Sales --compare-baselines --save-model
python -m src.pipelines.train_kmeans --save-model
python -m pytest -q tests/test_knn_kmeans.py
```

The standalone workflows write metrics, diagnostic CSVs, predictions/assignments, manifests, and figures without requiring MLflow. Add `--mlflow` to log the run in the team's MLflow environment. `--save-model` writes local models under the already-ignored `trained_models/` folder. It is optional. The supplied results used the separately documented tested environment, not the original pinned requirements.

KNN parameters are chosen on training-only chronological CV. K-means selects cluster count from training-sample silhouette scores and uses lateness labels only for post-fit description. Neither workflow predicts or evaluates the test partition.
