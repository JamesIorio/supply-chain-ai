# Supply Chain AI Project Roadmap

> **AI-assisted project document:** This roadmap consolidates planning material prepared with AI from the project specifications and the team's instructions. It is a working guide, not evidence that an experiment is complete. Check task status against the current code, saved artifacts, and course rubric.

This is the project's detailed plan and status reference. Use [commands.md](commands.md) for terminal commands and [Assumptions and Ambiguities](assumptions_and_ambiguities.md) for unresolved source assumptions. The current primary work is DataCo shipment lateness; NOAA, GMRID/NLP, PCA, clustering, tuning, and ensembles must be evaluated as separate, documented experiments.

## 1. Project purpose and prediction contract

### Primary question

At order placement, estimate whether an order will be classified as late under the DataCo target definition. This is the primary scenario because an early estimate can help a customer plan. Keep shipment-dispatch prediction as a separate, later-warning benchmark.

### Target and interpretation

`src/data/targets.py` defines:

- `delay_days = Days for shipping (real) - Days for shipment (scheduled)`
- `is_late = 1` when `delay_days > 0`, otherwise `0`

The model predicts the dataset-defined late outcome. The available DataCo columns do not provide a separate delivery-arrival timestamp, so do not claim the project predicts a real-world arrival date or exact arrival lateness unless the data source's field semantics support that interpretation. Keep `delay_days` as a separate, optional regression target; do not mix its metrics with classification results.

### Prediction moments

| Scenario | Split column | Available feature timing | Use |
| --- | --- | --- | --- |
| Order time | `order_time_split` | Order-time features only; the current code adds `order_hour` and removes dispatch-only features. `Days for shipment (scheduled)` is included only under the assumption that the promise is set by order confirmation. | Primary model for early planning |
| Dispatch time | `split` | May include `dispatch_month`, `dispatch_day_of_week`, and `order_to_dispatch_hours`; joined NOAA observations are also a later-time exploratory group. | Secondary benchmark after more fulfillment information is known |

The DataCo data dictionary describes scheduled days as the scheduled delivery duration, but does not establish exactly when the field was recorded. A run with scheduled days excluded is the availability sensitivity check. Observed NOAA weather matched to dispatch is unavailable at order time; a forecast would need its own point-in-time source and feature pipeline.

### Population and prediction unit

- One row represents a DataCo order item, identified for joins and prediction tracing by `source_row_id`.
- `src/pipelines/dataco_preprocessing.py` excludes canceled shipments because they have no completed shipping outcome.
- Rows sharing an `order_id` stay together in each chronological split.
- Do not use target, outcome, status, identifier, or split fields as predictors. `src/data/leakage_checks.py` maintains the explicit forbidden-field list.

## 2. Current implementation status

Status is based on the repository code and local artifacts reviewed on 2026-11-08. Regenerate reports and check manifests when raw inputs or code change.

| Area | Implemented now | Remaining work / gate |
| --- | --- | --- |
| DataCo cleaning and target | `load_data.py`, `clean_data.py`, and `targets.py` load, clean, derive `is_late`/`delay_days`, and report source-label agreement. The preprocessing pipeline filters canceled shipments. | Review the generated quality report and document the dataset target's exact operational meaning. |
| DataCo features and splits | `structured_features.py` builds structured groups. `dataco_preprocessing.py` emits both order-time and dispatch-time order-grouped chronological splits, plus manifests and quality reports. | Keep generated tables and manifests together; re-run DataCo preprocessing after changing its feature or split logic. |
| Feature-group experiments | `train_baselines.py` supports `--add-groups`, `--exclude-features`, order/dispatch mode, and selecting registered models. | Keep experiments bounded and compare candidates on the same validation split. |
| Classifier baselines | Majority, Logistic Regression, and Random Forest are registered in `train_baselines.py`; the baseline RF uses a fixed default tree count. The separate `tune_random_forest.py` pipeline searches tree counts with chronological, order-grouped CV and logs to MLflow. | Saved RF tuning artifacts are present. KNN is now registered, with a separate DataCo-only chronological CV tuner. See `docs/dataco_knn_kmeans.md` for the contribution and measured results. |
| K-means and PCA | K-means is implemented with a DataCo-only workflow, cluster-count diagnostics, seed stability, source-aligned assignments, and profiles. PCA remains a placeholder. | Review the saved K-means profiles and document their limited association with lateness; implement PCA separately if justified. K-means is not a classifier and PCA is a transform, not a feature selector. |
| Validation visualizations | `train_baselines.py` saves confusion matrices. `create_visualizations.py` reads metrics/predictions and creates split-balance, comparison, and selected-run precision-recall plots. | Inspect labels and prediction-time separation. Add method-specific and final test figures after model selection. |
| NOAA | Client, station matching, cleaning, weather features, and preprocessing pipeline exist; weather can be selected for dispatch-time modeling from an enriched table. | Validate coordinate meaning, timezone assumption, station distance, age, coverage, and missingness. Treat results as exploratory while timing/location assumptions remain unresolved. |
| GMRID aggregate features | Download, cleaning, country matching, prior-event feature generation, and enrichment code exist. | Recheck `gmrid_quality_report.json`. Earlier reviewed output had no prior-event history for train/validation, blocking a supervised comparison until coverage is resolved. |
| GMRID headline NLP | Text columns are cleaned, but there is no time-safe shipment-level TF-IDF pipeline in the active training flow. | Implement only if prior headline availability is adequate in train and validation and publication-time semantics are defensible. Neural networks are out of scope. |
| Tests | The original generic test files are empty; `tests/test_knn_kmeans.py` adds focused checks for the DataCo contribution. | Add focused tests for target derivation, split integrity, feature exclusions, and group/model selection as implementation stabilizes. |
| Report | Planning documents describe the course deliverables. | Fill the report, Gantt chart, and contribution table with actual work and publish/check the required GT GitHub Pages site. |

For current exact commands and feature group names, see [commands.md](commands.md). Do not treat a placeholder file or plan as a completed method.

## 3. Data processing map

### DataCo pipeline

| File | Responsibility |
| --- | --- |
| `src/data/load_data.py` | Load the raw DataCo file with the source encoding. |
| `src/data/clean_data.py` | Normalize column names/types, parse dates and numeric fields, and summarize quality issues. |
| `src/data/targets.py` | Derive `is_late` and `delay_days`; compare with the published risk field for audit only. |
| `src/features/structured_features.py` | Create the baseline, order-timing, and optional structured feature groups. |
| `src/data/leakage_checks.py` | Validate target/split integrity and reject forbidden predictor fields. |
| `src/pipelines/dataco_preprocessing.py` | Orchestrate filtering, target/features, both time splits, quality report, and manifest. |
| `data/raw/DataCo/DataCoSupplyChainDataset.csv` | Immutable raw input; never edit generated data by hand. |
| `data/processed/DataCo/dataco_modeling_table.csv` | One row per eligible order item with predictors, labels, metadata, and split columns. |
| `data/processed/DataCo/data_quality_report.json` | Cleaning, target, excluded-row, and split quality summary. |
| `data/processed/DataCo/run_manifest.json` | Source hash, feature groups, target definition, versions, split strategy, cutoffs, and counts. |

### Feature group reference

Feature definitions in `structured_features.py` are the source of truth. The trainer always starts with `baseline`; it adds the requested secondary groups. In order mode it also adds `order_timing` and excludes the dispatch-only fields.

| Group | Current columns | Timing/notes |
| --- | --- | --- |
| `baseline` | `Days for shipment (scheduled)`, `Shipping Mode`, `Category Name`, `Department Name`, `Order Item Quantity`, `Order Item Product Price`, `Order Country`, `Order Region`, `Market`, `order_month`, `order_day_of_week`, `dispatch_month`, `dispatch_day_of_week`, `order_to_dispatch_hours` | Order mode automatically removes the three dispatch-only derived fields. Scheduled days is an availability assumption. |
| `order_timing` | `order_hour` | Automatically added in order mode. |
| `destination` | `Order State`, `Order City` | Add only when selected. |
| `customer_profile` | `Customer Country`, `Customer State`, `Customer City`, `Customer Segment` | Audit availability, privacy, and identity shortcuts. |
| `transactions` | `Order Item Discount Rate`, `Order Item Discount`, `Order Item Total`, `Sales` | Audit whether captured at the intended prediction time and whether redundant. |
| `type` | `Category Id`, `Product Category Id` | Categorical IDs, not outcome labels. |
| `weather` | `temperature_c`, `dew_point_c`, `sea_level_pressure_hpa`, `wind_speed_mps`, `precipitation_mm` | Only dispatch-matched observations; order mode rejects this group. |

Keep `is_late`, `delay_days`, actual shipping days, `Late_delivery_risk`, delivery/order status, IDs, raw timestamps, split values, station IDs, and weather join/audit timestamps out of `X`. Retain join keys and metadata for validation and tracing.

### External-source pipelines and eligibility

| Source | Pipeline files | Gate before modeling |
| --- | --- | --- |
| NOAA | `src/data/noaa_client.py`, `clean_weather.py`, `build_station_matches.py`, `src/features/weather_features.py`, `src/pipelines/weather_preprocessing.py` | Review `weather_quality_report.json`: actual coordinate meaning; timezone conversion status; station distance; observation age; match/missingness by split and field. Weather joins use prior observations only, but the local-time assumption is not verified. Details are in [Assumptions and Ambiguities](assumptions_and_ambiguities.md). |
| GMRID counts | `src/data/download_gmrid.py`, `clean_gmrid.py`, `src/features/gmrid_features.py`, `src/pipelines/gmrid_preprocessing.py` | Review country mapping, event-time definition, and nonzero 7-day/30-day history by split. Do not use counts if train/validation coverage is absent. |
| GMRID text | `src/features/text_features.py` and text model stubs are not yet a completed shipment text pipeline. | Match GMRID `Region` to DataCo `Order Country`; only use headlines known strictly before the prediction timestamp. `Datetime` may be incident time rather than publication/availability time. Require usable history in every split before implementing TF-IDF. Start with headline text; evaluate `Details` separately; fit vectorization inside train folds. |
| Enrichment | `src/pipelines/dataco_enrichment.py` | Join one row per DataCo `source_row_id`; verify row counts, key uniqueness, split preservation, and no accidental feature/metadata collisions. Keep source feature tables separate from the modeling table. |

External features are optional. A source with poor timing or train/validation coverage is a documented limitation, not a reason to delay DataCo modeling.

## 4. Leakage and split controls

1. Use explicit feature allowlists from `structured_features.py`; never treat every non-target column as a predictor.
2. Confirm each feature exists at the selected prediction moment. Order-time and dispatch-time are separate tasks and use separate saved split columns.
3. Fit imputers, encoders, scalers, dimensionality reduction, feature selection, and text vectorization on training data/folds only. Validation and test are transform/evaluation-only.
4. Keep all rows from one `order_id` in a single partition. The pipeline creates chronological splits grouped by order, separately by order time and dispatch time.
5. Use validation to choose groups, models, thresholds, and parameters. Repeatedly selecting against validation can overfit that period, so run a small justified experiment set.
6. Freeze the model/feature/threshold choices before using test. Evaluate the chosen configuration on test once for the final report.
7. Record input hash, prediction time, split column/cutoffs, selected model, selected and excluded features, parameters, metrics, and MLflow run ID.

Do not treat a high score or correlation alone as proof of leakage. Audit whether a value is known at prediction time and whether it is derived from the realized outcome. In particular, `is_late` is defined using actual and scheduled shipping days; the actual-duration field itself is a target component and must not enter `X`.

## 5. Baselines and controlled feature experiments

### Current baseline workflow

`src/pipelines/train_baselines.py` selects order/dispatch time, feature groups, exclusions, and registered classifiers. It trains on train rows and reports validation metrics. The current registered classifiers are majority, Logistic Regression, and Random Forest. Use the `--models` option to run one or several; see [commands.md](commands.md). Feature preprocessors are scikit-learn pipelines, and the training pipeline logs parameters, metrics, artifacts, and model manifests to local MLflow.

### Experiment sequence

1. Keep the majority classifier as a reference and run Logistic Regression and Random Forest on the order-time baseline.
2. Compare the scheduled-days field included versus excluded. This is an availability sensitivity experiment; report it as an assumption, not a fact about the source system.
3. Add one feature group at a time, then run only a few motivated combinations (for example destination + transactions). Preserve prediction time, split, threshold, and input rows for each comparison.
4. Ablate individual features only after the stronger feature groups are known. Record exact selected/excluded columns in manifests and MLflow.
5. Choose one primary selection metric based on the project's use. For an early warning system, consider average precision/recall alongside precision; report accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, and average precision to show tradeoffs. Do not expect one model to maximize all metrics at one threshold.
6. The separate Random Forest tuner searches tree counts using chronological, order-grouped cross-validation on training rows. Run it after feature groups are screened; use validation for a forward-time check and never tune on test.
7. KNN is implemented and registered. Review its DataCo-only CV and validation artifacts, including numeric scaling, one-hot handling, and runtime; see `docs/dataco_knn_kmeans_results.md`.

Do not exhaustively try every feature subset/model/parameter combination. A large search against one validation split can select validation noise rather than a robust improvement.

## 6. K-means and PCA experiments

These are distinct analyses; neither should be inserted into the ordinary classifier comparison without a clear method-specific evaluation.

### K-means

- Fit clustering on training predictors without using `is_late` as input.
- Select `k` using internal measures such as silhouette score and cluster interpretability/stability.
- Describe cluster sizes, feature profiles, and late-label rates per cluster. Adjusted Rand index or a train-derived cluster-to-class mapping can be supplementary external checks; do not present K-means as a classifier trained to maximize accuracy.
- Do not tune K-means on the test set. Keep its results separate from supervised model leaderboard plots.

### PCA

- PCA reduces/transforms features; it does not select original columns.
- First compare a no-PCA classifier with a controlled PCA branch using the same rows and feature selection. Fit imputation, scaling, and PCA inside the train pipeline only.
- Begin with numeric features. Standard PCA on a large one-hot sparse matrix may densify data and use substantial memory. Consider TruncatedSVD for sparse one-hot/text matrices; identify it correctly as SVD.
- Plot explained variance and, only if useful, a labeled two-dimensional projection. Do not claim that a projection proves class separation.
- Keep PCA only if validation evidence or the course objective justifies the added complexity.

## 7. Visualizations and error analysis

Reusable code lives in `src/evals/visualizations.py`; the plotting workflow is `src/pipelines/create_visualizations.py`. The training pipeline already saves validation confusion matrices. The visualization workflow reads saved metrics/predictions and the processed DataCo table.

### First-pass figures

1. On-time/late counts and proportions for each order-time and dispatch-time split.
2. Model/feature-group comparison using one selected validation metric, with order and dispatch experiments shown separately.
3. Precision-recall curves for selected models from the same prediction-time split. Show class prevalence and average precision.
4. Confusion matrices for finalist classifiers at the stated threshold.
5. If weather is evaluated, show coverage, missingness, station distance, and observation age beside model results. If GMRID or K-means/PCA is evaluated, use source-specific coverage/cluster/explained-variance plots.

### Final report figures

- Final selected-model comparison using identical test examples, generated only after model freeze.
- Final confusion matrix and precision-recall curve, with sample count, target, prediction moment, split, threshold, and run reference.
- Error review of false positives and false negatives; use non-sensitive fields and sufficient group counts.
- Optional held-out permutation importance or coefficients. Describe these as model associations, not causal effects.
- Keep preliminary validation figures and final test figures clearly labeled; never make model-selection decisions from test plots.

Generated results are reproducibility artifacts. Keep prior run outputs; put a curated copy of only the selected report figures in a clearly named report folder rather than deleting experiment history.

## 8. Hyperparameter selection, ensembles, and optional regression

### Tuning

After feature screening, tune a small set of finalists (for example Random Forest and KNN) with a bounded search. Preserve order grouping in folds; a grouped CV procedure avoids placing order items from one order on both sides of a fold. Chronological validation remains the final forward-time check. Log every candidate configuration and use one primary scoring objective selected before searching.

### Ensembles

Only try ensembles after at least two individually evaluated models return comparable scores on identical examples.

1. Start with equal-weight soft voting; check probability calibration if probabilities are presented as risks.
2. Choose any probability threshold on validation under an explicit objective.
3. Try stacking only if time-respecting, order-aware out-of-fold predictions can be produced. Never train a meta-model on in-sample base predictions.
4. Compare the ensemble to each constituent on the same validation examples, then freeze and evaluate on test once.
5. Neural networks are out of scope.

### Optional `delay_days` regression

Use `delay_days` as a separate regression target to estimate realized shipping-duration difference from the schedule. At the chosen prediction moment, include only predictors available then; never use actual shipping days as an input. Report MAE/RMSE (and R² with context), separately from `is_late` metrics. Confirm the source meaning before describing this as exact customer arrival lateness.

## 9. Midterm report and project completion checklist

The checkpoint requires evidence of an implemented/evaluated method, visualizations and quantitative results, analysis, next steps, references, a hosted report, Gantt chart, contribution table, and repository guide. Follow the course's current instructions; this list is a working checklist, not a replacement for the rubric.

- [ ] **Introduction/background:** motivation, supply-chain disruption scope, citations, and any changes from the proposal.
- [ ] **Problem definition:** unit, target, positive class, intended user, prediction time, and the limitation in DataCo target semantics.
- [ ] **Methods:** cleaning, target construction, canceled-row eligibility, splits, feature availability/leakage review, preprocessing fit policy, models, why chosen, and experiment tracking.
- [ ] **Results/discussion:** validation-based selection, final test result after freeze, metrics, figures, false-positive/false-negative discussion, assumptions, limitations, and next steps.
- [ ] **References:** cite DataCo, NOAA/GMRID if used, methods, and relevant prior research.
- [ ] **Gantt chart:** full project responsibilities and planned schedule for each member.
- [ ] **Contribution table:** actual individual contributions to the midterm; do not infer or invent contributions.
- [ ] **Repository guide:** explain directories and important files in the README or report.
- [ ] **GT GitHub Pages:** build/host the report as required and check that links/figures render.
- [ ] **Reproducibility:** link commands, input hashes, split cutoffs, features, MLflow runs, metrics, and exact figures.

Reserve time for the final frozen test evaluation and report review. Do not let optional K-means, PCA, external-source NLP, or ensembles displace the required report work.

## 10. Repository map

| Path | Purpose |
| --- | --- |
| `data/raw/` | Downloaded source files; preserve raw sources unchanged. |
| `data/processed/` | Regenerable cleaned tables, joined features, quality reports, and manifests. |
| `src/data/` | Loaders, cleaners, targets, leakage/split checks, NOAA client, and station mapping. |
| `src/features/` | Structured, weather, GMRID aggregate, and optional text feature construction. |
| `src/models/baseline/` | Classifier and K-means builders, shared preprocessing, and the in-progress PCA implementation. |
| `src/models/advanced/` | Optional advanced models/ensemble work; only report methods that are implemented and evaluated. |
| `src/models/text/` | Optional text models; use only after GMRID timing/coverage gate passes. |
| `src/evals/` | Metrics, metric aggregation, confusion matrices, and visualization helpers. |
| `src/pipelines/` | Reproducible command-line preprocessing, training, enrichment, and visualization flows. |
| `tests/` | Unit/integration tests to add for data, features, split/leakage checks, and model interfaces. |
| `results/` | Run-level metrics, predictions, manifests, and figures. Preserve experiment history; curate report figures separately. |
| `mlflow.db`, `mlruns/` | Local MLflow tracking store and artifacts; back up if experiment history is valuable. |

The runnable terminal commands and current group names are centralized in [commands.md](commands.md). This roadmap is the single detailed project plan; add new status and task details here rather than creating another overlapping planning document.
