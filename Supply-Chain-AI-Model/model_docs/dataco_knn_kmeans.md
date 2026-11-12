# DataCo KNN and K-means

This contribution implements and evaluates KNN classification and K-means clustering using DataCo only. NOAA, GMRID, text features, and final test evaluation are outside this contribution. Results are validation/development results, not final test performance.

## Files

| File | Responsibility |
| --- | --- |
| `src/models/baseline/knn.py` | Train-fitted preprocessing and KNN classifier builder. |
| `src/models/baseline/k_means.py` | Train-fitted preprocessing and K-means builder. |
| `src/pipelines/dataco_modeling.py` | DataCo-only order-time feature selection, split checks, chronological CV, manifests, and optional MLflow logging. |
| `src/pipelines/tune_knn.py` | KNN parameter selection on training-only CV, forward validation, optional same-data baseline comparison, and saved results. |
| `src/pipelines/train_kmeans.py` | K-means candidate fitting, cluster-count selection, seed stability, assignments, profiles, and plots. |
| `src/pipelines/train_baselines.py` | Existing classifier trainer, with KNN added to its registry. |
| `src/evals/clustering_metrics.py` | Existing fitted-model metrics, with sampled sparse-to-dense handling for metrics that require it. |
| `tests/test_knn_kmeans.py` | Focused checks for preprocessing, feature exclusions, time splits, predictions, cluster metrics, and source alignment. |

The existing baseline preprocessor is reused without changing other models. In that preprocessor, `order_hour` is encoded categorically because it is not in `NUMERIC_FEATURES`; this behavior is preserved for consistency with the team's previous experiments.

## Input and splits

Extract `DataCoSupplyChainDataset.csv` from the included `data/raw/DataCo/dataco.zip` into the same directory. Run from the repository root:

```bash
python -m src.pipelines.dataco_preprocessing
```

The existing pipeline removes 7,754 canceled rows from 180,519 source records, leaving 172,765 eligible order-item records. Its derived binary target matches the published late-delivery-risk field on all eligible records in the supplied dataset.

Both methods use `order_time_split`: 132,175 training rows, 28,211 validation rows, and 12,379 reserved test rows. All rows from an order stay in one partition. The helper checks strictly increasing timestamp ranges. Preprocessing fits only on training rows (or on each CV training fold). The input file is hashed and versions, features, parameters, split boundaries, and artifact paths are saved.

Test metadata and split integrity are checked, but test rows are not passed to model fitting, parameter selection, prediction, or performance evaluation. No test scores are produced.

## KNN

KNN uses median imputation and scaling for numeric inputs, most-frequent imputation and one-hot encoding for categorical inputs, and Euclidean distance. The sparse one-hot representation is retained. Brute-force neighbor search is explicit; distance calculations use a 128 MiB working-memory setting and one search worker. Other numerical libraries may use their own threads.

The saved experiment uses the order-time baseline plus `destination` and `transactions`, excluding `Sales`. Dispatch month/day and the order-to-dispatch interval are removed automatically. This is the same feature configuration as the team's earlier enriched order-time comparison. Scheduled shipping days is included under the team's order-time availability assumption. Geographic categories and transaction values likewise require availability at order placement.

```bash
python -m src.pipelines.tune_knn --add-groups destination transactions --exclude-features Sales --compare-baselines --save-model
```

The search compares 5, 15, and 31 neighbors with uniform and distance weighting, using three expanding chronological, order-grouped folds within training. Each candidate fits its own preprocessing inside each fold. Average precision selects parameters, with the first candidate winning exact score ties according to GridSearchCV's ordering. The selected configuration is refitted on all training rows and evaluated once on the forward validation partition. The probability threshold is fixed at `y_score >= 0.5`, including ties. It is not tuned on validation.

`--compare-baselines` reruns majority, Logistic Regression, and Random Forest on the same features and rows, using that same threshold convention. This is a reference comparison, not another parameter search. Older repository runs used `predict()` and can differ on exact 0.5 ties; the saved new comparison is internally consistent.

For a baseline-only KNN search, omit `--add-groups` and `--exclude-features`. This creates a separate experiment; it was not part of the supplied completed run.

After registration, the existing MLflow-based trainer also supports:

```bash
python -m src.pipelines.train_baselines --prediction-time order --models knn
```

That command uses the builder defaults (15 neighbors, uniform weights), not the saved tuner's chosen parameters. The existing trainer's `predict()`/threshold behavior is unchanged; use `tune_knn` to reproduce the supplied results.

KNN output files include training-CV candidate scores, fold boundaries, validation metrics, validation predictions with source/order IDs, a feature manifest, confusion matrices, and a precision-recall comparison. Candidate search time, full-training refit time, and validation prediction time are recorded separately. Sparse high-dimensional neighborhoods and repeated items within orders can limit generalization; grouping prevents the same order from crossing a fold but does not make item-level measurements independent.

## K-means

The first clustering experiment uses four interpretable, order-time numerical predictors: `Order Item Quantity`, `Order Item Product Price`, `Order Item Discount Rate`, and `Order Item Total`. All are median-imputed and standardized using training statistics. Calendar fields, geographic one-hot fields, labels, and realized shipping information are excluded from this clustering experiment.

```bash
python -m src.pipelines.train_kmeans --save-model
```

The workflow fits 2 through 8 clusters, with 10 initializations, a 300-iteration limit, Lloyd's algorithm, and seed 42. Candidate models see all training rows. Inertia uses all fitted rows. Silhouette, Calinski-Harabasz, and Davies-Bouldin use the same reproducible 3,000-row training sample. The highest training-sample silhouette selects the cluster count, with smaller k breaking exact ties. The elbow and other metrics are supplementary diagnostics, not alternative label-driven selection rules.

The selected cluster count is refitted with seeds 52 and 62 for a stability check. Pairwise adjusted Rand indices compare assignments on a fixed 5,000-row training sample; this compares seed runs, not clusters against lateness labels. Seed 42 remains the reported model. The seed experiments do not choose a model based on validation.

Only after selection are `is_late` labels attached for descriptive profiles. Validation rows are assigned by the fitted training model without refitting preprocessing or centers. Profiles contain cluster sizes, shares, late rates, and original-unit means and medians for training and validation separately. Centers are also exported in original units. After selection, the workflow also records silhouette, Calinski-Harabasz, and Davies-Bouldin on a fixed validation sample; these checks do not select k.

Plots are generated automatically. The existing plot workflow can also read the timestamped CSVs:

```bash
python -m src.pipelines.create_model_diagnostics --kmeans-scores results/diagnostics/kmeans_order_TIMESTAMP_scores.csv --kmeans-assignments results/diagnostics/kmeans_order_TIMESTAMP_train_assignments.csv
```

Replace `TIMESTAMP` with the value in the supplied filenames. This command plots saved outputs; it does not train models.

K-means measures similarity under the selected scaled features. Price and total are correlated, so that economic dimension receives overlapping representation. The resulting segments are not causal explanations of lateness or a trained lateness classifier. Cluster numbers are arbitrary and can change on reruns or under different versions. Weak differences in post-fit late rates are a valid negative finding.

## Execution environment and checks

The completed runs used Python 3.12.2, NumPy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, and Matplotlib 3.9.2. Exact versions, including SciPy, are in each manifest. This differs from the original repository's pinned environment. The original requirements file is not changed. Use `requirements-dataco-tested.txt` in a separate environment if exact reproduction is needed; do not overlay it on the team's existing environment without checking conflicts.

The standalone workflows save all local artifacts without requiring MLflow. Add `--mlflow` in the team's environment to log the completed run and model to its local tracking store. The supplied runs were not logged to MLflow because that package was unavailable in the execution environment; this optional logging path and the existing MLflow trainer were not exercised here. No model or metric logging is simulated.

Install pytest if it is not already available, then run the focused tests:

```bash
python -m pytest -q tests/test_knn_kmeans.py
```

The tests cover train-fitted scaling with extreme validation inputs, unseen categories, positive-class probability/threshold handling, forbidden features, DataCo-only selection, order-grouped chronological folds, split-order and timestamp failures, K-means preprocessing, sparse/dense metrics, and assignment/profile alignment. The full supplied commands are also end-to-end experiment checks on DataCo.

## GitHub handoff

Copy the upload bundle's folders into the matching directories at the repository root, merging folders and replacing only the listed files. Do not replace the entire repository with this contribution. Existing datasets, previous results, and unrelated models are not included or deleted.

Commit scripts, tests, documentation, `requirements-dataco-tested.txt`, and the new `results/` artifacts together. `docs/dataco_knn_kmeans_results.md` records measured findings and report-ready wording. Keep the supplied timestamped files together so manifests and figures refer to the matching run.

Processed data is regenerated by the existing preprocessing command and remains ignored by Git. Trained `.joblib` models are provided separately for local reuse; the repository already ignores `trained_models/`. They need not be committed. Use the recorded environment when loading them. The upload bundle contains no raw personal/customer fields or external datasets.

Final test evaluation remains the team's next step after its model/feature decisions are frozen. This contribution does not claim deployment readiness or final test performance.
