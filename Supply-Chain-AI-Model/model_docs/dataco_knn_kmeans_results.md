# DataCo KNN and K-means: measured results

These are completed training/validation experiments for the DataCo dataset. No NOAA, GMRID, text, or final test results are included. Run filenames use UTC timestamps. The source archive was supplied for review on November 9, 2026.

## Data and reproducibility

The source has 180,519 order-item records. The existing preprocessing excludes 7,754 canceled records, leaving 172,765 eligible records. The order-time split contains 132,175 training, 28,211 validation, and 12,379 reserved test records. The validation source rows and targets match the team's earlier `random_forest_20261108T164141Z_val_predictions.csv` exactly.

Preprocessing input/source details and data quality are preserved in `results/manifests/dataco_knn_kmeans_preprocessing.json`. The generated modeling-table hash is `6b9f585da09c97ee12064b76697635cf0ef9b93fd6aa7476f3996bab81e67e84`. It differs from the earlier stored modeling-table hash; this run regenerates the table using the recorded environment rather than assuming byte-for-byte compatibility with another pandas version.

The test partition is checked for integrity and kept out of model fitting, selection, prediction, and performance evaluation. This is not a final test benchmark.

## KNN method and results

KNN used train-fitted median imputation/scaling, most-frequent categorical imputation, one-hot encoding, and Euclidean distance. Predictor groups were baseline, order timing, destination, and transactions, excluding Sales and dispatch-only features. The full feature list is given below.

Three expanding chronological folds within training compared six configurations. All rows belonging to one order remained together. Average precision selected **31 neighbors with distance weights**. Mean training-CV average precision was **0.8343**. Fold standard deviations below describe variation across chronological folds; they are not confidence intervals.

| Neighbors | Weights | Mean CV average precision | Fold SD | Rank |
| ---: | --- | ---: | ---: | ---: |
| 31 | distance | 0.834268 | 0.001949 | 1 |
| 15 | distance | 0.828578 | 0.002696 | 2 |
| 31 | uniform | 0.825571 | 0.002390 | 3 |
| 15 | uniform | 0.814952 | 0.002698 | 4 |
| 5 | distance | 0.792005 | 0.002036 | 5 |
| 5 | uniform | 0.768943 | 0.001061 | 6 |


After selection, KNN was refitted on all 132,175 training rows. The comparison below uses identical validation rows, features, and a fixed probability rule of `score >= 0.5` for all four classifiers. Reference models were rerun with the existing builders; older saved runs may differ at exact probability ties.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random_forest | 0.7236 | 0.7378 | 0.8395 | 0.6375 | 0.7247 | 0.7896 | 0.8590 |
| logistic_regression | 0.7003 | 0.7093 | 0.7911 | 0.6451 | 0.7107 | 0.7649 | 0.8443 |
| knn | 0.6809 | 0.6863 | 0.7578 | 0.6479 | 0.6985 | 0.7464 | 0.8326 |
| majority | 0.5706 | 0.5000 | 0.5706 | 1.0000 | 0.7266 | 0.5000 | 0.5706 |


KNN achieved **68.09% accuracy**, **75.78% precision**, **64.79% recall**, and **0.8326 average precision**. The strongest model in this same-data comparison by validation average precision was **random_forest**. A contribution is still informative when it does not outperform the team's other model.

The entire KNN parameter search/refit took 16.25 minutes in this environment; the final training refit took 0.40 seconds and validation probability prediction took 101.09 seconds. KNN's cheap fit does not imply cheap inference: it retains training examples and performs neighbor search during prediction. Runtime is hardware- and threading-dependent.

The selected neighbor count is the largest tested value; this bounded search does not establish a global optimum. KNN limitations include distance behavior in sparse, high-dimensional categorical data; sensitivity to scaling, redundant predictors, and feature weighting; and validation on one forward period. Scheduled shipping days and transaction fields are assumed to be known at order placement. This experiment does not establish causal effects or calibrated operational risks.

### KNN report wording

We implemented K-nearest neighbors as a supervised baseline for predicting DataCo's order-item lateness label at order placement. Preprocessing was fitted within each training fold, and neighbor count and weighting were selected using three order-grouped chronological training folds with average precision as the objective. The selected model used 31 neighbors and distance weighting. On 28,211 forward validation examples, it obtained 68.09% accuracy, 75.78% precision, 64.79% recall, and 0.8326 average precision. The test partition was reserved for the team's later frozen evaluation.

## K-means method and results

K-means used only quantity, product price, discount rate, and item total. These order-time numeric predictors were imputed and standardized from training data. Candidate counts 2 through 8 were fitted on all training rows using seed 42, 10 initializations, and a 300-iteration limit. The highest silhouette score on a fixed 3,000-row training sample selected **2 clusters**. The chosen model's training inertia was **345,565.92** over all training rows; sampled silhouette was **0.4127**, Calinski-Harabasz was **1683.39**, and Davies-Bouldin was **0.8953**.

The selected training model was applied to validation without refitting. Validation-sample silhouette was **0.3963** on 3,000 validation rows. This check was performed after selection and did not choose k. Repeating the selected k with seeds 42, 52, and 62 gave pairwise adjusted Rand indices of **0.9832 to 1.0000** on a fixed 5,000-row training sample.

| Split | Cluster | Records | Share | Late rate | Mean quantity | Mean product price | Mean item total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 0 | 24,491 | 18.53% | 57.09% | 1.12 | 348.09 | 324.63 |
| train | 1 | 107,684 | 81.47% | 57.41% | 2.45 | 82.05 | 143.64 |
| validation | 0 | 5,451 | 19.32% | 57.55% | 1.13 | 344.58 | 322.87 |
| validation | 1 | 22,760 | 80.68% | 56.95% | 2.33 | 91.04 | 151.47 |


Cluster 0 contains higher-priced items and generally lower quantities. Cluster 1 contains lower-priced items and generally higher quantities. Original-unit means and medians, including discount rate, are in the profile CSV. Price/total values use dataset units; no currency conversion is assumed.

The validation late rates are **57.55% and 56.95%**, a difference of about **0.60 percentage points**, against overall validation lateness of **57.06%**. The direction of the small difference reverses relative to training. The clusters therefore describe order characteristics but do not demonstrate useful or stable lateness-risk separation. Labels were attached only after fitting and k selection; K-means was not evaluated as a supervised classifier.

Price and item total are correlated, so the selected geometry gives related economic characteristics overlapping representation. Clustering quality and stability do not prove operational usefulness, class separation, or causality. Cluster identifiers are arbitrary.

### K-means report wording

We used K-means to explore segments in DataCo order-item quantity, price, discount rate, and item total. These features were imputed and standardized using training data only. Comparing 2 through 8 clusters by training-sample silhouette selected two clusters, with a silhouette score of 0.4127. The clusters broadly separated higher-price/lower-quantity records from lower-price/higher-quantity records and were stable across three random seeds. Their validation lateness rates were similar, approximately 57.55% and 56.95%, so the analysis supports descriptive segmentation rather than effective lateness-risk classification.

## Evidence and remaining work

- KNN run: `knn_order_20261109T200508Z`; [manifest](../results/manifests/knn_order_20261109T200508Z.json).
- K-means run: `kmeans_order_20261109T201335Z`; [manifest](../results/manifests/kmeans_order_20261109T201335Z.json).
- Thirteen focused tests pass; see `results/diagnostics/dataco_knn_kmeans_tests.txt`.
- All seven classifier metrics were independently recomputed from saved predictions, source IDs/labels were checked, no test assignments were found, and both saved models were reloaded for a small prediction check. See `results/diagnostics/dataco_knn_kmeans_artifact_checks.json`.
- Figures include KNN CV, classifier confusion matrices and precision-recall curves, plus K-means candidate scores, label composition, split profiles, and original-unit feature means.
- MLflow was unavailable for these runs; standalone outputs are complete and optional tracking is documented. The original MLflow trainer and optional logging path were not executed here.
- PCA, external enrichment, other model families, and the team's final held-out test evaluation remain outside this contribution.

The code and tests follow the repository's existing Python layout, snake_case names, pipeline builders, Path constants, CSV/JSON outputs, and concise explanatory comments. See [the contribution guide](dataco_knn_kmeans.md) for commands and environment details.

## Exact KNN features

- `Days for shipment (scheduled)`
- `Shipping Mode`
- `Category Name`
- `Department Name`
- `Order Item Quantity`
- `Order Item Product Price`
- `Order Country`
- `Order Region`
- `Market`
- `order_month`
- `order_day_of_week`
- `order_hour`
- `Order State`
- `Order City`
- `Order Item Discount Rate`
- `Order Item Discount`
- `Order Item Total`
