# KNN DataCo experiments — November 13, 2026

## Review of the supplied latest repository

The supplied archive is `Supply-Chain-AI-Site-main (1).zip`, commit `573986205af37b7e5bffce5f5bc3fc19cb7a89b4`. It contains the model project under `Supply-Chain-AI-Model/` and the website under root-level `docs/`.

Compared with the verified November 9 model project, the archive adds PCA pipelines, PCA diagnostics and tests, shared chronological-CV utilities, and expanded baseline training that supports Random Forest CV, probability thresholds, and final test evaluation. New Random Forest feature, tuning, threshold, and test artifacts are present. The latest saved RF test result is dated November 12; earlier statements that no test results existed applied to the older ZIP.

KNN's model builder and tuner are unchanged. Its only completed archived KNN experiment remains `knn_order_20261109T200508Z`, which tuned neighbors and weights on one destination-plus-transactions configuration. No later KNN feature-group or exclusion comparisons were found. The new experiments below fill that gap.

Model documentation moved from `docs/` to `model_docs/`, but the model README still linked to the old paths and called PCA a placeholder. The accompanying README update corrects those references, updates PCA implementation status without claiming completed PCA evaluation, and links this KNN analysis. The website HTML and all other model implementations are unchanged by this contribution.

## Data and environment

We reran the supplied, unchanged `src.pipelines.dataco_preprocessing` using the original DataCo CSV from the earlier supplied archive. Its output has the same SHA-256 as our verified November 9 modeling table: `6b9f585da09c97ee12064b76697635cf0ef9b93fd6aa7476f3996bab81e67e84`. The original source contains 180,519 order-item records; excluding 7,754 canceled records leaves 172,765. The existing order-time splits remain 132,175 train, 28,211 validation, and 12,379 reserved test rows, grouped by order and chronological.

The source archive omits ignored raw/processed datasets; these are local inputs, not added to GitHub. Actual execution used Python 3.12.2 and these recorded versions: numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, scikit-learn 1.5.1, matplotlib 3.9.2. `requirements-knn-experiments-tested.txt` specifies the isolated tested environment. The team's original `requirements.txt` is unchanged. MLflow was unavailable here, so completed runs are recorded as CSV/JSON/PNG artifacts with local run IDs; no MLflow logging is claimed.

## Predeclared experiment procedure

All feature selection and parameter selection used training rows only. The protocol and source hashes were saved before the first experiment in `knn_experiments_order_20261113T213936Z/plan.json`.

1. **Feature-group screening:** compare nine predefined configurations at 31 neighbors and distance weighting. Use three chronological folds inside training, sampling 4,000 whole training orders and 1,500 whole forward-validation orders per fold with fixed seeds. This produces approximately 12,000 training and 4,400–4,500 evaluation rows per screening fold. Every feature configuration uses identical screening rows and fold-specific train-fitted preprocessing.
2. **Feature exclusions:** on the winning screened feature group, remove each predictor individually. Also test a combined exclusion of features whose individual removal improves sampled CV average precision by more than 0.001. This combination is evaluated explicitly; individual gains are not assumed to add together.
3. **Full-data confirmation:** compare the baseline, winning feature group, best single exclusion, and combined exclusion after removing duplicates. All rows of the original three expanding training folds are used: training sizes 33,020, 65,979, and 98,968, with forward fold evaluation sizes 32,959, 32,989, and 33,207. Select features by highest mean full-training CV average precision.
4. **Hyperparameter tuning:** for the selected feature list, compare 15, 31, 61, and 101 neighbors with uniform and distance weighting on the same full training folds. Distance is Euclidean. Exact nearest-neighbor queries are reused between the two weighting rules; the results are checked against scikit-learn on dense and sparse inputs, including exact-distance ties. A query is performed separately for each neighbor count, so truncating a larger neighbor pool does not alter tie handling. Full-fold 31-neighbor results are reused from confirmation.
5. **Forward validation:** refit the selected configuration on all 132,175 training rows and evaluate it on the 28,211 saved validation rows at the fixed rule `score >= 0.5`. The selection workflow does not fit, predict, score, or choose anything from test rows. A separate final evaluation is now recorded below.

Average precision is the primary selection metric. Exact feature-score ties favor fewer features and then the configuration name. Exact parameter-score ties favor fewer neighbors and then weight name. Fold standard deviations are descriptive variation, not confidence intervals. The staged sample screening and greedy feature selection are bounded searches, not proof of a global optimum. Repeated selection on these training folds is exploratory, and validation was already used in the November 9 project run; the separately frozen test evaluation below provides the final score for the selected configuration.

## Feature-group comparison — sampled training-only CV

| Configuration | Features | Mean CV average precision | Fold SD |
| --- | --- | --- | --- |
| baseline | 12 | 0.830823 | 0.009937 |
| destination | 14 | 0.829050 | 0.008501 |
| type | 14 | 0.827875 | 0.009003 |
| customer_profile | 16 | 0.827329 | 0.009404 |
| transactions | 16 | 0.827100 | 0.009472 |
| destination_customer | 18 | 0.826988 | 0.008388 |
| previous_configuration | 17 | 0.826465 | 0.009266 |
| destination_transactions | 18 | 0.826004 | 0.009444 |
| all_groups | 24 | 0.812980 | 0.011064 |

The order-time baseline leads this sample screen. Extra destination, transaction, customer-profile, and category-ID groups did not improve average precision under the controlled 31-neighbor setting. In KNN, more dimensions can dilute useful similarity, and redundant one-hot categories can change distance weighting; these scores do not establish that those fields lack predictive value for every model or parameter setting. Scores in this section are sampled training-CV results, not full-data validation results.

## Feature-exclusion comparison — sampled training-only CV

| Configuration | Features | Mean CV average precision | Fold SD |
| --- | --- | --- | --- |
| drop_04_Department_Name | 11 | 0.834034 | 0.010592 |
| drop_03_Category_Name | 11 | 0.833933 | 0.011929 |
| drop_08_Order_Region | 11 | 0.832593 | 0.010805 |
| drop_07_Order_Country | 11 | 0.832437 | 0.009085 |
| drop_09_Market | 11 | 0.831942 | 0.011137 |
| drop_06_Order_Item_Product_Price | 11 | 0.831141 | 0.009482 |
| baseline | 12 | 0.830823 | 0.009937 |
| drop_05_Order_Item_Quantity | 11 | 0.830662 | 0.009029 |
| drop_11_order_day_of_week | 11 | 0.828095 | 0.007938 |
| drop_10_order_month | 11 | 0.821635 | 0.014025 |
| drop_12_order_hour | 11 | 0.815588 | 0.003761 |
| combined_improving_exclusions | 7 | 0.812820 | 0.009737 |
| drop_01_Days_for_shipment_(scheduled) | 11 | 0.806495 | 0.015616 |
| drop_02_Shipping_Mode | 11 | 0.798338 | 0.007750 |

Dropping department information helps slightly. Category, department, and geographic labels can overlap with other descriptors, so removing one may change the effective distance weighting. The combined exclusion result illustrates feature interactions: removing several individually favorable-to-drop features together hurts performance. Scheduled shipping days and shipping mode show the largest losses when removed individually in this screen. Scheduled days is included under the team's assumption that the shipping promise is available at order placement.

## Full training-fold confirmation

| Configuration | Features | Mean CV average precision | Fold SD |
| --- | --- | --- | --- |
| drop_04_Department_Name | 11 | 0.837505 | 0.002956 |
| baseline | 12 | 0.834972 | 0.002925 |
| combined_improving_exclusions | 7 | 0.784685 | 0.023762 |

Full-data confirmation selects **drop_04_Department_Name**. At the same 31-neighbor distance-weighted setting, dropping department improves mean AP from 0.834972 to 0.837505. The combined exclusion remains worse and is rejected. Only these shortlisted feature sets were confirmed on all fold rows; the other group/exclusion results remain screening evidence.

## Full training-fold hyperparameter comparison

| Neighbors | Weights | Mean CV average precision | Fold SD |
| --- | --- | --- | --- |
| 31 | distance | 0.837505 | 0.002956 |
| 61 | distance | 0.836881 | 0.003347 |
| 101 | uniform | 0.835010 | 0.001356 |
| 61 | uniform | 0.835005 | 0.000788 |
| 101 | distance | 0.834579 | 0.004775 |
| 31 | uniform | 0.832408 | 0.001484 |
| 15 | distance | 0.831479 | 0.003190 |
| 15 | uniform | 0.821923 | 0.002305 |

Selected parameters: **31 neighbors, distance weights**, with mean training-CV AP **0.837505**. The selected count is best within the stated grid; no claim is made about all possible counts or distance metrics. Numeric columns are median-imputed and standardized, categorical columns use most-frequent imputation and one-hot encoding, and all preprocessing fits inside the corresponding training partition. The existing shared preprocessor treats `order_hour` categorically; that behavior is preserved.

## Final forward validation result

| Metric | Selected KNN |
| --- | --- |
| Accuracy | 0.683634 |
| Balanced Accuracy | 0.688622 |
| Precision | 0.758748 |
| Recall | 0.653311 |
| F1 | 0.702093 |
| Roc Auc | 0.742846 |
| Average Precision | 0.809724 |

The selected KNN obtains **68.36% accuracy**, **75.87% precision**, **65.33% recall**, and **0.8097 average precision**. The previous November 9 KNN had 68.09% accuracy and 0.8326 AP on identical validation source rows and labels. The new AP change is -0.0229; accuracy changes by +0.27 percentage points. The selected neighbor count and weighting match the earlier run, but the feature configurations differ in several columns; this comparison does not isolate the effect of dropping department alone. The CV-selected candidate does not improve the primary validation metric, so these experiments do not justify replacing the earlier KNN configuration on average-precision grounds. The small accuracy gain and AP loss show why the full metric table matters. Repeated-CV selection, temporal variation, or sensitivity of neighborhood geometry may contribute, but these experiments do not identify a single cause.

For context, the team's latest saved RF validation has 72.28% accuracy and 0.8590 AP on the same validation examples, using its own selected destination features and parameters. Its separately reported test score is not compared against KNN validation. The separate final KNN test evaluation is recorded below; its test scores are not mixed into this validation comparison.

The final refit takes 0.24 seconds and validation prediction 76.45 seconds in this environment. Two fold queries can execute concurrently. Fold query timing is shared by the two weighting rows and should not be summed twice. Timings depend on hardware and concurrency.

### Exact final feature list

- `Days for shipment (scheduled)`
- `Shipping Mode`
- `Category Name`
- `Order Item Quantity`
- `Order Item Product Price`
- `Order Country`
- `Order Region`
- `Market`
- `order_month`
- `order_day_of_week`
- `order_hour`

Excluded fields are `Department Name, dispatch_day_of_week, dispatch_month, order_to_dispatch_hours`. Outcome labels, actual shipping duration, order/delivery status, IDs, dispatch timestamps, and external-source fields are never predictors.

## Analysis for the report or website

We completed DataCo-only KNN feature-group comparisons, individual feature exclusions, full-training confirmation, and neighbor/weight tuning using chronological, order-grouped training folds. The basic order-time predictors performed better in the screening stage than the larger feature-group combinations, and full-data confirmation supported removing department information. Dropping several individually redundant descriptors together reduced performance, showing that exclusion effects interact.

The selected model uses 31 neighbors with distance weighting over 11 predictors. It achieved 68.36% accuracy, 75.87% precision, 65.33% recall, and 0.8097 average precision on 28,211 forward validation records. Its results should be interpreted as prediction of DataCo's constructed lateness label. The staged search is not exhaustive, probability calibration was not evaluated, and the separate final held-out test evaluation is reported below.

## Reproduce and inspect

Run from `Supply-Chain-AI-Model/`, after restoring the DataCo CSV locally:

```bash
python -m src.pipelines.dataco_preprocessing
python -m src.pipelines.run_knn_experiments
python -m pytest -q tests/test_knn_experiments.py tests/test_knn_kmeans.py
```

A completed fold query is checkpointed under `results/diagnostics/knn_experiments_order_20261113T213936Z/progress.json`. Resume an interrupted run with the identical data, source, versions, and protocol:

```bash
python -m src.pipelines.run_knn_experiments --resume results/diagnostics/knn_experiments_order_20261113T213936Z
```

The runner rejects resumes with changed source/data/protocol fingerprints. The supplied artifact directory includes all group/exclusion/confirmation/tuning tables, per-fold metrics, screening source rows, fold boundaries, and the frozen protocol. Standard validation metrics, five-column predictions, and JSON manifests use the existing results folders. Figures show group/exclusion/confirmation comparisons, tuning, the confusion matrix, and precision-recall curve.

Nineteen focused tests pass. Independent verification checks all seven validation metrics, sampled order grouping, chronology and source IDs, summary means/standard deviations, exact source hashes, artifact presence, and reload predictions. See `verification.json` and `tests.txt` in the run's diagnostic directory. The model is provided separately under `trained_models/` for local use; it need not be committed. The original experiment-run package did not edit the website or shared document. The separate final-test update now includes the full website HTML and figures; publication and the shared-document update remain manual steps.

## Final held-out test evaluation

At the user's request, the selected 11-feature configuration was frozen before accessing test outcomes: 31 neighbors, distance weighting, Euclidean distance, and threshold 0.5. A fresh pipeline, including preprocessing, was refitted on train plus validation (160,386 records), matching the existing Random Forest final-test procedure. It was evaluated once on all 12,379 reserved test records. No feature, parameter, or threshold changes were made from the test scores.

| Metric | Earlier validation | Final test |
| --- | --- | --- |
| Accuracy | 68.36% | 68.96% |
| Balanced Accuracy | 68.86% | 69.39% |
| Precision (Late Class) | 75.87% | 76.29% |
| Average Precision | 80.97% | 82.44% |
| Recall (Late Class) | 65.33% | 66.35% |
| F1 Score (Late Class) | 70.21% | 70.97% |
| ROC-AUC | 0.7428 | 0.7461 |

Test confusion matrix: true negatives 3,838; false positives 1,460; false negatives 2,383; true positives 4,698. The test records and labels match the team's saved Random Forest test evaluation. Random Forest's test accuracy (71.88%) and AP (85.96%) remain higher than KNN's; KNN has slightly higher recall (66.35% vs 64.76%) and lower precision (76.29% vs 82.30%). These are final run-specific results, not a basis for further test-driven tuning.

Validation and test scores come from different chronological periods and different fitting sizes (train-only versus train-plus-validation). Their difference cannot be attributed solely to generalization or solely to additional training data. The original selection manifests remain unchanged to preserve their historical record.

Final test run: `knn_final_test_order_20261113T225113Z`. Reproduce the fixed evaluation from the model-project root:

```bash
python -m src.pipelines.evaluate_knn_test --selection-manifest results/manifests/knn_experiments_order_20261113T213936Z.json
```

The separate final-test manifest records the selection-manifest hash, feature list, parameters, threshold, final-fit/test sizes, test metrics, and artifacts. `verification.json` independently checks all seven metrics, source/label alignment, matching RF test examples, frozen settings, and model reload predictions. MLflow was not used.
