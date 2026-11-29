# Supply Chain AI: DataCo Shipment Lateness

Georgia Tech CS 4641 project using classical machine learning to predict the DataCo dataset's late-shipment label. The primary experiment predicts at order time; dispatch-time models are a later-warning benchmark. NOAA weather and GMRID events/headlines are optional feature sources and are included only when timing, location, and coverage checks support them. Neural networks are out of scope.

> **Documentation note:** The detailed project plan was consolidated with AI from the team's specifications. Confirm project status against source code, artifacts, and the current course rubric. See [the roadmap](model_docs/project_roadmap.md).

## Current state

DataCo preprocessing, feature construction, separate order-time/dispatch-time splits, Logistic Regression and Random Forest baseline training, MLflow tracking, and validation visualizations are implemented. The training pipeline supports Random Forest tree-count tuning with chronological, order-grouped cross-validation, threshold selection on validation, and optional held-out test evaluation using `--test true`. In test mode, the selected pipeline is refit on train plus validation and writes test metrics, predictions, a confusion matrix, and a precision-recall curve.

The current order-time Random Forest run uses the baseline, order-timing, and destination features, 85 trees, and a 0.5 classification threshold. Its validation accuracy is 72.28%; held-out test accuracy is 71.88%, with test balanced accuracy 73.08%, late-class precision 82.30%, recall 64.76%, F1 72.49%, ROC-AUC 78.77%, and average precision 85.96%. Treat these as run-specific results, not guarantees about later experiments. The test split was held out from model and threshold selection. See the run files in `results/metrics/`, `results/predictions/`, and `results/figures/baselines/`, and [the command guide](model_docs/commands.md) for how to reproduce evaluation.

DataCo-only KNN classification and K-means clustering are also implemented, with training/validation workflows and focused tests; see [the contribution guide](model_docs/dataco_knn_kmeans.md) and [measured results](model_docs/dataco_knn_kmeans_results.md). PCA pipelines and diagnostics are implemented; their experiment evaluation is separate from the KNN contribution. Final report writing, figure curation, and the hosted project report remain in progress. Check [the roadmap](model_docs/project_roadmap.md) for project status and gates.

The target `is_late` is derived by comparing `Days for shipping (real)` with `Days for shipment (scheduled)`. Describe results as prediction of the DataCo-defined label; confirm its operational meaning before calling it actual late arrival. `delay_days` is a separate optional regression target.

## Data sources

| Source | Use | Notes |
| --- | --- | --- |
| DataCo Smart Supply Chain | Primary labels and structured order/shipping features | Raw source belongs under `data/raw/DataCo/`. |
| NOAA Global Hourly | Optional dispatch-time weather features | Local-time/coordinate assumptions require review; see [Assumptions and Ambiguities](model_docs/assumptions_and_ambiguities.md). |
| GMRID | Optional prior event counts or headline text | Supervised use requires eligible history in train and validation and a defensible publication-time rule. |

Raw data and generated tables may be excluded from Git by ignore rules or source-specific policy. See [commands](model_docs/commands.md) for download, preprocessing, model, and visualization commands.

## Repository guide

| Path | Purpose |
| --- | --- |
| `data/raw/` | Source datasets and source descriptions; keep downloaded source files unchanged. |
| `data/processed/` | Regenerable cleaned data, feature tables, quality reports, and split manifests. |
| `model_docs/` | Project roadmap, command reference, and assumptions. |
| `src/data/` | Data loading, cleaning, target construction, leakage checks, NOAA access, and station matching. |
| `src/features/` | Structured, NOAA, and GMRID feature construction. |
| `src/models/baseline/` | Classifier and K-means builders plus shared preprocessing; PCA pipelines and diagnostics are implemented; their experiment evaluation is separate from the KNN contribution. |
| `src/models/advanced/` | Optional advanced models and ensemble work. |
| `src/models/text/` | Optional classical NLP components for GMRID if its eligibility gate passes. |
| `src/evals/` | Classification metrics, metric aggregation, confusion matrices, and precision-recall visualization helpers. |
| `src/pipelines/` | Command-line preprocessing, enrichment, training, and visualization workflows. |
| `tests/` | Unit and integration tests for data, feature, split, and model behavior. |
| `results/` | Run metrics, predictions, manifests, and validation/test figures; preserve experiment history and curate final report figures separately. |
| `mlruns/` | Local MLflow run metadata and artifacts; `mlflow.db` is the local tracking database. |

## Setup and workflow

Use the `supply-chain-ai` Conda environment. Install dependencies from the repository root:

```powershell
conda run -n supply-chain-ai python -m pip install -r requirements.txt
```

Use [model_docs/commands.md](model_docs/commands.md) for current commands. Use [model_docs/project_roadmap.md](model_docs/project_roadmap.md) for the ordered plan and [model_docs/assumptions_and_ambiguities.md](model_docs/assumptions_and_ambiguities.md) for unverified timestamp/location assumptions.

## Team

- James Iorio
- Keerthan Gorjala
- Matthew Bender
- Trix Sunga
- Alex Salontai

## KNN feature-selection experiments

The November 13 DataCo-only KNN workflow compares feature groups, runs single-feature exclusions, confirms finalists with full-training chronological CV, and tunes neighbor count and weighting. See [the experiment analysis](model_docs/knn_experiments.md) for the protocol, measured results, and exact commands. This workflow does not evaluate the test split.

The selected KNN configuration also has a separate final held-out test evaluation, refitted on training plus validation. See the final-test section of [the KNN analysis](model_docs/knn_experiments.md) and run `python -m src.pipelines.evaluate_knn_test` to reproduce the frozen configuration evaluation.


```powershell
$env:DASHBOARD_MODEL = "xgboost"
python -m uvicorn src.api:app --reload

```