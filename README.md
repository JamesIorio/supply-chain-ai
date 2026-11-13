# Supply Chain AI

Georgia Tech CS 4641 project exploring machine learning for supply-chain shipment outcomes. The modeling work primarily predicts the DataCo-defined `is_late` label. The website and report are in `docs/`; the machine-learning code and its documentation are in `Supply-Chain-AI-Model/`.

## Repository directory and file guide

Paths below are relative to the repository root.

### Website and reports

`/docs/`: Website pages, report pages, styles, and static assets. This folder is configured for GitHub Pages publishing.

`/docs/index.html`: Website home page.

`/docs/proposal.html`: Project proposal and background.

`/docs/midpoint.html`: Midpoint report, including methods, results, figures, references, Gantt chart, and contribution table.

`/docs/final.html`: Final report page.

`/docs/dashboard.html`: Shipment prediction dashboard page.

`/docs/css/`: Stylesheets used by the website pages.

`/docs/css/style.css`: Shared website layout, typography, colors, and responsive styles.

`/docs/assets/`: Logos, report figures, team images, and downloadable website resources.

### Machine-learning project

`/Supply-Chain-AI-Model/`: Python project containing the DataCo processing and modeling code, tests, results, and project documentation.

`/Supply-Chain-AI-Model/README.md`: Model-project overview, current status, setup instructions, and guide to the modeling subdirectories.

`/Supply-Chain-AI-Model/requirements.txt`: Main Python dependency list for the modeling project.

`/Supply-Chain-AI-Model/requirements-knn-experiments-tested.txt`: Dependency versions recorded for the tested KNN experiment workflow.

`/Supply-Chain-AI-Model/.gitignore`: Ignore rules for Python caches, local environments, downloaded or generated data, and experiment artifacts.

`/Supply-Chain-AI-Model/.python-version`: Python version recorded for the model project.

`/Supply-Chain-AI-Model/src/`: Python package containing data, feature, model, evaluation, and pipeline code.

`/Supply-Chain-AI-Model/src/data/`: Data loading and cleaning, target creation, leakage and split checks, NOAA access, and station matching.

`/Supply-Chain-AI-Model/src/features/`: Structured DataCo features and optional weather and GMRID feature construction.

`/Supply-Chain-AI-Model/src/models/`: Model builders and related implementations.

`/Supply-Chain-AI-Model/src/models/baseline/`: Baseline classification, clustering, PCA, and shared preprocessing implementations.

`/Supply-Chain-AI-Model/src/models/advanced/`: Optional advanced model and ensemble implementations.

`/Supply-Chain-AI-Model/src/models/text/`: Text-model code for optional GMRID headline experiments.

`/Supply-Chain-AI-Model/src/evals/`: Classification and clustering metrics, model comparison, diagnostics, and visualization helpers.

`/Supply-Chain-AI-Model/src/pipelines/`: Command-line workflows for preprocessing, enrichment, training, tuning, and visualization.

`/Supply-Chain-AI-Model/src/pipelines/dataco_preprocessing.py`: Prepares DataCo modeling data, targets, feature tables, and chronological splits.

`/Supply-Chain-AI-Model/src/pipelines/train_baselines.py`: Trains and evaluates registered classification baselines.

`/Supply-Chain-AI-Model/src/pipelines/tune_random_forest.py`: Tunes Random Forest tree count using the project's training-only chronological, order-grouped cross-validation workflow.

`/Supply-Chain-AI-Model/src/pipelines/run_knn_experiments.py`: Runs the DataCo KNN feature-selection and parameter experiment workflow.

`/Supply-Chain-AI-Model/src/pipelines/train_kmeans.py`: Trains and evaluates the DataCo K-means clustering workflow.

`/Supply-Chain-AI-Model/tests/`: Focused tests for model, feature, data, and experiment behavior.

`/Supply-Chain-AI-Model/data/raw/`: Source datasets and source descriptions. Raw downloads may be excluded from Git; follow each source's license and handling requirements.

`/Supply-Chain-AI-Model/data/processed/`: Regenerable cleaned datasets, features, split tables, quality reports, and manifests. Generated files may be excluded from Git.

`/Supply-Chain-AI-Model/model_docs/`: Detailed modeling documentation, experiment results, commands, assumptions, and project roadmap.

`/Supply-Chain-AI-Model/model_docs/commands.md`: Commands for setting up data, running model workflows, and reproducing experiments.

`/Supply-Chain-AI-Model/model_docs/project_roadmap.md`: Project scope, implementation status, experiment guidance, and completion checklist.

`/Supply-Chain-AI-Model/model_docs/assumptions_and_ambiguities.md`: Unresolved assumptions about data definitions, timing, locations, and external sources.

`/Supply-Chain-AI-Model/model_docs/dataco_knn_kmeans.md`: Method and workflow documentation for the DataCo KNN and K-means contribution.

`/Supply-Chain-AI-Model/model_docs/dataco_knn_kmeans_results.md`: Measured KNN and K-means results and their interpretation.

`/Supply-Chain-AI-Model/model_docs/knn_experiments.md`: KNN feature-selection experiment protocol, results, and commands.

`/Supply-Chain-AI-Model/results/`: Generated metrics, predictions, manifests, and figures. Check ignore rules and source-data requirements before adding generated artifacts to Git.

`/Supply-Chain-AI-Model/trained_models/`: Local saved model files when generated; this directory may be ignored by Git.

`/Supply-Chain-AI-Model/mlruns/`: Local MLflow run artifacts when generated; this directory may be ignored by Git.

`/Supply-Chain-AI-Model/mlflow.db`: Local MLflow tracking database; it is machine-specific and may be ignored by Git.

## Setup and commands

See [`Supply-Chain-AI-Model/README.md`](Supply-Chain-AI-Model/README.md) for environment setup and the project overview. See [`Supply-Chain-AI-Model/model_docs/commands.md`](Supply-Chain-AI-Model/model_docs/commands.md) for the current preprocessing, training, and evaluation commands.

## Notes

- The target `is_late` represents the label derived from the DataCo shipping-duration fields. Do not describe it as a guaranteed real-time arrival prediction without evidence supporting that interpretation.
- Data files, trained models, MLflow artifacts, and other generated results may be absent from a fresh clone because they can be ignored or too large to publish.
- Confirm experiment status and submission requirements against the current source, results, and course rubric.
