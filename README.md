# ThreatLens

**An ML-powered network intrusion detection and threat-analysis research project.**

ThreatLens classifies network-flow records as **Normal** or **Malicious** using supervised machine-learning models. It compares several classifiers, selects a model and operating threshold using validation data, evaluates the selected configuration on an untouched test split, and can persist batch predictions to MySQL.

> **Research / educational use only.** ThreatLens is not a production network security appliance. CICIDS2017-based results do not establish reliable detection of real-world or zero-day attacks. Do not use its predictions as the sole basis for security decisions.

## Highlights

- Chunked CSV ingestion with configurable sampling for memory-constrained machines.
- Data validation, duplicate removal, infinity handling, median imputation, scaling, and one-hot encoding for nominal categorical features.
- Comparison of Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, and LightGBM.
- Separate training, validation, and final test partitions. Model selection and threshold tuning use validation data; final test data is held back until the selected model is fixed.
- Threshold selection targets high validation recall where feasible, then reports precision/recall/F1, specificity, false-positive/false-negative rates, balanced accuracy, and confusion-matrix counts.
- Batch inference with strict required-feature checks and incremental CSV processing.
- Optional MySQL storage for model-run metrics and prediction history.
- Held-out attack-category evaluation and optional SHAP explanations for supported tree models.
- Automated preprocessing tests and GitHub Actions CI.

## Architecture

```mermaid
flowchart TD
    A[Cleaned CICIDS2017 CSV] --> B[Load in chunks / sample]
    B --> C[Validate and clean]
    C --> D[Train / validation / test split]
    D --> E[Fit preprocessing on training data only]
    E --> F[Train and compare six classifiers]
    F --> G[Select model and threshold on validation set]
    G --> H[Final evaluation on untouched test set]
    G --> I[Save model bundle]
    I --> J[Batch prediction on new CSV]
    J --> K[CSV prediction report]
    J --> L[(Optional MySQL history)]
```

## Repository layout

```text
ThreatLens/
├── data/                         # Put the cleaned dataset here (not committed)
├── models/                       # Trained model bundle (not committed)
├── reports/                      # Generated metrics, plots and predictions
├── tests/                         # Unit tests
├── config.py
├── data_prep.py
├── models_list.py
├── train.py
├── predict.py
├── unseen_test.py
├── explain.py
├── database.py
├── schema.sql
├── requirements.txt
├── requirements-explainability.txt
├── .env.example
└── README.md
```

## Dataset

The training script expects a cleaned CSV named `cicids2017_cleaned.csv` with the target column `Attack Type`. Place it at `data/cicids2017_cleaned.csv`.

- Expected target values include `Normal Traffic` and attack categories.
- The binary target is `0 = Normal Traffic`, `1 = any other attack category`.
- By default, `MAX_ROWS = 200_000` in `config.py` to limit memory use. Set it to `None` to read the complete file.
- The dataset itself is deliberately excluded from Git because it is large and may have separate redistribution terms.

**Dataset attribution:** Cite the original CICIDS2017 dataset from the Canadian Institute for Cybersecurity and include the exact Kaggle cleaned-dataset URL/source and applicable license here before publishing. Do not redistribute the cleaned CSV unless its terms permit it.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
git clone <your-repository-url>
cd ThreatLens
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the dataset in `data/cicids2017_cleaned.csv`.

## Train and evaluate

```bash
python train.py
```

Or specify a dataset path:

```bash
python train.py --data "data/cicids2017_cleaned.csv"
```

Generated artifacts include:

- `models/best_model.joblib` — selected model and fitted preprocessing transformer.
- `reports/validation_leaderboard.csv` — validation metrics used for model selection.
- `reports/final_test_metrics.csv` — one final held-out test evaluation.
- `reports/model_comparison.png` — validation comparison chart.
- `reports/confusion_matrix_test.png` — final test confusion matrix.
- `reports/training_metadata.json` — model and threshold metadata.

The threshold is selected from the validation precision-recall curve. The default target recall is 0.95 (`TARGET_RECALL` in `config.py`). This is a configurable operating preference, not a guarantee that the target recall will be achieved.

## Predict on new traffic

The input CSV must contain all feature columns used during training. Extra columns are ignored; missing required features cause an explicit error instead of silently being imputed.

```bash
python predict.py "path/to/new_flows.csv"
python predict.py "path/to/new_flows.csv" --batch-size 50000
```

If `Attack Type` is present in the input, it is copied to the output as `actual_label` for offline evaluation. It is not passed to the model.

Predictions are written to `reports/predictions_<batch-id>.csv`. Large input files are processed incrementally to limit memory usage.

## Held-out attack-category test

```bash
python unseen_test.py
```

This experiment removes one attack category from model training and measures detection on that held-out category, while measuring false positives on normal traffic. It uses a pre-specified 0.50 threshold so threshold selection does not use the held-out category. It is a **dataset-specific generalization stress test**, not proof of zero-day detection. Attack families can share flow characteristics, and this test does not reproduce a live adversarial environment.

## Optional SHAP explanations

Install the optional dependency:

```bash
pip install -r requirements-explainability.txt
```

Then run:

```bash
python explain.py "path/to/new_flows.csv" --rows 500
```

This creates `reports/shap_summary.png` for supported tree-based models. SHAP values describe how features contribute to the model output; they are not causal explanations and are not a security analyst's verdict for an individual event.

## Optional MySQL integration

MySQL is optional. If unavailable, training and prediction reports are still produced locally.

1. Copy `.env.example` to `.env`.
2. Set your local database credentials in `.env`.
3. Keep `.env` private; it is ignored by Git.
4. The application creates the configured database and required tables if the MySQL user has permission. Alternatively, execute `schema.sql` manually.

Example `.env`:

```dotenv
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_local_password
DB_NAME=threatlens
```

For a shared or production database, use a dedicated least-privilege database user rather than an administrator account. Do not expose database credentials in source code, screenshots, commits, or issue reports.

## Run tests

```bash
pytest -q
```

GitHub Actions runs the test suite on pushes and pull requests.

## Evaluation limitations and responsible interpretation

- Random stratified splits can place highly similar flows in both training and test partitions. Scores may therefore overstate generalization to future traffic.
- CICIDS2017 is a benchmark dataset, not a complete representation of modern enterprise networks.
- This project currently performs binary classification; it does not reliably identify the exact attack family.
- Threshold choice trades false positives against false negatives. Tune it for the operational environment and report both.
- A stronger next evaluation should use a trustworthy timestamp- or capture-session-based split if those fields are available in the source data. The cleaned file used here reportedly omits timestamp/session identifiers, so such a split cannot be claimed from this version.
- Test on an independent dataset and monitor drift before considering any operational use.

## Roadmap

- Independent cross-dataset evaluation.
- Session/time-aware evaluation when source metadata is available.
- Calibrated probabilities and cost-sensitive threshold selection.
- Model/data drift monitoring.
- Analyst-facing dashboard and alert review workflow.

## License

Choose and add a license only after checking the rights for your own code and the dataset. A repository license does not grant rights to third-party datasets or dependencies.
