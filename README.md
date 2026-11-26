# ProcureGuard AI

ProcureGuard AI is a procurement-anomaly review system built with Python, Streamlit, TensorFlow, scikit-learn, MySQL, and Groq. It validates procurement CSV files, engineers audit-oriented features, scores purchase orders with an Autoencoder and Isolation Forest, and presents the results in an interactive dashboard.

The system is designed to prioritize transactions for human review. An anomaly flag is a statistical signal—not proof of fraud, corruption, non-compliance, or financial loss.

## Key features

- Upload-first Streamlit dashboard for analyzing new procurement CSV files
- Strict schema, data-type, date, status, and duplicate-ID validation
- Data-quality indicators without silently inventing missing values
- Data preprocessing and feature engineering reused from the training pipeline
- Two unsupervised models: a TensorFlow/Keras Autoencoder and scikit-learn Isolation Forest
- Model-agreement categories: `Both`, `Autoencoder only`, `Isolation Forest only`, and `Neither`
- Search and filters for suppliers, categories, order status, data quality, and anomaly status
- Purchase-order investigation with model scores and saved thresholds
- CSV downloads with spreadsheet-formula escaping
- Optional Groq-powered explanations and audit-report drafts
- Markdown and PDF report downloads
- Session-only history for the five most recent uploads
- Optional read-only view of previously saved MySQL results
- Scripts for inspection, cleaning, feature engineering, training, evaluation, persistence, and verification

## Technology stack

| Area | Technology |
|---|---|
| Dashboard | Streamlit |
| Data processing | pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Machine learning | TensorFlow/Keras, scikit-learn |
| Model persistence | Joblib, Keras format, JSON thresholds |
| Generative AI | Groq API |
| Database | MySQL |
| PDF export | ReportLab |
| Testing | Python `unittest` |

## How it works

```text
Procurement CSV
      |
      v
Schema and value validation
      |
      v
Cleaning and data-quality indicators
      |
      v
Feature engineering and saved preprocessing
      |
      +--------------------+
      |                    |
      v                    v
Autoencoder          Isolation Forest
      |                    |
      +---------+----------+
                |
                v
     Model agreement and review flags
                |
                v
 Streamlit investigation dashboard
                |
       +--------+---------+
       |                  |
       v                  v
CSV/PDF downloads   Optional Groq drafts
```

Uploaded files are processed in memory. Upload analysis does not retrain models, write to MySQL, or call Groq automatically. Groq is contacted only after the user explicitly requests an AI explanation or report.

## Dashboard

The application starts in **Uploaded CSV** mode. After a valid upload, it provides:

- **Overview** — metrics, model agreement, and category summaries
- **Investigate** — filterable orders, downloadable results, and individual order inspection
- **AI reports** — on-demand explanations and an anomaly-focused audit draft
- **CSV details** — cleaning summary, missing or invalid-field review, and processed-data downloads
- **Recents** — up to five analyzed files held in the current Streamlit session

The optional **Saved database** view reads original persisted transactions, anomaly results, explanations, and reports from MySQL. Its queries are read-only.

## Expected upload format

Upload a UTF-8 CSV with exactly these 11 columns:

| Column | Description |
|---|---|
| `PO_ID` | Unique purchase-order identifier |
| `Supplier` | Supplier name |
| `Order_Date` | Order date in `YYYY-MM-DD` format |
| `Delivery_Date` | Delivery date in `YYYY-MM-DD` format; may be missing where appropriate |
| `Item_Category` | Procurement category |
| `Order_Status` | `Delivered`, `Cancelled`, `Pending`, or `Partially Delivered` |
| `Quantity` | Positive whole-number quantity |
| `Unit_Price` | Positive unit price |
| `Negotiated_Price` | Positive negotiated price |
| `Defective_Units` | Whole-number defective count; may be missing where appropriate |
| `Compliance` | `Yes` or `No` |

Upload constraints:

- Maximum file size: **5 MB**
- Maximum rows: **2,000**
- One row per `PO_ID`; duplicate IDs are rejected
- Missing or additional columns are rejected
- Invalid dates and non-numeric values are rejected
- Suppliers or categories not seen during training are accepted but reported

The included source dataset is `dataset/Procurement KPI Analysis Dataset.csv`.

## Quick start on Windows

### Option 1: One-click launcher

1. Clone or download the repository.
2. Open the project folder.
3. Double-click `run.bat`.
4. Open `http://127.0.0.1:8501` if the browser does not open automatically.

The launcher checks for Python 3.12, creates a dedicated environment at `%USERPROFILE%\.procureguard\venv`, installs dependencies, and starts Streamlit.

### Option 2: Manual setup

Python 3.12 is recommended for compatibility with the TensorFlow version used by this project.

```powershell
git clone <your-repository-url>
cd ProcureGuard_Ai

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r phase11_requirements.txt

python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Then visit `http://127.0.0.1:8501`.

If PowerShell blocks activation, run this for the current terminal session and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Environment variables

Create a `.env` file in the project root when using Groq or the optional database view:

```dotenv
# Optional: required only for live AI explanations and reports
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model

# Optional: used by the Streamlit saved-database view
PROCUREGUARD_DB_PASSWORD=your_mysql_password
PROCUREGUARD_DB_HOST=127.0.0.1
PROCUREGUARD_DB_PORT=3306
PROCUREGUARD_DB_USER=procureguard_app
```

Do not commit `.env`; it is excluded by `.gitignore`. If the database password is not set, the dashboard requests it in the sidebar when the saved-data view is opened.

## Optional MySQL setup

MySQL is not required to analyze new uploads. It is needed only for the historical saved-data workflow.

### 1. Create the base schema

Run `database/database.sql` in MySQL Workbench as an administrator. This creates the `procureguard` database and `procurement_transactions` table.

### 2. Create an application user

Use a strong password in place of the placeholder:

```sql
CREATE USER IF NOT EXISTS 'procureguard_app'@'localhost'
IDENTIFIED BY 'replace_with_a_strong_password';

GRANT SELECT, INSERT ON procureguard.*
TO 'procureguard_app'@'localhost';

FLUSH PRIVILEGES;
```

### 3. Import engineered transactions

```powershell
python import_to_mysql.py
python verify_database.py
```

The importer validates records before connecting, uses parameterized statements, avoids overwriting existing orders, verifies stored values, and rolls back on mismatch.

### 4. Create result tables

Run `database/phase10_results.sql` in MySQL Workbench. It creates:

- `anomaly_results`
- `ai_explanations`
- `ai_audit_reports`

### 5. Validate and save Phase 10 results

```powershell
python phase10_mysql.py --check-files
python phase10_mysql.py --save
python phase10_mysql.py --verify
python phase11_check.py
```

Saved AI documents are immutable snapshots identified by SHA-256 hashes. Phase 10 does not modify existing transaction rows.

## AI explanations and reports

The dashboard can request a Groq-generated explanation for an order or a report for selected flagged orders. These outputs are generated only after an explicit click, are drafts rather than findings, and must be checked against original procurement evidence. For new uploads, they remain in the current Streamlit session.

Command-line examples:

```powershell
# Offline template; no API call
python genai_explanation.py --po-id PO-00002 --mode dry-run

# Live explanation saved as Markdown and JSON
python genai_explanation.py --po-id PO-00002 --mode live --save

# Offline report template
python generate_audit_report.py --mode dry-run --limit 3

# Live audit-report draft
python generate_audit_report.py --mode live --limit 3
```

Live report mode can make one external API request per selected order. Review provider limits and costs first.

## Reproducing the pipeline

Completed model artifacts are included, so retraining is not required to use the dashboard. To reproduce the pipeline from the original dataset, run:

```powershell
# Phase 1: inspect the original dataset
python inspect_dataset.py

# Phase 2: clean, validate, and identify rows for review
python clean_dataset.py

# Phase 3: perform EDA and engineer features
python eda_feature_engineering.py

# Phase 5: fit preprocessing and create dataset splits
python preprocess_model_data.py --source csv

# Phases 6-8: train and evaluate both models
python train_autoencoder.py
python train_isolation_forest.py
python evaluate_models.py
```

Upload scoring always uses the saved preprocessor and thresholds. It does not fit an encoder or recalibrate thresholds from uploaded data.

## Model outputs

| Output | Meaning |
|---|---|
| `ae_score` | Autoencoder reconstruction error |
| `ae_threshold` | Saved Autoencoder review threshold |
| `ae_flag` | `1` when the Autoencoder score exceeds its threshold |
| `if_score` | Transformed Isolation Forest anomaly score |
| `if_threshold` | Saved Isolation Forest review threshold |
| `if_flag` | `1` when the Isolation Forest score exceeds its threshold |
| `agreement_type` | Combined model result |

The two scores use different scales. They are not probabilities and should not be compared directly.

## Testing and verification

Run all automated tests:

```powershell
python -m unittest discover -s tests -v
```

The tests cover uploaded-CSV inference, upload-specific AI behavior, and read-only database access. Additional checks include:

```powershell
python upload_check.py
python groq_provider_check.py
python phase11_check.py
python verify_database.py
```

`groq_provider_check.py` may contact the configured provider. Other checks may require the original dataset or MySQL.

## Project structure

```text
ProcureGuard_Ai/
|-- app.py                         # Streamlit application
|-- run.bat                        # Windows launcher
|-- requirements.txt               # Data, ML, database, and AI dependencies
|-- phase11_requirements.txt       # Dashboard and PDF dependencies
|-- dataset/                       # Source, cleaned, and engineered CSV files
|-- models/                        # Preprocessor, models, metadata, and thresholds
|-- model_data/                    # Dataset splits and transformed arrays
|-- reports/                       # Inspection, training, evaluation, and AI outputs
|-- charts/                        # EDA, training, and evaluation charts
|-- database/                      # MySQL schemas and verification queries
|-- tests/                         # Unit tests
|-- clean_dataset.py               # Cleaning and validation
|-- eda_feature_engineering.py     # EDA and feature engineering
|-- preprocess_model_data.py       # Preprocessing and splits
|-- train_autoencoder.py           # Autoencoder training
|-- train_isolation_forest.py      # Isolation Forest training
|-- evaluate_models.py             # Model evaluation
|-- upload_inference.py            # In-memory upload scoring
|-- upload_quality.py              # Upload cleaning summary
|-- upload_filters.py              # Upload result filtering
|-- upload_ai.py                   # Upload-specific AI drafts
|-- genai_explanation.py           # CLI explanation generation
|-- generate_audit_report.py       # CLI report generation
|-- report_pdf.py                  # Markdown-to-PDF conversion
|-- import_to_mysql.py             # Safe transaction import
|-- phase10_mysql.py               # Persist model and AI outputs
`-- phase11_db.py                  # Read-only dashboard queries
```

## Security and privacy

- Secrets are loaded locally and are not hard-coded.
- `.env`, virtual environments, bytecode, and caches are ignored by Git.
- Uploads are limited by size and row count and must match the expected schema.
- Uploaded model files or Python code are never executed.
- Joblib and Keras artifacts are loaded only from the trusted local `models/` folder.
- Database document lookups use parameterized queries and validated SHA-256 identifiers.
- The saved-data dashboard performs only `SELECT` queries.
- Downloaded text is escaped where needed to reduce spreadsheet formula-injection risk.
- Recent upload results and AI drafts are held in session memory and disappear when the session ends or recents are cleared.
- Groq receives order information only when the user explicitly requests a live AI document.

Do not upload confidential data to an external deployment until access controls, retention, database security, and the AI provider's data policy have been reviewed.

## Limitations

- The models are unsupervised and were not trained on verified fraud labels.
- A flagged order is not a confirmed fraud case.
- A non-flagged order is not guaranteed to be safe or compliant.
- Scores are not calibrated risk probabilities.
- Unseen suppliers or categories can reduce reliability.
- Generative-AI output can be incomplete or incorrect.
- Final decisions require a qualified human reviewer and original source evidence.
- The saved-data view expects the verified original dataset and Phase 10 counts used by this project.

## Responsible use

Use ProcureGuard AI as a review-prioritization and decision-support tool. Do not use it as the sole basis for disciplinary, legal, financial, procurement, or supplier decisions. Preserve source evidence and provide a process for human review and correction.

## License

No license file is currently included. Unless one is added, reuse and redistribution rights remain reserved to the repository owner. Add a suitable `LICENSE` before inviting third-party reuse or contributions.

## Acknowledgments

This project uses open-source components from the Python, Streamlit, pandas, NumPy, Plotly, TensorFlow, scikit-learn, MySQL Connector/Python, Groq, and ReportLab ecosystems.
