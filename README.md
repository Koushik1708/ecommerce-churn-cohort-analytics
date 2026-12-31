# E-Commerce Customer Churn & Cohort Analytics Pipeline

An end-to-end **data engineering, SQL analytics, and churn ML pipeline** covering synthetic order ingestion (`--orders` configurable up to 500K+), strict schema/null/referential ETL validation with quarantine logging, PostgreSQL-ready analytical SQL (**RFM segmentation**, **monthly cohort retention**, **CLV & churn KPIs** using CTEs and window functions), churn modeling with explainability, and an interactive **Streamlit** dashboard + **Power BI** modeling guide.

## Architecture

```text
  Synthetic / Raw E-Commerce CSVs (customers, orders, order_items, products)
                  │
                  ▼
┌────────────────────────────────────┐
│  ETL & Data Quality Gate           │  Schema, types, nulls, duplicates,
│  (src/etl_pipeline.py)             │  negative amounts, FK checks
│  Bad rows ──▶ quarantined_records  │
└─────────────────┬──────────────────┘
                  │ Clean relational load (PostgreSQL via DATABASE_URL or SQLite)
                  ▼
┌────────────────────────────────────┐
│  SQL Analytics Layer (sql/)        │  CTEs + Window Functions:
│  • 02_rfm_segmentation.sql         │  NTILE RFM segments
│  • 03_cohort_retention.sql         │  Monthly retention matrix
│  • 04_clv_churn_kpis.sql           │  Repeat rate, AOV, CLV, churn KPIs
└─────────────────┬──────────────────┘
                  │ Feature mart
                  ▼
┌────────────────────────────────────┐
│  Churn ML & Explainability         │  Logistic Regression vs. XGBoost/
│  (src/train_model.py)              │  HistGradientBoosting + SHAP/permutation
│  Outputs: reports/metrics.json     │
└─────────────────┬──────────────────┘
                  │
                  ▼
     Streamlit Dashboard  &  Power BI Star Schema Guide
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # Optional: point DATABASE_URL at PostgreSQL
```

### 1. Generate Synthetic Data (scalable up to 500K+ orders)
```bash
python -m src.generate_data --customers 4000 --orders 25000 --out data/raw
# Full-scale benchmark:
# python -m src.generate_data --customers 50000 --orders 500000 --out data/raw
```

### 2. Run ETL & Strict Quality Validation
```bash
python -m src.etl_pipeline --raw data/raw
```

### 3. Train Churn Models & Export Verified Metrics
```bash
python -m src.train_model
```

### 4. Launch Dashboard / Run Tests
```bash
streamlit run dashboard/app.py
pytest -v
```

## Verified Run Summary

Executed locally with `python -m src.generate_data --customers 4000 --orders 25000 --out data/raw`, `python -m src.etl_pipeline --raw data/raw`, and `python -m src.train_model` (deterministic seed `42`, synthetic data, 90-day leakage-free churn window):

- **ETL:** `25,004` raw orders → **`25,000` clean orders loaded**, **`4` dirty rows quarantined** (duplicate PK, orphan FK, negative amount, null date)
- **Customers modeled:** `3,602` (`58.61%` churn rate in trailing 90-day window)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8478 | 0.8983 | 0.7946 | 0.8135 | 0.7765 |
| HistGradientBoosting* | **0.8504** | **0.9010** | **0.8015** | **0.8157** | **0.7879** |

*\*Uses `XGBClassifier` automatically when `xgboost` is installed.*

**Top Churn Drivers (permutation ROC-AUC drop):** `recency_at_cutoff` (`0.2202`), `order_frequency_per_90d` (`0.0268`), `hist_orders` (`0.0161`), `total_attempts` (`0.0156`), `tenure_days` (`0.0130`).

See `reports/metrics.json` for full output.

## Project Structure

```text
.
├── Dockerfile
├── requirements.txt
├── .env.example
├── docs/
│   └── powerbi_setup_guide.md   # Star schema relationships & DAX measures
├── sql/
│   ├── 01_schema_postgres.sql   # Production PostgreSQL DDL
│   ├── 02_rfm_segmentation.sql  # CTEs + NTILE window functions
│   ├── 03_cohort_retention.sql  # Monthly cohort retention matrix
│   └── 04_clv_churn_kpis.sql    # CLV, AOV, repeat & churn KPIs
├── src/
│   ├── __init__.py
│   ├── generate_data.py         # Deterministic multi-table generator
│   ├── etl_pipeline.py          # Validation, quarantine, SQLAlchemy loader
│   ├── analytics.py             # SQLite/Postgres RFM & cohort execution
│   └── train_model.py           # Model training, comparison & explainability
├── dashboard/
│   └── app.py                   # Interactive Streamlit KPI & churn dashboard
└── tests/
    └── test_pipeline.py         # End-to-end pytest suite
```

## License

MIT
