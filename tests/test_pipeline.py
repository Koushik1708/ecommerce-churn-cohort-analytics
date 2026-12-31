from pathlib import Path

from src.etl_pipeline import run_etl
from src.generate_data import generate_dataset
from src.train_model import train_and_evaluate


def test_end_to_end_pipeline(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    db_file = tmp_path / "test.db"
    rep_dir = tmp_path / "reports"

    gen = generate_dataset(n_customers=400, n_orders=3000, seed=7, out_dir=raw_dir, inject_dirty_rows=True)
    assert gen["orders_raw"] == 3004

    etl = run_etl(raw_dir=raw_dir, database_url=f"sqlite:///{db_file.as_posix()}")
    assert etl["orders_loaded"] == 3000
    assert etl["quarantined_count"] == 4

    metrics = train_and_evaluate(database_url=f"sqlite:///{db_file.as_posix()}", reports_dir=rep_dir, cutoff_days=90)
    assert metrics["customers_modeled"] > 100
    assert metrics["models"]["logistic_regression"]["roc_auc"] > 0.55
    assert (rep_dir / "metrics.json").exists()
    assert (rep_dir / "rfm_segments.csv").exists()
    assert (rep_dir / "cohort_retention.csv").exists()
