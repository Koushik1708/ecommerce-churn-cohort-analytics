from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

REQUIRED_COLUMNS = {
    "products": {"product_id", "category", "unit_price"},
    "customers": {"customer_id", "signup_date", "region", "acquisition_channel", "tier"},
    "orders": {
        "order_id",
        "customer_id",
        "order_date",
        "order_amount",
        "discount_amount",
        "status",
        "payment_method",
    },
    "order_items": {"order_item_id", "order_id", "product_id", "quantity", "line_total"},
}
VALID_STATUSES = {"completed", "returned", "cancelled"}


def _validate_schema(df: pd.DataFrame, table: str) -> None:
    missing = REQUIRED_COLUMNS[table] - set(df.columns)
    if missing:
        raise ValueError(f"Table '{table}' missing required columns: {sorted(missing)}")


def _quarantine(df: pd.DataFrame, mask: pd.Series, table: str, reason: str, bucket: list[dict]) -> pd.DataFrame:
    bad = df.loc[mask]
    if not bad.empty:
        for row in bad.to_dict(orient="records"):
            bucket.append({"source_table": table, "reason": reason, "raw_payload": json.dumps(row, default=str)})
    return df.loc[~mask].copy()


def run_etl(
    raw_dir: Path | str = "data/raw",
    database_url: str | None = None,
) -> dict:
    raw = Path(raw_dir)
    db_url = database_url or os.getenv("DATABASE_URL", "sqlite:///data/ecommerce_analytics.db")
    if db_url.startswith("sqlite:///"):
        db_path = Path(db_url.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    products = pd.read_csv(raw / "products.csv")
    customers = pd.read_csv(raw / "customers.csv")
    orders = pd.read_csv(raw / "orders.csv")
    order_items = pd.read_csv(raw / "order_items.csv")

    for name, df in [("products", products), ("customers", customers), ("orders", orders), ("order_items", order_items)]:
        _validate_schema(df, name)

    quarantined: list[dict] = []

    products["unit_price"] = pd.to_numeric(products["unit_price"], errors="coerce")
    products = _quarantine(products, products["product_id"].isna() | (products["unit_price"] <= 0) | products["unit_price"].isna(), "products", "invalid_price_or_id", quarantined)
    products = products.drop_duplicates(subset=["product_id"], keep="first")

    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")
    customers = _quarantine(customers, customers["customer_id"].isna() | customers["signup_date"].isna(), "customers", "null_id_or_signup_date", quarantined)
    customers = customers.drop_duplicates(subset=["customer_id"], keep="first")
    customers["signup_date"] = customers["signup_date"].dt.strftime("%Y-%m-%d")

    raw_order_count = len(orders)
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["order_amount"] = pd.to_numeric(orders["order_amount"], errors="coerce")
    orders["discount_amount"] = pd.to_numeric(orders["discount_amount"], errors="coerce").fillna(0.0)

    orders = _quarantine(orders, orders["order_id"].isna() | orders["customer_id"].isna() | orders["order_date"].isna(), "orders", "null_required_field", quarantined)
    orders = _quarantine(orders, orders["order_id"].duplicated(keep="first"), "orders", "duplicate_order_id", quarantined)
    orders = _quarantine(orders, orders["order_amount"].isna() | (orders["order_amount"] <= 0) | (orders["discount_amount"] < 0), "orders", "invalid_amount", quarantined)
    orders = _quarantine(orders, ~orders["status"].isin(VALID_STATUSES), "orders", "invalid_status", quarantined)
    valid_customers = set(customers["customer_id"])
    orders = _quarantine(orders, ~orders["customer_id"].isin(valid_customers), "orders", "orphan_customer_fk", quarantined)
    orders["order_date"] = orders["order_date"].dt.strftime("%Y-%m-%d")

    valid_orders = set(orders["order_id"])
    valid_products = set(products["product_id"])
    order_items["quantity"] = pd.to_numeric(order_items["quantity"], errors="coerce")
    order_items["line_total"] = pd.to_numeric(order_items["line_total"], errors="coerce")
    order_items = _quarantine(
        order_items,
        ~order_items["order_id"].isin(valid_orders) | ~order_items["product_id"].isin(valid_products) | (order_items["quantity"] <= 0) | (order_items["line_total"] <= 0),
        "order_items",
        "invalid_fk_or_quantity",
        quarantined,
    )

    engine = create_engine(db_url)
    with engine.begin() as conn:
        products.to_sql("products", conn, if_exists="replace", index=False)
        customers.to_sql("customers", conn, if_exists="replace", index=False)
        orders.to_sql("orders", conn, if_exists="replace", index=False)
        order_items.to_sql("order_items", conn, if_exists="replace", index=False)
        q_df = pd.DataFrame(quarantined, columns=["source_table", "reason", "raw_payload"])
        q_df.to_sql("quarantined_records", conn, if_exists="replace", index=False)

    summary = {
        "database_url": db_url,
        "products_loaded": len(products),
        "customers_loaded": len(customers),
        "orders_raw": raw_order_count,
        "orders_loaded": len(orders),
        "order_items_loaded": len(order_items),
        "quarantined_count": len(quarantined),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ETL and data quality validation.")
    parser.add_argument("--raw", type=str, default="data/raw")
    parser.add_argument("--db", type=str, default=None)
    args = parser.parse_args()
    summary = run_etl(raw_dir=args.raw, database_url=args.db)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
