from __future__ import annotations

import os

import pandas as pd
from sqlalchemy import create_engine


def load_tables(database_url: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    db_url = database_url or os.getenv("DATABASE_URL", "sqlite:///data/ecommerce_analytics.db")
    engine = create_engine(db_url)
    with engine.connect() as conn:
        customers = pd.read_sql("SELECT * FROM customers", conn)
        orders = pd.read_sql("SELECT * FROM orders", conn)
        order_items = pd.read_sql("SELECT * FROM order_items", conn)
    customers["signup_date"] = pd.to_datetime(customers["signup_date"])
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    return customers, orders, order_items


def compute_rfm(customers: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    completed = orders[orders["status"] == "completed"].copy()
    as_of = completed["order_date"].max()
    agg = (
        completed.groupby("customer_id", as_index=False)
        .agg(
            last_order=("order_date", "max"),
            frequency=("order_id", "nunique"),
            monetary=("order_amount", "sum"),
        )
    )
    agg["recency_days"] = (as_of - agg["last_order"]).dt.days
    agg["r_score"] = pd.qcut(agg["recency_days"].rank(method="first", ascending=False), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    agg["f_score"] = pd.qcut(agg["frequency"].rank(method="first", ascending=True), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    agg["m_score"] = pd.qcut(agg["monetary"].rank(method="first", ascending=True), 5, labels=[1, 2, 3, 4, 5]).astype(int)

    def label(row: pd.Series) -> str:
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        if r >= 3 and f >= 3:
            return "Loyal Customers"
        if r >= 4 and f <= 2:
            return "Recent / Promising"
        if r <= 2 and f >= 3:
            return "At-Risk High Value"
        if r <= 2 and f <= 2:
            return "Hibernating / Lost"
        return "Needs Attention"

    agg["segment"] = agg.apply(label, axis=1)
    return agg.merge(customers, on="customer_id", how="left")


def compute_cohort_retention(orders: pd.DataFrame) -> pd.DataFrame:
    completed = orders[orders["status"] == "completed"].copy()
    completed["order_month"] = completed["order_date"].dt.to_period("M")
    first = completed.groupby("customer_id")["order_month"].min().rename("cohort_month")
    df = completed.join(first, on="customer_id")
    df["months_since_first"] = (df["order_month"] - df["cohort_month"]).apply(lambda p: p.n)

    cohort_sizes = df.groupby("cohort_month")["customer_id"].nunique().rename("cohort_size")
    active = (
        df.groupby(["cohort_month", "months_since_first"])["customer_id"]
        .nunique()
        .rename("active_customers")
        .reset_index()
        .merge(cohort_sizes, on="cohort_month", how="left")
    )
    active["retention_pct"] = (100.0 * active["active_customers"] / active["cohort_size"]).round(2)
    active["cohort_month"] = active["cohort_month"].astype(str)
    return active


def compute_monthly_kpis(orders: pd.DataFrame) -> pd.DataFrame:
    completed = orders[orders["status"] == "completed"].copy()
    completed["month"] = completed["order_date"].dt.to_period("M").astype(str)
    monthly = (
        completed.groupby("month", as_index=False)
        .agg(
            total_orders=("order_id", "nunique"),
            active_customers=("customer_id", "nunique"),
            gross_revenue=("order_amount", "sum"),
            aov=("order_amount", "mean"),
        )
        .sort_values("month")
    )
    monthly["arpu"] = (monthly["gross_revenue"] / monthly["active_customers"]).round(2)
    monthly["gross_revenue"] = monthly["gross_revenue"].round(2)
    monthly["aov"] = monthly["aov"].round(2)
    monthly["mom_growth_pct"] = (monthly["gross_revenue"].pct_change() * 100.0).round(2)
    return monthly
