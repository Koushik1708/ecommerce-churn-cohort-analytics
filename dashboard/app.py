"""Interactive Streamlit dashboard for E-Commerce Churn & Cohort Analytics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics import compute_cohort_retention, compute_monthly_kpis, compute_rfm, load_tables

st.set_page_config(page_title="E-Commerce Churn & Cohort Analytics", layout="wide")
st.title("E-Commerce Customer Churn & Cohort Analytics")

customers, orders, _ = load_tables()
rfm = compute_rfm(customers, orders)
cohort = compute_cohort_retention(orders)
monthly = compute_monthly_kpis(orders)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Active Customers", f"{customers['customer_id'].nunique():,}")
c2.metric("Completed Orders", f"{(orders['status'] == 'completed').sum():,}")
c3.metric("Total Revenue", f"${orders.loc[orders['status'] == 'completed', 'order_amount'].sum():,.0f}")
c4.metric("Avg Order Value", f"${monthly['aov'].mean():,.2f}")

tab1, tab2, tab3 = st.tabs(["Revenue & KPIs", "RFM Segments & Cohorts", "Churn Model Metrics"])

with tab1:
    st.subheader("Monthly Gross Revenue")
    st.line_chart(monthly.set_index("month")["gross_revenue"])
    st.dataframe(monthly, use_container_width=True)

with tab2:
    st.subheader("RFM Segment Summary")
    seg = rfm.groupby("segment", as_index=False).agg(
        customers=("customer_id", "nunique"),
        avg_recency_days=("recency_days", "mean"),
        total_revenue=("monetary", "sum"),
    ).round(2)
    st.bar_chart(seg.set_index("segment")["customers"])
    st.dataframe(seg, use_container_width=True)

    st.subheader("Monthly Cohort Retention (%)")
    pivot = cohort.pivot(index="cohort_month", columns="months_since_first", values="retention_pct").fillna(0)
    st.dataframe(pivot, use_container_width=True)

with tab3:
    metrics_path = Path("reports/metrics.json")
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.json(m)
        st.bar_chart(pd.DataFrame(m["top_churn_drivers"]).set_index("feature"))
    else:
        st.info("Run `python -m src.train_model` to generate churn model metrics.")
