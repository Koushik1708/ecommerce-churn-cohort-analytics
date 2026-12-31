from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .analytics import compute_cohort_retention, compute_monthly_kpis, compute_rfm, load_tables


def build_feature_matrix(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    cutoff_days: int = 90,
) -> tuple[pd.DataFrame, pd.Series]:
    max_date = orders["order_date"].max()
    cutoff_date = max_date - pd.Timedelta(days=cutoff_days)

    hist = orders[orders["order_date"] <= cutoff_date].copy()
    future = orders[(orders["order_date"] > cutoff_date) & (orders["status"] == "completed")]
    active_future = set(future["customer_id"].unique())

    hist_completed = hist[hist["status"] == "completed"]
    cust_hist = (
        hist_completed.groupby("customer_id", as_index=False)
        .agg(
            hist_orders=("order_id", "nunique"),
            hist_revenue=("order_amount", "sum"),
            avg_order_value=("order_amount", "mean"),
            avg_discount=("discount_amount", "mean"),
            first_order=("order_date", "min"),
            last_order=("order_date", "max"),
        )
    )
    return_counts = (
        hist.groupby("customer_id")
        .agg(
            total_attempts=("order_id", "nunique"),
            returned_or_cancelled=("status", lambda s: int((s != "completed").sum())),
        )
        .reset_index()
    )
    feat = cust_hist.merge(return_counts, on="customer_id", how="left").merge(customers, on="customer_id", how="inner")
    feat["recency_at_cutoff"] = (cutoff_date - feat["last_order"]).dt.days
    feat["tenure_days"] = (cutoff_date - feat["first_order"]).dt.days.clip(lower=1)
    feat["order_frequency_per_90d"] = (feat["hist_orders"] / (feat["tenure_days"] / 90.0)).round(4)
    feat["discount_ratio"] = (feat["avg_discount"] / feat["avg_order_value"].clip(lower=1.0)).round(4)
    feat["return_cancel_rate"] = (feat["returned_or_cancelled"] / feat["total_attempts"].clip(lower=1)).round(4)

    y = (~feat["customer_id"].isin(active_future)).astype(int)
    drop_cols = ["customer_id", "first_order", "last_order", "signup_date"]
    X = feat.drop(columns=drop_cols)
    return X, y


def _make_gb_model():
    try:
        from xgboost import XGBClassifier  # type: ignore

        return "xgboost", XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
        )
    except ImportError:
        return "hist_gradient_boosting", HistGradientBoostingClassifier(
            max_iter=220,
            max_depth=5,
            learning_rate=0.06,
            random_state=42,
        )


def train_and_evaluate(
    database_url: str | None = None,
    reports_dir: Path | str = "reports",
    cutoff_days: int = 90,
) -> dict:
    customers, orders, _ = load_tables(database_url)
    X, y = build_feature_matrix(customers, orders, cutoff_days=cutoff_days)

    cat_cols = ["region", "acquisition_channel", "tier"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre_lr = ColumnTransformer(
        [("num", StandardScaler(), num_cols), ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)]
    )
    pre_gb = ColumnTransformer(
        [("num", "passthrough", num_cols), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    gb_name, gb_est = _make_gb_model()
    models = {
        "logistic_regression": Pipeline([("pre", pre_lr), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        gb_name: Pipeline([("pre", pre_gb), ("clf", gb_est)]),
    }

    results: dict[str, dict] = {}
    best_name, best_auc, best_pipe = "", -1.0, None
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        auc = float(roc_auc_score(y_test, prob))
        results[name] = {
            "roc_auc": round(auc, 4),
            "pr_auc": round(float(average_precision_score(y_test, prob)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        }
        if auc > best_auc:
            best_name, best_auc, best_pipe = name, auc, pipe

    assert best_pipe is not None
    perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=6, random_state=42, scoring="roc_auc")
    top_features = sorted(
        [{"feature": col, "importance_auc_drop": round(float(val), 4)} for col, val in zip(X.columns, perm.importances_mean)],
        key=lambda item: item["importance_auc_drop"],
        reverse=True,
    )[:8]

    rfm = compute_rfm(customers, orders)
    cohort = compute_cohort_retention(orders)
    kpis = compute_monthly_kpis(orders)

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rfm.groupby("segment", as_index=False).agg(
        customers=("customer_id", "nunique"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        total_revenue=("monetary", "sum"),
    ).round(2).to_csv(out_dir / "rfm_segments.csv", index=False)
    cohort.to_csv(out_dir / "cohort_retention.csv", index=False)
    kpis.to_csv(out_dir / "monthly_kpis.csv", index=False)

    metrics = {
        "customers_modeled": int(len(X)),
        "churn_window_days": cutoff_days,
        "churn_rate": round(float(y.mean()), 4),
        "best_model": best_name,
        "models": results,
        "top_churn_drivers": top_features,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    metrics = train_and_evaluate()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
