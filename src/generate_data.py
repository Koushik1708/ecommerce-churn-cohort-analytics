from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(
    n_customers: int = 4000,
    n_orders: int = 25000,
    seed: int = 42,
    out_dir: Path | str = "data/raw",
    inject_dirty_rows: bool = True,
) -> dict[str, int]:
    """Generate deterministic relational e-commerce tables for ETL & churn modeling."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    start_date = pd.Timestamp("2024-01-01")
    end_date = pd.Timestamp("2026-06-30")
    total_days = (end_date - start_date).days

    categories = ["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports", "Books"]
    n_products = 120
    product_ids = [f"P{i:04d}" for i in range(1, n_products + 1)]
    prod_cats = rng.choice(categories, size=n_products, p=[0.20, 0.24, 0.18, 0.14, 0.14, 0.10])
    base_prices = {
        "Electronics": (45, 420),
        "Apparel": (18, 110),
        "Home & Kitchen": (22, 180),
        "Beauty": (12, 85),
        "Sports": (25, 220),
        "Books": (10, 45),
    }
    unit_prices = np.array([round(rng.uniform(*base_prices[c]), 2) for c in prod_cats])
    products = pd.DataFrame(
        {"product_id": product_ids, "category": prod_cats, "unit_price": unit_prices}
    )

    customer_ids = [f"C{i:06d}" for i in range(1, n_customers + 1)]
    signup_offsets = rng.integers(0, int(total_days * 0.72), size=n_customers)
    signup_dates = start_date + pd.to_timedelta(signup_offsets, unit="D")
    regions = rng.choice(["North", "South", "East", "West"], size=n_customers, p=[0.28, 0.26, 0.22, 0.24])
    channels = rng.choice(
        ["Organic", "Paid Search", "Social", "Referral", "Email"],
        size=n_customers,
        p=[0.30, 0.25, 0.20, 0.13, 0.12],
    )
    tiers = rng.choice(["Standard", "Silver", "Gold"], size=n_customers, p=[0.62, 0.26, 0.12])
    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "signup_date": signup_dates.strftime("%Y-%m-%d"),
            "region": regions,
            "acquisition_channel": channels,
            "tier": tiers,
        }
    )

    tier_mult = np.where(tiers == "Gold", 2.1, np.where(tiers == "Silver", 1.4, 1.0))
    channel_mult = np.where(channels == "Referral", 1.35, np.where(channels == "Organic", 1.15, 0.90))
    base_weights = rng.gamma(shape=1.8, scale=1.0, size=n_customers) * tier_mult * channel_mult
    probs = base_weights / base_weights.sum()

    chosen_cust_idx = rng.choice(n_customers, size=n_orders, p=probs)
    cust_signup_days = signup_offsets[chosen_cust_idx]
    max_tenure = np.where(
        base_weights[chosen_cust_idx] > np.median(base_weights),
        total_days - cust_signup_days,
        np.minimum(total_days - cust_signup_days, rng.integers(30, 420, size=n_orders)),
    )
    max_tenure = np.maximum(max_tenure, 1)
    order_day_offsets = cust_signup_days + (rng.random(size=n_orders) * max_tenure).astype(int)
    order_dates = start_date + pd.to_timedelta(order_day_offsets, unit="D")

    order_ids = [f"O{i:07d}" for i in range(1, n_orders + 1)]
    prod_idx = rng.integers(0, n_products, size=n_orders)
    qty = rng.choice([1, 2, 3, 4], size=n_orders, p=[0.56, 0.25, 0.13, 0.06])
    raw_total = np.round(unit_prices[prod_idx] * qty, 2)
    discount_pct = rng.choice([0.0, 0.05, 0.10, 0.15, 0.25], size=n_orders, p=[0.50, 0.18, 0.16, 0.10, 0.06])
    discount_amt = np.round(raw_total * discount_pct, 2)
    net_total = np.round(np.maximum(raw_total - discount_amt, 1.0), 2)

    status = rng.choice(["completed", "returned", "cancelled"], size=n_orders, p=[0.88, 0.07, 0.05])
    payment = rng.choice(["UPI", "Credit Card", "Debit Card", "NetBanking", "COD"], size=n_orders, p=[0.36, 0.26, 0.16, 0.10, 0.12])

    orders = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": [customer_ids[i] for i in chosen_cust_idx],
            "order_date": order_dates.strftime("%Y-%m-%d"),
            "order_amount": net_total,
            "discount_amount": discount_amt,
            "status": status,
            "payment_method": payment,
        }
    )

    order_items = pd.DataFrame(
        {
            "order_item_id": [f"OI{i:07d}" for i in range(1, n_orders + 1)],
            "order_id": order_ids,
            "product_id": [product_ids[i] for i in prod_idx],
            "quantity": qty,
            "line_total": net_total,
        }
    )

    if inject_dirty_rows and n_orders >= 50:
        bad_orders = pd.DataFrame(
            [
                {
                    "order_id": orders.iloc[0]["order_id"],
                    "customer_id": orders.iloc[0]["customer_id"],
                    "order_date": "2025-05-01",
                    "order_amount": 100.0,
                    "discount_amount": 0.0,
                    "status": "completed",
                    "payment_method": "UPI",
                },
                {
                    "order_id": "OBAD0001",
                    "customer_id": "C999999",
                    "order_date": "2025-06-01",
                    "order_amount": 55.0,
                    "discount_amount": 0.0,
                    "status": "completed",
                    "payment_method": "COD",
                },
                {
                    "order_id": "OBAD0002",
                    "customer_id": customer_ids[0],
                    "order_date": "2025-06-02",
                    "order_amount": -15.0,
                    "discount_amount": 0.0,
                    "status": "completed",
                    "payment_method": "UPI",
                },
                {
                    "order_id": "OBAD0003",
                    "customer_id": customer_ids[1],
                    "order_date": None,
                    "order_amount": 40.0,
                    "discount_amount": 0.0,
                    "status": "completed",
                    "payment_method": "Credit Card",
                },
            ]
        )
        orders = pd.concat([orders, bad_orders], ignore_index=True)

    products.to_csv(out / "products.csv", index=False)
    customers.to_csv(out / "customers.csv", index=False)
    orders.to_csv(out / "orders.csv", index=False)
    order_items.to_csv(out / "order_items.csv", index=False)

    return {
        "products": len(products),
        "customers": len(customers),
        "orders_raw": len(orders),
        "order_items": len(order_items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic e-commerce data.")
    parser.add_argument("--customers", type=int, default=4000)
    parser.add_argument("--orders", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/raw")
    args = parser.parse_args()
    summary = generate_dataset(args.customers, args.orders, args.seed, args.out)
    print("Generated dataset:", summary)


if __name__ == "__main__":
    main()
