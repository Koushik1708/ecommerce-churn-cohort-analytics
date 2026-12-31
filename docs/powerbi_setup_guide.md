# Power BI Star Schema & DAX Guide

## 1. Connect to PostgreSQL / SQLite Views
Connect Power BI Desktop to the database populated by `src/etl_pipeline.py` and load:
- **Fact table:** `orders` (`order_id`, `customer_id`, `order_date`, `order_amount`, `discount_amount`, `status`)
- **Fact detail:** `order_items` (`order_item_id`, `order_id`, `product_id`, `quantity`, `line_total`)
- **Dimensions:** `customers`, `products`, and a generated `dim_date` calendar table
- **SQL Views (from `sql/`):** `rfm_segments` (`02_rfm_segmentation.sql`) and `cohort_retention` (`03_cohort_retention.sql`)

## 2. Relationships
- `customers[customer_id]` (1) → `orders[customer_id]` (*)
- `orders[order_id]` (1) → `order_items[order_id]` (*)
- `products[product_id]` (1) → `order_items[product_id]` (*)
- `dim_date[date]` (1) → `orders[order_date]` (*)

## 3. Core DAX Measures
```dax
Gross Revenue =
CALCULATE(SUM(orders[order_amount]), orders[status] = "completed")

Completed Orders =
CALCULATE(DISTINCTCOUNT(orders[order_id]), orders[status] = "completed")

AOV = DIVIDE([Gross Revenue], [Completed Orders], 0)

Active Customers =
CALCULATE(DISTINCTCOUNT(orders[customer_id]), orders[status] = "completed")

ARPU = DIVIDE([Gross Revenue], [Active Customers], 0)
```
