-- Production PostgreSQL Schema for E-Commerce Churn & Cohort Analytics

CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(32) PRIMARY KEY,
    signup_date DATE NOT NULL,
    region VARCHAR(40) NOT NULL,
    acquisition_channel VARCHAR(40) NOT NULL,
    tier VARCHAR(20) NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    product_id VARCHAR(32) PRIMARY KEY,
    category VARCHAR(40) NOT NULL,
    unit_price NUMERIC(12, 2) NOT NULL CHECK (unit_price > 0)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id VARCHAR(32) PRIMARY KEY,
    customer_id VARCHAR(32) NOT NULL REFERENCES customers(customer_id),
    order_date DATE NOT NULL,
    order_amount NUMERIC(12, 2) NOT NULL CHECK (order_amount > 0),
    discount_amount NUMERIC(12, 2) NOT NULL DEFAULT 0 CHECK (discount_amount >= 0),
    status VARCHAR(20) NOT NULL CHECK (status IN ('completed', 'returned', 'cancelled')),
    payment_method VARCHAR(30) NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    order_item_id VARCHAR(40) PRIMARY KEY,
    order_id VARCHAR(32) NOT NULL REFERENCES orders(order_id),
    product_id VARCHAR(32) NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    line_total NUMERIC(12, 2) NOT NULL CHECK (line_total > 0)
);

CREATE TABLE IF NOT EXISTS quarantined_records (
    quarantine_id SERIAL PRIMARY KEY,
    source_table VARCHAR(40) NOT NULL,
    reason VARCHAR(120) NOT NULL,
    raw_payload TEXT NOT NULL,
    ingested_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_orders_customer_date ON orders (customer_id, order_date);
CREATE INDEX IF NOT EXISTS idx_orders_status_date ON orders (status, order_date);
