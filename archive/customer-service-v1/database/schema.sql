CREATE TABLE IF NOT EXISTS cs_customers (
    user_id TEXT PRIMARY KEY,
    vip_level TEXT NOT NULL DEFAULT 'normal',
    account_age_days INTEGER NOT NULL DEFAULT 365,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cs_orders (
    user_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    product TEXT NOT NULL,
    amount REAL NOT NULL,
    payment_status TEXT NOT NULL,
    order_status TEXT NOT NULL,
    tracking_no TEXT,
    shipped_at TEXT,
    delivered_at TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, order_id)
);

CREATE TABLE IF NOT EXISTS cs_logistics (
    user_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    status TEXT NOT NULL,
    last_event TEXT NOT NULL,
    last_update_at TEXT NOT NULL,
    PRIMARY KEY (user_id, order_id)
);

CREATE TABLE IF NOT EXISTS cs_refund_requests (
    refund_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    amount REAL NOT NULL,
    status TEXT NOT NULL,
    external_refund_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cs_tickets (
    ticket_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    order_id TEXT,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    description TEXT NOT NULL,
    assigned_group TEXT,
    sla_due_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cs_tickets_user
ON cs_tickets (user_id, created_at);

CREATE TABLE IF NOT EXISTS cs_traces (
    trace_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    node TEXT NOT NULL,
    status TEXT NOT NULL,
    payload TEXT NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (trace_id, node, created_at)
);

CREATE TABLE IF NOT EXISTS cs_contexts (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    current_order_id TEXT,
    current_ticket_id TEXT,
    current_topic TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, session_id)
);
