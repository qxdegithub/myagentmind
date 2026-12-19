from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .config import settings


def database_path() -> Path:
    target = settings.resolved_data_dir / "workmind.db"
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return target


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(
        database_path(),
        timeout=10,
        isolation_level=None,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def init_database() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS persona_accounts (
                user_id TEXT PRIMARY KEY,
                initialized_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS personas (
                user_id TEXT NOT NULL,
                persona_id TEXT NOT NULL,
                name TEXT NOT NULL,
                icon TEXT NOT NULL DEFAULT '✨',
                description TEXT NOT NULL DEFAULT '',
                system_prompt TEXT NOT NULL,
                is_default INTEGER NOT NULL DEFAULT 0,
                sort_order INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, persona_id)
            );

            CREATE INDEX IF NOT EXISTS idx_personas_user_sort
            ON personas (user_id, sort_order, created_at);

            CREATE TABLE IF NOT EXISTS knowledge_documents (
                user_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                title TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'manual',
                source_uri TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'general',
                department TEXT NOT NULL DEFAULT '',
                version TEXT NOT NULL DEFAULT '1.0',
                status TEXT NOT NULL DEFAULT 'active',
                effective_from TEXT,
                effective_to TEXT,
                acl_groups TEXT NOT NULL DEFAULT '["owner"]',
                content_hash TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, document_id)
            );

            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                user_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                parent_chunk_id TEXT,
                title TEXT NOT NULL,
                section TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                embedding TEXT NOT NULL,
                metadata TEXT NOT NULL,
                PRIMARY KEY (user_id, chunk_id)
            );

            CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document
            ON knowledge_chunks (user_id, document_id);

            CREATE TABLE IF NOT EXISTS rag_traces (
                trace_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                node TEXT NOT NULL,
                input_count INTEGER NOT NULL DEFAULT 0,
                output_count INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'success',
                detail TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                PRIMARY KEY (trace_id, node, created_at)
            );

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
            """
        )
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(knowledge_documents)")
        }
        if "department" not in columns:
            connection.execute(
                "ALTER TABLE knowledge_documents ADD COLUMN department TEXT NOT NULL DEFAULT ''"
            )
    os.chmod(database_path(), 0o600)


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    connection = connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
