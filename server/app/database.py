from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .config import settings


def database_path() -> Path:
    target = settings.resolved_database_path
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
            CREATE TABLE IF NOT EXISTS app_users (
                user_id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                password_iterations INTEGER NOT NULL,
                model_config TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_app_users_email
            ON app_users (email);

            CREATE TABLE IF NOT EXISTS auth_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_auth_tokens_user
            ON auth_tokens (user_id);

            CREATE TABLE IF NOT EXISTS model_usage_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                feature TEXT NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0,
                cost_cny REAL NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                from_cache INTEGER NOT NULL DEFAULT 0,
                trace_id TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_model_usage_user_created
            ON model_usage_calls (user_id, created_at DESC, id DESC);

            CREATE INDEX IF NOT EXISTS idx_model_usage_trace
            ON model_usage_calls (user_id, trace_id);

            CREATE TABLE IF NOT EXISTS user_budgets (
                user_id TEXT PRIMARY KEY,
                daily_budget REAL NOT NULL DEFAULT 50,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS legacy_chat_sessions (
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                history TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, session_id)
            );

            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                profile TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS response_cache (
                cache_key TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                tokens INTEGER NOT NULL DEFAULT 0,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_response_cache_user_created
            ON response_cache (user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS storage_migrations (
                name TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL
            );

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
                embedding_profile TEXT NOT NULL DEFAULT 'local:hash-md5-128-v1',
                embedding_model TEXT NOT NULL DEFAULT 'local-hash-128',
                embedding_dimension INTEGER NOT NULL DEFAULT 128,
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

            CREATE TABLE IF NOT EXISTS qx_trace_runs (
                trace_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                query TEXT NOT NULL DEFAULT '',
                trace_type TEXT NOT NULL DEFAULT 'chat',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_qx_trace_runs_user_created
            ON qx_trace_runs (user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS qx_trace_events (
                trace_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                category TEXT NOT NULL,
                stage TEXT NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL,
                event_json TEXT NOT NULL,
                PRIMARY KEY (trace_id, step)
            );

            CREATE INDEX IF NOT EXISTS idx_qx_trace_events_trace
            ON qx_trace_events (trace_id, step);

            CREATE TABLE IF NOT EXISTS qx_chat_sessions (
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, session_id)
            );

            CREATE INDEX IF NOT EXISTS idx_qx_chat_sessions_user_updated
            ON qx_chat_sessions (user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS qx_chat_messages (
                id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                trace_id TEXT,
                agent_result TEXT NOT NULL DEFAULT '{}',
                agent_steps TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, id)
            );

            CREATE INDEX IF NOT EXISTS idx_qx_chat_messages_session
            ON qx_chat_messages (user_id, session_id, created_at);

            CREATE TABLE IF NOT EXISTS taobao_goods (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                price REAL NOT NULL DEFAULT 0,
                shop_name TEXT NOT NULL DEFAULT '',
                sales INTEGER NOT NULL DEFAULT 0,
                score REAL NOT NULL DEFAULT 0,
                url TEXT NOT NULL,
                keyword TEXT NOT NULL DEFAULT '',
                fetched_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_taobao_goods_user_url
            ON taobao_goods (user_id, url);

            CREATE INDEX IF NOT EXISTS idx_taobao_goods_user_fetched
            ON taobao_goods (user_id, fetched_at);

            CREATE TABLE IF NOT EXISTS pdd_goods (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                price REAL NOT NULL DEFAULT 0,
                shop_name TEXT NOT NULL DEFAULT '',
                sales INTEGER NOT NULL DEFAULT 0,
                score REAL NOT NULL DEFAULT 0,
                url TEXT NOT NULL,
                keyword TEXT NOT NULL DEFAULT '',
                fetched_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_pdd_goods_user_url
            ON pdd_goods (user_id, url);

            CREATE INDEX IF NOT EXISTS idx_pdd_goods_user_fetched
            ON pdd_goods (user_id, fetched_at);

            CREATE TABLE IF NOT EXISTS jd_goods (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                price REAL NOT NULL DEFAULT 0,
                shop_name TEXT NOT NULL DEFAULT '',
                sales INTEGER NOT NULL DEFAULT 0,
                score REAL NOT NULL DEFAULT 0,
                url TEXT NOT NULL,
                keyword TEXT NOT NULL DEFAULT '',
                fetched_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_jd_goods_user_url
            ON jd_goods (user_id, url);

            CREATE INDEX IF NOT EXISTS idx_jd_goods_user_fetched
            ON jd_goods (user_id, fetched_at);

            CREATE TABLE IF NOT EXISTS goods_price_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                platform TEXT NOT NULL,
                url TEXT NOT NULL,
                name TEXT NOT NULL DEFAULT '',
                old_price REAL NOT NULL,
                new_price REAL NOT NULL,
                fetched_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_goods_price_history_lookup
            ON goods_price_history (user_id, platform, url, id);

            CREATE TABLE IF NOT EXISTS trace_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                level TEXT NOT NULL DEFAULT 'info',
                message TEXT NOT NULL DEFAULT '',
                detail TEXT NOT NULL DEFAULT '{}',
                duration_ms INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_trace_log_trace
            ON trace_log (trace_id, id);

            CREATE INDEX IF NOT EXISTS idx_trace_log_user_created
            ON trace_log (user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS agent_context (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                session_key TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'compare',
                query TEXT NOT NULL DEFAULT '',
                payload TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                UNIQUE (user_id, session_key)
            );

            CREATE TABLE IF NOT EXISTS goods_audit_task (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                op_user_id TEXT NOT NULL,
                trace_id TEXT NOT NULL DEFAULT '',
                action TEXT NOT NULL,
                platform TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                op_json TEXT NOT NULL,
                preview_sql TEXT NOT NULL,
                params_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                auditor_id TEXT,
                reject_reason TEXT NOT NULL DEFAULT '',
                result_rows INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                decided_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_goods_audit_task_status
            ON goods_audit_task (status, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_goods_audit_task_user
            ON goods_audit_task (op_user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS op_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                action TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                sql_text TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'ok',
                detail TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_op_log_user_created
            ON op_log (user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS price_chat_sessions (
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, session_id)
            );

            CREATE INDEX IF NOT EXISTS idx_price_chat_sessions_user_updated
            ON price_chat_sessions (user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS price_chat_messages (
                id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                response_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, id)
            );

            CREATE INDEX IF NOT EXISTS idx_price_chat_messages_session
            ON price_chat_messages (user_id, session_id, created_at);

            CREATE TABLE IF NOT EXISTS user_prompt_library (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                prompt_name TEXT NOT NULL,
                related_fields TEXT NOT NULL DEFAULT '[]',
                remark TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'manual',
                prompt_content TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_deleted INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_prompt_library_user
            ON user_prompt_library (user_id, is_deleted, updated_at DESC);

            CREATE TABLE IF NOT EXISTS file_extract_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                step_name TEXT NOT NULL,
                step_desc TEXT NOT NULL DEFAULT '',
                input_payload TEXT NOT NULL DEFAULT '{}',
                output_payload TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'success',
                error_msg TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_file_log_trace
            ON file_extract_log (trace_id, user_id, created_at, id);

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
        chunk_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(knowledge_chunks)")
        }
        if "embedding_profile" not in chunk_columns:
            connection.execute(
                "ALTER TABLE knowledge_chunks ADD COLUMN embedding_profile "
                "TEXT NOT NULL DEFAULT 'local:hash-md5-128-v1'"
            )
        if "embedding_model" not in chunk_columns:
            connection.execute(
                "ALTER TABLE knowledge_chunks ADD COLUMN embedding_model "
                "TEXT NOT NULL DEFAULT 'local-hash-128'"
            )
        if "embedding_dimension" not in chunk_columns:
            connection.execute(
                "ALTER TABLE knowledge_chunks ADD COLUMN embedding_dimension "
                "INTEGER NOT NULL DEFAULT 128"
            )
        audit_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(goods_audit_task)")
        }
        if "trace_id" not in audit_columns:
            connection.execute(
                "ALTER TABLE goods_audit_task ADD COLUMN trace_id "
                "TEXT NOT NULL DEFAULT ''"
            )
        prompt_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(user_prompt_library)")
        }
        if "prompt_content" not in prompt_columns:
            connection.execute(
                "ALTER TABLE user_prompt_library ADD COLUMN prompt_content "
                "TEXT NOT NULL DEFAULT ''"
            )
        old_file_log = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'contract_extract_log'"
        ).fetchone()
        if old_file_log:
            connection.execute(
                """
                INSERT OR IGNORE INTO file_extract_log (
                    id, trace_id, user_id, step_name, step_desc,
                    input_payload, output_payload, status, error_msg, created_at
                )
                SELECT
                    id, trace_id, user_id, step_name, step_desc,
                    input_payload, output_payload, status, error_msg, created_at
                FROM contract_extract_log
                """
            )
            connection.execute("DROP TABLE contract_extract_log")
    _migrate_legacy_storage()
    os.chmod(database_path(), 0o600)


def _legacy_json(name: str) -> dict:
    path = settings.resolved_data_dir / name
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"旧数据文件迁移失败：{path}") from exc
    return value if isinstance(value, dict) else {}


def _migration_applied(connection: sqlite3.Connection, name: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM storage_migrations WHERE name = ?",
            (name,),
        ).fetchone()
        is not None
    )


def _mark_migration(connection: sqlite3.Connection, name: str) -> None:
    connection.execute(
        "INSERT OR IGNORE INTO storage_migrations (name, applied_at) VALUES (?, ?)",
        (name, datetime.now(timezone.utc).isoformat()),
    )


def _migrate_users(connection: sqlite3.Connection) -> None:
    for user_id, user in _legacy_json("users.json").items():
        if not isinstance(user, dict):
            continue
        password = user.get("password") if isinstance(user.get("password"), dict) else {}
        connection.execute(
            """
            INSERT OR IGNORE INTO app_users (
                user_id, email, name, password_salt, password_hash,
                password_iterations, model_config, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(user.get("id") or user_id),
                str(user.get("email") or "").strip().lower(),
                str(user.get("name") or "用户"),
                str(password.get("salt") or ""),
                str(password.get("hash") or ""),
                int(password.get("iterations") or 390_000),
                json.dumps(user.get("modelConfig") or {}, ensure_ascii=False),
                str(user.get("createdAt") or datetime.now(timezone.utc).isoformat()),
                str(user.get("updatedAt") or datetime.now(timezone.utc).isoformat()),
            ),
        )


def _migrate_auth_tokens(connection: sqlite3.Connection) -> None:
    payload = _legacy_json("auth_tokens.json")
    for token_hash, item in (payload.get("tokens") or {}).items():
        if not isinstance(item, dict) or not item.get("userId"):
            continue
        connection.execute(
            """
            INSERT OR IGNORE INTO auth_tokens (
                token_hash, user_id, created_at, expires_at
            ) VALUES (?, ?, ?, ?)
            """,
            (
                token_hash,
                str(item["userId"]),
                float(item.get("createdAt") or 0),
                float(item.get("expiresAt") or 0),
            ),
        )


def _migrate_monitor(connection: sqlite3.Connection) -> None:
    payload = _legacy_json("monitor.json")
    for user_id, record in (payload.get("users") or {}).items():
        if not isinstance(record, dict):
            continue
        connection.execute(
            """
            INSERT OR IGNORE INTO user_budgets (
                user_id, daily_budget, updated_at
            ) VALUES (?, ?, ?)
            """,
            (
                str(user_id),
                float(record.get("dailyBudget", 50)),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        for call in record.get("calls") or []:
            if not isinstance(call, dict) or not call.get("time"):
                continue
            connection.execute(
                """
                INSERT INTO model_usage_calls (
                    user_id, feature, input_tokens, output_tokens,
                    cost_usd, cost_cny, latency_ms, from_cache,
                    trace_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(user_id),
                    str(call.get("feature") or "chat"),
                    int(call.get("inputT") or 0),
                    int(call.get("outputT") or 0),
                    float(call.get("costUSD") or 0),
                    float(call.get("costCNY") or 0),
                    int(call.get("latencyMs") or 0),
                    int(bool(call.get("fromCache"))),
                    str(call["traceId"]) if call.get("traceId") else None,
                    str(call["time"]),
                ),
            )


def _migrate_chat_sessions(connection: sqlite3.Connection) -> None:
    payload = _legacy_json("sessions.json")
    now = datetime.now(timezone.utc).isoformat()
    for user_id, sessions in payload.items():
        if not isinstance(sessions, dict):
            continue
        for session_id, history in sessions.items():
            connection.execute(
                """
                INSERT OR IGNORE INTO legacy_chat_sessions (
                    user_id, session_id, history, updated_at
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    str(user_id),
                    str(session_id),
                    json.dumps(history or [], ensure_ascii=False),
                    now,
                ),
            )


def _migrate_profiles(connection: sqlite3.Connection) -> None:
    payload = _legacy_json("profiles.json")
    now = datetime.now(timezone.utc).isoformat()
    for user_id, profile in payload.items():
        if not isinstance(profile, dict):
            continue
        connection.execute(
            """
            INSERT OR IGNORE INTO user_profiles (
                user_id, profile, updated_at
            ) VALUES (?, ?, ?)
            """,
            (str(user_id), json.dumps(profile, ensure_ascii=False), now),
        )


def _migrate_cache(connection: sqlite3.Connection) -> None:
    payload = _legacy_json("cache.json")
    for cache_key, entry in (payload.get("entries") or {}).items():
        if not isinstance(entry, dict) or not entry.get("userId"):
            continue
        connection.execute(
            """
            INSERT OR IGNORE INTO response_cache (
                cache_key, user_id, content, tokens, metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(cache_key),
                str(entry["userId"]),
                str(entry.get("content") or ""),
                int(entry.get("tokens") or 0),
                json.dumps(entry.get("metadata") or {}, ensure_ascii=False),
                float(entry.get("ts") or 0),
            ),
        )


def _migrate_personas(connection: sqlite3.Connection) -> None:
    payload = _legacy_json("personas.json")
    now = datetime.now(timezone.utc).isoformat()
    for user_id, personas in payload.items():
        if not isinstance(personas, dict):
            continue
        for persona_id, item in personas.items():
            if not isinstance(item, dict) or persona_id in {"general", "tech"}:
                continue
            connection.execute(
                """
                INSERT OR IGNORE INTO personas (
                    user_id, persona_id, name, icon, description,
                    system_prompt, is_default, sort_order, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    str(user_id),
                    str(persona_id),
                    str(item.get("label") or "自定义人设")[:20],
                    str(item.get("icon") or "✨")[:8],
                    str(item.get("desc") or "")[:80],
                    str(item.get("prompt") or "")[:4000],
                    int(item.get("sortOrder") or 2),
                    now,
                    now,
                ),
            )


def _migrate_prompt_files(connection: sqlite3.Connection) -> None:
    root = settings.resolved_data_dir / "prompt-library"
    if not root.exists():
        return
    for user_dir in root.iterdir():
        if not user_dir.is_dir():
            continue
        for path in user_dir.glob("prompt-*.txt"):
            try:
                prompt_id = int(path.stem.removeprefix("prompt-"))
                content = path.read_text(encoding="utf-8").strip()
            except (ValueError, OSError):
                continue
            if not content:
                continue
            connection.execute(
                """
                UPDATE user_prompt_library
                SET prompt_content = ?
                WHERE id = ? AND user_id = ? AND prompt_content = ''
                """,
                (content, prompt_id, user_dir.name),
            )


def _migrate_legacy_storage() -> None:
    migrations = (
        ("legacy_users_json", _migrate_users),
        ("legacy_auth_tokens_json", _migrate_auth_tokens),
        ("legacy_monitor_json", _migrate_monitor),
        ("legacy_sessions_json", _migrate_chat_sessions),
        ("legacy_profiles_json", _migrate_profiles),
        ("legacy_cache_json", _migrate_cache),
        ("legacy_personas_json", _migrate_personas),
        ("legacy_prompt_files", _migrate_prompt_files),
    )
    with connect() as connection:
        for name, migrate in migrations:
            if _migration_applied(connection, name):
                continue
            connection.execute("BEGIN IMMEDIATE")
            try:
                if not _migration_applied(connection, name):
                    migrate(connection)
                    _mark_migration(connection, name)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise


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
