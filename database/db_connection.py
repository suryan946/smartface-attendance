"""
Database connection layer.

Provides a single `get_connection()` factory and a `Database` helper class
that wraps common operations (query, execute, init schema). Supports both
SQLite (default, zero-config) and MySQL (via config.USE_MYSQL).

Both drivers use parameterised SQL everywhere, so user input is never
interpolated into a query string (SQL-injection safe by construction).
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import config


def _connect_sqlite() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _connect_mysql():
    import mysql.connector  # imported lazily: optional dependency

    cfg = config.MYSQL
    return mysql.connector.connect(
        host=cfg["host"], port=cfg["port"], user=cfg["user"],
        password=cfg["password"], database=cfg["database"], autocommit=False,
    )


def get_connection():
    """Return a new DB connection (SQLite or MySQL per config)."""
    return _connect_mysql() if config.USE_MYSQL else _connect_sqlite()


@contextmanager
def db_session(commit: bool = True):
    """
    Context manager that yields a connection and commits/rolls back.

    Usage:
        with db_session() as conn:
            conn.execute("INSERT ...", (params,))
    """
    conn = get_connection()
    try:
        yield conn
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create every table in database/schema.sql (idempotent)."""
    schema = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    with db_session() as conn:
        if config.USE_MYSQL:
            # MySQL cannot parse AUTOINCREMENT / IF NOT EXISTS indexes verbatim
            # for sqlite syntax; strip sqlite-specific bits.
            for stmt in schema.split(";"):
                s = stmt.strip()
                if not s:
                    continue
                s = s.replace("AUTOINCREMENT", "AUTO_INCREMENT")
                # MySQL 8 supports IF NOT EXISTS for tables and indexes
                conn.cursor().execute(s)
        else:
            conn.executescript(schema)


class Database:
    """Thin convenience wrapper used by the modules and the Streamlit app."""

    @staticmethod
    def query(sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with db_session(commit=False) as conn:
            cur = conn.execute(sql, tuple(params))
            return [dict(r) for r in cur.fetchall()]

    @staticmethod
    def query_one(sql: str, params: Iterable[Any] = ()) -> dict | None:
        rows = Database.query(sql, params)
        return rows[0] if rows else None

    @staticmethod
    def execute(sql: str, params: Iterable[Any] = ()) -> int:
        """Run a write statement, return lastrowid."""
        with db_session() as conn:
            cur = conn.execute(sql, tuple(params))
            return cur.lastrowid

    @staticmethod
    def execute_many(sql: str, seq: Iterable[Iterable[Any]]) -> None:
        with db_session() as conn:
            conn.executemany(sql, [tuple(p) for p in seq])


if __name__ == "__main__":
    init_db()
    print(f"Database initialised at {config.DB_PATH}")
