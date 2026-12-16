"""SQLite persistence for user accounts and saved CV versions."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Database:
    """Lightweight SQLite store for users and versioned CV documents."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cv_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    target_role TEXT NOT NULL DEFAULT '',
                    template TEXT NOT NULL DEFAULT 'ats',
                    source_text TEXT NOT NULL DEFAULT '',
                    cv_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )

    def create_user(self, email: str, name: str, password_hash: str) -> dict[str, Any]:
        """Insert a new user record and return its public fields."""
        now = _utc_now()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (email, name, password_hash, now),
            )
            return {"id": int(cursor.lastrowid), "email": email, "name": name}

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        """Fetch a user row by normalized email address."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, name, password_hash, created_at FROM users WHERE email = ?",
                (email,),
            ).fetchone()
            return dict(row) if row else None

    def save_cv_version(
        self,
        user_id: int,
        title: str,
        cv: dict[str, Any],
        target_role: str = "",
        template: str = "ats",
        source_text: str = "",
        version_id: int | None = None,
    ) -> int:
        """Create or update a saved CV version for a user and return its ID."""
        now = _utc_now()
        payload = json.dumps(cv, ensure_ascii=False)
        clean_title = title.strip() or "Untitled CV"
        with self._connect() as conn:
            if version_id is not None:
                cur = conn.execute(
                    """
                    UPDATE cv_versions
                    SET title = ?, target_role = ?, template = ?, source_text = ?, cv_json = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (clean_title, target_role, template, source_text, payload, now, version_id, user_id),
                )
                if cur.rowcount > 0:
                    return version_id
            cur = conn.execute(
                """
                INSERT INTO cv_versions (user_id, title, target_role, template, source_text, cv_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, clean_title, target_role, template, source_text, payload, now),
            )
            return int(cur.lastrowid)

    def list_cv_versions(self, user_id: int) -> list[dict[str, Any]]:
        """List saved CV versions for a user ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, target_role, template, updated_at
                FROM cv_versions
                WHERE user_id = ?
                ORDER BY updated_at DESC, id DESC
                """,
                (user_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_cv_version(self, user_id: int, version_id: int) -> dict[str, Any] | None:
        """Load one saved CV version owned by user_id."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, title, target_role, template, source_text, cv_json, updated_at
                FROM cv_versions
                WHERE id = ? AND user_id = ?
                """,
                (version_id, user_id),
            ).fetchone()
            if not row:
                return None
            record = dict(row)
            record["cv"] = json.loads(record.pop("cv_json"))
            return record

    def delete_cv_version(self, user_id: int, version_id: int) -> bool:
        """Delete a saved CV version owned by user_id."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM cv_versions WHERE id = ? AND user_id = ?",
                (version_id, user_id),
            )
            return cur.rowcount > 0
