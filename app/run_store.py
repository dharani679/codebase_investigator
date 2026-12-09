import hashlib
import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = PROJECT_DIR / "data" / "investigations.sqlite3"


class IdempotencyConflict(Exception):
    """An idempotency key was already used for a different request."""


def hash_request(github_url: str, question: str) -> str:
    canonical_request = json.dumps(
        {"github_url": github_url, "question": question},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()


class RunStore:
    def __init__(self, database_path: Path | None = None) -> None:
        configured_path = os.getenv("INVESTIGATION_DB_PATH")
        self.database_path = Path(configured_path) if configured_path else (
            database_path or DEFAULT_DATABASE
        )
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 15000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS investigation_runs (
                    run_id TEXT PRIMARY KEY,
                    github_url TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('queued', 'cloning', 'investigating', 'completed', 'failed')
                    ),
                    answer TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    idempotency_key TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    run_id TEXT NOT NULL REFERENCES investigation_runs(run_id),
                    expires_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_investigation_runs_status "
                "ON investigation_runs(status)"
            )
        logger.info("run_store_ready database=%s", self.database_path)

    def create_or_get(
        self,
        *,
        run_id: str,
        idempotency_key: str,
        request_hash: str,
        github_url: str,
        question: str,
    ) -> tuple[dict[str, Any], bool]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            expired = connection.execute(
                "DELETE FROM idempotency_keys WHERE expires_at <= "
                "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
            )
            if expired.rowcount:
                logger.info("idempotency_keys_expired count=%d", expired.rowcount)
            existing = connection.execute(
                """
                SELECT investigation_runs.*, idempotency_keys.request_hash
                FROM idempotency_keys
                JOIN investigation_runs USING (run_id)
                WHERE idempotency_keys.idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if existing["request_hash"] != request_hash:
                    connection.rollback()
                    logger.warning(
                        "idempotency_conflict run_id=%s", existing["run_id"]
                    )
                    raise IdempotencyConflict
                connection.commit()
                logger.info(
                    "idempotency_replay run_id=%s status=%s",
                    existing["run_id"],
                    existing["status"],
                )
                return dict(existing), False

            connection.execute(
                """
                INSERT INTO investigation_runs (
                    run_id, github_url, question, status
                ) VALUES (?, ?, ?, 'queued')
                """,
                (run_id, github_url, question),
            )
            connection.execute(
                """
                INSERT INTO idempotency_keys (
                    idempotency_key, request_hash, run_id, expires_at
                ) VALUES (?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+24 hours'))
                """,
                (idempotency_key, request_hash, run_id),
            )
            row = connection.execute(
                "SELECT * FROM investigation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            connection.commit()
            logger.info("run_created run_id=%s status=queued", run_id)
            return dict(row), True
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def claim_queued_run(self, run_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE investigation_runs
                SET status = 'cloning', updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE run_id = ? AND status = 'queued'
                """,
                (run_id,),
            )
            claimed = cursor.rowcount == 1
        if claimed:
            logger.info("run_status run_id=%s status=cloning", run_id)
        return claimed

    def set_status(self, run_id: str, status: str) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE investigation_runs
                SET status = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE run_id = ?
                """,
                (status, run_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Investigation run not found: {run_id}")
        logger.info("run_status run_id=%s status=%s", run_id, status)

    def complete(self, run_id: str, answer: str) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE investigation_runs
                SET status = 'completed', answer = ?, error = NULL,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE run_id = ?
                """,
                (answer, run_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Investigation run not found: {run_id}")
        logger.info("run_status run_id=%s status=completed", run_id)

    def fail(self, run_id: str, error: str) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE investigation_runs
                SET status = 'failed', error = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE run_id = ?
                """,
                (error, run_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Investigation run not found: {run_id}")
        logger.error("run_status run_id=%s status=failed error=%s", run_id, error)

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM investigation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def queued_run_ids(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT run_id FROM investigation_runs WHERE status = 'queued'"
            ).fetchall()
        return [row["run_id"] for row in rows]


run_store = RunStore()
