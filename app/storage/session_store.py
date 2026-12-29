import os
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from app.schemas.session import RepositoryStatus, SessionResponse, SessionStatus
from app.sensitive_data import redact_sensitive_text


BASE_DIR = Path(__file__).resolve().parents[2]
DATABASE_PATH = BASE_DIR / "data" / "sessions.db"
SCHEMA_VERSION = 5
CONVERSATION_TURN_LEASE_DURATION = timedelta(minutes=5)
REPOSITORY_CLONE_LEASE_DURATION = timedelta(minutes=5)
CONVERSATION_HISTORY_TURN_LIMIT = int(
    os.getenv("CONVERSATION_HISTORY_TURN_LIMIT", "10")
)
CONVERSATION_RAW_HISTORY_TURN_LIMIT = 4
SQLITE_BUSY_TIMEOUT_MS = 10_000
SESSION_INACTIVITY_TIMEOUT_SECONDS = int(
    os.getenv("SESSION_INACTIVITY_TIMEOUT_SECONDS", str(24 * 60 * 60))
)
if SESSION_INACTIVITY_TIMEOUT_SECONDS <= 0:
    raise ValueError("SESSION_INACTIVITY_TIMEOUT_SECONDS must be positive.")
EXPIRED_SESSION_RETENTION_DAYS = int(
    os.getenv("EXPIRED_SESSION_RETENTION_DAYS", "30")
)
if EXPIRED_SESSION_RETENTION_DAYS <= 0:
    raise ValueError("EXPIRED_SESSION_RETENTION_DAYS must be positive.")


@dataclass(frozen=True)
class ConversationTurnDispatchClaim:
    """Outcome of the atomic, one-use conversation-turn dispatch claim."""

    execution_owner_token: UUID | None = None
    rejection_reason: str | None = None
    caller_owns_turn: bool = False


def _connect() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=SQLITE_BUSY_TIMEOUT_MS / 1000,
    )
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}")
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _enable_wal_mode(connection: sqlite3.Connection) -> None:
    """Enable WAL before any migration transaction, tolerating a concurrent initializer."""
    if connection.in_transaction:
        raise RuntimeError("SQLite journal mode must be configured outside a transaction.")
    retry_deadline = time.monotonic() + SQLITE_BUSY_TIMEOUT_MS / 1000
    while True:
        try:
            row = connection.execute("PRAGMA journal_mode = WAL").fetchone()
        except sqlite3.OperationalError as error:
            error_code = getattr(error, "sqlite_errorcode", None)
            lock_error = error_code in {
                getattr(sqlite3, "SQLITE_BUSY", -1),
                getattr(sqlite3, "SQLITE_LOCKED", -2),
            } or "locked" in str(error).lower() or "busy" in str(error).lower()
            if not lock_error:
                raise
            try:
                current = connection.execute("PRAGMA journal_mode").fetchone()
            except sqlite3.OperationalError:
                current = None
            if current is not None and str(current[0]).lower() == "wal":
                return
            if time.monotonic() >= retry_deadline:
                raise
            time.sleep(0.01)
            continue
        if row is not None and str(row[0]).lower() == "wal":
            return
        current = connection.execute("PRAGMA journal_mode").fetchone()
        if current is not None and str(current[0]).lower() == "wal":
            return
        raise RuntimeError("SQLite could not enable WAL journal mode safely.")


def _initialize_database(connection: sqlite3.Connection) -> None:
    # journal_mode is persistent database state and cannot be changed from an
    # active transaction. Configure it before the existing migration logic.
    _enable_wal_mode(connection)
    current_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if current_version > SCHEMA_VERSION:
        raise RuntimeError(
            f"Database schema version {current_version} is newer than supported "
            f"version {SCHEMA_VERSION}."
        )
    if current_version == SCHEMA_VERSION:
        return

    connection.execute("BEGIN IMMEDIATE")
    try:
        # Another worker may have completed the migration while this connection
        # waited for SQLite's write lock.
        current_version = connection.execute("PRAGMA user_version").fetchone()[0]
        if current_version > SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema version {current_version} is newer than supported "
                f"version {SCHEMA_VERSION}."
            )
        if current_version == SCHEMA_VERSION:
            connection.commit()
            return

        if current_version < 1:
            _create_sessions_table(connection)
            _migrate_session_columns(connection)
            _create_conversation_turns_table(connection)
            _migrate_conversation_messages_table(connection)
            _create_turn_required_triggers(connection)
            connection.execute("PRAGMA user_version = 1")
            current_version = 1

        if current_version < 2:
            _create_conversation_summaries_table(connection)
            connection.execute("PRAGMA user_version = 2")
            current_version = 2

        if current_version < 3:
            _migrate_session_activity_column(connection)
            connection.execute("PRAGMA user_version = 3")
            current_version = 3

        if current_version < 4:
            _migrate_session_expired_at_column(connection)
            connection.execute("PRAGMA user_version = 4")
            current_version = 4

        if current_version < 5:
            _migrate_repository_clone_ownership_columns(connection)
            connection.execute("PRAGMA user_version = 5")
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def _create_sessions_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            github_url TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'ENDED', 'EXPIRED')),
            created_at TEXT NOT NULL,
            repository_status TEXT NOT NULL DEFAULT 'PENDING'
                CHECK (repository_status IN ('PENDING', 'CLONING', 'READY', 'FAILED')),
            local_repository_path TEXT NOT NULL DEFAULT ''
        )
        """
    )


def _migrate_session_columns(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "repository_status" not in columns:
        connection.execute(
            """
            ALTER TABLE sessions ADD COLUMN repository_status TEXT NOT NULL
                DEFAULT 'PENDING'
                CHECK (repository_status IN ('PENDING', 'CLONING', 'READY', 'FAILED'))
            """
        )
    if "local_repository_path" not in columns:
        connection.execute(
            "ALTER TABLE sessions ADD COLUMN local_repository_path TEXT NOT NULL DEFAULT ''"
        )


def _create_conversation_turns_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_turns (
            turn_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL
                REFERENCES sessions(session_id) ON DELETE CASCADE,
            turn_sequence INTEGER NOT NULL CHECK (turn_sequence > 0),
            status TEXT NOT NULL
                CHECK (status IN ('PENDING', 'COMPLETED', 'FAILED', 'TIMED_OUT')),
            lease_owner_token TEXT,
            lease_expires_at TEXT,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            UNIQUE (session_id, turn_sequence),
            UNIQUE (session_id, turn_id)
        )
        """
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS one_pending_turn_per_session
        ON conversation_turns(session_id)
        WHERE status = 'PENDING'
        """
    )


def _conversation_messages_schema(table_name: str) -> str:
    if table_name not in {"conversation_messages", "conversation_messages_new"}:
        raise ValueError("Unexpected conversation message table name.")
    return f"""
        CREATE TABLE {table_name} (
            message_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL
                REFERENCES sessions(session_id) ON DELETE CASCADE,
            turn_id TEXT,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (turn_id, role),
            FOREIGN KEY (session_id, turn_id)
                REFERENCES conversation_turns(session_id, turn_id)
                ON DELETE CASCADE
        )
    """


def _migrate_conversation_messages_table(connection: sqlite3.Connection) -> None:
    table = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'conversation_messages'"
    ).fetchone()
    if table is None:
        connection.execute(_conversation_messages_schema("conversation_messages"))
        return

    columns = {
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(conversation_messages)"
        ).fetchall()
    }
    if "turn_id" in columns:
        turn_id_expression = """
            CASE WHEN EXISTS (
                SELECT 1 FROM conversation_turns AS turn
                WHERE turn.turn_id = conversation_messages.turn_id
                  AND turn.session_id = conversation_messages.session_id
            ) THEN conversation_messages.turn_id ELSE NULL END
        """
    else:
        # A role/timestamp sequence cannot prove which old question belongs to
        # which answer, so all pre-turn transcript rows remain unassociated.
        turn_id_expression = "NULL"

    connection.execute(
        _conversation_messages_schema("conversation_messages_new")
    )
    connection.execute(
        f"""
        INSERT INTO conversation_messages_new
            (message_id, session_id, turn_id, role, content, created_at)
        SELECT message_id, session_id, {turn_id_expression}, role, content, created_at
        FROM conversation_messages
        ORDER BY created_at ASC, rowid ASC
        """
    )
    connection.execute("DROP TABLE conversation_messages")
    connection.execute(
        "ALTER TABLE conversation_messages_new RENAME TO conversation_messages"
    )


def _create_turn_required_triggers(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TRIGGER IF NOT EXISTS conversation_messages_require_turn_on_insert
        BEFORE INSERT ON conversation_messages
        WHEN NEW.turn_id IS NULL
        BEGIN
            SELECT RAISE(ABORT, 'turn_id is required for new conversation messages');
        END
        """
    )
    connection.execute(
        """
        CREATE TRIGGER IF NOT EXISTS conversation_messages_require_turn_on_update
        BEFORE UPDATE OF session_id, turn_id ON conversation_messages
        WHEN NEW.turn_id IS NULL
        BEGIN
            SELECT RAISE(ABORT, 'turn_id is required for conversation message updates');
        END
        """
    )


def _create_conversation_summaries_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_summaries (
            session_id TEXT PRIMARY KEY
                REFERENCES sessions(session_id) ON DELETE CASCADE,
            summary_text TEXT NOT NULL,
            last_covered_turn_id TEXT NOT NULL,
            last_covered_turn_sequence INTEGER NOT NULL
                CHECK (last_covered_turn_sequence > 0),
            updated_at TEXT NOT NULL,
            FOREIGN KEY (session_id, last_covered_turn_id)
                REFERENCES conversation_turns(session_id, turn_id)
                ON DELETE CASCADE
        )
        """
    )


def _migrate_session_activity_column(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "last_activity_at" not in columns:
        connection.execute(
            "ALTER TABLE sessions ADD COLUMN last_activity_at TEXT"
        )
    connection.execute(
        "UPDATE sessions SET last_activity_at = created_at "
        "WHERE last_activity_at IS NULL OR last_activity_at = ''"
    )


def _migrate_session_expired_at_column(connection: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "expired_at" not in columns:
        connection.execute("ALTER TABLE sessions ADD COLUMN expired_at TEXT")


def _migrate_repository_clone_ownership_columns(
    connection: sqlite3.Connection,
) -> None:
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "clone_owner_token" not in columns:
        connection.execute("ALTER TABLE sessions ADD COLUMN clone_owner_token TEXT")
    if "clone_lease_expires_at" not in columns:
        connection.execute(
            "ALTER TABLE sessions ADD COLUMN clone_lease_expires_at TEXT"
        )


def save_conversation_message(
    session_id: UUID,
    role: str,
    content: str,
    turn_id: UUID | None = None,
) -> UUID:
    if role not in {"user", "assistant"}:
        raise ValueError("role must be 'user' or 'assistant'.")
    if turn_id is None:
        raise ValueError("turn_id is required for new conversation messages.")

    message_id = uuid4()
    created_at = datetime.now(timezone.utc)
    with closing(_connect()) as connection, connection:
        _initialize_database(connection)
        connection.execute(
            """
            INSERT INTO conversation_messages
                (message_id, session_id, turn_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(message_id),
                str(session_id),
                str(turn_id),
                role,
                content,
                created_at.isoformat(),
            ),
        )

    return message_id


def _lease_has_expired(lease_expires_at: str | None, now: datetime) -> bool:
    if not lease_expires_at:
        return True
    try:
        expires_at = datetime.fromisoformat(lease_expires_at)
    except ValueError:
        return True
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at <= now


def begin_conversation_turn(session_id: UUID, question: str) -> tuple[UUID, UUID]:
    """Atomically create a pending turn, its user message, and its lease."""
    now = datetime.now(timezone.utc)
    now_text = now.isoformat()
    turn_id = uuid4()
    lease_owner_token = uuid4()
    lease_expires_at = (now + CONVERSATION_TURN_LEASE_DURATION).isoformat()
    message_id = uuid4()

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            session = connection.execute(
                "SELECT status FROM sessions WHERE session_id = ?",
                (str(session_id),),
            ).fetchone()
            if session is None or session["status"] != SessionStatus.ACTIVE.value:
                raise ValueError("An active session is required to begin a turn.")

            pending_turn = connection.execute(
                """SELECT turn_id, lease_owner_token, lease_expires_at
                   FROM conversation_turns
                   WHERE session_id = ? AND status = 'PENDING'""",
                (str(session_id),),
            ).fetchone()
            if pending_turn is not None:
                if (
                    not pending_turn["lease_owner_token"]
                    or _lease_has_expired(pending_turn["lease_expires_at"], now)
                ):
                    connection.execute(
                        """UPDATE conversation_turns
                           SET status = 'TIMED_OUT', completed_at = ?,
                               lease_owner_token = NULL, lease_expires_at = NULL
                           WHERE session_id = ? AND turn_id = ? AND status = 'PENDING'""",
                        (now_text, str(session_id), pending_turn["turn_id"]),
                    )
                else:
                    raise RuntimeError("Another conversation turn is already pending.")

            next_sequence = connection.execute(
                """SELECT COALESCE(MAX(turn_sequence), 0) + 1
                   FROM conversation_turns WHERE session_id = ?""",
                (str(session_id),),
            ).fetchone()[0]
            connection.execute(
                """INSERT INTO conversation_turns
                   (turn_id, session_id, turn_sequence, status, lease_owner_token,
                    lease_expires_at, created_at)
                   VALUES (?, ?, ?, 'PENDING', ?, ?, ?)""",
                (
                    str(turn_id),
                    str(session_id),
                    next_sequence,
                    str(lease_owner_token),
                    lease_expires_at,
                    now_text,
                ),
            )
            connection.execute(
                """INSERT INTO conversation_messages
                   (message_id, session_id, turn_id, role, content, created_at)
                   VALUES (?, ?, ?, 'user', ?, ?)""",
                (
                    str(message_id),
                    str(session_id),
                    str(turn_id),
                    redact_sensitive_text(question),
                    now_text,
                ),
            )
            connection.execute(
                "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
                (now_text, str(session_id)),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    return turn_id, lease_owner_token


def complete_conversation_turn(
    session_id: UUID,
    turn_id: UUID,
    lease_owner_token: UUID,
    answer: str,
) -> None:
    """Atomically store the assistant answer and complete its owned turn."""
    message_id = uuid4()

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            # Take the completion time after obtaining the write lock so time
            # spent waiting is included in the turn lease validation.
            now = datetime.now(timezone.utc)
            now_text = now.isoformat()

            session = connection.execute(
                "SELECT status FROM sessions WHERE session_id = ?",
                (str(session_id),),
            ).fetchone()
            if session is None or session["status"] != SessionStatus.ACTIVE.value:
                raise RuntimeError("An active session is required to complete a turn.")

            turn = connection.execute(
                """SELECT lease_expires_at FROM conversation_turns
                   WHERE session_id = ? AND turn_id = ? AND lease_owner_token = ?
                     AND status = 'PENDING'""",
                (str(session_id), str(turn_id), str(lease_owner_token)),
            ).fetchone()
            if turn is None:
                raise RuntimeError("Turn is not pending or the lease owner is invalid.")
            if _lease_has_expired(turn["lease_expires_at"], now):
                raise RuntimeError("The conversation turn lease has expired.")

            connection.execute(
                """INSERT INTO conversation_messages
                   (message_id, session_id, turn_id, role, content, created_at)
                   VALUES (?, ?, ?, 'assistant', ?, ?)""",
                (
                    str(message_id),
                    str(session_id),
                    str(turn_id),
                    redact_sensitive_text(answer),
                    now_text,
                ),
            )
            updated = connection.execute(
                """UPDATE conversation_turns
                   SET status = 'COMPLETED', completed_at = ?,
                       lease_owner_token = NULL, lease_expires_at = NULL
                   WHERE session_id = ? AND turn_id = ? AND lease_owner_token = ?
                     AND status = 'PENDING'""",
                (now_text, str(session_id), str(turn_id), str(lease_owner_token)),
            )
            if updated.rowcount != 1:
                raise RuntimeError("The conversation turn could not be completed.")
            connection.execute(
                "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
                (now_text, str(session_id)),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise


def claim_conversation_turn_execution(
    session_id: UUID,
    turn_id: UUID,
    lease_owner_token: UUID,
) -> ConversationTurnDispatchClaim:
    """Atomically rotate a pending turn's owner token for one dispatch.

    The existing token is a one-use handoff credential. Rotating it inside the
    transaction makes duplicate dispatches fail without adding schema state.
    """
    execution_owner_token = uuid4()

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            now = datetime.now(timezone.utc)
            session = connection.execute(
                "SELECT status FROM sessions WHERE session_id = ?",
                (str(session_id),),
            ).fetchone()
            if session is None:
                connection.rollback()
                return ConversationTurnDispatchClaim(
                    rejection_reason="SESSION_NOT_FOUND"
                )

            turn = connection.execute(
                """SELECT status, lease_owner_token, lease_expires_at
                   FROM conversation_turns
                   WHERE session_id = ? AND turn_id = ?""",
                (str(session_id), str(turn_id)),
            ).fetchone()
            if turn is None:
                connection.rollback()
                return ConversationTurnDispatchClaim(
                    rejection_reason="TURN_NOT_FOUND"
                )

            caller_owns_token = turn["lease_owner_token"] == str(lease_owner_token)
            lease_is_valid = not _lease_has_expired(turn["lease_expires_at"], now)
            if session["status"] != SessionStatus.ACTIVE.value:
                connection.rollback()
                return ConversationTurnDispatchClaim(
                    rejection_reason="SESSION_INACTIVE",
                    caller_owns_turn=(
                        caller_owns_token
                        and turn["status"] == "PENDING"
                        and lease_is_valid
                    ),
                )
            if turn["status"] != "PENDING":
                connection.rollback()
                return ConversationTurnDispatchClaim(
                    rejection_reason="TURN_NOT_PENDING"
                )
            if not caller_owns_token:
                connection.rollback()
                return ConversationTurnDispatchClaim(
                    rejection_reason="OTHER_OWNER"
                )
            if not lease_is_valid:
                connection.rollback()
                return ConversationTurnDispatchClaim(
                    rejection_reason="LEASE_EXPIRED",
                    caller_owns_turn=False,
                )

            updated = connection.execute(
                """UPDATE conversation_turns
                   SET lease_owner_token = ?
                   WHERE session_id = ? AND turn_id = ?
                     AND lease_owner_token = ? AND status = 'PENDING'""",
                (
                    str(execution_owner_token),
                    str(session_id),
                    str(turn_id),
                    str(lease_owner_token),
                ),
            )
            if updated.rowcount != 1:
                connection.rollback()
                return ConversationTurnDispatchClaim(
                    rejection_reason="CLAIM_RACE_LOST"
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    return ConversationTurnDispatchClaim(
        execution_owner_token=execution_owner_token
    )


def fail_conversation_turn(
    session_id: UUID,
    turn_id: UUID,
    lease_owner_token: UUID,
    status: str = "FAILED",
) -> None:
    """Atomically mark an owned pending turn FAILED or TIMED_OUT."""
    if status not in {"FAILED", "TIMED_OUT"}:
        raise ValueError("status must be 'FAILED' or 'TIMED_OUT'.")

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            now_text = datetime.now(timezone.utc).isoformat()
            updated = connection.execute(
                """UPDATE conversation_turns
                   SET status = ?, completed_at = ?,
                       lease_owner_token = NULL, lease_expires_at = NULL
                   WHERE session_id = ? AND turn_id = ? AND lease_owner_token = ?
                     AND status = 'PENDING'
                     AND lease_expires_at IS NOT NULL
                     AND julianday(lease_expires_at) > julianday(?)""",
                (
                    status,
                    now_text,
                    str(session_id),
                    str(turn_id),
                    str(lease_owner_token),
                    now_text,
                ),
            )
            if updated.rowcount != 1:
                raise RuntimeError(
                    "Turn is not pending or the lease owner is invalid or expired."
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise


def recover_stale_conversation_turns(
    now: datetime | None = None,
) -> list[UUID]:
    """Mark pending turns with missing, malformed, or expired leases TIMED_OUT.

    The candidate scan and conditional updates run under a short immediate
    transaction. Each update repeats the stale-lease predicate so only turns
    that still need recovery are changed.
    """
    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            current_time = now or datetime.now(timezone.utc)
            if current_time.tzinfo is None:
                current_time = current_time.replace(tzinfo=timezone.utc)
            current_time = current_time.astimezone(timezone.utc)
            now_text = current_time.isoformat()
            stale_lease = """(
                lease_owner_token IS NULL OR trim(lease_owner_token) = ''
                OR lease_expires_at IS NULL OR trim(lease_expires_at) = ''
                OR julianday(lease_expires_at) IS NULL
                OR julianday(lease_expires_at) <= julianday(?)
            )"""
            candidates = connection.execute(
                f"""SELECT turn_id FROM conversation_turns
                    WHERE status = 'PENDING' AND {stale_lease}
                    ORDER BY turn_sequence""",
                (now_text,),
            ).fetchall()

            recovered_turn_ids: list[UUID] = []
            for candidate in candidates:
                turn_id = candidate["turn_id"]
                updated = connection.execute(
                    f"""UPDATE conversation_turns
                        SET status = 'TIMED_OUT', completed_at = ?,
                            lease_owner_token = NULL, lease_expires_at = NULL
                        WHERE turn_id = ? AND status = 'PENDING'
                          AND {stale_lease}""",
                    (now_text, turn_id, now_text),
                )
                if updated.rowcount == 1:
                    recovered_turn_ids.append(UUID(turn_id))

            connection.commit()
            return recovered_turn_ids
        except Exception:
            connection.rollback()
            raise


def get_conversation_messages(session_id: UUID) -> list[dict[str, str]]:
    with closing(_connect()) as connection, connection:
        _initialize_database(connection)
        rows = connection.execute(
            """
            SELECT message_id, session_id, role, content, created_at
            FROM conversation_messages
            WHERE session_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (str(session_id),),
        ).fetchall()

    return [
        {
            "message_id": row["message_id"],
            "session_id": row["session_id"],
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_recent_conversation_messages(
    session_id: UUID,
    turn_limit: int = CONVERSATION_HISTORY_TURN_LIMIT,
) -> list[dict[str, object]]:
    """Return recent complete user/assistant turns, oldest selected turn first."""
    if turn_limit <= 0:
        return []
    turn_limit = min(turn_limit, CONVERSATION_HISTORY_TURN_LIMIT)
    if turn_limit <= 0:
        return []

    with closing(_connect()) as connection, connection:
        _initialize_database(connection)
        rows = connection.execute(
            """WITH complete_turns AS (
                   SELECT turn.turn_id, turn.turn_sequence
                   FROM conversation_turns AS turn
                   WHERE turn.session_id = ? AND turn.status = 'COMPLETED'
                     AND EXISTS (
                         SELECT 1 FROM conversation_messages AS user_message
                         WHERE user_message.turn_id = turn.turn_id
                           AND user_message.session_id = turn.session_id
                           AND user_message.role = 'user'
                     )
                     AND EXISTS (
                         SELECT 1 FROM conversation_messages AS assistant_message
                         WHERE assistant_message.turn_id = turn.turn_id
                           AND assistant_message.session_id = turn.session_id
                           AND assistant_message.role = 'assistant'
                     )
                   ORDER BY turn.turn_sequence DESC
                   LIMIT ?
               )
               SELECT message.message_id, message.session_id, message.turn_id,
                      turn.turn_sequence, message.role, message.content,
                      message.created_at
               FROM complete_turns AS turn
               JOIN conversation_messages AS message
                 ON message.turn_id = turn.turn_id
                AND message.session_id = ?
               ORDER BY turn.turn_sequence ASC,
                        CASE message.role WHEN 'user' THEN 0 ELSE 1 END ASC,
                        message.created_at ASC, message.rowid ASC""",
            (str(session_id), turn_limit, str(session_id)),
        ).fetchall()

    return [
        {
            "message_id": row["message_id"],
            "session_id": row["session_id"],
            "turn_id": row["turn_id"],
            "turn_sequence": row["turn_sequence"],
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def get_conversation_summary(session_id: UUID) -> Optional[dict[str, str | int]]:
    """Return the active summary and its completed-turn coverage boundary."""
    with closing(_connect()) as connection, connection:
        _initialize_database(connection)
        row = connection.execute(
            """SELECT summary.session_id, summary.summary_text,
                      summary.last_covered_turn_id,
                      summary.last_covered_turn_sequence, summary.updated_at
               FROM conversation_summaries AS summary
               JOIN conversation_turns AS turn
                 ON turn.session_id = summary.session_id
                AND turn.turn_id = summary.last_covered_turn_id
                AND turn.turn_sequence = summary.last_covered_turn_sequence
                AND turn.status = 'COMPLETED'
               WHERE summary.session_id = ?
                 AND EXISTS (
                     SELECT 1 FROM conversation_messages AS user_message
                     WHERE user_message.session_id = turn.session_id
                       AND user_message.turn_id = turn.turn_id
                       AND user_message.role = 'user'
                 )
                 AND EXISTS (
                     SELECT 1 FROM conversation_messages AS assistant_message
                     WHERE assistant_message.session_id = turn.session_id
                       AND assistant_message.turn_id = turn.turn_id
                       AND assistant_message.role = 'assistant'
                 )""",
            (str(session_id),),
        ).fetchone()

    if row is None:
        return None
    return {
        "session_id": row["session_id"],
        "summary_text": row["summary_text"],
        "last_covered_turn_id": row["last_covered_turn_id"],
        "last_covered_turn_sequence": row["last_covered_turn_sequence"],
        "updated_at": row["updated_at"],
    }


def get_summary_eligible_turns(
    session_id: UUID,
    after_turn_id: UUID | None = None,
    after_turn_sequence: int = 0,
    raw_history_turn_limit: int = CONVERSATION_RAW_HISTORY_TURN_LIMIT,
) -> dict[str, object]:
    """Return complete turns after the summary boundary and before raw history.

    The query is intentionally not subject to the normal conversation-history
    retrieval cap. It returns the raw-history boundary alongside the turns so
    callers can validate summary coverage against the same database snapshot.
    """
    if raw_history_turn_limit <= 0:
        raise ValueError("raw_history_turn_limit must be positive.")
    if after_turn_sequence < 0 or (after_turn_id is None) != (after_turn_sequence == 0):
        raise ValueError("A summary boundary requires both turn ID and sequence.")

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN")
        try:
            if after_turn_id is not None:
                boundary_turn = connection.execute(
                    """SELECT turn.turn_sequence FROM conversation_turns AS turn
                       WHERE turn.session_id = ? AND turn.turn_id = ?
                         AND turn.status = 'COMPLETED'
                         AND EXISTS (
                             SELECT 1 FROM conversation_messages AS user_message
                             WHERE user_message.session_id = turn.session_id
                               AND user_message.turn_id = turn.turn_id
                               AND user_message.role = 'user'
                         )
                         AND EXISTS (
                             SELECT 1 FROM conversation_messages AS assistant_message
                             WHERE assistant_message.session_id = turn.session_id
                               AND assistant_message.turn_id = turn.turn_id
                               AND assistant_message.role = 'assistant'
                         )""",
                    (str(session_id), str(after_turn_id)),
                ).fetchone()
                if (
                    boundary_turn is None
                    or boundary_turn["turn_sequence"] != after_turn_sequence
                ):
                    raise ValueError(
                        "The summary boundary must identify a completed turn in this session."
                    )

            complete_turns = """SELECT turn.turn_id, turn.turn_sequence
                FROM conversation_turns AS turn
                WHERE turn.session_id = ? AND turn.status = 'COMPLETED'
                  AND EXISTS (
                      SELECT 1 FROM conversation_messages AS user_message
                      WHERE user_message.session_id = turn.session_id
                        AND user_message.turn_id = turn.turn_id
                        AND user_message.role = 'user'
                  )
                  AND EXISTS (
                      SELECT 1 FROM conversation_messages AS assistant_message
                      WHERE assistant_message.session_id = turn.session_id
                        AND assistant_message.turn_id = turn.turn_id
                        AND assistant_message.role = 'assistant'
                  )"""
            raw_boundary = connection.execute(
                f"""WITH complete_turns AS ({complete_turns})
                    SELECT turn_id, turn_sequence FROM complete_turns
                    ORDER BY turn_sequence ASC
                    LIMIT 1 OFFSET MAX(0, (SELECT COUNT(*) FROM complete_turns) - ?)""",
                (str(session_id), raw_history_turn_limit),
            ).fetchone()

            eligible_rows = []
            if raw_boundary is not None:
                eligible_rows = connection.execute(
                    f"""WITH complete_turns AS ({complete_turns})
                        SELECT turn.turn_id, turn.turn_sequence,
                               user_message.content AS user_question,
                               assistant_message.content AS assistant_answer
                        FROM complete_turns AS turn
                        JOIN conversation_messages AS user_message
                          ON user_message.session_id = ?
                         AND user_message.turn_id = turn.turn_id
                         AND user_message.role = 'user'
                        JOIN conversation_messages AS assistant_message
                          ON assistant_message.session_id = ?
                         AND assistant_message.turn_id = turn.turn_id
                         AND assistant_message.role = 'assistant'
                        WHERE turn.turn_sequence > ?
                          AND turn.turn_sequence < ?
                        ORDER BY turn.turn_sequence ASC""",
                    (
                        str(session_id),
                        str(session_id),
                        str(session_id),
                        after_turn_sequence,
                        raw_boundary["turn_sequence"],
                    ),
                ).fetchall()

            connection.commit()
        except Exception:
            connection.rollback()
            raise

    return {
        "turns": [
            {
                "turn_id": row["turn_id"],
                "turn_sequence": row["turn_sequence"],
                "user_question": row["user_question"],
                "assistant_answer": row["assistant_answer"],
            }
            for row in eligible_rows
        ],
        "raw_history_start_turn_id": (
            raw_boundary["turn_id"] if raw_boundary is not None else None
        ),
        "raw_history_start_sequence": (
            raw_boundary["turn_sequence"] if raw_boundary is not None else None
        ),
    }


def save_conversation_summary(
    session_id: UUID,
    summary_text: str,
    last_covered_turn_id: UUID,
    last_covered_turn_sequence: int,
) -> bool:
    """Save a summary through a completed turn, rejecting stale replacements.

    Returns False when an active summary already covers a later turn.
    """
    if last_covered_turn_sequence <= 0:
        raise ValueError("last_covered_turn_sequence must be positive.")

    now_text = datetime.now(timezone.utc).isoformat()
    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            covered_turn = connection.execute(
                """SELECT turn_sequence FROM conversation_turns
                   WHERE session_id = ? AND turn_id = ? AND status = 'COMPLETED'""",
                (str(session_id), str(last_covered_turn_id)),
            ).fetchone()
            if (
                covered_turn is None
                or covered_turn["turn_sequence"] != last_covered_turn_sequence
            ):
                raise ValueError(
                    "The summary coverage turn must be completed and match its sequence."
                )

            result = connection.execute(
                """INSERT INTO conversation_summaries
                       (session_id, summary_text, last_covered_turn_id,
                        last_covered_turn_sequence, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                       summary_text = excluded.summary_text,
                       last_covered_turn_id = excluded.last_covered_turn_id,
                       last_covered_turn_sequence = excluded.last_covered_turn_sequence,
                       updated_at = excluded.updated_at
                   WHERE excluded.last_covered_turn_sequence >
                         conversation_summaries.last_covered_turn_sequence""",
                (
                    str(session_id),
                    redact_sensitive_text(summary_text),
                    str(last_covered_turn_id),
                    last_covered_turn_sequence,
                    now_text,
                ),
            )
            connection.commit()
            return result.rowcount == 1
        except Exception:
            connection.rollback()
            raise


def create_session(github_url: str) -> SessionResponse:
    session_id = uuid4()
    created_at = datetime.now(timezone.utc)
    with closing(_connect()) as connection, connection:
        _initialize_database(connection)
        connection.execute(
            """
            INSERT INTO sessions
                (session_id, github_url, status, created_at, last_activity_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(session_id),
                github_url,
                SessionStatus.ACTIVE.value,
                created_at.isoformat(),
                created_at.isoformat(),
            ),
        )

    return SessionResponse(
        session_id=session_id,
        github_url=github_url,
        status=SessionStatus.ACTIVE,
        repository_status=RepositoryStatus.PENDING,
        local_repository_path="",
        created_at=created_at,
    )


def update_repository_status(
    session_id: UUID,
    repository_status: RepositoryStatus,
    local_repository_path: str = "",
    owner_token: UUID | None = None,
) -> bool:
    """Finish an owned clone attempt while its owning session is active.

    The owner and lease checks share the immediate transaction with the status
    update, so stale attempts cannot finish or attach a path after expiry.
    """
    if repository_status not in {RepositoryStatus.READY, RepositoryStatus.FAILED}:
        return False
    if owner_token is None:
        return False

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            now_text = datetime.now(timezone.utc).isoformat()
            result = connection.execute(
                """
            UPDATE sessions
            SET repository_status = ?, local_repository_path = ?,
                clone_owner_token = NULL, clone_lease_expires_at = NULL
            WHERE session_id = ?
              AND status = ?
              AND repository_status = ?
              AND clone_owner_token = ?
              AND clone_lease_expires_at IS NOT NULL
              AND julianday(clone_lease_expires_at) > julianday(?)
            """,
                (
                    repository_status.value,
                    local_repository_path,
                    str(session_id),
                    SessionStatus.ACTIVE.value,
                    RepositoryStatus.CLONING.value,
                    str(owner_token),
                    now_text,
                ),
            )
            connection.commit()
            return result.rowcount == 1
        except Exception:
            connection.rollback()
            raise


def claim_repository_clone(session_id: UUID) -> UUID | None:
    """Atomically claim a pending clone and return its owner token."""
    owner_token = uuid4()
    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            now = datetime.now(timezone.utc)
            lease_expires_at = (now + REPOSITORY_CLONE_LEASE_DURATION).isoformat()
            result = connection.execute(
                """UPDATE sessions
                   SET repository_status = ?, clone_owner_token = ?,
                       clone_lease_expires_at = ?
                   WHERE session_id = ?
                     AND status = ?
                     AND repository_status = ?""",
                (
                    RepositoryStatus.CLONING.value,
                    str(owner_token),
                    lease_expires_at,
                    str(session_id),
                    SessionStatus.ACTIVE.value,
                    RepositoryStatus.PENDING.value,
                ),
            )
            connection.commit()
            return owner_token if result.rowcount == 1 else None
        except Exception:
            connection.rollback()
            raise


def claim_failed_repository_clone(session_id: UUID) -> UUID | None:
    """Atomically claim an ACTIVE FAILED clone for a retry attempt."""
    owner_token = uuid4()
    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            now = datetime.now(timezone.utc)
            lease_expires_at = (now + REPOSITORY_CLONE_LEASE_DURATION).isoformat()
            result = connection.execute(
                """UPDATE sessions
                   SET repository_status = ?, local_repository_path = '',
                       clone_owner_token = ?, clone_lease_expires_at = ?
                   WHERE session_id = ?
                     AND status = ?
                     AND repository_status = ?""",
                (
                    RepositoryStatus.CLONING.value,
                    str(owner_token),
                    lease_expires_at,
                    str(session_id),
                    SessionStatus.ACTIVE.value,
                    RepositoryStatus.FAILED.value,
                ),
            )
            connection.commit()
            return owner_token if result.rowcount == 1 else None
        except Exception:
            connection.rollback()
            raise


def renew_repository_clone_lease(session_id: UUID, owner_token: UUID) -> bool:
    """Extend an active, unexpired clone lease owned by ``owner_token``."""
    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            now = datetime.now(timezone.utc)
            now_text = now.isoformat()
            lease_expires_at = (now + REPOSITORY_CLONE_LEASE_DURATION).isoformat()
            result = connection.execute(
                """UPDATE sessions
                   SET clone_lease_expires_at = ?
                   WHERE session_id = ?
                     AND status = ?
                     AND repository_status = ?
                     AND clone_owner_token = ?
                     AND clone_lease_expires_at IS NOT NULL
                     AND julianday(clone_lease_expires_at) > julianday(?)""",
                (
                    lease_expires_at,
                    str(session_id),
                    SessionStatus.ACTIVE.value,
                    RepositoryStatus.CLONING.value,
                    str(owner_token),
                    now_text,
                ),
            )
            connection.commit()
            return result.rowcount == 1
        except Exception:
            connection.rollback()
            raise


def recover_interrupted_repository_clones() -> list[tuple[UUID, str, UUID]]:
    """Atomically claim active sessions whose clone attempt was interrupted.

    Each returned attempt is already in CLONING with a new owner token and
    lease, so concurrent workers cannot schedule the same recovery attempt.
    """
    interrupted_clone_predicate = """(
        repository_status = ?
        OR (
            repository_status = ?
            AND (
                clone_owner_token IS NULL OR clone_owner_token = ''
                OR clone_lease_expires_at IS NULL OR clone_lease_expires_at = ''
                OR julianday(clone_lease_expires_at) IS NULL
                OR julianday(clone_lease_expires_at) <= julianday(?)
            )
        )
    )"""

    recovered: list[tuple[UUID, str, UUID]] = []
    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            now = datetime.now(timezone.utc)
            now_text = now.isoformat()
            lease_expires_at = (now + REPOSITORY_CLONE_LEASE_DURATION).isoformat()
            candidates = connection.execute(
                f"""SELECT session_id, github_url FROM sessions
                    WHERE status = ? AND {interrupted_clone_predicate}
                    ORDER BY created_at, session_id""",
                (
                    SessionStatus.ACTIVE.value,
                    RepositoryStatus.PENDING.value,
                    RepositoryStatus.CLONING.value,
                    now_text,
                ),
            ).fetchall()

            for candidate in candidates:
                owner_token = uuid4()
                result = connection.execute(
                    f"""UPDATE sessions
                        SET repository_status = ?, clone_owner_token = ?,
                            clone_lease_expires_at = ?
                        WHERE session_id = ? AND status = ?
                          AND {interrupted_clone_predicate}""",
                    (
                        RepositoryStatus.CLONING.value,
                        str(owner_token),
                        lease_expires_at,
                        candidate["session_id"],
                        SessionStatus.ACTIVE.value,
                        RepositoryStatus.PENDING.value,
                        RepositoryStatus.CLONING.value,
                        now_text,
                    ),
                )
                if result.rowcount == 1:
                    recovered.append(
                        (
                            UUID(candidate["session_id"]),
                            candidate["github_url"],
                            owner_token,
                        )
                    )

            connection.commit()
            return recovered
        except Exception:
            connection.rollback()
            raise


def get_session(session_id: UUID) -> Optional[SessionResponse]:
    with closing(_connect()) as connection, connection:
        _initialize_database(connection)
        row = connection.execute(
            """
            SELECT session_id, github_url, status, repository_status,
                   local_repository_path, created_at
            FROM sessions WHERE session_id = ?
            """,
            (str(session_id),),
        ).fetchone()

    if row is None:
        return None

    return SessionResponse(
        session_id=UUID(row["session_id"]),
        github_url=row["github_url"],
        status=SessionStatus(row["status"]),
        repository_status=RepositoryStatus(row["repository_status"]),
        local_repository_path=row["local_repository_path"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def expire_inactive_sessions(
    now: datetime | None = None,
) -> list[UUID]:
    """Mark inactive sessions EXPIRED, preserving all associated records.

    The selection and status update share a short BEGIN IMMEDIATE transaction,
    serializing expiry with accepted turns and successful turn completion.
    Sessions with a currently valid pending turn are left active.
    """
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    current_time = current_time.astimezone(timezone.utc)
    cutoff = current_time - timedelta(seconds=SESSION_INACTIVITY_TIMEOUT_SECONDS)
    now_text = current_time.isoformat()

    eligible_sessions = """SELECT session.session_id
        FROM sessions AS session
        WHERE session.status = 'ACTIVE'
          AND julianday(COALESCE(NULLIF(session.last_activity_at, ''), session.created_at))
              <= julianday(?)
          AND NOT EXISTS (
              SELECT 1 FROM conversation_turns AS turn
              WHERE turn.session_id = session.session_id
                AND turn.status = 'PENDING'
                AND turn.lease_owner_token IS NOT NULL
                AND turn.lease_owner_token <> ''
                AND julianday(turn.lease_expires_at) > julianday(?)
          )"""

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            session_ids = [
                UUID(row["session_id"])
                for row in connection.execute(
                    eligible_sessions,
                    (cutoff.isoformat(), now_text),
                ).fetchall()
            ]
            if session_ids:
                connection.execute(
                    f"""UPDATE sessions
                        SET status = 'EXPIRED', expired_at = COALESCE(expired_at, ?)
                        WHERE session_id IN ({','.join('?' for _ in session_ids)})
                          AND status = 'ACTIVE'
                          AND julianday(COALESCE(NULLIF(last_activity_at, ''), created_at))
                              <= julianday(?)
                          AND NOT EXISTS (
                              SELECT 1 FROM conversation_turns AS turn
                              WHERE turn.session_id = sessions.session_id
                                AND turn.status = 'PENDING'
                                AND turn.lease_owner_token IS NOT NULL
                                AND turn.lease_owner_token <> ''
                                AND julianday(turn.lease_expires_at) > julianday(?)
                          )""",
                    (
                        now_text,
                        *[str(session_id) for session_id in session_ids],
                        cutoff.isoformat(),
                        now_text,
                    ),
                )
            connection.commit()
            return session_ids
        except Exception:
            connection.rollback()
            raise


def purge_expired_sessions(now: datetime | None = None) -> int:
    """Delete expired sessions past their retention period and their DB data.

    Repository directories are intentionally not touched. Candidate selection
    and deletion are serialized in one immediate transaction so retries and
    concurrent cleanup calls are safe.
    """
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    current_time = current_time.astimezone(timezone.utc)
    cutoff = current_time - timedelta(days=EXPIRED_SESSION_RETENTION_DAYS)
    now_text = current_time.isoformat()
    cutoff_text = cutoff.isoformat()

    eligible_sessions = """SELECT session.session_id
        FROM sessions AS session
        WHERE session.status = 'EXPIRED'
          AND session.expired_at IS NOT NULL
          AND julianday(session.expired_at) <= julianday(?)
          AND NOT EXISTS (
              SELECT 1 FROM conversation_turns AS turn
              WHERE turn.session_id = session.session_id
                AND turn.status = 'PENDING'
                AND turn.lease_owner_token IS NOT NULL
                AND turn.lease_owner_token <> ''
                AND julianday(turn.lease_expires_at) > julianday(?)
          )"""

    with closing(_connect()) as connection:
        _initialize_database(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            session_ids = [
                row["session_id"]
                for row in connection.execute(
                    eligible_sessions,
                    (cutoff_text, now_text),
                ).fetchall()
            ]

            deleted_count = 0
            for session_id in session_ids:
                result = connection.execute(
                    """DELETE FROM sessions
                       WHERE session_id = ?
                         AND status = 'EXPIRED'
                         AND expired_at IS NOT NULL
                         AND julianday(expired_at) <= julianday(?)
                         AND NOT EXISTS (
                             SELECT 1 FROM conversation_turns AS turn
                             WHERE turn.session_id = sessions.session_id
                               AND turn.status = 'PENDING'
                               AND turn.lease_owner_token IS NOT NULL
                               AND turn.lease_owner_token <> ''
                               AND julianday(turn.lease_expires_at) > julianday(?)
                         )""",
                    (session_id, cutoff_text, now_text),
                )
                deleted_count += result.rowcount

            connection.commit()
            return deleted_count
        except Exception:
            connection.rollback()
            raise
