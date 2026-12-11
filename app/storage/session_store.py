import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from app.schemas.session import RepositoryStatus, SessionResponse, SessionStatus


BASE_DIR = Path(__file__).resolve().parents[2]
DATABASE_PATH = BASE_DIR / "data" / "sessions.db"


def _connect() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize_database(connection: sqlite3.Connection) -> None:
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
    connection.commit()


def create_session(github_url: str) -> SessionResponse:
    session_id = uuid4()
    created_at = datetime.now(timezone.utc)
    with _connect() as connection:
        _initialize_database(connection)
        connection.execute(
            """
            INSERT INTO sessions (session_id, github_url, status, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (str(session_id), github_url, SessionStatus.ACTIVE.value, created_at.isoformat()),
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
) -> None:
    with _connect() as connection:
        _initialize_database(connection)
        connection.execute(
            """
            UPDATE sessions
            SET repository_status = ?, local_repository_path = ?
            WHERE session_id = ?
            """,
            (repository_status.value, local_repository_path, str(session_id)),
        )


def get_session(session_id: UUID) -> Optional[SessionResponse]:
    with _connect() as connection:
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
