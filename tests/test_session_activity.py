from contextlib import closing
from pathlib import Path
from time import sleep
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"activity-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _session_activity(database_path, session_id):
    with closing(session_store._connect()) as connection:
        return connection.execute(
            "SELECT created_at, last_activity_at FROM sessions WHERE session_id = ?",
            (str(session_id),),
        ).fetchone()


def test_new_session_initializes_activity_from_created_at(isolated_database):
    session = session_store.create_session("https://github.com/example/new-session")

    row = _session_activity(isolated_database, session.session_id)

    assert row["last_activity_at"] == row["created_at"]


def test_version_two_migration_preserves_sessions_and_backfills_activity(
    isolated_database,
):
    created_at = "2024-03-02T12:30:45+00:00"
    session_id = uuid4()
    with closing(session_store._connect()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        session_store._create_sessions_table(connection)
        session_store._migrate_session_columns(connection)
        session_store._create_conversation_turns_table(connection)
        session_store._migrate_conversation_messages_table(connection)
        session_store._create_turn_required_triggers(connection)
        connection.execute("PRAGMA user_version = 1")
        session_store._create_conversation_summaries_table(connection)
        connection.execute("PRAGMA user_version = 2")
        connection.execute(
            """INSERT INTO sessions
               (session_id, github_url, status, created_at, repository_status,
                local_repository_path)
               VALUES (?, ?, 'ACTIVE', ?, 'READY', ?)""",
            (
                str(session_id),
                "https://github.com/example/legacy-session",
                created_at,
                "repositories/example/legacy-session",
            ),
        )
        connection.commit()

    with closing(session_store._connect()) as connection:
        session_store._initialize_database(connection)
        row = connection.execute(
            """SELECT created_at, last_activity_at, status, repository_status,
                      local_repository_path, expired_at
               FROM sessions WHERE session_id = ?""",
            (str(session_id),),
        ).fetchone()
        version = connection.execute("PRAGMA user_version").fetchone()[0]

    assert version == 5
    assert row["last_activity_at"] == created_at
    assert row["expired_at"] is None
    assert row["created_at"] == created_at
    assert row["status"] == "ACTIVE"
    assert row["repository_status"] == "READY"
    assert row["local_repository_path"] == "repositories/example/legacy-session"


def test_accepted_question_refreshes_activity_transactionally(isolated_database):
    session = session_store.create_session("https://github.com/example/question")
    sleep(0.002)

    turn_id, _ = session_store.begin_conversation_turn(
        session.session_id, "Accepted question"
    )

    row = _session_activity(isolated_database, session.session_id)
    messages = session_store.get_conversation_messages(session.session_id)
    assert row["last_activity_at"] > row["created_at"]
    assert row["last_activity_at"] == messages[0]["created_at"]
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Accepted question"


def test_successful_completion_refreshes_activity_with_turn_completion(
    isolated_database,
):
    session = session_store.create_session("https://github.com/example/completion")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Question"
    )
    after_question = _session_activity(isolated_database, session.session_id)[
        "last_activity_at"
    ]
    sleep(0.002)

    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, "Successful answer"
    )

    row = _session_activity(isolated_database, session.session_id)
    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status, completed_at FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
    assert row["last_activity_at"] > after_question
    assert row["last_activity_at"] == turn["completed_at"]
    assert turn["status"] == "COMPLETED"


def test_get_session_status_request_does_not_refresh_activity(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "recover_interrupted_repository_clones", lambda: [])
    session = session_store.create_session("https://github.com/example/read-only")
    old_activity = "2024-01-01T00:00:00+00:00"
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
            (old_activity, str(session.session_id)),
        )

    response = TestClient(app).get(f"/api/v1/sessions/{session.session_id}")

    assert response.status_code == 200
    assert _session_activity(isolated_database, session.session_id)[
        "last_activity_at"
    ] == old_activity
