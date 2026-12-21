import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

from app.schemas.session import SessionStatus
from app.storage import session_store


@pytest.fixture
def isolated_session(monkeypatch):
    database_path = Path(__file__).parent / f"redaction-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    session = session_store.create_session("https://github.com/example/repository")
    try:
        yield session, database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def test_transcript_storage_redacts_question_and_answer_only_in_database(
    isolated_session,
):
    session, _ = isolated_session
    question = "Question includes api_key=" + "AIza" + "A" * 32
    answer = (
        "Use password=not-a-real-password and access_token=fake-access-token. "
        "-----BEGIN PRIVATE KEY-----\nfake-key\n-----END PRIVATE KEY-----"
    )
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, question
    )
    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, answer
    )

    messages = session_store.get_conversation_messages(session.session_id)

    assert [message["content"] for message in messages] == [
        "Question includes api_key=[REDACTED]",
        "Use password=[REDACTED] and access_token=[REDACTED] [REDACTED]",
    ]
    # Redaction is applied at persistence; it does not mutate caller values.
    assert "AIza" in question
    assert "not-a-real-password" in answer


def test_summary_storage_redacts_before_persistence(isolated_session):
    session, _ = isolated_session
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Question about configuration"
    )
    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, "Answer about configuration"
    )
    summary = "Previous credential password=not-a-real-password"

    assert session_store.save_conversation_summary(
        session.session_id, summary, turn_id, 1
    )

    stored = session_store.get_conversation_summary(session.session_id)
    assert stored["summary_text"] == "Previous credential password=[REDACTED]"
    assert "not-a-real-password" in summary


def test_redaction_does_not_change_failed_pending_or_expired_turn_lifecycle(
    isolated_session,
):
    session, database_path = isolated_session
    failed_id, failed_owner = session_store.begin_conversation_turn(
        session.session_id, "failed question token=fake-token-value"
    )
    session_store.fail_conversation_turn(
        session.session_id, failed_id, failed_owner, status="FAILED"
    )
    pending_id, pending_owner = session_store.begin_conversation_turn(
        session.session_id, "pending question api_key=" + "AIza" + "B" * 32
    )

    assert session_store.get_recent_conversation_messages(session.session_id) == []
    stored = session_store.get_conversation_messages(session.session_id)
    assert stored[0]["content"] == "failed question token=[REDACTED]"
    assert stored[1]["content"] == "pending question api_key=[REDACTED]"

    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE conversation_turns SET lease_expires_at = ? WHERE turn_id = ?",
            ("2000-01-01T00:00:00+00:00", str(pending_id)),
        )

    recovered_id, _ = session_store.begin_conversation_turn(
        session.session_id, "recovery question"
    )
    with closing(session_store._connect()) as connection:
        rows = connection.execute(
            "SELECT turn_id, status FROM conversation_turns WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchall()
    by_id = {row["turn_id"]: row["status"] for row in rows}
    assert by_id[str(failed_id)] == "FAILED"
    assert by_id[str(pending_id)] == "TIMED_OUT"
    assert by_id[str(recovered_id)] == "PENDING"
    # The owner token remains valid in the API contract for the pending turn.
    assert pending_owner is not None
