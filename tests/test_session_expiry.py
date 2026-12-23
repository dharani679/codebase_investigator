from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest

from app.schemas.session import SessionStatus
from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"expiry-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    monkeypatch.setattr(
        session_store,
        "SESSION_INACTIVITY_TIMEOUT_SECONDS",
        24 * 60 * 60,
    )
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _set_last_activity(database_path, session_id, activity_at):
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
            (activity_at.isoformat(), str(session_id)),
        )


def _session_and_turn_statuses(database_path, session_id):
    with closing(session_store._connect()) as connection:
        session = connection.execute(
            "SELECT status FROM sessions WHERE session_id = ?",
            (str(session_id),),
        ).fetchone()
        turns = connection.execute(
            "SELECT status FROM conversation_turns WHERE session_id = ?",
            (str(session_id),),
        ).fetchall()
    return session["status"], [turn["status"] for turn in turns]


def test_new_session_has_no_expired_timestamp(isolated_database):
    session = session_store.create_session("https://github.com/example/new-session")

    with closing(session_store._connect()) as connection:
        row = connection.execute(
            "SELECT status, expired_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()

    assert row["status"] == "ACTIVE"
    assert row["expired_at"] is None


def test_active_session_is_not_expired(isolated_database):
    session = session_store.create_session("https://github.com/example/active")
    now = datetime.now(timezone.utc)
    _set_last_activity(isolated_database, session.session_id, now - timedelta(hours=1))

    expired = session_store.expire_inactive_sessions(now)

    assert session.session_id not in expired
    assert session_store.get_session(session.session_id).status == SessionStatus.ACTIVE
    with closing(session_store._connect()) as connection:
        expired_at = connection.execute(
            "SELECT expired_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["expired_at"]
    assert expired_at is None


def test_inactive_session_is_expired_without_deleting_related_records(
    isolated_database,
):
    session = session_store.create_session("https://github.com/example/inactive")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Question remains stored"
    )
    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, "Answer remains stored"
    )
    assert session_store.save_conversation_summary(
        session.session_id, "Summary remains stored", turn_id, 1
    )
    now = datetime.now(timezone.utc)
    _set_last_activity(
        isolated_database,
        session.session_id,
        now - timedelta(seconds=session_store.SESSION_INACTIVITY_TIMEOUT_SECONDS + 1),
    )

    expired = session_store.expire_inactive_sessions(now)

    assert expired == [session.session_id]
    assert session_store.get_session(session.session_id).status == SessionStatus.EXPIRED
    with closing(session_store._connect()) as connection:
        expired_at = connection.execute(
            "SELECT expired_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["expired_at"]
    assert expired_at == now.isoformat()
    assert [message["content"] for message in session_store.get_conversation_messages(session.session_id)] == [
        "Question remains stored",
        "Answer remains stored",
    ]
    assert session_store.get_conversation_summary(session.session_id)["summary_text"] == (
        "Summary remains stored"
    )
    assert _session_and_turn_statuses(isolated_database, session.session_id) == (
        "EXPIRED",
        ["COMPLETED"],
    )

    assert session_store.expire_inactive_sessions(now + timedelta(days=1)) == []
    with closing(session_store._connect()) as connection:
        repeated_expired_at = connection.execute(
            "SELECT expired_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["expired_at"]
    assert repeated_expired_at == now.isoformat()


def test_valid_pending_turn_prevents_session_expiry(isolated_database):
    session = session_store.create_session("https://github.com/example/pending")
    turn_id, _ = session_store.begin_conversation_turn(
        session.session_id, "Pending question"
    )
    now = datetime.now(timezone.utc)
    _set_last_activity(isolated_database, session.session_id, now - timedelta(days=2))

    expired = session_store.expire_inactive_sessions(now)

    assert session.session_id not in expired
    assert _session_and_turn_statuses(isolated_database, session.session_id) == (
        "ACTIVE",
        ["PENDING"],
    )
    assert session_store.get_recent_conversation_messages(session.session_id) == []
    assert turn_id is not None


def test_expired_pending_turn_does_not_change_existing_recovery_semantics(
    isolated_database,
):
    session = session_store.create_session("https://github.com/example/expired-pending")
    turn_id, _ = session_store.begin_conversation_turn(
        session.session_id, "Pending question"
    )
    now = datetime.now(timezone.utc) + timedelta(minutes=6)
    _set_last_activity(isolated_database, session.session_id, now - timedelta(days=2))
    expired_turns = session_store.expire_inactive_sessions(now)

    assert expired_turns == [session.session_id]
    assert _session_and_turn_statuses(isolated_database, session.session_id) == (
        "EXPIRED",
        ["PENDING"],
    )
    with pytest.raises(ValueError, match="active session"):
        session_store.begin_conversation_turn(session.session_id, "Must be rejected")
    assert _session_and_turn_statuses(isolated_database, session.session_id) == (
        "EXPIRED",
        ["PENDING"],
    )
    assert turn_id is not None


def test_expiry_serializes_with_concurrent_question_acceptance(isolated_database):
    session = session_store.create_session("https://github.com/example/concurrent")
    now = datetime.now(timezone.utc)
    _set_last_activity(isolated_database, session.session_id, now - timedelta(days=2))
    barrier = Barrier(2)

    def accept_question():
        barrier.wait()
        try:
            return session_store.begin_conversation_turn(
                session.session_id, "Racing question"
            )
        except ValueError:
            return None

    def expire_session():
        barrier.wait()
        return session_store.expire_inactive_sessions(now)

    with ThreadPoolExecutor(max_workers=2) as executor:
        accept_future = executor.submit(accept_question)
        expire_future = executor.submit(expire_session)
        accepted_turn = accept_future.result()
        expired_sessions = expire_future.result()

    status, turn_statuses = _session_and_turn_statuses(
        isolated_database, session.session_id
    )
    if accepted_turn is not None:
        assert session.session_id not in expired_sessions
        assert status == "ACTIVE"
        assert turn_statuses == ["PENDING"]
    else:
        assert session.session_id in expired_sessions
        assert status == "EXPIRED"
        assert turn_statuses == []
