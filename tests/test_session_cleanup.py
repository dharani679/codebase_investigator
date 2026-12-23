from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from threading import Barrier
from uuid import uuid4

import pytest

from app.schemas.session import SessionStatus
from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"session-cleanup-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    monkeypatch.setattr(session_store, "EXPIRED_SESSION_RETENTION_DAYS", 30)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _create_session_with_status(status, expired_at):
    session = session_store.create_session("https://github.com/example/cleanup")
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ?, expired_at = ? WHERE session_id = ?",
            (
                status.value,
                expired_at.isoformat() if expired_at is not None else None,
                str(session.session_id),
            ),
        )
    return session


def _create_session_with_conversation(expired_at):
    session = session_store.create_session("https://github.com/example/cleanup-data")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Stored user question"
    )
    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, "Stored assistant answer"
    )
    assert session_store.save_conversation_summary(
        session.session_id, "Stored summary", turn_id, 1
    )
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = 'EXPIRED', expired_at = ? WHERE session_id = ?",
            (expired_at.isoformat(), str(session.session_id)),
        )
    return session, turn_id


def test_retention_boundary_and_status_filtering(isolated_database):
    now = datetime(2032, 6, 1, 12, 0, tzinfo=timezone.utc)
    cutoff = now - timedelta(days=30)
    too_recent = _create_session_with_status(
        SessionStatus.EXPIRED, cutoff + timedelta(seconds=1)
    )
    exactly_at_cutoff = _create_session_with_status(SessionStatus.EXPIRED, cutoff)
    beyond_cutoff = _create_session_with_status(
        SessionStatus.EXPIRED, cutoff - timedelta(days=1)
    )
    active = _create_session_with_status(SessionStatus.ACTIVE, cutoff - timedelta(days=1))
    ended = _create_session_with_status(SessionStatus.ENDED, cutoff - timedelta(days=1))
    missing_timestamp = _create_session_with_status(SessionStatus.EXPIRED, None)

    deleted = session_store.purge_expired_sessions(now)

    assert deleted == 2
    assert session_store.get_session(too_recent.session_id) is not None
    assert session_store.get_session(exactly_at_cutoff.session_id) is None
    assert session_store.get_session(beyond_cutoff.session_id) is None
    assert session_store.get_session(active.session_id).status == SessionStatus.ACTIVE
    assert session_store.get_session(ended.session_id).status == SessionStatus.ENDED
    assert session_store.get_session(missing_timestamp.session_id).status == SessionStatus.EXPIRED


def test_expired_session_with_valid_pending_lease_is_retained(isolated_database):
    now = datetime.now(timezone.utc)
    session = session_store.create_session("https://github.com/example/live-lease")
    session_store.begin_conversation_turn(session.session_id, "Still running")
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            """UPDATE sessions SET status = 'EXPIRED', expired_at = ?
               WHERE session_id = ?""",
            ((now - timedelta(days=31)).isoformat(), str(session.session_id)),
        )

    assert session_store.purge_expired_sessions(now) == 0
    assert session_store.get_session(session.session_id).status == SessionStatus.EXPIRED


def test_expired_pending_turn_without_valid_lease_does_not_block_cleanup(
    isolated_database,
):
    now = datetime.now(timezone.utc)
    session = session_store.create_session("https://github.com/example/stale-lease")
    turn_id, _ = session_store.begin_conversation_turn(session.session_id, "Interrupted")
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            """UPDATE sessions SET status = 'EXPIRED', expired_at = ?
               WHERE session_id = ?""",
            ((now - timedelta(days=31)).isoformat(), str(session.session_id)),
        )
        connection.execute(
            "UPDATE conversation_turns SET lease_expires_at = ? WHERE turn_id = ?",
            ((now - timedelta(minutes=1)).isoformat(), str(turn_id)),
        )

    assert session_store.purge_expired_sessions(now) == 1
    assert session_store.get_session(session.session_id) is None


def test_session_delete_cascades_messages_turns_and_summary(isolated_database):
    now = datetime.now(timezone.utc)
    session, turn_id = _create_session_with_conversation(now - timedelta(days=31))

    assert session_store.purge_expired_sessions(now) == 1

    with closing(session_store._connect()) as connection:
        session_count = connection.execute(
            "SELECT COUNT(*) FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()[0]
        turn_count = connection.execute(
            "SELECT COUNT(*) FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()[0]
        message_count = connection.execute(
            "SELECT COUNT(*) FROM conversation_messages WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()[0]
        summary_count = connection.execute(
            "SELECT COUNT(*) FROM conversation_summaries WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()[0]

    assert (session_count, turn_count, message_count, summary_count) == (0, 0, 0, 0)


def test_repeated_cleanup_is_harmless(isolated_database):
    now = datetime.now(timezone.utc)
    session = _create_session_with_status(
        SessionStatus.EXPIRED, now - timedelta(days=31)
    )

    assert session_store.purge_expired_sessions(now) == 1
    assert session_store.purge_expired_sessions(now) == 0
    assert session_store.get_session(session.session_id) is None


def test_concurrent_cleanup_calls_delete_each_session_once(isolated_database):
    now = datetime.now(timezone.utc)
    session = _create_session_with_status(
        SessionStatus.EXPIRED, now - timedelta(days=31)
    )
    barrier = Barrier(2)

    def purge():
        barrier.wait()
        return session_store.purge_expired_sessions(now)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: purge(), range(2)))

    assert sorted(results) == [0, 1]
    assert session_store.get_session(session.session_id) is None


def test_failed_cleanup_transaction_does_not_partially_delete_records(
    isolated_database,
):
    now = datetime.now(timezone.utc)
    session, turn_id = _create_session_with_conversation(now - timedelta(days=31))
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            f"""CREATE TRIGGER reject_cleanup BEFORE DELETE ON sessions
                WHEN OLD.session_id = '{session.session_id}'
                BEGIN SELECT RAISE(ABORT, 'synthetic cleanup failure'); END"""
        )

    with pytest.raises(sqlite3.IntegrityError, match="synthetic cleanup failure"):
        session_store.purge_expired_sessions(now)

    assert session_store.get_session(session.session_id).status == SessionStatus.EXPIRED
    assert len(session_store.get_conversation_messages(session.session_id)) == 2
    assert session_store.get_conversation_summary(session.session_id)["summary_text"] == (
        "Stored summary"
    )
    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
    assert turn["status"] == "COMPLETED"
