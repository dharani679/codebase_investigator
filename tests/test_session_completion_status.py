from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from time import sleep
from uuid import uuid4

import pytest

from app.schemas.session import SessionStatus
from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"completion-status-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _session_and_pending_turn():
    session = session_store.create_session("https://github.com/example/completion-status")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Question"
    )
    return session, turn_id, owner_token


def test_active_session_turn_completes_successfully(isolated_database):
    session, turn_id, owner_token = _session_and_pending_turn()

    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, "Answer"
    )

    messages = session_store.get_conversation_messages(session.session_id)
    assert [(message["role"], message["content"]) for message in messages] == [
        ("user", "Question"),
        ("assistant", "Answer"),
    ]
    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
    assert turn["status"] == "COMPLETED"


def test_expired_turn_lease_rejects_completion_without_saving_or_refreshing(
    isolated_database,
):
    session, turn_id, owner_token = _session_and_pending_turn()
    activity_before = "2024-01-01T00:00:00+00:00"
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
            (activity_before, str(session.session_id)),
        )
        connection.execute(
            "UPDATE conversation_turns SET lease_expires_at = ? WHERE turn_id = ?",
            (
                (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
                str(turn_id),
            ),
        )

    with pytest.raises(RuntimeError, match="lease has expired"):
        session_store.complete_conversation_turn(
            session.session_id, turn_id, owner_token, "Must not be saved"
        )

    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
        assistant_count = connection.execute(
            """SELECT COUNT(*) FROM conversation_messages
               WHERE turn_id = ? AND role = 'assistant'""",
            (str(turn_id),),
        ).fetchone()[0]
        activity_after = connection.execute(
            "SELECT last_activity_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["last_activity_at"]

    assert turn["status"] == "PENDING"
    assert assistant_count == 0
    assert activity_after == activity_before


def test_lock_wait_is_included_in_completion_lease_validation(
    isolated_database, monkeypatch
):
    session, turn_id, owner_token = _session_and_pending_turn()
    activity_before = "2024-01-01T00:00:00+00:00"
    lease_expires_at = datetime.now(timezone.utc) + timedelta(seconds=0.5)
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
            (activity_before, str(session.session_id)),
        )
        connection.execute(
            "UPDATE conversation_turns SET lease_expires_at = ? WHERE turn_id = ?",
            (lease_expires_at.isoformat(), str(turn_id)),
        )

    blocker = session_store._connect()
    session_store._initialize_database(blocker)
    blocker.execute("BEGIN IMMEDIATE")
    connection_opened = Event()
    original_connect = session_store._connect

    def tracked_connect():
        connection = original_connect()
        connection_opened.set()
        return connection

    monkeypatch.setattr(session_store, "_connect", tracked_connect)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            completion = executor.submit(
                session_store.complete_conversation_turn,
                session.session_id,
                turn_id,
                owner_token,
                "Must not be saved",
            )
            assert connection_opened.wait(timeout=2)
            sleep(0.7)
            blocker.commit()
            with pytest.raises(RuntimeError, match="lease has expired"):
                completion.result(timeout=5)
    finally:
        blocker.close()

    with closing(original_connect()) as connection:
        turn = connection.execute(
            "SELECT status FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
        assistant_count = connection.execute(
            """SELECT COUNT(*) FROM conversation_messages
               WHERE turn_id = ? AND role = 'assistant'""",
            (str(turn_id),),
        ).fetchone()[0]
        activity_after = connection.execute(
            "SELECT last_activity_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["last_activity_at"]

    assert turn["status"] == "PENDING"
    assert assistant_count == 0
    assert activity_after == activity_before


@pytest.mark.parametrize("session_status", [SessionStatus.EXPIRED, SessionStatus.ENDED])
def test_inactive_session_rejects_completion_without_saving_answer(
    isolated_database, session_status
):
    session, turn_id, owner_token = _session_and_pending_turn()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (session_status.value, str(session.session_id)),
        )

    with closing(session_store._connect()) as connection:
        lease = connection.execute(
            "SELECT lease_expires_at FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()["lease_expires_at"]
    assert datetime.fromisoformat(lease) > datetime.now(timezone.utc)

    with pytest.raises(RuntimeError, match="active session"):
        session_store.complete_conversation_turn(
            session.session_id, turn_id, owner_token, "Must not be saved"
        )

    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
        assistant_count = connection.execute(
            """SELECT COUNT(*) FROM conversation_messages
               WHERE turn_id = ? AND role = 'assistant'""",
            (str(turn_id),),
        ).fetchone()[0]

    assert turn["status"] == "PENDING"
    assert assistant_count == 0
