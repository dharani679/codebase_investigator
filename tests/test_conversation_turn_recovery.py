from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest

from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"turn-recovery-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _pending_turn():
    session = session_store.create_session("https://github.com/example/recovery")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Investigate this repository"
    )
    return session.session_id, turn_id, owner_token


def _set_lease(turn_id, owner_token="owner", expires_at=None):
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            """UPDATE conversation_turns
               SET lease_owner_token = ?, lease_expires_at = ? WHERE turn_id = ?""",
            (owner_token, expires_at, str(turn_id)),
        )


def _turn(turn_id):
    with closing(session_store._connect()) as connection:
        return connection.execute(
            """SELECT status, completed_at, lease_owner_token, lease_expires_at
               FROM conversation_turns WHERE turn_id = ?""",
            (str(turn_id),),
        ).fetchone()


def test_recovery_preserves_valid_unexpired_lease(isolated_database):
    _, turn_id, owner_token = _pending_turn()
    now = datetime.now(timezone.utc)

    recovered = session_store.recover_stale_conversation_turns(now)

    turn = _turn(turn_id)
    assert recovered == []
    assert turn["status"] == "PENDING"
    assert turn["completed_at"] is None
    assert turn["lease_owner_token"] == str(owner_token)
    assert datetime.fromisoformat(turn["lease_expires_at"]) > now


@pytest.mark.parametrize(
    "owner_token, expires_at",
    [
        ("owner", lambda now: (now - timedelta(seconds=1)).isoformat()),
        (None, lambda now: (now + timedelta(minutes=5)).isoformat()),
        ("owner", lambda now: None),
        ("owner", lambda now: "not-a-timestamp"),
        ("", lambda now: (now + timedelta(minutes=5)).isoformat()),
        ("owner", lambda now: ""),
    ],
    ids=["expired", "missing-owner", "missing-expiry", "malformed", "empty-owner", "empty-expiry"],
)
def test_recovery_times_out_stale_pending_lease(isolated_database, owner_token, expires_at):
    _, turn_id, _ = _pending_turn()
    now = datetime.now(timezone.utc)
    _set_lease(turn_id, owner_token, expires_at(now))

    recovered = session_store.recover_stale_conversation_turns(now)

    turn = _turn(turn_id)
    assert recovered == [turn_id]
    assert turn["status"] == "TIMED_OUT"
    assert turn["completed_at"] == now.isoformat()
    assert turn["lease_owner_token"] is None
    assert turn["lease_expires_at"] is None


def test_recovery_leaves_terminal_turns_untouched(isolated_database):
    completed_session = session_store.create_session("https://github.com/example/completed")
    completed_id, completed_owner = session_store.begin_conversation_turn(
        completed_session.session_id, "Complete this turn"
    )
    session_store.complete_conversation_turn(
        completed_session.session_id, completed_id, completed_owner, "Done"
    )

    failed_session = session_store.create_session("https://github.com/example/failed")
    failed_id, failed_owner = session_store.begin_conversation_turn(
        failed_session.session_id, "Fail this turn"
    )
    session_store.fail_conversation_turn(failed_session.session_id, failed_id, failed_owner)

    timed_out_session = session_store.create_session("https://github.com/example/timed-out")
    timed_out_id, timed_out_owner = session_store.begin_conversation_turn(
        timed_out_session.session_id, "Time out this turn"
    )
    session_store.fail_conversation_turn(
        timed_out_session.session_id, timed_out_id, timed_out_owner, "TIMED_OUT"
    )

    snapshots = {turn_id: tuple(_turn(turn_id)) for turn_id in (completed_id, failed_id, timed_out_id)}
    assert session_store.recover_stale_conversation_turns() == []
    assert {turn_id: tuple(_turn(turn_id)) for turn_id in snapshots} == snapshots


def test_concurrent_recovery_only_returns_turn_once(isolated_database):
    _, turn_id, _ = _pending_turn()
    now = datetime.now(timezone.utc)
    _set_lease(turn_id, "stale-owner", (now - timedelta(seconds=1)).isoformat())
    barrier = Barrier(2)

    def recover():
        barrier.wait()
        return session_store.recover_stale_conversation_turns(now)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: recover(), range(2)))

    assert sorted(len(result) for result in results) == [0, 1]
    assert sum(result.count(turn_id) for result in results) == 1
    assert _turn(turn_id)["status"] == "TIMED_OUT"


@pytest.mark.parametrize("operation", ["complete", "fail"])
def test_stale_owner_cannot_complete_or_fail_recovered_turn(isolated_database, operation):
    session_id, turn_id, owner_token = _pending_turn()
    now = datetime.now(timezone.utc)
    _set_lease(turn_id, str(owner_token), (now - timedelta(seconds=1)).isoformat())
    assert session_store.recover_stale_conversation_turns(now) == [turn_id]

    with pytest.raises(RuntimeError):
        if operation == "complete":
            session_store.complete_conversation_turn(
                session_id, turn_id, owner_token, "Must not be saved"
            )
        else:
            session_store.fail_conversation_turn(session_id, turn_id, owner_token)

    with closing(session_store._connect()) as connection:
        assistant_count = connection.execute(
            """SELECT COUNT(*) FROM conversation_messages
               WHERE turn_id = ? AND role = 'assistant'""",
            (str(turn_id),),
        ).fetchone()[0]
    assert _turn(turn_id)["status"] == "TIMED_OUT"
    assert assistant_count == 0
