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


def test_investigation_dispatch_claim_rotates_owner_and_prevents_replay(
    isolated_database,
):
    session, turn_id, original_owner = _session_and_pending_turn()

    claim = session_store.claim_conversation_turn_execution(
        session.session_id, turn_id, original_owner
    )
    execution_owner = claim.execution_owner_token

    assert claim.rejection_reason is None
    assert execution_owner is not None
    assert execution_owner != original_owner
    replay = session_store.claim_conversation_turn_execution(
        session.session_id, turn_id, original_owner
    )
    assert replay.execution_owner_token is None
    assert replay.rejection_reason == "OTHER_OWNER"
    assert not replay.caller_owns_turn
    with pytest.raises(RuntimeError, match="owner is invalid"):
        session_store.complete_conversation_turn(
            session.session_id, turn_id, original_owner, "Stale owner answer"
        )

    session_store.complete_conversation_turn(
        session.session_id, turn_id, execution_owner, "Current owner answer"
    )
    messages = session_store.get_conversation_messages(session.session_id)
    assert [message["content"] for message in messages] == [
        "Question",
        "Current owner answer",
    ]


def test_investigation_dispatch_claim_rejects_inactive_and_expired_turns(
    isolated_database,
):
    session, turn_id, owner_token = _session_and_pending_turn()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE conversation_turns SET lease_expires_at = ? WHERE turn_id = ?",
            (
                (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
                str(turn_id),
            ),
        )
    expired_lease_claim = session_store.claim_conversation_turn_execution(
        session.session_id, turn_id, owner_token
    )
    assert expired_lease_claim.rejection_reason == "LEASE_EXPIRED"
    assert not expired_lease_claim.caller_owns_turn

    active_session, active_turn_id, active_owner = _session_and_pending_turn()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = 'EXPIRED' WHERE session_id = ?",
            (str(active_session.session_id),),
        )
    inactive_claim = session_store.claim_conversation_turn_execution(
        active_session.session_id, active_turn_id, active_owner
    )
    assert inactive_claim.rejection_reason == "SESSION_INACTIVE"
    assert inactive_claim.caller_owns_turn


def test_matching_expired_lease_owner_cannot_fail_turn(isolated_database):
    session, turn_id, owner_token = _session_and_pending_turn()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE conversation_turns SET lease_expires_at = ? WHERE turn_id = ?",
            (
                (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
                str(turn_id),
            ),
        )

    with pytest.raises(RuntimeError, match="expired"):
        session_store.fail_conversation_turn(
            session.session_id, turn_id, owner_token, "FAILED"
        )

    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status, lease_owner_token FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
    assert turn["status"] == "PENDING"
    assert turn["lease_owner_token"] == str(owner_token)


def test_matching_valid_lease_owner_can_fail_turn(isolated_database):
    session, turn_id, owner_token = _session_and_pending_turn()

    session_store.fail_conversation_turn(
        session.session_id, turn_id, owner_token, "FAILED"
    )

    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status, lease_owner_token, lease_expires_at FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
    assert turn["status"] == "FAILED"
    assert turn["lease_owner_token"] is None
    assert turn["lease_expires_at"] is None


def test_investigation_dispatch_claim_rejects_turn_that_is_no_longer_pending(
    isolated_database,
):
    session, turn_id, owner_token = _session_and_pending_turn()
    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, "Already completed"
    )

    claim = session_store.claim_conversation_turn_execution(
        session.session_id, turn_id, owner_token
    )

    assert claim.rejection_reason == "TURN_NOT_PENDING"
    assert not claim.caller_owns_turn
    assert claim.execution_owner_token is None


def test_concurrent_dispatch_claims_rotate_the_owner_once(isolated_database):
    session, turn_id, owner_token = _session_and_pending_turn()
    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(
            executor.map(
                lambda _: session_store.claim_conversation_turn_execution(
                    session.session_id, turn_id, owner_token
                ),
                range(2),
            )
        )

    successful_claims = [
        claim.execution_owner_token
        for claim in claims
        if claim.execution_owner_token is not None
    ]
    assert len(successful_claims) == 1
    assert successful_claims[0] != owner_token
    rejection = next(claim for claim in claims if claim.execution_owner_token is None)
    assert rejection.rejection_reason == "OTHER_OWNER"
    assert not rejection.caller_owns_turn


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
