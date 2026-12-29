import asyncio
from contextlib import closing
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import threading
import time
from uuid import uuid4

import pytest

from app import main
from app.schemas.session import SessionStatus
from app.storage import session_store


@pytest.fixture(autouse=True)
def disable_clone_recovery_in_maintenance_tests(monkeypatch):
    monkeypatch.setattr(main, "recover_interrupted_repository_clones", lambda: [])


@pytest.fixture
def isolated_lifecycle_database(monkeypatch):
    database_path = Path(__file__).parent / f"lifecycle-restart-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    monkeypatch.setattr(session_store, "EXPIRED_SESSION_RETENTION_DAYS", 30)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


async def _wait_for_thread_event(event: threading.Event, timeout: float = 1.0):
    await asyncio.wait_for(asyncio.to_thread(event.wait), timeout=timeout)


def test_expiry_task_starts_and_runs_periodically(monkeypatch, caplog):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 0.01)
    caplog.set_level(logging.INFO, logger="app.main")
    expiry_calls = 0
    cleanup_calls = 0
    second_expiry_run = threading.Event()
    second_cleanup_run = threading.Event()

    def expire():
        nonlocal expiry_calls
        expiry_calls += 1
        if expiry_calls >= 2:
            second_expiry_run.set()
        return []

    def cleanup():
        nonlocal cleanup_calls
        cleanup_calls += 1
        if cleanup_calls >= 2:
            second_cleanup_run.set()
        return 2 if cleanup_calls == 1 else 0

    monkeypatch.setattr(main, "expire_inactive_sessions", expire)
    monkeypatch.setattr(main, "purge_expired_sessions", cleanup)

    async def run():
        async with main.lifespan(main.app):
            task = main.app.state.session_expiry_task
            assert not task.done()
            await _wait_for_thread_event(second_expiry_run)
            await _wait_for_thread_event(second_cleanup_run)
            assert expiry_calls >= 2
            assert cleanup_calls >= 2

    asyncio.run(run())
    assert "expired_session_cleanup_completed deleted_session_count=2" in caplog.text


def test_cleanup_failure_does_not_skip_expiry_or_later_cleanup_runs(
    monkeypatch, caplog
):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 0.01)
    expiry_calls = 0
    cleanup_calls = 0
    second_expiry_after_failure = threading.Event()
    cleanup_retry_succeeded = threading.Event()

    def expire():
        nonlocal expiry_calls
        expiry_calls += 1
        if cleanup_calls >= 1 and expiry_calls >= 2:
            second_expiry_after_failure.set()
        return []

    def cleanup():
        nonlocal cleanup_calls
        cleanup_calls += 1
        if cleanup_calls == 1:
            raise RuntimeError("synthetic cleanup failure")
        cleanup_retry_succeeded.set()
        return 0

    monkeypatch.setattr(main, "expire_inactive_sessions", expire)
    monkeypatch.setattr(main, "purge_expired_sessions", cleanup)
    caplog.set_level(logging.ERROR, logger="app.main")

    async def run():
        async with main.lifespan(main.app):
            await _wait_for_thread_event(second_expiry_after_failure)
            await _wait_for_thread_event(cleanup_retry_succeeded)

    asyncio.run(run())
    assert expiry_calls >= 2
    assert cleanup_calls >= 2
    assert "expired_session_cleanup_failed" in caplog.text


def test_expiry_failure_does_not_stop_later_runs(monkeypatch, caplog):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 0.01)
    calls = 0
    later_run = threading.Event()

    def expire():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic storage failure")
        later_run.set()
        return []

    monkeypatch.setattr(main, "expire_inactive_sessions", expire)
    caplog.set_level(logging.ERROR, logger="app.main")

    async def run():
        async with main.lifespan(main.app):
            await _wait_for_thread_event(later_run)

    asyncio.run(run())
    assert calls >= 2
    assert "session_expiry_run_failed" in caplog.text


def test_expiry_runs_off_event_loop(monkeypatch):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 1)
    started = threading.Event()
    finished = threading.Event()

    def expire():
        started.set()
        time.sleep(0.2)
        finished.set()
        return []

    monkeypatch.setattr(main, "expire_inactive_sessions", expire)

    async def run():
        async with main.lifespan(main.app):
            await _wait_for_thread_event(started)
            # This timer must run while the synchronous storage call is still blocked.
            await asyncio.wait_for(asyncio.sleep(0.02), timeout=0.1)
            assert not finished.is_set()
            await _wait_for_thread_event(finished)

    asyncio.run(run())


def test_cleanup_runs_off_event_loop(monkeypatch):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 1)
    cleanup_started = threading.Event()
    cleanup_finished = threading.Event()

    def cleanup():
        cleanup_started.set()
        time.sleep(0.2)
        cleanup_finished.set()
        return 0

    monkeypatch.setattr(main, "expire_inactive_sessions", lambda: [])
    monkeypatch.setattr(main, "purge_expired_sessions", cleanup)

    async def run():
        async with main.lifespan(main.app):
            await _wait_for_thread_event(cleanup_started)
            await asyncio.wait_for(asyncio.sleep(0.02), timeout=0.1)
            assert not cleanup_finished.is_set()
            await _wait_for_thread_event(cleanup_finished)

    asyncio.run(run())


def test_shutdown_cancels_and_awaits_expiry_task(monkeypatch):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 60)
    monkeypatch.setattr(main, "expire_inactive_sessions", lambda: [])
    monkeypatch.setattr(main, "purge_expired_sessions", lambda: 0)

    async def run():
        async with main.lifespan(main.app):
            task = main.app.state.session_expiry_task
            await asyncio.sleep(0)
            assert not task.done()
        assert task.done()
        assert task.cancelled()

    asyncio.run(run())


def test_application_restart_preserves_session_and_runs_retention_cleanup(
    isolated_lifecycle_database, monkeypatch
):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 60)
    first_expiry_run = threading.Event()
    first_cleanup_run = threading.Event()
    second_expiry_run = threading.Event()
    second_cleanup_run = threading.Event()
    expiry_signal = [first_expiry_run]
    cleanup_signal = [first_cleanup_run]
    cleanup_results = []
    pre_cleanup_state = {}
    preserved_session = {}
    expected_expired_at = []
    actual_expire = session_store.expire_inactive_sessions
    actual_purge = session_store.purge_expired_sessions

    def tracked_expire():
        result = actual_expire()
        expiry_signal[0].set()
        return result

    def tracked_purge():
        if preserved_session:
            session_id = preserved_session["session_id"]
            with closing(session_store._connect()) as connection:
                row = connection.execute(
                    "SELECT expired_at FROM sessions WHERE session_id = ?",
                    (str(session_id),),
                ).fetchone()
                turn = connection.execute(
                    "SELECT status FROM conversation_turns WHERE turn_id = ?",
                    (str(preserved_session["turn_id"]),),
                ).fetchone()
            pre_cleanup_state.update(
                expired_at=row["expired_at"] if row else None,
                turn_status=turn["status"] if turn else None,
                messages=session_store.get_conversation_messages(session_id),
                summary=session_store.get_conversation_summary(session_id),
            )
        result = actual_purge()
        cleanup_results.append(result)
        cleanup_signal[0].set()
        return result

    monkeypatch.setattr(main, "expire_inactive_sessions", tracked_expire)
    monkeypatch.setattr(main, "purge_expired_sessions", tracked_purge)

    async def run():
        async with main.lifespan(main.app):
            first_task = main.app.state.session_expiry_task
            await _wait_for_thread_event(first_expiry_run)
            await _wait_for_thread_event(first_cleanup_run)

            session = session_store.create_session(
                "https://github.com/example/restart-preserved"
            )
            turn_id, owner_token = session_store.begin_conversation_turn(
                session.session_id, "Question before restart"
            )
            session_store.complete_conversation_turn(
                session.session_id,
                turn_id,
                owner_token,
                "Answer before restart",
            )
            assert session_store.save_conversation_summary(
                session.session_id,
                "Summary before restart",
                turn_id,
                1,
            )

            expiry_time = datetime.now(timezone.utc)
            last_activity = expiry_time - timedelta(
                seconds=session_store.SESSION_INACTIVITY_TIMEOUT_SECONDS + 1
            )
            with closing(session_store._connect()) as connection, connection:
                connection.execute(
                    "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
                    (last_activity.isoformat(), str(session.session_id)),
                )

            assert session_store.expire_inactive_sessions(expiry_time) == [
                session.session_id
            ]
            expired_at = expiry_time.isoformat()
            expected_expired_at.append(expired_at)
            assert session_store.get_session(session.session_id).status == (
                SessionStatus.EXPIRED
            )
            with closing(session_store._connect()) as connection:
                saved_expired_at = connection.execute(
                    "SELECT expired_at FROM sessions WHERE session_id = ?",
                    (str(session.session_id),),
                ).fetchone()["expired_at"]
            assert saved_expired_at == expired_at
            preserved_session.update(
                session_id=session.session_id,
                turn_id=turn_id,
            )

        assert first_task.done()
        assert first_task.cancelled()

        retention_session = session_store.create_session(
            "https://github.com/example/restart-retention"
        )
        eligible_expired_at = datetime.now(timezone.utc) - timedelta(days=31)
        with closing(session_store._connect()) as connection, connection:
            connection.execute(
                "UPDATE sessions SET status = 'EXPIRED', expired_at = ? "
                "WHERE session_id = ?",
                (eligible_expired_at.isoformat(), str(retention_session.session_id)),
            )

        expiry_signal[0] = second_expiry_run
        cleanup_signal[0] = second_cleanup_run
        async with main.lifespan(main.app):
            second_task = main.app.state.session_expiry_task
            assert second_task is not first_task
            assert not second_task.done()
            await _wait_for_thread_event(second_expiry_run)
            await _wait_for_thread_event(second_cleanup_run)

            assert session_store.get_session(retention_session.session_id) is None
            assert session_store.get_session(session.session_id).status == (
                SessionStatus.EXPIRED
            )
            with closing(session_store._connect()) as connection:
                saved_expired_at = connection.execute(
                    "SELECT expired_at FROM sessions WHERE session_id = ?",
                    (str(session.session_id),),
                ).fetchone()["expired_at"]
                turn = connection.execute(
                    "SELECT status FROM conversation_turns WHERE turn_id = ?",
                    (str(turn_id),),
                ).fetchone()
            assert saved_expired_at == expired_at
            assert turn["status"] == "COMPLETED"
            assert [message["content"] for message in session_store.get_conversation_messages(
                session.session_id
            )] == ["Question before restart", "Answer before restart"]
            assert session_store.get_conversation_summary(session.session_id)[
                "summary_text"
            ] == "Summary before restart"

        assert second_task.done()
        assert second_task.cancelled()

    asyncio.run(run())
    assert cleanup_results[0] == 0
    assert cleanup_results[-1] == 1
    assert pre_cleanup_state["expired_at"] == expected_expired_at[0]
    assert pre_cleanup_state["turn_status"] == "COMPLETED"
    assert [message["content"] for message in pre_cleanup_state["messages"]] == [
        "Question before restart",
        "Answer before restart",
    ]
    assert pre_cleanup_state["summary"]["summary_text"] == "Summary before restart"


def test_pending_turn_with_valid_lease_survives_application_restart(
    isolated_lifecycle_database, monkeypatch
):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 60)
    first_expiry_run = threading.Event()
    first_cleanup_run = threading.Event()
    second_expiry_run = threading.Event()
    second_cleanup_run = threading.Event()
    expiry_signal = [first_expiry_run]
    cleanup_signal = [first_cleanup_run]
    actual_expire = session_store.expire_inactive_sessions
    actual_purge = session_store.purge_expired_sessions

    def tracked_expire():
        result = actual_expire()
        expiry_signal[0].set()
        return result

    def tracked_purge():
        result = actual_purge()
        cleanup_signal[0].set()
        return result

    monkeypatch.setattr(main, "expire_inactive_sessions", tracked_expire)
    monkeypatch.setattr(main, "purge_expired_sessions", tracked_purge)

    async def run():
        async with main.lifespan(main.app):
            first_task = main.app.state.session_expiry_task
            await _wait_for_thread_event(first_expiry_run)
            await _wait_for_thread_event(first_cleanup_run)
            session = session_store.create_session(
                "https://github.com/example/restart-valid-pending"
            )
            turn_id, owner_token = session_store.begin_conversation_turn(
                session.session_id, "Question pending across restart"
            )

        assert first_task.done()
        assert first_task.cancelled()
        with closing(session_store._connect()) as connection:
            before_restart = connection.execute(
                """SELECT turn_sequence, status, lease_owner_token,
                          lease_expires_at
                   FROM conversation_turns WHERE turn_id = ?""",
                (str(turn_id),),
            ).fetchone()
        assert before_restart["status"] == "PENDING"
        assert before_restart["lease_owner_token"] == str(owner_token)
        assert datetime.fromisoformat(before_restart["lease_expires_at"]) > (
            datetime.now(timezone.utc)
        )

        expiry_signal[0] = second_expiry_run
        cleanup_signal[0] = second_cleanup_run
        async with main.lifespan(main.app):
            second_task = main.app.state.session_expiry_task
            assert second_task is not first_task
            await _wait_for_thread_event(second_expiry_run)
            await _wait_for_thread_event(second_cleanup_run)

            assert session_store.get_session(session.session_id).status == (
                SessionStatus.ACTIVE
            )
            with closing(session_store._connect()) as connection:
                turns = connection.execute(
                    """SELECT turn_id, turn_sequence, status, lease_owner_token
                       FROM conversation_turns WHERE session_id = ?""",
                    (str(session.session_id),),
                ).fetchall()
                messages = connection.execute(
                    """SELECT role, turn_id FROM conversation_messages
                       WHERE session_id = ? ORDER BY created_at, rowid""",
                    (str(session.session_id),),
                ).fetchall()

            assert len(turns) == 1
            assert turns[0]["turn_id"] == str(turn_id)
            assert turns[0]["turn_sequence"] == 1
            assert turns[0]["status"] == "PENDING"
            assert turns[0]["lease_owner_token"] == str(owner_token)
            assert [(message["role"], message["turn_id"]) for message in messages] == [
                ("user", str(turn_id))
            ]
            assert session_store.get_recent_conversation_messages(session.session_id) == []

        assert second_task.done()
        assert second_task.cancelled()

    asyncio.run(run())


def test_expired_pending_leases_are_expired_or_recovered_after_restart(
    isolated_lifecycle_database, monkeypatch
):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 60)
    first_expiry_run = threading.Event()
    first_cleanup_run = threading.Event()
    second_expiry_run = threading.Event()
    second_cleanup_run = threading.Event()
    expiry_signal = [first_expiry_run]
    cleanup_signal = [first_cleanup_run]
    actual_expire = session_store.expire_inactive_sessions
    actual_purge = session_store.purge_expired_sessions

    def tracked_expire():
        result = actual_expire()
        expiry_signal[0].set()
        return result

    def tracked_purge():
        result = actual_purge()
        cleanup_signal[0].set()
        return result

    monkeypatch.setattr(main, "expire_inactive_sessions", tracked_expire)
    monkeypatch.setattr(main, "purge_expired_sessions", tracked_purge)

    async def run():
        async with main.lifespan(main.app):
            first_task = main.app.state.session_expiry_task
            await _wait_for_thread_event(first_expiry_run)
            await _wait_for_thread_event(first_cleanup_run)
            inactive_session = session_store.create_session(
                "https://github.com/example/restart-inactive-pending"
            )
            inactive_turn_id, inactive_owner = session_store.begin_conversation_turn(
                inactive_session.session_id, "Interrupted inactive question"
            )
            recovering_session = session_store.create_session(
                "https://github.com/example/restart-recovering-pending"
            )
            stale_turn_id, stale_owner = session_store.begin_conversation_turn(
                recovering_session.session_id, "Interrupted active question"
            )

        assert first_task.done()
        assert first_task.cancelled()

        restart_time = datetime.now(timezone.utc)
        expired_lease = (restart_time - timedelta(seconds=1)).isoformat()
        inactive_activity = (
            restart_time
            - timedelta(seconds=session_store.SESSION_INACTIVITY_TIMEOUT_SECONDS + 1)
        ).isoformat()
        with closing(session_store._connect()) as connection, connection:
            connection.execute(
                "UPDATE conversation_turns SET lease_expires_at = ? "
                "WHERE turn_id IN (?, ?)",
                (expired_lease, str(inactive_turn_id), str(stale_turn_id)),
            )
            connection.execute(
                "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
                (inactive_activity, str(inactive_session.session_id)),
            )

        expiry_signal[0] = second_expiry_run
        cleanup_signal[0] = second_cleanup_run
        async with main.lifespan(main.app):
            second_task = main.app.state.session_expiry_task
            assert second_task is not first_task
            await _wait_for_thread_event(second_expiry_run)
            await _wait_for_thread_event(second_cleanup_run)

            assert session_store.get_session(inactive_session.session_id).status == (
                SessionStatus.EXPIRED
            )
            assert session_store.get_session(recovering_session.session_id).status == (
                SessionStatus.ACTIVE
            )
            with closing(session_store._connect()) as connection:
                inactive_turn = connection.execute(
                    "SELECT status FROM conversation_turns WHERE turn_id = ?",
                    (str(inactive_turn_id),),
                ).fetchone()
            assert inactive_turn["status"] == "PENDING"

            with pytest.raises(RuntimeError, match="active session"):
                session_store.complete_conversation_turn(
                    inactive_session.session_id,
                    inactive_turn_id,
                    inactive_owner,
                    "Late inactive answer",
                )
            with pytest.raises(RuntimeError, match="lease has expired"):
                session_store.complete_conversation_turn(
                    recovering_session.session_id,
                    stale_turn_id,
                    stale_owner,
                    "Late answer after lease expiry",
                )

            with closing(session_store._connect()) as connection:
                assistant_count = connection.execute(
                    """SELECT COUNT(*) FROM conversation_messages
                       WHERE role = 'assistant' AND turn_id IN (?, ?)""",
                    (str(inactive_turn_id), str(stale_turn_id)),
                ).fetchone()[0]
            assert assistant_count == 0

            next_turn_id, _ = session_store.begin_conversation_turn(
                recovering_session.session_id, "Question after restart"
            )
            with closing(session_store._connect()) as connection:
                turns = connection.execute(
                    """SELECT turn_id, turn_sequence, status
                       FROM conversation_turns WHERE session_id = ?
                       ORDER BY turn_sequence""",
                    (str(recovering_session.session_id),),
                ).fetchall()
                messages = connection.execute(
                    """SELECT role, turn_id FROM conversation_messages
                       WHERE session_id = ? ORDER BY created_at, rowid""",
                    (str(recovering_session.session_id),),
                ).fetchall()
                stale_assistant_count = connection.execute(
                    """SELECT COUNT(*) FROM conversation_messages
                       WHERE turn_id = ? AND role = 'assistant'""",
                    (str(stale_turn_id),),
                ).fetchone()[0]

            assert [(turn["turn_id"], turn["turn_sequence"], turn["status"]) for turn in turns] == [
                (str(stale_turn_id), 1, "TIMED_OUT"),
                (str(next_turn_id), 2, "PENDING"),
            ]
            assert [(message["role"], message["turn_id"]) for message in messages] == [
                ("user", str(stale_turn_id)),
                ("user", str(next_turn_id)),
            ]
            assert stale_assistant_count == 0

        assert second_task.done()
        assert second_task.cancelled()

    asyncio.run(run())
