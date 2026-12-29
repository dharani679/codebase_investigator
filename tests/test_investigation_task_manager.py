import asyncio
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, get_ident
from uuid import uuid4

import pytest

from app.agents.investigation_task_manager import (
    InvestigationTaskManager,
    TurnCompletionError,
)
from app import main
from app.storage.session_store import ConversationTurnDispatchClaim
from app.storage import session_store


@pytest.fixture
def isolated_session_database(monkeypatch):
    database_path = Path(__file__).parent / f"manager-dispatch-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _manager(investigator, complete, fail, summary=None, **kwargs):
    claimed_turns = set()

    def claim_turn(session_id, turn_id, owner_token):
        if turn_id in claimed_turns:
            return None
        claimed_turns.add(turn_id)
        return owner_token

    return InvestigationTaskManager(
        claim_turn=kwargs.pop("claim_turn", claim_turn),
        investigator=investigator,
        complete_turn=complete,
        fail_turn=fail,
        summary_updater=summary or (lambda session_id: None),
        timeout_seconds=kwargs.pop("timeout_seconds", 120),
        **kwargs,
    )


def _submit(manager, turn_id=None):
    return manager.submit(
        turn_id=turn_id or uuid4(),
        session_id=uuid4(),
        lease_owner_token=uuid4(),
        repository_path="repositories/example",
        question="Where is the app initialized?",
        conversation_history=[],
        conversation_summary=None,
    )


def test_manager_persists_successful_investigation_and_updates_summary():
    calls = []
    summaries = []
    turn_id = uuid4()
    session_id = uuid4()
    owner_token = uuid4()
    claim_thread_ids = []

    def investigate(*args, **kwargs):
        calls.append((args, kwargs))
        return "The app is in app/main.py."

    manager = _manager(
        investigate,
        lambda *args: calls.append(("complete", args)),
        lambda *args: calls.append(("fail", args)),
        lambda current_session_id: summaries.append(current_session_id),
        claim_turn=lambda session, turn, owner: (
            claim_thread_ids.append(get_ident()), owner
        )[1],
    )

    async def run():
        task = manager.submit(
            turn_id=turn_id,
            session_id=session_id,
            lease_owner_token=owner_token,
            repository_path="repositories/example",
            question="Where is the app initialized?",
            conversation_history=[],
            conversation_summary=None,
        )
        answer = await asyncio.shield(task)
        await manager.shutdown()
        return answer

    assert asyncio.run(run()) == "The app is in app/main.py."
    assert calls[0][1]["deadline"] > 0
    assert calls[1] == (
        "complete",
        (session_id, turn_id, owner_token, "The app is in app/main.py."),
    )
    assert not any(call[0] == "fail" for call in calls if isinstance(call, tuple))
    assert summaries == [session_id]
    assert claim_thread_ids and claim_thread_ids[0] != get_ident()


def test_failed_dispatch_claim_does_not_start_investigation():
    investigation_calls = []
    failure_calls = []
    manager = _manager(
        lambda *args, **kwargs: investigation_calls.append(args),
        lambda *args: None,
        lambda *args: failure_calls.append(args),
        claim_turn=lambda *args: ConversationTurnDispatchClaim(
            rejection_reason="OTHER_OWNER", caller_owns_turn=False
        ),
    )

    async def run():
        task = _submit(manager)
        with pytest.raises(RuntimeError, match="dispatch rejected"):
            await task
        await manager.shutdown()

    asyncio.run(run())
    assert investigation_calls == []
    assert failure_calls == []


@pytest.mark.parametrize(
    ("rejection_reason", "caller_owns_turn", "expected_failures"),
    [
        ("SESSION_INACTIVE", True, 1),
        ("LEASE_EXPIRED", False, 0),
    ],
)
def test_rejected_claim_failure_requires_valid_lease_ownership(
    rejection_reason, caller_owns_turn, expected_failures
):
    failure_calls = []
    session_id = uuid4()
    turn_id = uuid4()
    owner_token = uuid4()
    manager = _manager(
        lambda *args, **kwargs: pytest.fail("rejected claim must not investigate"),
        lambda *args: pytest.fail("rejected claim must not complete"),
        lambda *args: failure_calls.append(args),
        claim_turn=lambda *args: ConversationTurnDispatchClaim(
            rejection_reason=rejection_reason,
            caller_owns_turn=caller_owns_turn,
        ),
    )

    async def run():
        task = manager.submit(
            turn_id=turn_id,
            session_id=session_id,
            lease_owner_token=owner_token,
            repository_path="repositories/example",
            question="Question",
            conversation_history=[],
            conversation_summary=None,
        )
        with pytest.raises(RuntimeError, match="dispatch rejected"):
            await task
        await manager.shutdown()

    asyncio.run(run())
    assert len(failure_calls) == expected_failures
    if expected_failures:
        assert failure_calls == [(session_id, turn_id, owner_token, "FAILED")]


def test_task_creation_failure_persists_failure_off_event_loop(monkeypatch):
    failure_threads = []
    session_id = uuid4()
    turn_id = uuid4()
    owner_token = uuid4()
    manager = _manager(
        lambda *args, **kwargs: pytest.fail("task was not created"),
        lambda *args: pytest.fail("task was not created"),
        lambda session, turn, owner, status: failure_threads.append(get_ident()),
    )

    async def run():
        loop_thread = get_ident()
        monkeypatch.setattr(
            asyncio,
            "create_task",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no task")),
        )
        task = manager.submit(
            turn_id=turn_id,
            session_id=session_id,
            lease_owner_token=owner_token,
            repository_path="repositories/example",
            question="Question",
            conversation_history=[],
            conversation_summary=None,
        )
        with pytest.raises(RuntimeError, match="could not be created"):
            await task
        assert failure_threads and failure_threads[0] != loop_thread

    asyncio.run(run())


def test_expired_sqlite_lease_rejection_through_manager_stays_pending(
    isolated_session_database,
):
    session = session_store.create_session("https://github.com/example/manager-expired")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Question"
    )
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE conversation_turns SET lease_expires_at = ? WHERE turn_id = ?",
            (
                (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
                str(turn_id),
            ),
        )

    manager = InvestigationTaskManager(
        claim_turn=session_store.claim_conversation_turn_execution,
        investigator=lambda *args, **kwargs: pytest.fail(
            "an expired lease must not start an investigation"
        ),
        complete_turn=session_store.complete_conversation_turn,
        fail_turn=session_store.fail_conversation_turn,
        summary_updater=lambda _: None,
        timeout_seconds=120,
    )

    async def run():
        task = manager.submit(
            turn_id=turn_id,
            session_id=session.session_id,
            lease_owner_token=owner_token,
            repository_path="repositories/example",
            question="Question",
            conversation_history=[],
            conversation_summary=None,
        )
        with pytest.raises(RuntimeError, match="LEASE_EXPIRED"):
            await task
        await manager.shutdown()

    asyncio.run(run())

    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status, lease_owner_token FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
        assistant_count = connection.execute(
            "SELECT COUNT(*) FROM conversation_messages WHERE turn_id = ? AND role = 'assistant'",
            (str(turn_id),),
        ).fetchone()[0]
    assert turn["status"] == "PENDING"
    assert turn["lease_owner_token"] == str(owner_token)
    assert assistant_count == 0


def test_inactive_session_with_valid_lease_is_failed_by_manager(
    isolated_session_database,
):
    session = session_store.create_session("https://github.com/example/manager-inactive")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Question"
    )
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = 'EXPIRED' WHERE session_id = ?",
            (str(session.session_id),),
        )

    manager = InvestigationTaskManager(
        claim_turn=session_store.claim_conversation_turn_execution,
        investigator=lambda *args, **kwargs: pytest.fail(
            "an inactive session must not start an investigation"
        ),
        complete_turn=session_store.complete_conversation_turn,
        fail_turn=session_store.fail_conversation_turn,
        summary_updater=lambda _: None,
        timeout_seconds=120,
    )

    async def run():
        task = manager.submit(
            turn_id=turn_id,
            session_id=session.session_id,
            lease_owner_token=owner_token,
            repository_path="repositories/example",
            question="Question",
            conversation_history=[],
            conversation_summary=None,
        )
        with pytest.raises(RuntimeError, match="SESSION_INACTIVE"):
            await task
        await manager.shutdown()

    asyncio.run(run())
    with closing(session_store._connect()) as connection:
        status = connection.execute(
            "SELECT status FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()["status"]
    assert status == "FAILED"


def test_manager_leaves_another_workers_active_claim_untouched(
    isolated_session_database,
):
    session = session_store.create_session("https://github.com/example/manager-other-owner")
    turn_id, original_owner = session_store.begin_conversation_turn(
        session.session_id, "Question"
    )
    other_owner_claim = session_store.claim_conversation_turn_execution(
        session.session_id, turn_id, original_owner
    )
    other_owner = other_owner_claim.execution_owner_token
    assert other_owner is not None

    manager = InvestigationTaskManager(
        claim_turn=session_store.claim_conversation_turn_execution,
        investigator=lambda *args, **kwargs: pytest.fail(
            "the stale caller must not start an investigation"
        ),
        complete_turn=session_store.complete_conversation_turn,
        fail_turn=session_store.fail_conversation_turn,
        summary_updater=lambda _: None,
        timeout_seconds=120,
    )

    async def run():
        task = manager.submit(
            turn_id=turn_id,
            session_id=session.session_id,
            lease_owner_token=original_owner,
            repository_path="repositories/example",
            question="Question",
            conversation_history=[],
            conversation_summary=None,
        )
        with pytest.raises(RuntimeError, match="OTHER_OWNER"):
            await task
        await manager.shutdown()

    asyncio.run(run())
    with closing(session_store._connect()) as connection:
        turn = connection.execute(
            "SELECT status, lease_owner_token FROM conversation_turns WHERE turn_id = ?",
            (str(turn_id),),
        ).fetchone()
    assert turn["status"] == "PENDING"
    assert turn["lease_owner_token"] == str(other_owner)


def test_cancellation_while_dispatch_claim_runs_terminalizes_claimed_turn():
    claim_started = Event()
    release_claim = Event()
    failure_calls = []
    investigation_calls = []
    original_owner = uuid4()
    execution_owner = uuid4()
    session_id = uuid4()
    turn_id = uuid4()

    def claim(session, turn, owner):
        claim_started.set()
        assert release_claim.wait(timeout=5)
        return execution_owner

    manager = _manager(
        lambda *args, **kwargs: investigation_calls.append(args),
        lambda *args: pytest.fail("cancelled dispatch must not complete"),
        lambda *args: failure_calls.append(args),
        claim_turn=claim,
    )

    async def run():
        manager.submit(
            turn_id=turn_id,
            session_id=session_id,
            lease_owner_token=original_owner,
            repository_path="repositories/example",
            question="Question",
            conversation_history=[],
            conversation_summary=None,
        )
        task = manager._tasks[turn_id]
        assert await asyncio.wait_for(asyncio.to_thread(claim_started.wait, 2), 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release_claim.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await manager.shutdown()

    asyncio.run(run())
    assert failure_calls == [(session_id, turn_id, execution_owner, "FAILED")]
    assert investigation_calls == []


def test_dispatch_claim_contention_does_not_block_event_loop():
    claim_started = Event()
    release_claim = Event()
    loop_progressed = asyncio.Event()
    manager = _manager(
        lambda *args, **kwargs: "answer",
        lambda *args: None,
        lambda *args: None,
        claim_turn=lambda *args: (
            claim_started.set(),
            release_claim.wait(timeout=5),
            args[-1],
        )[-1],
    )

    async def run():
        task = _submit(manager)
        assert await asyncio.wait_for(asyncio.to_thread(claim_started.wait, 2), 3)
        asyncio.get_running_loop().call_soon(loop_progressed.set)
        await asyncio.wait_for(loop_progressed.wait(), 1)
        release_claim.set()
        assert await task == "answer"
        await manager.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("investigator_error", "expected_status"),
    [
        (RuntimeError("investigation failed"), "FAILED"),
        (TimeoutError("investigation deadline expired"), "TIMED_OUT"),
    ],
)
def test_manager_persists_failed_and_timed_out_statuses(
    investigator_error, expected_status
):
    failure_calls = []

    def investigate(*args, **kwargs):
        raise investigator_error

    manager = _manager(
        investigate,
        lambda *args: pytest.fail("failed investigation must not complete"),
        lambda *args: failure_calls.append(args),
    )

    async def run():
        task = _submit(manager)
        with pytest.raises(type(investigator_error)):
            await asyncio.shield(task)
        await manager.shutdown()

    asyncio.run(run())
    assert len(failure_calls) == 1
    assert failure_calls[0][-1] == expected_status


def test_manager_completion_failure_marks_turn_failed():
    failure_calls = []
    manager = _manager(
        lambda *args, **kwargs: "answer",
        lambda *args: (_ for _ in ()).throw(RuntimeError("write failed")),
        lambda *args: failure_calls.append(args),
    )

    async def run():
        task = _submit(manager)
        with pytest.raises(TurnCompletionError):
            await asyncio.shield(task)
        await manager.shutdown()

    asyncio.run(run())
    assert len(failure_calls) == 1
    assert failure_calls[0][-1] == "FAILED"


def test_cancelling_waiter_does_not_cancel_managed_investigation():
    started = Event()
    release = Event()
    completed = []

    def investigate(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return "persisted result"

    manager = _manager(
        investigate,
        lambda *args: completed.append(args),
        lambda *args: pytest.fail("successful task must not fail"),
    )

    async def run():
        task = _submit(manager)
        turn_id = next(iter(manager.active_turn_ids))
        manager_task = manager._tasks[turn_id]
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), 3)
        waiter = asyncio.ensure_future(asyncio.shield(task))
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not manager_task.cancelled()
        assert not manager_task.done()

        release.set()
        assert await task == "persisted result"
        await manager.shutdown()

    asyncio.run(run())
    assert len(completed) == 1


def test_direct_manager_task_cancellation_fails_turn_and_discards_worker_result():
    started = Event()
    release = Event()
    worker_finished = Event()
    failure_calls = []
    completion_calls = []
    session_id = uuid4()
    turn_id = uuid4()
    owner_token = uuid4()

    def investigate(*args, **kwargs):
        started.set()
        try:
            assert release.wait(timeout=5)
            return "late worker result"
        finally:
            worker_finished.set()

    manager = _manager(
        investigate,
        lambda *args: completion_calls.append(args),
        lambda *args: failure_calls.append(args),
    )

    async def run():
        manager.submit(
            turn_id=turn_id,
            session_id=session_id,
            lease_owner_token=owner_token,
            repository_path="repositories/example",
            question="Question cancelled in manager",
            conversation_history=[],
            conversation_summary=None,
        )
        task = manager._tasks[turn_id]
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert failure_calls == [(session_id, turn_id, owner_token, "FAILED")]
        assert completion_calls == []
        release.set()
        assert await asyncio.wait_for(asyncio.to_thread(worker_finished.wait, 2), 3)
        await manager.shutdown()

    asyncio.run(run())


def test_public_handle_cancelled_before_start_does_not_cancel_manager_task():
    completed = []
    failure_calls = []
    started = Event()
    manager = _manager(
        lambda *args, **kwargs: (started.set(), "completed answer")[1],
        lambda *args: completed.append(args),
        lambda *args: failure_calls.append(args),
    )

    async def run():
        handle = _submit(manager)
        turn_id = next(iter(manager.active_turn_ids))
        manager_task = manager._tasks[turn_id]
        handle.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handle
        assert not manager_task.cancelled()
        assert await manager_task == "completed answer"
        await manager.shutdown()

    asyncio.run(run())
    assert started.is_set()
    assert len(completed) == 1
    assert failure_calls == []


def test_cancellation_during_completion_drains_commit_before_exiting():
    completion_started = Event()
    release_completion = Event()
    completion_committed = []
    failure_calls = []

    def complete(*args):
        completion_started.set()
        assert release_completion.wait(timeout=5)
        completion_committed.append(args)

    manager = _manager(
        lambda *args, **kwargs: "answer",
        complete,
        lambda *args: failure_calls.append(args),
    )

    async def run():
        _submit(manager)
        turn_id = next(iter(manager.active_turn_ids))
        task = manager._tasks[turn_id]
        assert await asyncio.wait_for(asyncio.to_thread(completion_started.wait, 2), 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release_completion.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await manager.shutdown()

    asyncio.run(run())
    assert len(completion_committed) == 1
    assert failure_calls == []


def test_duplicate_turn_submission_returns_one_managed_task():
    started = Event()
    release = Event()
    investigator_calls = []

    def investigate(*args, **kwargs):
        investigator_calls.append(1)
        started.set()
        assert release.wait(timeout=5)
        return "one result"

    manager = _manager(investigate, lambda *args: None, lambda *args: None)
    turn_id = uuid4()

    async def run():
        first = _submit(manager, turn_id)
        manager_task = manager._tasks[turn_id]
        second = _submit(manager, turn_id)
        assert first is not second
        assert manager._tasks[turn_id] is manager_task
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), 3)
        release.set()
        assert await first == "one result"
        duplicate_after_completion = _submit(manager, turn_id)
        with pytest.raises(RuntimeError, match="not pending"):
            await duplicate_after_completion
        await manager.shutdown()

    asyncio.run(run())
    assert investigator_calls == [1]


def test_shutdown_stops_submissions_and_waits_for_active_tasks():
    started = Event()
    release = Event()
    manager = _manager(
        lambda *args, **kwargs: (
            started.set(),
            release.wait(timeout=5),
            "completed",
        )[-1],
        lambda *args: None,
        lambda *args: None,
        shutdown_margin_seconds=1,
    )

    async def run():
        task = _submit(manager)
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), 3)
        shutdown_task = asyncio.create_task(manager.shutdown())
        await asyncio.sleep(0)
        assert not manager.accepting
        assert not shutdown_task.done()
        with pytest.raises(RuntimeError, match="shutting down"):
            _submit(manager)
        release.set()
        await shutdown_task
        assert await task == "completed"

    asyncio.run(run())


def test_shutdown_waits_for_multiple_active_investigations():
    started = [Event(), Event()]
    release = Event()
    completed = []
    call_count = [0]

    def investigate(*args, **kwargs):
        index = call_count[0]
        call_count[0] += 1
        started[index].set()
        assert release.wait(timeout=5)
        return f"answer-{index}"

    manager = _manager(
        investigate,
        lambda *args: completed.append(args),
        lambda *args: pytest.fail("investigations complete successfully"),
    )

    async def run():
        tasks = [_submit(manager), _submit(manager)]
        assert await asyncio.wait_for(asyncio.to_thread(started[0].wait, 2), 3)
        assert await asyncio.wait_for(asyncio.to_thread(started[1].wait, 2), 3)
        shutdown_task = asyncio.create_task(manager.shutdown())
        await asyncio.sleep(0)
        assert not shutdown_task.done()
        release.set()
        await shutdown_task
        assert [await task for task in tasks] == ["answer-0", "answer-1"]

    asyncio.run(run())
    assert len(completed) == 2


def test_shutdown_deadline_cancels_manager_task_and_terminalizes_turn():
    started = Event()
    release = Event()
    worker_finished = Event()
    failure_calls = []
    completion_calls = []

    def investigate(*args, **kwargs):
        started.set()
        try:
            assert release.wait(timeout=5)
            return "must not be committed"
        finally:
            worker_finished.set()

    manager = _manager(
        investigate,
        lambda *args: completion_calls.append(args),
        lambda *args: failure_calls.append(args),
        timeout_seconds=0.01,
        shutdown_margin_seconds=0.01,
    )

    async def run():
        task = _submit(manager)
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), 3)
        await manager.shutdown()
        assert task.cancelled()
        assert failure_calls and failure_calls[0][-1] == "FAILED"
        assert completion_calls == []
        release.set()
        assert await asyncio.wait_for(asyncio.to_thread(worker_finished.wait, 2), 3)

    asyncio.run(run())


def test_slow_summary_update_is_bounded_and_worker_exception_is_consumed():
    summary_started = Event()
    release_summary = Event()
    summary_finished = Event()

    def update_summary(session_id):
        summary_started.set()
        try:
            assert release_summary.wait(timeout=5)
            raise RuntimeError("late summary failure")
        finally:
            summary_finished.set()

    manager = _manager(
        lambda *args, **kwargs: "persisted answer",
        lambda *args: None,
        lambda *args: pytest.fail("investigation succeeds"),
        summary=update_summary,
        summary_timeout_seconds=0.01,
    )

    async def run():
        task = _submit(manager)
        assert await asyncio.wait_for(asyncio.to_thread(summary_started.wait, 2), 3)
        assert await asyncio.wait_for(task, timeout=1) == "persisted answer"
        await manager.shutdown()
        release_summary.set()
        assert await asyncio.wait_for(asyncio.to_thread(summary_finished.wait, 2), 3)

    asyncio.run(run())


def test_fastapi_lifespan_owns_and_stops_investigation_manager():
    async def run():
        async with main.lifespan(main.app):
            manager = main.app.state.investigation_task_manager
            assert isinstance(manager, InvestigationTaskManager)
            assert manager.accepting
        assert not manager.accepting

    asyncio.run(run())
