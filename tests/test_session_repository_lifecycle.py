from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, Event
from uuid import uuid4

import pytest

from app import main
from app.schemas.session import RepositoryStatus, SessionStatus
from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"repository-lifecycle-{uuid4()}.db"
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


def _set_old_activity(database_path, session_id):
    old_activity = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
            (old_activity, str(session_id)),
        )


def test_active_pending_repository_clone_can_be_claimed_once(isolated_database):
    session = session_store.create_session("https://github.com/example/claim-once")

    assert session_store.claim_repository_clone(session.session_id) is True
    assert session_store.claim_repository_clone(session.session_id) is False

    stored = session_store.get_session(session.session_id)
    assert stored.status == SessionStatus.ACTIVE
    assert stored.repository_status == RepositoryStatus.CLONING
    assert stored.local_repository_path == ""


def test_expired_session_repository_clone_cannot_be_claimed(isolated_database):
    session = session_store.create_session("https://github.com/example/claim-expired")
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (SessionStatus.EXPIRED.value, str(session.session_id)),
        )

    assert session_store.claim_repository_clone(session.session_id) is False
    stored = session_store.get_session(session.session_id)
    assert stored.status == SessionStatus.EXPIRED
    assert stored.repository_status == RepositoryStatus.PENDING


def test_concurrent_repository_clone_claims_have_one_winner(isolated_database):
    session = session_store.create_session("https://github.com/example/claim-race")
    barrier = Barrier(2)

    def claim():
        barrier.wait()
        return session_store.claim_repository_clone(session.session_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: claim(), range(2)))

    assert sum(results) == 1
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.CLONING


def test_active_session_clone_moves_from_cloning_to_ready(isolated_database, monkeypatch):
    session = session_store.create_session("https://github.com/example/ready")
    monkeypatch.setattr(
        main, "clone_repository", lambda github_url: "repositories/example/ready"
    )

    main.clone_repository_for_session(session.session_id, session.github_url)

    stored = session_store.get_session(session.session_id)
    assert stored.status == SessionStatus.ACTIVE
    assert stored.repository_status == RepositoryStatus.READY
    assert stored.local_repository_path == "repositories/example/ready"


def test_expiry_during_clone_prevents_late_path_attachment(
    isolated_database, monkeypatch
):
    session = session_store.create_session("https://github.com/example/slow")
    clone_started = Event()
    finish_clone = Event()

    def slow_clone(github_url):
        clone_started.set()
        assert finish_clone.wait(timeout=5)
        return "repositories/example/slow"

    monkeypatch.setattr(main, "clone_repository", slow_clone)

    with ThreadPoolExecutor(max_workers=1) as executor:
        clone_future = executor.submit(
            main.clone_repository_for_session, session.session_id, session.github_url
        )
        assert clone_started.wait(timeout=5)

        _set_old_activity(isolated_database, session.session_id)
        now = datetime.now(timezone.utc)
        assert session_store.expire_inactive_sessions(now) == [session.session_id]

        finish_clone.set()
        clone_future.result(timeout=5)

    stored = session_store.get_session(session.session_id)
    assert stored.status == SessionStatus.EXPIRED
    assert stored.repository_status == RepositoryStatus.CLONING
    assert stored.local_repository_path == ""


@pytest.mark.parametrize("session_status", [SessionStatus.EXPIRED, SessionStatus.ENDED])
def test_repository_updates_are_rejected_for_inactive_sessions(
    isolated_database, session_status
):
    session = session_store.create_session("https://github.com/example/inactive")
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (session_status.value, str(session.session_id)),
        )

    updated = session_store.update_repository_status(
        session.session_id,
        RepositoryStatus.READY,
        "repositories/example/inactive",
    )

    stored = session_store.get_session(session.session_id)
    assert updated is False
    assert stored.status == session_status
    assert stored.repository_status == RepositoryStatus.PENDING
    assert stored.local_repository_path == ""


def test_clone_does_not_start_if_session_expired_before_background_task(
    isolated_database, monkeypatch
):
    session = session_store.create_session("https://github.com/example/expired-first")
    _set_old_activity(isolated_database, session.session_id)
    assert session_store.expire_inactive_sessions() == [session.session_id]
    clone_called = False

    def clone(github_url):
        nonlocal clone_called
        clone_called = True
        return "repositories/example/expired-first"

    monkeypatch.setattr(main, "clone_repository", clone)
    main.clone_repository_for_session(session.session_id, session.github_url)

    stored = session_store.get_session(session.session_id)
    assert not clone_called
    assert stored.status == SessionStatus.EXPIRED
    assert stored.repository_status == RepositoryStatus.PENDING
    assert stored.local_repository_path == ""


def test_active_clone_failure_preserves_failed_repository_status(
    isolated_database, monkeypatch
):
    session = session_store.create_session("https://github.com/example/failed")

    def failed_clone(github_url):
        raise RuntimeError("synthetic clone failure")

    monkeypatch.setattr(main, "clone_repository", failed_clone)
    main.clone_repository_for_session(session.session_id, session.github_url)

    stored = session_store.get_session(session.session_id)
    assert stored.status == SessionStatus.ACTIVE
    assert stored.repository_status == RepositoryStatus.FAILED
    assert stored.local_repository_path == ""
