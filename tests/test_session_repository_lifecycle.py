from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
from threading import Barrier, Event, Lock
from uuid import uuid4

import pytest
from fastapi import BackgroundTasks, HTTPException
from fastapi.testclient import TestClient

from app import main
from app.schemas.session import RepositoryStatus, SessionStatus
from app.storage import session_store
from app.tools import repository_tools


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


@pytest.fixture
def isolated_repository_directory(monkeypatch):
    repository_directory = Path(__file__).parent / f"repository-recovery-{uuid4()}"
    monkeypatch.setattr(repository_tools, "REPOSITORY_DIR", repository_directory)
    try:
        yield repository_directory
    finally:
        if repository_directory.exists():
            shutil.rmtree(repository_directory)


def _set_old_activity(database_path, session_id):
    old_activity = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
            (old_activity, str(session_id)),
        )


def _failed_repository_session(github_path="failed"):
    session = session_store.create_session(
        f"https://github.com/example/{github_path}"
    )
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    assert session_store.update_repository_status(
        session.session_id,
        RepositoryStatus.FAILED,
        owner_token=owner_token,
    )
    return session, owner_token


def test_schema_v4_session_migrates_clone_ownership_columns(isolated_database):
    session_id = uuid4()
    created_at = datetime.now(timezone.utc).isoformat()
    with closing(session_store._connect()) as connection:
        session_store._create_sessions_table(connection)
        session_store._migrate_session_columns(connection)
        session_store._migrate_session_activity_column(connection)
        session_store._migrate_session_expired_at_column(connection)
        connection.execute(
            """INSERT INTO sessions
               (session_id, github_url, status, created_at, repository_status,
                local_repository_path, last_activity_at, expired_at)
               VALUES (?, ?, 'ACTIVE', ?, 'PENDING', '', ?, NULL)""",
            (
                str(session_id),
                "https://github.com/example/schema-v4",
                created_at,
                created_at,
            ),
        )
        connection.execute("PRAGMA user_version = 4")
        connection.commit()

    with closing(session_store._connect()) as connection:
        session_store._initialize_database(connection)
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        row = connection.execute(
            """SELECT status, repository_status, clone_owner_token,
                      clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session_id),),
        ).fetchone()

    assert version == 5
    assert row["status"] == SessionStatus.ACTIVE.value
    assert row["repository_status"] == RepositoryStatus.PENDING.value
    assert row["clone_owner_token"] is None
    assert row["clone_lease_expires_at"] is None


def test_active_pending_repository_clone_can_be_claimed_once(isolated_database):
    session = session_store.create_session("https://github.com/example/claim-once")

    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    assert session_store.claim_repository_clone(session.session_id) is None

    stored = session_store.get_session(session.session_id)
    assert stored.status == SessionStatus.ACTIVE
    assert stored.repository_status == RepositoryStatus.CLONING
    assert stored.local_repository_path == ""
    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] == str(owner_token)
    assert datetime.fromisoformat(ownership["clone_lease_expires_at"]) > (
        datetime.now(timezone.utc)
    )


def test_expired_session_repository_clone_cannot_be_claimed(isolated_database):
    session = session_store.create_session("https://github.com/example/claim-expired")
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (SessionStatus.EXPIRED.value, str(session.session_id)),
        )

    assert session_store.claim_repository_clone(session.session_id) is None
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

    successful_claims = [owner for owner in results if owner is not None]
    assert len(successful_claims) == 1
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.CLONING


@pytest.mark.parametrize(
    "old_lease",
    [
        lambda: (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
        lambda: None,
    ],
)
def test_recovery_claims_pending_and_interrupted_clone_attempts(
    isolated_database, old_lease
):
    pending_session = session_store.create_session(
        "https://github.com/example/recover-pending"
    )
    interrupted_session = session_store.create_session(
        "https://github.com/example/recover-interrupted"
    )
    stale_owner = session_store.claim_repository_clone(interrupted_session.session_id)
    assert stale_owner is not None
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET clone_lease_expires_at = ? WHERE session_id = ?",
            (old_lease(), str(interrupted_session.session_id)),
        )

    recovered = session_store.recover_interrupted_repository_clones()
    recovered_by_session = {session_id: (url, owner) for session_id, url, owner in recovered}

    assert set(recovered_by_session) == {
        pending_session.session_id,
        interrupted_session.session_id,
    }
    assert recovered_by_session[pending_session.session_id][0] == str(
        pending_session.github_url
    )
    new_owner = recovered_by_session[interrupted_session.session_id][1]
    assert new_owner != stale_owner
    with closing(session_store._connect()) as connection:
        rows = connection.execute(
            """SELECT session_id, repository_status, clone_owner_token,
                      clone_lease_expires_at
               FROM sessions WHERE session_id IN (?, ?)""",
            (str(pending_session.session_id), str(interrupted_session.session_id)),
        ).fetchall()
    assert all(row["repository_status"] == RepositoryStatus.CLONING.value for row in rows)
    owners = {row["session_id"]: row["clone_owner_token"] for row in rows}
    assert owners[str(interrupted_session.session_id)] == str(new_owner)
    assert all(row["clone_lease_expires_at"] is not None for row in rows)

    assert session_store.update_repository_status(
        interrupted_session.session_id,
        RepositoryStatus.READY,
        "repositories/example/stale",
        stale_owner,
    ) is False


def test_recovery_skips_valid_lease_and_inactive_session(isolated_database):
    valid_session = session_store.create_session(
        "https://github.com/example/recover-valid"
    )
    valid_owner = session_store.claim_repository_clone(valid_session.session_id)
    assert valid_owner is not None
    expired_session = session_store.create_session(
        "https://github.com/example/recover-expired"
    )
    expired_owner = session_store.claim_repository_clone(expired_session.session_id)
    assert expired_owner is not None
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (SessionStatus.EXPIRED.value, str(expired_session.session_id)),
        )

    assert session_store.recover_interrupted_repository_clones() == []
    assert session_store.get_session(valid_session.session_id).repository_status == (
        RepositoryStatus.CLONING
    )
    assert session_store.get_session(expired_session.session_id).repository_status == (
        RepositoryStatus.CLONING
    )


def test_concurrent_recovery_attempts_return_only_one_clone_claim(isolated_database):
    session = session_store.create_session("https://github.com/example/recover-race")
    barrier = Barrier(2)

    def recover():
        barrier.wait()
        return session_store.recover_interrupted_repository_clones()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(recover)
        second = executor.submit(recover)
        results = [first.result(), second.result()]

    attempts = [attempt for result in results for attempt in result]
    assert len(attempts) == 1
    assert attempts[0][0] == session.session_id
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


def test_active_failed_session_retry_succeeds_and_becomes_ready(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "recover_interrupted_repository_clones", lambda: [])
    session, _ = _failed_repository_session("retry-success")
    clone_calls = []

    def clone(github_url, force_clone=False):
        clone_calls.append((github_url, force_clone))
        return "repositories/example/retry-success-attempt"

    monkeypatch.setattr(main, "clone_repository", clone)

    with TestClient(main.app) as client:
        response = client.post(
            f"/api/v1/sessions/{session.session_id}/repository/retry"
        )

    assert response.status_code == 202
    assert response.json() == {
        "session_id": str(session.session_id),
        "repository_status": "CLONING",
        "message": "Repository clone retry accepted.",
    }
    assert clone_calls == [(str(session.github_url), True)]
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.READY
    assert stored.local_repository_path == "repositories/example/retry-success-attempt"


def test_failed_retry_remains_failed(isolated_database, monkeypatch):
    monkeypatch.setattr(main, "recover_interrupted_repository_clones", lambda: [])
    session, _ = _failed_repository_session("retry-fails")

    def failed_clone(github_url, force_clone=False):
        raise RuntimeError("synthetic retry failure")

    monkeypatch.setattr(main, "clone_repository", failed_clone)

    with TestClient(main.app) as client:
        response = client.post(
            f"/api/v1/sessions/{session.session_id}/repository/retry"
        )

    assert response.status_code == 202
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.FAILED
    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] is None
    assert ownership["clone_lease_expires_at"] is None


def test_retry_endpoint_returns_404_for_missing_session(isolated_database, monkeypatch):
    monkeypatch.setattr(main, "recover_interrupted_repository_clones", lambda: [])
    with TestClient(main.app) as client:
        response = client.post(f"/api/v1/sessions/{uuid4()}/repository/retry")

    assert response.status_code == 404
    assert response.json()["detail"] == "Session not found."


def test_retry_endpoint_rejects_inactive_session(isolated_database, monkeypatch):
    monkeypatch.setattr(main, "recover_interrupted_repository_clones", lambda: [])
    session, _ = _failed_repository_session("retry-expired")
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (SessionStatus.EXPIRED.value, str(session.session_id)),
        )

    with TestClient(main.app) as client:
        response = client.post(
            f"/api/v1/sessions/{session.session_id}/repository/retry"
        )

    assert response.status_code == 409
    assert response.json()["detail"] == "Session is not active."


@pytest.mark.parametrize("repository_status", ["PENDING", "CLONING", "READY"])
def test_retry_endpoint_rejects_non_failed_repository_status(
    isolated_database, monkeypatch, repository_status
):
    monkeypatch.setattr(main, "recover_interrupted_repository_clones", lambda: [])
    session = session_store.create_session(
        f"https://github.com/example/retry-not-{repository_status.lower()}"
    )
    if repository_status == "CLONING":
        assert session_store.claim_repository_clone(session.session_id) is not None
    elif repository_status == "READY":
        owner_token = session_store.claim_repository_clone(session.session_id)
        assert owner_token is not None
        assert session_store.update_repository_status(
            session.session_id,
            RepositoryStatus.READY,
            "repositories/example/ready",
            owner_token,
        )

    with TestClient(main.app) as client:
        response = client.post(
            f"/api/v1/sessions/{session.session_id}/repository/retry"
        )

    assert response.status_code == 409
    assert "only be retried" in response.json()["detail"]


def test_concurrent_retry_requests_schedule_exactly_one_attempt(isolated_database):
    session, _ = _failed_repository_session("retry-race")
    barrier = Barrier(2)

    def retry():
        background_tasks = BackgroundTasks()
        barrier.wait()
        try:
            response = main.retry_session_repository_endpoint(
                session.session_id, background_tasks
            )
            return response, background_tasks, None
        except HTTPException as error:
            return None, background_tasks, error

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(retry)
        second = executor.submit(retry)
        results = [first.result(), second.result()]

    accepted = [result for result in results if result[0] is not None]
    rejected = [result for result in results if result[2] is not None]
    scheduled_tasks = [task for _, tasks, _ in results for task in tasks.tasks]
    assert len(accepted) == 1
    assert len(rejected) == 1
    assert rejected[0][2].status_code == 409
    assert len(scheduled_tasks) == 1
    assert session_store.get_session(session.session_id).repository_status == (
        RepositoryStatus.CLONING
    )


def test_stale_owner_cannot_overwrite_retry_result(isolated_database, monkeypatch):
    session, stale_owner = _failed_repository_session("retry-stale-owner")
    background_tasks = BackgroundTasks()
    response = main.retry_session_repository_endpoint(
        session.session_id, background_tasks
    )
    retry_task = background_tasks.tasks[0]
    retry_owner = retry_task.args[2]
    assert retry_owner != stale_owner
    assert response["repository_status"] == RepositoryStatus.CLONING.value

    assert session_store.update_repository_status(
        session.session_id,
        RepositoryStatus.READY,
        "repositories/example/stale-owner",
        stale_owner,
    ) is False

    monkeypatch.setattr(
        main,
        "clone_repository",
        lambda github_url, force_clone=False: "repositories/example/retry-result",
    )
    retry_task.func(*retry_task.args, **retry_task.kwargs)

    assert session_store.get_session(session.session_id).repository_status == (
        RepositoryStatus.READY
    )
    assert session_store.update_repository_status(
        session.session_id,
        RepositoryStatus.FAILED,
        owner_token=stale_owner,
    ) is False


def test_retry_scheduling_failure_restores_failed_status(isolated_database):
    session, _ = _failed_repository_session("retry-schedule-failure")

    class RejectedBackgroundTasks:
        def add_task(self, *args, **kwargs):
            raise RuntimeError("synthetic scheduling failure")

    with pytest.raises(HTTPException) as error:
        main.retry_session_repository_endpoint(
            session.session_id, RejectedBackgroundTasks()
        )

    assert error.value.status_code == 503
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.FAILED
    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] is None
    assert ownership["clone_lease_expires_at"] is None


def test_lifespan_recovers_pending_and_expired_lease_clone_attempts(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 60)
    pending_session = session_store.create_session(
        "https://github.com/example/startup-pending"
    )
    stale_session = session_store.create_session(
        "https://github.com/example/startup-stale"
    )
    stale_owner = session_store.claim_repository_clone(stale_session.session_id)
    assert stale_owner is not None
    expired_lease = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    valid_session = session_store.create_session(
        "https://github.com/example/startup-valid"
    )
    valid_owner = session_store.claim_repository_clone(valid_session.session_id)
    assert valid_owner is not None
    expired_session = session_store.create_session(
        "https://github.com/example/startup-expired"
    )
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET clone_lease_expires_at = ? WHERE session_id = ?",
            (expired_lease, str(stale_session.session_id)),
        )
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (SessionStatus.EXPIRED.value, str(expired_session.session_id)),
        )

    cloned_urls = []
    completion_count = 0
    completion_lock = Lock()
    clone_statuses_completed = Event()
    actual_update = main.update_repository_status

    def clone(github_url, force_clone=False):
        cloned_urls.append((github_url, force_clone))
        return f"repositories/{github_url.rsplit('/', 1)[-1]}"

    def tracked_update(session_id, status, local_repository_path="", owner_token=None):
        nonlocal completion_count
        updated = actual_update(
            session_id,
            status,
            local_repository_path,
            owner_token,
        )
        if updated and status in {RepositoryStatus.READY, RepositoryStatus.FAILED}:
            with completion_lock:
                completion_count += 1
                if completion_count == 2:
                    clone_statuses_completed.set()
        return updated

    monkeypatch.setattr(main, "clone_repository", clone)
    monkeypatch.setattr(main, "update_repository_status", tracked_update)

    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert clone_statuses_completed.wait(timeout=5)

    assert set(cloned_urls) == {
        (str(pending_session.github_url), True),
        (str(stale_session.github_url), True),
    }
    assert session_store.get_session(pending_session.session_id).repository_status == (
        RepositoryStatus.READY
    )
    assert session_store.get_session(stale_session.session_id).repository_status == (
        RepositoryStatus.READY
    )
    assert session_store.get_session(valid_session.session_id).repository_status == (
        RepositoryStatus.CLONING
    )
    assert session_store.get_session(expired_session.session_id).status == (
        SessionStatus.EXPIRED
    )


def test_startup_recovery_failure_does_not_prevent_application_startup(
    isolated_database, monkeypatch, caplog
):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 60)

    def fail_recovery():
        raise RuntimeError("synthetic recovery failure")

    monkeypatch.setattr(main, "recover_interrupted_repository_clones", fail_recovery)

    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200

    assert "repository_clone_startup_recovery_failed" in caplog.text


def test_recovery_clone_does_not_treat_existing_directory_as_success(
    isolated_repository_directory, monkeypatch
):
    existing_repository = isolated_repository_directory / "example" / "existing"
    existing_repository.mkdir(parents=True)
    (existing_repository / "partial-file").write_text("partial clone")
    commands = []

    def record_clone(command, **kwargs):
        commands.append(command)

    monkeypatch.setattr(repository_tools.subprocess, "run", record_clone)

    recovered_path = repository_tools.clone_repository(
        "https://github.com/example/existing", force_clone=True
    )

    assert len(commands) == 1
    assert Path(commands[0][-1]) != existing_repository
    assert Path(recovered_path) == Path(commands[0][-1])
    assert existing_repository.joinpath("partial-file").read_text() == "partial clone"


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
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (session_status.value, str(session.session_id)),
        )

    updated = session_store.update_repository_status(
        session.session_id,
        RepositoryStatus.READY,
        "repositories/example/inactive",
        owner_token,
    )

    stored = session_store.get_session(session.session_id)
    assert updated is False
    assert stored.status == session_status
    assert stored.repository_status == RepositoryStatus.CLONING
    assert stored.local_repository_path == ""


@pytest.mark.parametrize(
    "terminal_status", [RepositoryStatus.READY, RepositoryStatus.FAILED]
)
def test_different_owner_cannot_finish_clone_attempt(
    isolated_database, terminal_status
):
    session = session_store.create_session("https://github.com/example/wrong-owner")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None

    updated = session_store.update_repository_status(
        session.session_id,
        terminal_status,
        "repositories/example/wrong-owner",
        uuid4(),
    )

    assert updated is False
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.CLONING
    assert stored.local_repository_path == ""
    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] == str(owner_token)
    assert ownership["clone_lease_expires_at"] is not None


@pytest.mark.parametrize(
    "terminal_status", [RepositoryStatus.READY, RepositoryStatus.FAILED]
)
def test_correct_owner_finishes_clone_and_clears_ownership(
    isolated_database, terminal_status
):
    session = session_store.create_session("https://github.com/example/right-owner")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    repository_path = (
        "repositories/example/right-owner"
        if terminal_status == RepositoryStatus.READY
        else ""
    )

    updated = session_store.update_repository_status(
        session.session_id,
        terminal_status,
        repository_path,
        owner_token,
    )

    assert updated is True
    stored = session_store.get_session(session.session_id)
    assert stored.status == SessionStatus.ACTIVE
    assert stored.repository_status == terminal_status
    assert stored.local_repository_path == repository_path
    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] is None
    assert ownership["clone_lease_expires_at"] is None


def test_valid_owner_can_renew_unexpired_clone_lease(isolated_database):
    session = session_store.create_session("https://github.com/example/renew-valid")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    with closing(session_store._connect()) as connection:
        old_expiry = connection.execute(
            "SELECT clone_lease_expires_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["clone_lease_expires_at"]

    assert session_store.renew_repository_clone_lease(
        session.session_id, owner_token
    ) is True

    with closing(session_store._connect()) as connection:
        new_expiry = connection.execute(
            "SELECT clone_lease_expires_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["clone_lease_expires_at"]
    assert datetime.fromisoformat(new_expiry) > datetime.fromisoformat(old_expiry)


def test_wrong_owner_cannot_renew_clone_lease(isolated_database):
    session = session_store.create_session("https://github.com/example/renew-wrong")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    with closing(session_store._connect()) as connection:
        old_expiry = connection.execute(
            "SELECT clone_lease_expires_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["clone_lease_expires_at"]

    assert session_store.renew_repository_clone_lease(
        session.session_id, uuid4()
    ) is False

    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] == str(owner_token)
    assert ownership["clone_lease_expires_at"] == old_expiry


def test_expired_clone_lease_cannot_be_renewed(isolated_database):
    session = session_store.create_session("https://github.com/example/renew-expired")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    expired_at = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET clone_lease_expires_at = ? WHERE session_id = ?",
            (expired_at, str(session.session_id)),
        )

    assert session_store.renew_repository_clone_lease(
        session.session_id, owner_token
    ) is False
    with closing(session_store._connect()) as connection:
        stored_expiry = connection.execute(
            "SELECT clone_lease_expires_at FROM sessions WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()["clone_lease_expires_at"]
    assert stored_expiry == expired_at


@pytest.mark.parametrize("session_status", [SessionStatus.EXPIRED, SessionStatus.ENDED])
def test_inactive_session_cannot_renew_clone_lease(isolated_database, session_status):
    session = session_store.create_session("https://github.com/example/renew-inactive")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (session_status.value, str(session.session_id)),
        )

    assert session_store.renew_repository_clone_lease(
        session.session_id, owner_token
    ) is False


def test_matching_owner_cannot_finish_after_clone_lease_expires(isolated_database):
    session = session_store.create_session("https://github.com/example/stale-owner")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET clone_lease_expires_at = ? WHERE session_id = ?",
            (
                (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
                str(session.session_id),
            ),
        )

    updated = session_store.update_repository_status(
        session.session_id,
        RepositoryStatus.READY,
        "repositories/example/stale-owner",
        owner_token,
    )
    assert updated is False
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.CLONING
    assert stored.local_repository_path == ""


@pytest.mark.parametrize("clone_fails", [False, True])
def test_long_running_clone_renews_then_stops_renewal(
    isolated_database, monkeypatch, clone_fails
):
    monkeypatch.setattr(main, "REPOSITORY_CLONE_LEASE_RENEW_INTERVAL_SECONDS", 0.01)
    session = session_store.create_session("https://github.com/example/renew-running")
    renewal_completed = Event()
    renew_calls = []
    renewal_threads = []
    actual_renew = session_store.renew_repository_clone_lease
    actual_thread = main.Thread

    def tracked_renew(session_id, owner_token):
        result = actual_renew(session_id, owner_token)
        renew_calls.append(result)
        if result:
            renewal_completed.set()
        return result

    def tracked_thread(*args, **kwargs):
        thread = actual_thread(*args, **kwargs)
        renewal_threads.append(thread)
        return thread

    def running_clone(github_url):
        assert renewal_completed.wait(timeout=5)
        if clone_fails:
            raise RuntimeError("synthetic clone failure after renewal")
        return "repositories/example/renew-running"

    monkeypatch.setattr(main, "renew_repository_clone_lease", tracked_renew)
    monkeypatch.setattr(main, "Thread", tracked_thread)
    monkeypatch.setattr(main, "clone_repository", running_clone)

    main.clone_repository_for_session(session.session_id, session.github_url)

    assert renew_calls and all(renew_calls)
    assert len(renewal_threads) == 1
    assert not renewal_threads[0].is_alive()
    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == (
        RepositoryStatus.FAILED if clone_fails else RepositoryStatus.READY
    )
    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] is None
    assert ownership["clone_lease_expires_at"] is None


@pytest.mark.parametrize("clone_fails", [False, True])
def test_failed_renewal_prevents_clone_terminal_status_update(
    isolated_database, monkeypatch, clone_fails
):
    monkeypatch.setattr(main, "REPOSITORY_CLONE_LEASE_RENEW_INTERVAL_SECONDS", 0.01)
    session = session_store.create_session("https://github.com/example/renew-lost")
    renewal_rejected = Event()

    def reject_renewal(session_id, owner_token):
        renewal_rejected.set()
        return False

    def clone_after_rejection(github_url):
        assert renewal_rejected.wait(timeout=5)
        if clone_fails:
            raise RuntimeError("synthetic clone failure after lost lease")
        return "repositories/example/renew-lost"

    monkeypatch.setattr(main, "renew_repository_clone_lease", reject_renewal)
    monkeypatch.setattr(main, "clone_repository", clone_after_rejection)

    main.clone_repository_for_session(session.session_id, session.github_url)

    stored = session_store.get_session(session.session_id)
    assert stored.repository_status == RepositoryStatus.CLONING
    assert stored.local_repository_path == ""
    with closing(session_store._connect()) as connection:
        ownership = connection.execute(
            """SELECT clone_owner_token, clone_lease_expires_at
               FROM sessions WHERE session_id = ?""",
            (str(session.session_id),),
        ).fetchone()
    assert ownership["clone_owner_token"] is not None
    assert ownership["clone_lease_expires_at"] is not None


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
