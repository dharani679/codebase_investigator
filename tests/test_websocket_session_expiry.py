from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Lock
from time import sleep
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import main
from app.schemas.session import RepositoryStatus, SessionStatus
from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"websocket-expiry-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _ready_session():
    session = session_store.create_session("https://github.com/example/websocket")
    owner_token = session_store.claim_repository_clone(session.session_id)
    assert owner_token is not None
    assert session_store.update_repository_status(
        session.session_id,
        RepositoryStatus.READY,
        "repositories/example/websocket",
        owner_token,
    )
    return session


def _receive_connection_prelude(websocket, session):
    assert websocket.receive_json() == {
        "session_id": str(session.session_id),
        "repository_status": RepositoryStatus.READY.value,
    }
    assert websocket.receive_json() == {"type": "history", "messages": []}


def _set_status(session_id, status):
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET status = ? WHERE session_id = ?",
            (status.value, str(session_id)),
        )


def _set_old_activity(session_id):
    old_activity = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    with closing(session_store._connect()) as connection, connection:
        connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
            (old_activity, str(session_id)),
        )


def test_reconnecting_websocket_receives_completed_history_in_chronological_order(
    isolated_database,
):
    session = _ready_session()
    expected_messages = []
    for question, answer in (
        ("First previous question", "First previous answer"),
        ("Second previous question", "Second previous answer"),
    ):
        turn_id, owner_token = session_store.begin_conversation_turn(
            session.session_id, question
        )
        session_store.complete_conversation_turn(
            session.session_id, turn_id, owner_token, answer
        )
        expected_messages.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )

    failed_turn_id, failed_owner = session_store.begin_conversation_turn(
        session.session_id, "Failed question"
    )
    session_store.fail_conversation_turn(
        session.session_id, failed_turn_id, failed_owner, status="FAILED"
    )
    timed_out_turn_id, timed_out_owner = session_store.begin_conversation_turn(
        session.session_id, "Timed out question"
    )
    session_store.fail_conversation_turn(
        session.session_id, timed_out_turn_id, timed_out_owner, status="TIMED_OUT"
    )
    session_store.begin_conversation_turn(
        session.session_id, "Pending question"
    )

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            assert websocket.receive_json() == {
                "session_id": str(session.session_id),
                "repository_status": RepositoryStatus.READY.value,
            }
            history = websocket.receive_json()

    assert history == {"type": "history", "messages": expected_messages}
    assert all(
        "turn_id" not in message and "lease_owner_token" not in message
        for message in history["messages"]
    )
    assert "Pending question" not in {
        message["content"] for message in history["messages"]
    }
    assert "Failed question" not in {
        message["content"] for message in history["messages"]
    }
    assert "Timed out question" not in {
        message["content"] for message in history["messages"]
    }


def test_new_session_websocket_returns_empty_history(isolated_database):
    session = _ready_session()

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)


def test_invalid_session_id_cannot_receive_conversation_history(isolated_database):
    with TestClient(main.app) as client:
        with pytest.raises(WebSocketDisconnect) as disconnect:
            with client.websocket_connect("/api/v1/sessions/not-a-uuid/ws"):
                pass

    assert disconnect.value.code == 1008


@pytest.mark.parametrize("status", [SessionStatus.EXPIRED, SessionStatus.ENDED])
def test_websocket_rejects_inactive_session_at_connect(
    isolated_database, monkeypatch, status
):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 0.01)
    session = _ready_session()
    _set_status(session.session_id, status)

    with TestClient(main.app) as client:
        with pytest.raises(WebSocketDisconnect) as disconnect:
            with client.websocket_connect(
                f"/api/v1/sessions/{session.session_id}/ws"
            ):
                pass

    assert disconnect.value.code == 1008


def test_idle_websocket_closes_after_session_expires(isolated_database, monkeypatch):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 0.01)
    session = _ready_session()

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            _set_status(session.session_id, SessionStatus.EXPIRED)
            with pytest.raises(WebSocketDisconnect) as disconnect:
                websocket.receive_json()

    assert disconnect.value.code == 1008


def test_question_after_expiry_is_rejected_without_turn_or_investigation(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 30)
    session = _ready_session()
    investigate_called = False

    def investigate(*args, **kwargs):
        nonlocal investigate_called
        investigate_called = True
        return "should not be called"

    monkeypatch.setattr(main, "investigate_repository", investigate)

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            _set_status(session.session_id, SessionStatus.EXPIRED)
            websocket.send_json({"type": "question", "question": "Explain this"})
            error = websocket.receive_json()

    assert error["type"] == "error"
    assert "active session" in error["message"]
    assert not investigate_called
    assert session_store.get_recent_conversation_messages(session.session_id) == []
    with closing(session_store._connect()) as connection:
        turn_count = connection.execute(
            "SELECT COUNT(*) FROM conversation_turns WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchone()[0]
    assert turn_count == 0


def test_normal_question_and_response_work_while_monitor_runs(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 0.01)
    session = _ready_session()
    calls = []

    def investigate(repository_path, question, **kwargs):
        calls.append((repository_path, question))
        return "Normal answer"

    monkeypatch.setattr(main, "investigate_repository", investigate)
    monkeypatch.setattr(main, "update_conversation_summary", lambda session_id: None)

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            websocket.send_json({"type": "question", "question": "Normal question"})
            response = websocket.receive_json()

    assert response == {"type": "response", "answer": "Normal answer"}
    assert calls == [("repositories/example/websocket", "Normal question")]


def test_monitor_stops_after_client_disconnect(isolated_database, monkeypatch):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 0.01)
    session = _ready_session()
    calls = 0
    calls_lock = Lock()
    second_check = Event()
    original_get_session = main.get_session

    def tracked_get_session(session_id):
        nonlocal calls
        with calls_lock:
            calls += 1
            if calls >= 2:
                second_check.set()
        return original_get_session(session_id)

    monkeypatch.setattr(main, "get_session", tracked_get_session)

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            assert second_check.wait(timeout=2)
            websocket.close()

        sleep(0.05)
        with calls_lock:
            after_disconnect = calls
        sleep(0.05)
        with calls_lock:
            assert calls == after_disconnect


def test_disconnected_client_investigation_completes_and_is_available_after_reconnect(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 30)
    session = _ready_session()
    investigation_started = Event()
    finish_investigation = Event()
    turn_completed = Event()
    investigation_calls = []
    original_complete = main.complete_conversation_turn

    def investigate(repository_path, question, **kwargs):
        investigation_calls.append(question)
        investigation_started.set()
        assert finish_investigation.wait(timeout=5)
        return "Answer persisted after disconnect"

    def track_completion(*args, **kwargs):
        result = original_complete(*args, **kwargs)
        turn_completed.set()
        return result

    monkeypatch.setattr(main, "investigate_repository", investigate)
    monkeypatch.setattr(main, "complete_conversation_turn", track_completion)
    monkeypatch.setattr(main, "update_conversation_summary", lambda session_id: None)

    question = "Question asked before disconnect"
    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            websocket.send_json({"type": "question", "question": question})
            assert investigation_started.wait(timeout=2)
            websocket.close()

        # Exiting the socket context cancels its handler in TestClient. The
        # lifespan-owned investigation must remain active independently.
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as reconnect:
            _receive_connection_prelude(reconnect, session)
            reconnect.send_json({"type": "question", "question": question})
            error = reconnect.receive_json()
            assert error["type"] == "error"
            assert "pending" in error["message"].lower()

        assert investigation_calls == [question]
        finish_investigation.set()
        assert turn_completed.wait(timeout=2)

        # A later reconnect receives the persisted completed pair in order.
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as reconnect:
            assert reconnect.receive_json() == {
                "session_id": str(session.session_id),
                "repository_status": RepositoryStatus.READY.value,
            }
            assert reconnect.receive_json() == {
                "type": "history",
                "messages": [
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "content": "Answer persisted after disconnect",
                    },
                ],
            }

    with closing(session_store._connect()) as connection:
        turn_rows = connection.execute(
            "SELECT status FROM conversation_turns WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchall()
        message_rows = connection.execute(
            """SELECT role, content FROM conversation_messages
               WHERE session_id = ? ORDER BY created_at ASC, rowid ASC""",
            (str(session.session_id),),
        ).fetchall()

    assert [row["status"] for row in turn_rows] == ["COMPLETED"]
    assert [(row["role"], row["content"]) for row in message_rows] == [
        ("user", question),
        ("assistant", "Answer persisted after disconnect"),
    ]
    assert investigation_calls == [question]


def test_disconnected_client_investigation_failure_marks_turn_failed(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 30)
    session = _ready_session()
    investigation_started = Event()
    finish_investigation = Event()
    turn_failed = Event()
    original_fail = main.fail_conversation_turn

    def investigate(repository_path, question, **kwargs):
        investigation_started.set()
        assert finish_investigation.wait(timeout=5)
        raise RuntimeError("controlled investigation failure")

    def track_failure(*args, **kwargs):
        result = original_fail(*args, **kwargs)
        turn_failed.set()
        return result

    monkeypatch.setattr(main, "investigate_repository", investigate)
    monkeypatch.setattr(main, "fail_conversation_turn", track_failure)

    question = "Question whose investigation fails after disconnect"
    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            websocket.send_json({"type": "question", "question": question})
            assert investigation_started.wait(timeout=2)
            websocket.close()

        finish_investigation.set()
        assert turn_failed.wait(timeout=2)

        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)

    with closing(session_store._connect()) as connection:
        turn_rows = connection.execute(
            "SELECT status FROM conversation_turns WHERE session_id = ?",
            (str(session.session_id),),
        ).fetchall()
        message_rows = connection.execute(
            """SELECT role, content FROM conversation_messages
               WHERE session_id = ? ORDER BY created_at ASC, rowid ASC""",
            (str(session.session_id),),
        ).fetchall()

    assert [row["status"] for row in turn_rows] == ["FAILED"]
    assert [(row["role"], row["content"]) for row in message_rows] == [
        ("user", question),
    ]
    assert session_store.get_recent_conversation_messages(session.session_id) == []


def test_investigation_finishes_safely_while_valid_lease_blocks_expiry(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 0.01)
    session = _ready_session()
    investigation_started = Event()
    finish_investigation = Event()

    def investigate(repository_path, question, **kwargs):
        investigation_started.set()
        assert finish_investigation.wait(timeout=5)
        return "Completed answer"

    monkeypatch.setattr(main, "investigate_repository", investigate)
    monkeypatch.setattr(main, "update_conversation_summary", lambda session_id: None)

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            websocket.send_json({"type": "question", "question": "Slow question"})
            assert investigation_started.wait(timeout=2)
            _set_old_activity(session.session_id)
            assert session_store.expire_inactive_sessions() == []
            assert session_store.get_session(session.session_id).status == SessionStatus.ACTIVE
            finish_investigation.set()
            response = websocket.receive_json()

    assert response == {"type": "response", "answer": "Completed answer"}


def test_actual_expiry_closes_open_socket_preserves_data_and_rejects_late_completion(
    isolated_database, monkeypatch
):
    monkeypatch.setattr(main, "WEBSOCKET_SESSION_STATUS_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(session_store, "SESSION_INACTIVITY_TIMEOUT_SECONDS", 60)
    session = _ready_session()
    late_investigation_started = Event()
    finish_late_investigation = Event()
    late_turn_failed = Event()

    def investigate(repository_path, question, **kwargs):
        if question == "Completed question":
            return "Completed answer"
        late_investigation_started.set()
        assert finish_late_investigation.wait(timeout=5)
        return "Late investigation answer"

    monkeypatch.setattr(main, "investigate_repository", investigate)
    monkeypatch.setattr(main, "update_conversation_summary", lambda session_id: None)
    original_fail_turn = main.fail_conversation_turn

    def track_failed_turn(*args, **kwargs):
        original_fail_turn(*args, **kwargs)
        late_turn_failed.set()

    monkeypatch.setattr(main, "fail_conversation_turn", track_failed_turn)

    with TestClient(main.app) as client:
        with client.websocket_connect(
            f"/api/v1/sessions/{session.session_id}/ws"
        ) as websocket:
            _receive_connection_prelude(websocket, session)
            websocket.send_json(
                {"type": "question", "question": "Completed question"}
            )
            assert websocket.receive_json() == {
                "type": "response",
                "answer": "Completed answer",
            }

            with closing(session_store._connect()) as connection:
                completed_turn_id = connection.execute(
                    """SELECT turn_id FROM conversation_turns
                       WHERE session_id = ? AND status = 'COMPLETED'""",
                    (str(session.session_id),),
                ).fetchone()["turn_id"]
            assert session_store.save_conversation_summary(
                session.session_id,
                "Stored summary",
                UUID(completed_turn_id),
                1,
            )

            websocket.send_json(
                {"type": "question", "question": "Question still investigating"}
            )
            assert late_investigation_started.wait(timeout=2)
            with closing(session_store._connect()) as connection:
                pending_turn_id = connection.execute(
                    """SELECT turn_id FROM conversation_turns
                       WHERE session_id = ? AND status = 'PENDING'""",
                    (str(session.session_id),),
                ).fetchone()["turn_id"]

            _set_old_activity(session.session_id)
            # At this controlled future time the pending lease is expired, while
            # it is still valid against the real clock used by turn completion.
            expiry_time = datetime.now(timezone.utc) + timedelta(minutes=6)
            assert session_store.expire_inactive_sessions(expiry_time) == [
                session.session_id
            ]
            assert session_store.get_session(session.session_id).status == SessionStatus.EXPIRED

            with pytest.raises(WebSocketDisconnect) as disconnect:
                websocket.receive_json()
            assert disconnect.value.code == 1008

            finish_late_investigation.set()
            assert late_turn_failed.wait(timeout=2)

        with pytest.raises(WebSocketDisconnect) as reconnect_disconnect:
            with client.websocket_connect(
                f"/api/v1/sessions/{session.session_id}/ws"
            ):
                pass
        assert reconnect_disconnect.value.code == 1008

    with pytest.raises(ValueError, match="active session"):
        session_store.begin_conversation_turn(session.session_id, "New question")

    messages = session_store.get_conversation_messages(session.session_id)
    assert [(message["role"], message["content"]) for message in messages] == [
        ("user", "Completed question"),
        ("assistant", "Completed answer"),
        ("user", "Question still investigating"),
    ]
    assert session_store.get_conversation_summary(session.session_id)["summary_text"] == (
        "Stored summary"
    )
    with closing(session_store._connect()) as connection:
        turns = connection.execute(
            """SELECT turn_sequence, status FROM conversation_turns
               WHERE session_id = ? ORDER BY turn_sequence""",
            (str(session.session_id),),
        ).fetchall()
        late_assistant_count = connection.execute(
            """SELECT COUNT(*) FROM conversation_messages
               WHERE turn_id = ? AND role = 'assistant'""",
            (pending_turn_id,),
        ).fetchone()[0]

    assert [(turn["turn_sequence"], turn["status"]) for turn in turns] == [
        (1, "COMPLETED"),
        (2, "FAILED"),
    ]
    assert late_assistant_count == 0
