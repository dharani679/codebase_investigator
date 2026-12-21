from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

from app.storage import session_store


@pytest.fixture
def isolated_database(monkeypatch):
    database_path = Path(__file__).parent / f"sqlite-config-{uuid4()}.db"
    monkeypatch.setattr(session_store, "DATABASE_PATH", database_path)
    try:
        yield database_path
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()


def _initialize_one_connection():
    connection = session_store._connect()
    try:
        session_store._initialize_database(connection)
        return (
            connection.execute("PRAGMA journal_mode").fetchone()[0],
            connection.execute("PRAGMA foreign_keys").fetchone()[0],
            connection.execute("PRAGMA busy_timeout").fetchone()[0],
            connection.in_transaction,
        )
    finally:
        connection.close()


def test_new_connections_enable_foreign_keys_and_busy_timeout(isolated_database):
    with closing(session_store._connect()) as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert (
            connection.execute("PRAGMA busy_timeout").fetchone()[0]
            == session_store.SQLITE_BUSY_TIMEOUT_MS
        )


def test_initialization_enables_wal_without_open_transaction(isolated_database):
    with closing(session_store._connect()) as connection:
        session_store._initialize_database(connection)
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert connection.in_transaction is False


def test_existing_rows_survive_wal_initialization(isolated_database):
    session = session_store.create_session("https://github.com/example/repository")
    turn_id, owner_token = session_store.begin_conversation_turn(
        session.session_id, "Existing question stays in the database"
    )
    session_store.complete_conversation_turn(
        session.session_id, turn_id, owner_token, "Existing answer stays in the database"
    )

    with closing(session_store._connect()) as connection:
        session_store._initialize_database(connection)
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"

    messages = session_store.get_conversation_messages(session.session_id)
    assert [message["content"] for message in messages] == [
        "Existing question stays in the database",
        "Existing answer stays in the database",
    ]


def test_concurrent_initialization_reads_and_writes_are_safe(isolated_database):
    def initialize_and_check(_):
        return _initialize_one_connection()

    with ThreadPoolExecutor(max_workers=6) as executor:
        configuration = list(executor.map(initialize_and_check, range(6)))
    assert all(mode.lower() == "wal" for mode, _, _, _ in configuration)
    assert all(foreign_keys == 1 for _, foreign_keys, _, _ in configuration)
    assert all(
        busy_timeout == session_store.SQLITE_BUSY_TIMEOUT_MS
        for _, _, busy_timeout, _ in configuration
    )
    assert all(not in_transaction for _, _, _, in_transaction in configuration)

    base_session = session_store.create_session(
        "https://github.com/example/base-repository"
    )

    def create_session(index):
        return session_store.create_session(
            f"https://github.com/example/concurrent-{index}"
        ).session_id

    def read_base_session(_):
        return session_store.get_session(base_session.session_id).session_id

    with ThreadPoolExecutor(max_workers=8) as executor:
        writes = list(executor.map(create_session, range(8)))
        reads = list(executor.map(read_base_session, range(8)))

    assert len(set(writes)) == 8
    assert all(session_id == base_session.session_id for session_id in reads)
