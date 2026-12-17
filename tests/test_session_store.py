import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from app.storage import session_store


class ConversationStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parent
        )
        self.database_path = Path(self.temp_directory.name) / "sessions.db"
        self.database_path_patch = patch.object(
            session_store,
            "DATABASE_PATH",
            self.database_path,
        )
        self.database_path_patch.start()
        self.session = session_store.create_session(
            "https://github.com/example/repository"
        )

    def tearDown(self) -> None:
        self.database_path_patch.stop()
        self.temp_directory.cleanup()

    def test_saves_user_and_assistant_messages(self) -> None:
        user_message_id = session_store.save_conversation_message(
            self.session.session_id,
            "user",
            "Where is authentication handled?",
        )
        assistant_message_id = session_store.save_conversation_message(
            self.session.session_id,
            "assistant",
            "Authentication is handled in the auth module.",
        )

        messages = session_store.get_conversation_messages(self.session.session_id)

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["message_id"], str(user_message_id))
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["message_id"], str(assistant_message_id))
        self.assertEqual(messages[1]["role"], "assistant")

    def test_retrieves_messages_in_chronological_order(self) -> None:
        session_store.save_conversation_message(
            self.session.session_id, "user", "First"
        )
        session_store.save_conversation_message(
            self.session.session_id, "assistant", "Second"
        )

        messages = session_store.get_conversation_messages(self.session.session_id)

        timestamps = [message["created_at"] for message in messages]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertEqual([message["content"] for message in messages], ["First", "Second"])

    def test_recent_history_is_empty_without_complete_turns(self) -> None:
        self.assertEqual(
            session_store.get_recent_conversation_messages(self.session.session_id),
            [],
        )

    def test_recent_history_below_limit_returns_complete_turns(self) -> None:
        session_store.save_conversation_message(self.session.session_id, "user", "Q1")
        session_store.save_conversation_message(self.session.session_id, "assistant", "A1")

        messages = session_store.get_recent_conversation_messages(
            self.session.session_id, turn_limit=3
        )

        self.assertEqual([message["content"] for message in messages], ["Q1", "A1"])

    def test_recent_history_limits_turns_and_preserves_chronological_order(self) -> None:
        for index in range(1, 5):
            session_store.save_conversation_message(
                self.session.session_id, "user", f"Q{index}"
            )
            session_store.save_conversation_message(
                self.session.session_id, "assistant", f"A{index}"
            )

        messages = session_store.get_recent_conversation_messages(
            self.session.session_id, turn_limit=2
        )

        self.assertEqual(
            [message["content"] for message in messages], ["Q3", "A3", "Q4", "A4"]
        )
        # Retrieval is bounded; the complete transcript remains in SQLite.
        self.assertEqual(len(session_store.get_conversation_messages(self.session.session_id)), 8)

    def test_recent_history_skips_incomplete_turns(self) -> None:
        session_store.save_conversation_message(self.session.session_id, "user", "Unanswered")
        session_store.save_conversation_message(self.session.session_id, "user", "Q1")
        session_store.save_conversation_message(self.session.session_id, "assistant", "A1")
        session_store.save_conversation_message(self.session.session_id, "user", "Still unanswered")

        messages = session_store.get_recent_conversation_messages(
            self.session.session_id, turn_limit=2
        )

        self.assertEqual([message["content"] for message in messages], ["Q1", "A1"])

    def test_messages_are_isolated_between_sessions(self) -> None:
        other_session = session_store.create_session(
            "https://github.com/example/another-repository"
        )
        session_store.save_conversation_message(
            self.session.session_id, "user", "First session"
        )
        session_store.save_conversation_message(
            other_session.session_id, "user", "Second session"
        )

        first_messages = session_store.get_conversation_messages(self.session.session_id)
        second_messages = session_store.get_conversation_messages(other_session.session_id)

        self.assertEqual([message["content"] for message in first_messages], ["First session"])
        self.assertEqual([message["content"] for message in second_messages], ["Second session"])

    def test_rejects_invalid_roles(self) -> None:
        with self.assertRaises(ValueError):
            session_store.save_conversation_message(
                self.session.session_id, "system", "Not allowed"
            )

    def test_enforces_session_foreign_key(self) -> None:
        with self.assertRaises(sqlite3.IntegrityError):
            session_store.save_conversation_message(
                uuid4(), "user", "No matching session"
            )


if __name__ == "__main__":
    unittest.main()
