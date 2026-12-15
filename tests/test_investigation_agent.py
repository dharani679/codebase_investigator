import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from app.agents import investigation_agent


class InvestigationConversationHistoryTests(unittest.TestCase):
    def run_investigation_and_capture_contents(
        self,
        conversation_history: list[dict[str, str]] | None = None,
        *,
        omit_history: bool = False,
    ) -> list[types.Content]:
        captured_contents: list[list[types.Content]] = []

        def generate_content(**kwargs: object) -> SimpleNamespace:
            captured_contents.append(list(kwargs["contents"]))
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=types.Content(
                            role="model",
                            parts=[types.Part(text="Answer")],
                        )
                    )
                ],
                text="Answer",
            )

        with patch.object(
            investigation_agent.client.models,
            "generate_content",
            side_effect=generate_content,
        ):
            arguments: dict[str, object] = {
                "repo_path": "repository",
                "question": "Current question?",
                "deadline": time.monotonic() + 30,
            }
            if not omit_history:
                arguments["conversation_history"] = conversation_history
            answer = investigation_agent.investigate_repository(**arguments)

        self.assertEqual(answer, "Answer")
        return captured_contents[0]

    @staticmethod
    def content_text(content: types.Content) -> str:
        return "".join(part.text or "" for part in content.parts or [])

    def test_empty_history_preserves_single_current_question_input(self) -> None:
        contents = self.run_investigation_and_capture_contents([])

        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0].role, "user")
        self.assertEqual(self.content_text(contents[0]), "Repository path: repository\nQuestion: Current question?")

    def test_stored_assistant_role_is_converted_to_model(self) -> None:
        contents = self.run_investigation_and_capture_contents(
            [
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ]
        )

        self.assertEqual([content.role for content in contents], ["user", "model", "user"])
        self.assertEqual(self.content_text(contents[0]), "Earlier question")
        self.assertEqual(self.content_text(contents[1]), "Earlier answer")

    def test_previous_messages_precede_current_question_exactly_once(self) -> None:
        contents = self.run_investigation_and_capture_contents(
            [{"role": "user", "content": "Earlier question"}]
        )

        current_question_text = "Repository path: repository\nQuestion: Current question?"
        self.assertEqual(self.content_text(contents[-1]), current_question_text)
        self.assertEqual(
            sum(self.content_text(content) == current_question_text for content in contents),
            1,
        )

    def test_omitted_history_preserves_existing_behavior(self) -> None:
        contents = self.run_investigation_and_capture_contents(omit_history=True)

        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0].role, "user")
        self.assertEqual(self.content_text(contents[0]), "Repository path: repository\nQuestion: Current question?")


if __name__ == "__main__":
    unittest.main()
