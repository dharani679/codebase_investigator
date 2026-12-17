import time
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from app.agents import investigation_agent


class InvestigationConversationHistoryTests(unittest.TestCase):
    current_question = "Current question?"

    def run_investigation_and_capture_contents(
        self,
        conversation_history: list[dict[str, str]] | None = None,
        *,
        token_budget: int = 100,
        token_count_side_effect: object = None,
    ) -> tuple[list[types.Content], object]:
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

        count_tokens = patch.object(
            investigation_agent.client.models,
            "count_tokens",
            side_effect=token_count_side_effect or self.count_words,
        )
        with (
            count_tokens as count_mock,
            patch.object(
                investigation_agent.client.models,
                "generate_content",
                side_effect=generate_content,
            ),
            patch.object(
                investigation_agent,
                "CONVERSATION_HISTORY_TOKEN_BUDGET",
                token_budget,
            ),
        ):
            answer = investigation_agent.investigate_repository(
                "repository",
                self.current_question,
                deadline=time.monotonic() + 30,
                conversation_history=conversation_history,
            )

        self.assertEqual(answer, "Answer")
        return captured_contents[0], count_mock

    @staticmethod
    def content_text(content: types.Content) -> str:
        return "".join(part.text or "" for part in content.parts or [])

    @classmethod
    def count_words(cls, **kwargs: object) -> SimpleNamespace:
        contents = kwargs["contents"]
        total_tokens = sum(
            len(cls.content_text(content).split()) for content in contents
        )
        return SimpleNamespace(total_tokens=total_tokens)

    @staticmethod
    def make_turn(question: str, answer: str) -> list[dict[str, str]]:
        return [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]

    def test_history_within_budget_is_retained(self) -> None:
        history = self.make_turn("Question one", "Answer one")

        contents, count_mock = self.run_investigation_and_capture_contents(
            history, token_budget=4
        )

        self.assertEqual([item.role for item in contents], ["user", "model", "user"])
        self.assertEqual(count_mock.call_count, 1)

    def test_over_budget_history_keeps_most_recent_complete_turns(self) -> None:
        history = (
            self.make_turn("Question one", "Answer one")
            + self.make_turn("Question two", "Answer two")
            + self.make_turn("Question three", "Answer three")
        )

        contents, _ = self.run_investigation_and_capture_contents(
            history, token_budget=8
        )

        self.assertEqual(
            [self.content_text(item) for item in contents],
            [
                "Question two",
                "Answer two",
                "Question three",
                "Answer three",
                "Repository path: repository\nQuestion: Current question?",
            ],
        )

    def test_selected_turns_are_chronological(self) -> None:
        history = self.make_turn("Older", "Older answer") + self.make_turn(
            "Newer", "Newer answer"
        )

        contents, _ = self.run_investigation_and_capture_contents(
            history, token_budget=20
        )

        self.assertEqual(
            [self.content_text(item) for item in contents[:4]],
            ["Older", "Older answer", "Newer", "Newer answer"],
        )

    def test_oversized_newest_turn_excludes_older_turns(self) -> None:
        history = self.make_turn("Old", "Old answer") + self.make_turn(
            "This newest turn is oversized", "Answer is also oversized"
        )

        contents, _ = self.run_investigation_and_capture_contents(
            history, token_budget=3
        )

        self.assertEqual(len(contents), 1)
        self.assertIn(self.current_question, self.content_text(contents[0]))

    def test_empty_history_does_not_call_token_counter(self) -> None:
        contents, count_mock = self.run_investigation_and_capture_contents([])

        self.assertEqual(count_mock.call_count, 0)
        self.assertEqual(len(contents), 1)

    def test_token_count_failure_falls_back_to_no_history(self) -> None:
        history = self.make_turn("Earlier", "Earlier answer")
        contents, count_mock = self.run_investigation_and_capture_contents(
            history,
            token_count_side_effect=RuntimeError("token API unavailable"),
        )

        self.assertEqual(count_mock.call_count, 1)
        self.assertEqual(len(contents), 1)
        self.assertIn(self.current_question, self.content_text(contents[0]))

    def test_current_question_is_counted_and_sent_only_as_current_input(self) -> None:
        history = self.make_turn("Earlier", "Earlier answer")
        contents, count_mock = self.run_investigation_and_capture_contents(history)

        counted_contents = count_mock.call_args.kwargs["contents"]
        self.assertNotIn(
            self.current_question,
            [self.content_text(item) for item in counted_contents],
        )
        current_prompt = "Repository path: repository\nQuestion: Current question?"
        self.assertEqual(
            sum(self.content_text(item) == current_prompt for item in contents), 1
        )


class InvestigationToolOutputTests(unittest.TestCase):
    def test_file_structure_truncation_notice_is_sent_to_gemini(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp_dir:
            repository = Path(temp_dir)
            for index in range(501):
                (repository / f"file_{index:03}.py").touch()

            generate_calls: list[dict[str, object]] = []

            def generate_content(**kwargs: object) -> SimpleNamespace:
                generate_calls.append(kwargs)
                if len(generate_calls) == 1:
                    content = types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="get_file_structure",
                                    args={},
                                )
                            )
                        ],
                    )
                    return SimpleNamespace(
                        candidates=[SimpleNamespace(content=content)],
                        text=None,
                    )
                content = types.Content(
                    role="model",
                    parts=[types.Part(text="Done")],
                )
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=content)],
                    text="Done",
                )

            with patch.object(
                investigation_agent.client.models,
                "generate_content",
                side_effect=generate_content,
            ):
                answer = investigation_agent.investigate_repository(
                    str(repository),
                    "List the files",
                    deadline=time.monotonic() + 30,
                )

            self.assertEqual(answer, "Done")
            self.assertEqual(len(generate_calls), 2)
            second_contents = generate_calls[1]["contents"]
            function_responses = [
                part.function_response
                for content in second_contents
                for part in content.parts or []
                if part.function_response is not None
            ]
            self.assertEqual(len(function_responses), 1)
            result = function_responses[0].response["result"]
            self.assertTrue(
                any(
                    isinstance(item, str) and "TRUNCATED" in item
                    for item in result
                )
            )


if __name__ == "__main__":
    unittest.main()
