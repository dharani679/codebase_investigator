from copy import deepcopy
import logging
from types import SimpleNamespace
import time
from unittest.mock import Mock

from google.genai import _common, errors as genai_errors, types
import pytest

from app.agents import investigation_agent as agent
from app.agents.execution_state import AgentExecutionState


def _function_response(call_id: str, tool_name: str, arguments: dict[str, str]):
    call = types.FunctionCall(id=call_id, name=tool_name, args=arguments)
    content = types.Content(
        role="model",
        parts=[types.Part(function_call=call)],
    )
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)


def _function_calls_response(calls):
    parts = [
        types.Part(
            function_call=types.FunctionCall(id=call_id, name=name, args=arguments)
        )
        for call_id, name, arguments in calls
    ]
    content = types.Content(role="model", parts=parts)
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)


def _text_response(answer: str, *, response_text: str | None = None):
    content = types.Content(role="model", parts=[types.Part(text=answer)])
    candidate = SimpleNamespace(
        content=content,
        finish_reason=types.FinishReason.STOP,
        finish_message=None,
    )
    return SimpleNamespace(
        candidates=[candidate],
        text=answer if response_text is None else response_text,
    )


def _state() -> AgentExecutionState:
    return AgentExecutionState(
        repo_path="/temporary/repository",
        question="Where is the application initialized?",
        deadline=time.monotonic() + 60,
    )


class MockGeminiModels:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []
        self.serialized_requests = []
        self.configs = []
        self.count_tokens = Mock(return_value=SimpleNamespace(total_tokens=12))

    def generate_content(self, *, model, contents, config):
        self.requests.append(deepcopy(contents))
        parameters = types._GenerateContentParameters(
            model=model,
            contents=contents,
            config=config,
        )
        self.serialized_requests.append(_common.convert_to_dict(parameters))
        self.configs.append(config)
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


def test_tool_cache_miss_executes_and_correlates_function_response(monkeypatch):
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _text_response("The app is initialized in app.py."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    tool = Mock(return_value="1: app = FastAPI()")
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", tool)

    answer = agent._run_investigation(_state())

    assert answer == "The app is initialized in app.py."
    tool.assert_called_once()
    function_response = model.requests[1][-1].parts[0].function_response
    assert function_response.id == "call-1"
    assert function_response.name == "read_file"
    assert function_response.response == {"result": "1: app = FastAPI()"}
    assert model.configs[0].automatic_function_calling.disable is True


@pytest.mark.parametrize(
    ("status_code", "status"),
    [(503, "UNAVAILABLE"), (504, "DEADLINE_EXCEEDED")],
)
def test_transient_gemini_server_error_retries_once_with_bounded_timeout(
    monkeypatch, caplog, status_code, status
):
    model = MockGeminiModels([
        genai_errors.ServerError(
            status_code,
            {"error": {"code": status_code, "status": status}},
        ),
        _text_response("Completed after retry."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    state = _state()
    config = types.GenerateContentConfig(tools=agent.tools)
    caplog.set_level(logging.INFO, logger="app.agents.investigation_agent")

    response = agent._generate_content_with_deadline(
        state, [], config, round_number=1
    )

    assert response.text == "Completed after retry."
    assert len(model.requests) == 2
    assert all(config.http_options.timeout <= agent.GEMINI_TIMEOUT_MS for config in model.configs)
    assert all(config.http_options.retry_options.attempts == 1 for config in model.configs)
    assert f"status_code={status_code}" in caplog.text
    assert f"status={status}" in caplog.text


def test_gemini_504_without_remaining_deadline_is_not_retried(monkeypatch):
    model = MockGeminiModels([
        genai_errors.ServerError(
            504,
            {"error": {"code": 504, "status": "DEADLINE_EXCEEDED"}},
        ),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    state = _state()
    state.deadline = 120.0
    monkeypatch.setattr(agent.time, "monotonic", Mock(side_effect=[0.0, 120.0]))

    with pytest.raises(TimeoutError, match="deadline exhausted before retrying"):
        agent._generate_content_with_deadline(
            state,
            [],
            types.GenerateContentConfig(),
            round_number=1,
        )

    assert len(model.requests) == 1


def test_expired_investigation_deadline_skips_gemini_request(monkeypatch):
    model = MockGeminiModels([_text_response("must not be used")])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    state = _state()
    state.deadline = time.monotonic() - 1

    with pytest.raises(TimeoutError, match="deadline exhausted before Gemini request"):
        agent._generate_content_with_deadline(
            state,
            [],
            types.GenerateContentConfig(),
            round_number=1,
        )

    assert model.requests == []


def test_gemini_transport_timeout_is_logged_and_translated(monkeypatch, caplog):
    model = MockGeminiModels([agent.HttpTimeoutException("read timed out")])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    caplog.set_level(logging.INFO, logger="app.agents.investigation_agent")

    with pytest.raises(TimeoutError, match="Gemini HTTP request timed out"):
        agent._generate_content_with_deadline(
            _state(),
            [],
            types.GenerateContentConfig(),
            round_number=1,
        )

    assert "status_code=none" in caplog.text
    assert "error_type=TimeoutException" in caplog.text
    assert len(model.requests) == 1


def test_gemini_request_context_is_logged_with_secret_redaction(monkeypatch, caplog):
    model = MockGeminiModels([_text_response("answer")])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    caplog.set_level(logging.DEBUG, logger="app.agents.investigation_agent")
    contents = [
        types.Content(role="user", parts=[types.Part(text="Current question: explain startup")]),
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="call-7",
                        name="read_file",
                        args={"file_path": "app/main.py"},
                    )
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="call-7",
                        name="read_file",
                        response={"result": "startup code token=private-value"},
                    )
                )
            ],
        ),
    ]

    agent._generate_content_with_deadline(
        _state(), contents, types.GenerateContentConfig(), round_number=1
    )

    assert "gemini_request_context" in caplog.text
    assert "Current question: explain startup" in caplog.text
    assert "startup code token=[REDACTED]" in caplog.text
    assert '"id": "call-7"' in caplog.text
    assert "private-value" not in caplog.text


def test_generated_summary_is_logged_at_debug_with_secret_redaction(monkeypatch, caplog):
    model = MockGeminiModels([
        _text_response("User prefers concise answers; token=private-value")
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    caplog.set_level(logging.DEBUG, logger="app.agents.investigation_agent")

    summary = agent._generate_summary_from_counted_prompt("summary input")

    assert summary == "User prefers concise answers; token=[REDACTED]"
    assert "conversation_summary_generated" in caplog.text
    assert "summary_text=User prefers concise answers; token=[REDACTED]" in caplog.text
    assert "private-value" not in caplog.text


def test_gemini_504_after_bounded_retry_becomes_timeout_error(monkeypatch):
    error = genai_errors.ServerError(
        504,
        {"error": {"code": 504, "status": "DEADLINE_EXCEEDED"}},
    )
    model = MockGeminiModels([error, error])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)

    with pytest.raises(TimeoutError, match="HTTP 504.*after 2 attempts"):
        agent._generate_content_with_deadline(
            _state(),
            [],
            types.GenerateContentConfig(),
            round_number=1,
        )

    assert len(model.requests) == 2


def test_repeated_tool_call_is_suppressed_and_model_can_answer(monkeypatch):
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _function_response("call-2", "read_file", {"file_path": "app.py"}),
        _text_response("The app is initialized in app.py."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    tool = Mock(return_value="1: app = FastAPI()")
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", tool)

    answer = agent._run_investigation(_state())

    assert answer == "The app is initialized in app.py."
    tool.assert_called_once()
    first_response = model.requests[1][-1].parts[0].function_response
    second_response = model.requests[2][-2].parts[0].function_response
    assert (first_response.id, first_response.name) == ("call-1", "read_file")
    assert (second_response.id, second_response.name) == ("call-2", "read_file")
    assert first_response.response == {"result": "1: app = FastAPI()"}
    assert "already been completed" in second_response.response["result"]["error"]
    assert model.requests[2][-3].parts[0].function_call.id == second_response.id
    assert model.configs[2].tools is None
    final_serialized_contents = model.serialized_requests[2]["contents"]
    assert final_serialized_contents[-5]["parts"][0]["function_call"]["id"] == "call-1"
    assert final_serialized_contents[-4]["parts"][0]["function_response"]["response"] == {
        "result": "1: app = FastAPI()"
    }
    assert final_serialized_contents[-3]["parts"][0]["function_call"]["id"] == "call-2"
    assert "already been completed" in final_serialized_contents[-2]["parts"][0]["function_response"]["response"]["result"]["error"]
    assert "final answer as plain text" in final_serialized_contents[-1]["parts"][0]["text"]
    assert model.configs[2].tool_config.function_calling_config.mode == (
        types.FunctionCallingConfigMode.NONE
    )
    assert model.serialized_requests[2]["config"].get("tools") is None
    assert model.serialized_requests[2]["config"]["tool_config"]["function_calling_config"]["mode"] == "NONE"


def test_duplicate_synthesis_extracts_text_from_candidate(monkeypatch):
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _function_response("call-2", "read_file", {"file_path": "app.py"}),
        _text_response("Answer from the stored evidence.", response_text=""),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", Mock(return_value="source"))

    answer = agent._run_investigation(_state())

    assert answer == "Answer from the stored evidence."
    assert model.configs[2].tools is None


def test_duplicate_synthesis_empty_response_retries_once(monkeypatch, caplog):
    empty_response = SimpleNamespace(candidates=[], text=None)
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _function_response("call-2", "read_file", {"file_path": "app.py"}),
        empty_response,
        _text_response("Answer after bounded retry."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", Mock(return_value="SECRET_SOURCE"))
    caplog.set_level(logging.INFO, logger="app.agents.investigation_agent")

    answer = agent._run_investigation(_state())

    assert answer == "Answer after bounded retry."
    assert "candidate_count=0" in caplog.text
    assert "text_part_count=0" in caplog.text
    assert "SECRET_SOURCE" not in caplog.text
    assert len(model.requests) == 4
    assert model.configs[3].tool_config.function_calling_config.mode == (
        types.FunctionCallingConfigMode.NONE
    )


def test_duplicate_synthesis_retries_function_call_only_response(monkeypatch, caplog):
    unexpected_response = _function_response(
        "unexpected-call", "read_file", {"file_path": "other.py"}
    )
    unexpected_response.candidates[0].finish_reason = (
        types.FinishReason.MALFORMED_FUNCTION_CALL
    )
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _function_response("call-2", "read_file", {"file_path": "app.py"}),
        unexpected_response,
        _text_response("Answer after function-call fallback."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", Mock(return_value="source"))
    caplog.set_level(logging.INFO, logger="app.agents.investigation_agent")

    answer = agent._run_investigation(_state())

    assert answer == "Answer after function-call fallback."
    assert "function_call_count=1" in caplog.text
    assert "finish_reason=MALFORMED_FUNCTION_CALL" in caplog.text
    assert len(model.requests) == 4
    assert model.configs[3].tools is None


def test_duplicate_synthesis_has_bounded_failure_for_repeated_function_calls(
    monkeypatch, caplog
):
    function_call_only = _function_response(
        "unexpected-call", "read_file", {"file_path": "other.py"}
    )
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _function_response("call-2", "read_file", {"file_path": "app.py"}),
        function_call_only,
        function_call_only,
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", Mock(return_value="source"))
    caplog.set_level(logging.INFO, logger="app.agents.investigation_agent")

    with pytest.raises(
        RuntimeError,
        match="another function call without final answer text",
    ):
        agent._run_investigation(_state())

    assert len(model.requests) == 4
    assert caplog.text.count("gemini_final_synthesis_response") == 2
    assert "gemini_final_synthesis_failed reason=function_call_without_text" in caplog.text


def test_duplicate_synthesis_uses_text_even_if_response_also_has_tool_call(monkeypatch):
    mixed_content = types.Content(
        role="model",
        parts=[
            types.Part(text="The application is initialized in app.py."),
            types.Part(
                function_call=types.FunctionCall(
                    id="unexpected-call",
                    name="read_file",
                    args={"file_path": "app.py"},
                )
            ),
        ],
    )
    mixed_response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=mixed_content,
                finish_reason=types.FinishReason.STOP,
                finish_message=None,
            )
        ],
        text="The application is initialized in app.py.",
    )
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _function_response("call-2", "read_file", {"file_path": "app.py"}),
        mixed_response,
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", Mock(return_value="source"))

    answer = agent._run_investigation(_state())

    assert answer == "The application is initialized in app.py."


def test_normal_multi_tool_investigation_executes_distinct_calls(monkeypatch):
    model = MockGeminiModels([
        _function_calls_response([
            ("read-1", "read_file", {"file_path": "app.py"}),
            ("search-1", "search_code", {"keyword": "FastAPI"}),
        ]),
        _text_response("The file contains the FastAPI application setup."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    read = Mock(return_value="app = FastAPI()")
    search = Mock(return_value=[{"file": "app.py", "line_number": 1, "code": "app = FastAPI()"}])
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", read)
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "search_code", search)

    answer = agent._run_investigation(_state())

    assert answer == "The file contains the FastAPI application setup."
    assert model.configs[0].tools == agent.tools
    read.assert_called_once()
    search.assert_called_once()
    response_parts = model.requests[1][-1].parts
    assert [part.function_response.id for part in response_parts] == ["read-1", "search-1"]
    assert [part.function_response.name for part in response_parts] == ["read_file", "search_code"]


def test_different_arguments_do_not_reuse_cached_tool_result(monkeypatch):
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "one.py"}),
        _function_response("call-2", "read_file", {"file_path": "two.py"}),
        _text_response("Both files were checked."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    tool = Mock(side_effect=["one contents", "two contents"])
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", tool)

    answer = agent._run_investigation(_state())

    assert answer == "Both files were checked."
    assert [call.kwargs["file_path"] for call in tool.call_args_list] == [
        "one.py",
        "two.py",
    ]
    function_responses = [
        model.requests[index][-1].parts[0].function_response
        for index in (1, 2)
    ]
    assert [item.response["result"] for item in function_responses] == [
        "one contents",
        "two contents",
    ]


def test_final_answer_follows_tool_response_and_history_stays_ordered(monkeypatch):
    model = MockGeminiModels([
        _function_response("call-1", "read_file", {"file_path": "app.py"}),
        _text_response("The application is initialized in app.py."),
    ])
    monkeypatch.setattr(agent, "client", SimpleNamespace(models=model))
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "read_file", Mock(return_value="source"))
    history = [
        {"role": "user", "content": "What framework is used?"},
        {"role": "assistant", "content": "FastAPI."},
    ]

    answer = agent._run_investigation(_state(), conversation_history=history)

    assert answer == "The application is initialized in app.py."
    initial_contents = model.requests[0]
    assert [content.role for content in initial_contents] == ["user", "model", "user"]
    assert initial_contents[0].parts[0].text == "What framework is used?"
    assert initial_contents[1].parts[0].text == "FastAPI."
    assert "Question: Where is the application initialized?" in initial_contents[2].parts[0].text
    next_contents = model.requests[1]
    assert next_contents[-2].parts[0].function_call.id == "call-1"
    assert next_contents[-1].parts[0].function_response.id == "call-1"
    assert next_contents[-1].parts[0].function_response.response["result"] == "source"
