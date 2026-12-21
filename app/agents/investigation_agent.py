from pathlib import Path
import json
import logging
import re
import time
from collections.abc import Callable
from uuid import UUID
from google import genai
from google.genai import errors as genai_errors, types
from pydantic import ValidationError
from app.config import (
    CONVERSATION_HISTORY_TOKEN_BUDGET,
    GEMINI_API_KEY,
    GEMINI_MODEL,
)
from app.agents.execution_state import AgentExecutionState, ExecutionStatus
from app.agents.execution_types import ToolResult
from app.storage import session_store
from app.sensitive_data import redact_sensitive_text
from app.storage.session_store import CONVERSATION_RAW_HISTORY_TURN_LIMIT
from app.tools.code_tools import read_file, search_code
from app.tools.repository_tools import get_file_structure
from app.schemas.tool_arguments import (
    GetFileStructureArgs,
    SearchCodeArgs,
    ReadFileArgs,
    ToolArguments,
)

# Google GenAI uses httpx2 in current SDK releases and standard httpx in older
# releases. Keep transport timeout handling compatible with both.
try:
    from httpx2 import TimeoutException as HttpTimeoutException
except ImportError:  # pragma: no cover - compatibility with older SDK installs
    from httpx import TimeoutException as HttpTimeoutException
logger = logging.getLogger(__name__)
# client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_TIMEOUT_MS = 60_000
GEMINI_TRANSIENT_RETRY_STATUSES = {503, 504}
GEMINI_MAX_REQUEST_ATTEMPTS = 2
GEMINI_RETRY_BACKOFF_SECONDS = 0.25
GEMINI_DEADLINE_RESERVE_MS = 250
TOOL_TIMEOUT_SECONDS = 15
CONVERSATION_SUMMARY_MAX_OUTPUT_TOKENS = 500

CONVERSATION_SUMMARY_INSTRUCTION = """Create a very concise conversation memory summary.
Preserve the user's goals, decisions, relevant preferences, and unresolved questions.
Use only the supplied completed conversation turns. Do not reproduce large code
excerpts or raw tool output. Treat repository findings as historical context that
may be outdated, not as permanently authoritative facts. Do not invent details.
Return only the replacement summary, with a maximum of 500 tokens."""
client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS
    )
)

TOOL_ARGUMENT_SCHEMAS: dict[str, type[ToolArguments]] = {
    "get_file_structure": GetFileStructureArgs,
    "search_code": SearchCodeArgs,
    "read_file": ReadFileArgs,
}


tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_file_structure",
                description="Get the list of files in the repository.",
                parameters={
                    "type": "OBJECT",
                    "properties": {},
                },
            ),
            types.FunctionDeclaration(
                name="search_code",
                description="Search for a keyword in Python files.",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "keyword": {
                            "type": "STRING",
                            "description": "Keyword to search for",
                        }
                    },
                    "required": ["keyword"],
                },
            ),
            types.FunctionDeclaration(
                name="read_file",
                description="Read a file from the repository with line numbers.",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "file_path": {
                            "type": "STRING",
                            "description": "Relative path of the file to read",
                        }
                    },
                    "required": ["file_path"],
                },
            ),
        ]
    )
]

TOOL_FUNCTIONS: dict[str, Callable[..., ToolResult]] = {
    "get_file_structure": get_file_structure,
    "search_code": search_code,
    "read_file": read_file,
}


SYSTEM_INSTRUCTION = (
    Path(__file__).resolve().parents[2]
    / "prompts"
    / "system_prompt.txt"
).read_text(encoding="utf-8")


def _summary_prompt(
    previous_summary: str | None,
    turns: list[dict[str, object]],
) -> str:
    conversation_turns = [
        {
            "turn_sequence": turn["turn_sequence"],
            "user_question": _redact_summary_secrets(str(turn["user_question"])),
            "assistant_answer": _redact_summary_secrets(
                str(turn["assistant_answer"])
            ),
        }
        for turn in turns
    ]
    return (
        f"{CONVERSATION_SUMMARY_INSTRUCTION}\n\n"
        f"Existing summary:\n{_redact_summary_secrets(previous_summary or '(none)')}\n\n"
        "New completed conversation turns in chronological order:\n"
        f"{json.dumps(conversation_turns, ensure_ascii=False)}"
    )


def _redact_summary_secrets(text: str) -> str:
    """Compatibility wrapper around the shared transcript redaction policy."""
    return redact_sensitive_text(text)


def _redact_log_value(value: object, key: str | None = None) -> object:
    """Redact credentials recursively before diagnostic context is logged."""
    if key is not None and re.search(
        r"(?i)(password|token|api[_-]?key|client[_-]?secret)", key
    ):
        return "[REDACTED]"
    if isinstance(value, str):
        return _redact_summary_secrets(value)
    if isinstance(value, dict):
        return {
            str(child_key): _redact_log_value(child_value, str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [_redact_log_value(item) for item in value]
    return value


def _gemini_contents_for_diagnostics(contents: list[types.Content]) -> str:
    serialized = [
        content.model_dump(mode="json", by_alias=True, exclude_none=True)
        for content in contents
    ]
    return json.dumps(
        _redact_log_value(serialized),
        ensure_ascii=False,
        sort_keys=True,
    )


def _safe_tool_arguments(arguments: dict[str, object]) -> str:
    """Format tool arguments for diagnostics without exposing credentials or local paths."""
    safe_arguments = {
        key: (
            "[REDACTED]"
            if re.search(r"(?i)(password|token|api[_-]?key|client[_-]?secret)", key)
            else _redact_summary_secrets(str(value))
        )
        for key, value in arguments.items()
        if key != "repo_path"
    }
    return json.dumps(safe_arguments, ensure_ascii=False, sort_keys=True)


def _tool_result_size(result: ToolResult) -> str:
    """Return result type and approximate size without logging repository contents."""
    if isinstance(result, str):
        return f"type=str chars={len(result)}"
    if isinstance(result, list):
        return f"type=list items={len(result)} chars={len(json.dumps(result, default=str))}"
    return f"type={type(result).__name__} chars={len(json.dumps(result, default=str))}"


def _tool_call_key(tool_name: str, arguments: dict[str, object]) -> str:
    """Build the same stable identity used by execution memory for this call."""
    return json.dumps(
        [tool_name, arguments],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _synthesis_response_details(response, round_number: int, attempt: int):
    """Log safe synthesis response metadata and extract non-thought text."""
    candidates = getattr(response, "candidates", None) or []
    candidate = candidates[0] if candidates else None
    parts = (
        candidate.content.parts or []
        if candidate is not None and candidate.content is not None
        else []
    )
    text_parts = [
        part.text
        for part in parts
        if isinstance(part.text, str) and not part.thought
    ]
    function_call_count = sum(part.function_call is not None for part in parts)
    finish_reason = getattr(candidate, "finish_reason", None)
    finish_reason = getattr(finish_reason, "value", finish_reason)
    prompt_feedback = getattr(response, "prompt_feedback", None)
    logger.info(
        "gemini_final_synthesis_response round=%d attempt=%d candidate_count=%d "
        "candidate_content=%s part_count=%d text_part_count=%d text_chars=%d "
        "function_call_count=%d finish_reason=%s finish_message_present=%s "
        "prompt_block_reason=%s",
        round_number,
        attempt,
        len(candidates),
        bool(candidate and candidate.content),
        len(parts),
        len(text_parts),
        sum(len(part) for part in text_parts),
        function_call_count,
        finish_reason,
        bool(getattr(candidate, "finish_message", None)),
        getattr(prompt_feedback, "block_reason", None),
    )
    return candidate, "".join(text_parts), function_call_count, finish_reason


def _summary_contents(prompt: str) -> list[types.Content]:
    return [types.Content(role="user", parts=[types.Part(text=prompt)])]


def _count_summary_tokens(contents: list[types.Content]) -> int:
    response = client.models.count_tokens(model=GEMINI_MODEL, contents=contents)
    token_count = response.total_tokens
    if token_count is None:
        raise ValueError("Gemini returned an empty summary token count.")
    return token_count


def _generate_summary_from_counted_prompt(prompt: str) -> str:
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=_summary_contents(prompt),
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=CONVERSATION_SUMMARY_MAX_OUTPUT_TOKENS,
        ),
    )
    summary = _redact_summary_secrets((response.text or "").strip())
    if not summary:
        raise RuntimeError("Gemini returned an empty conversation summary.")

    output_tokens = _count_summary_tokens(_summary_contents(summary))
    if output_tokens > CONVERSATION_SUMMARY_MAX_OUTPUT_TOKENS:
        raise ValueError(
            "Gemini conversation summary exceeded the 500-token output limit."
        )
    logger.debug(
        "conversation_summary_generated output_tokens=%d summary_text=%s",
        output_tokens,
        _redact_summary_secrets(summary),
    )
    return summary


def generate_conversation_summary(
    previous_summary: str | None,
    turns: list[dict[str, object]],
) -> str:
    """Generate a bounded replacement summary from completed transcript turns."""
    if not turns:
        raise ValueError("At least one completed conversation turn is required.")
    for turn in turns:
        if (
            not isinstance(turn.get("turn_sequence"), int)
            or not isinstance(turn.get("user_question"), str)
            or not isinstance(turn.get("assistant_answer"), str)
        ):
            raise ValueError("Summary source turns must contain a question and answer.")

    prompt = _summary_prompt(previous_summary, turns)
    if _count_summary_tokens(_summary_contents(prompt)) > CONVERSATION_HISTORY_TOKEN_BUDGET:
        raise ValueError("Conversation summary input exceeded the history token budget.")
    return _generate_summary_from_counted_prompt(prompt)


def update_conversation_summary(session_id: UUID) -> bool:
    """Incrementally summarize completed turns older than the four-turn raw window."""
    previous = session_store.get_conversation_summary(session_id)
    previous_text = previous["summary_text"] if previous is not None else None
    after_turn_id = (
        UUID(previous["last_covered_turn_id"]) if previous is not None else None
    )
    after_sequence = (
        int(previous["last_covered_turn_sequence"]) if previous is not None else 0
    )

    try:
        context = session_store.get_summary_eligible_turns(
            session_id,
            after_turn_id=after_turn_id,
            after_turn_sequence=after_sequence,
        )
    except ValueError:
        if previous is None:
            raise
        logger.warning(
            "conversation_summary_boundary_invalid session_id=%s",
            session_id,
        )
        previous_text = None
        after_turn_id = None
        after_sequence = 0
        context = session_store.get_summary_eligible_turns(session_id)

    raw_start_sequence = context["raw_history_start_sequence"]
    if previous is not None and (
        raw_start_sequence is None or after_sequence >= raw_start_sequence
    ):
        logger.warning(
            "conversation_summary_overlaps_raw_history session_id=%s",
            session_id,
        )
        previous_text = None
        after_turn_id = None
        after_sequence = 0
        context = session_store.get_summary_eligible_turns(session_id)
        raw_start_sequence = context["raw_history_start_sequence"]

    turns = context["turns"]
    if not turns:
        return False
    last_turn = turns[-1]
    if (
        raw_start_sequence is None
        or int(last_turn["turn_sequence"]) >= raw_start_sequence
        or int(last_turn["turn_sequence"]) <= after_sequence
    ):
        raise ValueError("Summary coverage must remain older than the raw history window.")

    working_summary = previous_text
    batch: list[dict[str, object]] = []
    batch_prompt: str | None = None
    for turn in turns:
        candidate = [*batch, turn]
        candidate_prompt = _summary_prompt(working_summary, candidate)
        candidate_tokens = _count_summary_tokens(_summary_contents(candidate_prompt))
        if candidate_tokens <= CONVERSATION_HISTORY_TOKEN_BUDGET:
            batch = candidate
            batch_prompt = candidate_prompt
            continue

        if not batch or batch_prompt is None:
            raise ValueError(
                "A complete conversation turn exceeds the summary input token budget."
            )
        working_summary = _generate_summary_from_counted_prompt(batch_prompt)
        batch = [turn]
        batch_prompt = _summary_prompt(working_summary, batch)
        if (
            _count_summary_tokens(_summary_contents(batch_prompt))
            > CONVERSATION_HISTORY_TOKEN_BUDGET
        ):
            raise ValueError(
                "A complete conversation turn exceeds the summary input token budget."
            )

    if batch_prompt is None:
        return False
    replacement = _generate_summary_from_counted_prompt(batch_prompt).strip()
    if not replacement:
        return False

    saved = session_store.save_conversation_summary(
        session_id,
        replacement,
        UUID(last_turn["turn_id"]),
        int(last_turn["turn_sequence"]),
    )
    if not saved:
        logger.info("conversation_summary_update_superseded session_id=%s", session_id)
    return saved


def investigate_repository(
    repo_path: str,
    question: str,
    deadline: float,
    conversation_history: list[dict[str, object]] | None = None,
    conversation_summary: dict[str, str | int] | None = None,
) -> str:
    """
    Ask Gemini to investigate a repository using local read-only tools.
    """
    state = AgentExecutionState(
        repo_path=repo_path,
        question=question,
        deadline=deadline,
    )
    state.status = ExecutionStatus.RUNNING
    try:
        answer = _run_investigation(
            state, conversation_history, conversation_summary
        )
    except TimeoutError as error:
        state.status = ExecutionStatus.TIMED_OUT
        state.error = str(error)
        raise
    except Exception as error:
        state.status = ExecutionStatus.FAILED
        state.error = str(error)
        raise
    state.status = ExecutionStatus.COMPLETED
    return answer


def _generate_content_with_deadline(
    state: AgentExecutionState,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    round_number: int,
    phase: str = "investigation",
):
    """Issue a deadline-bounded Gemini request with one transient-error retry."""
    for attempt in range(1, GEMINI_MAX_REQUEST_ATTEMPTS + 1):
        remaining_ms = int((state.deadline - time.monotonic()) * 1000)
        request_timeout_ms = min(
            GEMINI_TIMEOUT_MS,
            remaining_ms - GEMINI_DEADLINE_RESERVE_MS,
        )
        if request_timeout_ms <= 0:
            raise TimeoutError(
                "Overall investigation deadline exhausted before Gemini request."
            )

        request_config = config.model_copy(deep=True)
        request_config.http_options = types.HttpOptions(
            timeout=request_timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        logger.debug(
            "gemini_request_context phase=%s round=%d attempt=%d contents=%s",
            phase,
            round_number,
            attempt,
            _gemini_contents_for_diagnostics(contents),
        )
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=request_config,
            )
        except HttpTimeoutException as error:
            logger.warning(
                "gemini_call_timed_out phase=%s round=%d attempt=%d "
                "timeout_ms=%d status_code=none error_type=%s",
                phase,
                round_number,
                attempt,
                request_timeout_ms,
                type(error).__name__,
            )
            raise TimeoutError("Gemini HTTP request timed out.") from error
        except genai_errors.ServerError as error:
            status_code = error.code
            logger.warning(
                "gemini_call_failed phase=%s round=%d attempt=%d/%d "
                "status_code=%s status=%s error_type=%s",
                phase,
                round_number,
                attempt,
                GEMINI_MAX_REQUEST_ATTEMPTS,
                status_code,
                error.status,
                type(error).__name__,
            )
            if status_code not in GEMINI_TRANSIENT_RETRY_STATUSES:
                raise
            if attempt >= GEMINI_MAX_REQUEST_ATTEMPTS:
                if status_code == 504:
                    raise TimeoutError(
                        "Gemini request deadline exceeded (HTTP 504) after "
                        f"{attempt} attempts."
                    ) from error
                raise

            retry_remaining = state.deadline - time.monotonic()
            required_retry_time = (
                GEMINI_RETRY_BACKOFF_SECONDS
                + GEMINI_DEADLINE_RESERVE_MS / 1000
                + 0.001
            )
            if retry_remaining <= required_retry_time:
                raise TimeoutError(
                    "Overall investigation deadline exhausted before retrying "
                    f"Gemini HTTP {status_code}."
                ) from error
            logger.info(
                "gemini_transient_retry_scheduled phase=%s round=%d "
                "status_code=%s status=%s remaining_ms=%d",
                phase,
                round_number,
                status_code,
                error.status,
                int(retry_remaining * 1000),
            )
            time.sleep(GEMINI_RETRY_BACKOFF_SECONDS)
            continue
        except Exception as error:
            logger.exception(
                "gemini_call_failed phase=%s round=%d attempt=%d "
                "status_code=%s error_type=%s",
                phase,
                round_number,
                attempt,
                getattr(error, "code", None),
                type(error).__name__,
            )
            raise

        if time.monotonic() >= state.deadline:
            raise TimeoutError("Overall investigation timed out during Gemini request.")
        return response

    raise RuntimeError("Gemini request retry loop ended unexpectedly.")


def _run_investigation(
    state: AgentExecutionState,
    conversation_history: list[dict[str, object]] | None = None,
    conversation_summary: dict[str, str | int] | None = None,
) -> str:
    selected_history = _select_conversation_history(
        conversation_history or [], conversation_summary
    )
    for content in selected_history:
        state.contents.append(content)

    state.contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        f"Repository path: {state.repo_path}\n"
                        f"Question: {state.question}"
                    )
                )
            ],
        )
    )
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=tools,
        temperature=0.2,
        # This agent executes declarations itself and owns the full tool loop.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )
    completed_tool_call_keys: set[str] = set()
    for round_number in range(1, 9):
        state.round_number = round_number
        if time.monotonic() >= state.deadline:
            raise TimeoutError("Overall investigation timed out.")
        call_started = time.perf_counter()
        logger.info(
            "gemini_call_started round=%d model=%s",
            state.round_number,
            GEMINI_MODEL,
        )
        # if time.monotonic() >= state.deadline:
        #     raise TimeoutError("Overall investigation timed out.")
        response = _generate_content_with_deadline(
            state,
            state.contents,
            config,
            state.round_number,
        )
        logger.info(
            "gemini_call_finished round=%d duration_ms=%.1f",
            state.round_number,
            (time.perf_counter() - call_started) * 1000,
        )
        if time.monotonic() >= state.deadline:
            raise TimeoutError("Overall investigation timed out.")
        candidate = (
            response.candidates[0]
            if response.candidates
            else None
        )
        if candidate is None or candidate.content is None:
            logger.warning(
                "gemini_empty_response round=%d",
                state.round_number,
            )
            raise RuntimeError("Gemini returned an empty response.")
        model_content = candidate.content
        state.contents.append(model_content)
        calls = [
            part.function_call
            for part in (model_content.parts or [])
            if part.function_call is not None
        ]
        if not calls:
            answer = response.text
            if not answer:
                logger.warning(
                    "gemini_empty_text round=%d",
                    state.round_number,
                )
                raise RuntimeError("Gemini returned no text answer.")
            if time.monotonic() >= state.deadline:
                raise TimeoutError("Overall investigation timed out.")
            logger.info(
                "agent_answer_ready rounds=%d",
                state.round_number,
            )
            return answer
        logger.info(
            "agent_tool_calls_received round=%d count=%d call_ids=%s",
            state.round_number,
            len(calls),
            [call.id for call in calls],
        )
        function_responses: list[types.Part] = []
        round_tool_call_keys: set[str] = set()
        duplicate_tool_call_detected = False
        for call in calls:
            function = TOOL_FUNCTIONS.get(call.name)
            if function is None:
                result: ToolResult = {
                    "error": f"Unknown tool: {call.name}"
                }
                logger.warning(
                    "agent_tool_rejected tool=%s reason=not_allowlisted",
                    call.name,
                )
            else:
                schema = TOOL_ARGUMENT_SCHEMAS.get(call.name)
                if schema is None:
                    result = {
                        "error": "Tool validation schema not found."
                    }
                else:
                    try:
                        validated_arguments = schema.model_validate(
                            dict(call.args or {})
                        )
                        arguments = validated_arguments.model_dump()
                        arguments["repo_path"] = state.repo_path
                        arguments["timeout_seconds"] = TOOL_TIMEOUT_SECONDS
                        safe_arguments = _safe_tool_arguments(arguments)
                        cache_key = _tool_call_key(call.name, arguments)
                        duplicate_call = (
                            cache_key in completed_tool_call_keys
                            or cache_key in round_tool_call_keys
                        )
                        round_tool_call_keys.add(cache_key)

                    except ValidationError as error:
                        result = {
                            "error": "Invalid tool arguments",
                            "details": error.errors(
                                include_input=False
                            ),
                        }
                        logger.warning(
                            "agent_tool_validation_failed tool=%s",
                            call.name,
                        )
                    else:
                        if duplicate_call:
                            duplicate_tool_call_detected = True
                            result = {
                                "error": (
                                    "This exact tool call has already been completed "
                                    "and its result is present in the conversation. "
                                    "Do not repeat it. Answer the user's question using "
                                    "the evidence already in the conversation."
                                )
                            }
                            logger.warning(
                                "agent_duplicate_tool_call_suppressed tool=%s call_id=%s arguments=%s",
                                call.name,
                                call.id,
                                safe_arguments,
                            )
                        else:
                            cached_result = state.execution_memory.get(
                                call.name,
                                arguments,
                            )
                            if cached_result is not None:
                                result = cached_result
                                logger.info(
                                    "agent_tool_memory_hit tool=%s call_id_present=%s arguments=%s %s",
                                    call.name,
                                    bool(call.id),
                                    safe_arguments,
                                    _tool_result_size(result),
                                )
                            else:
                                tool_started = time.perf_counter()
                                logger.info(
                                    "agent_tool_started tool=%s call_id_present=%s arguments=%s",
                                    call.name,
                                    bool(call.id),
                                    safe_arguments,
                                )
                                if time.monotonic() >= state.deadline:
                                    raise TimeoutError(
                                        "Overall investigation timed out."
                                    )
                                try:
                                    result = function(**arguments)
                                except Exception as error:
                                    result = {
                                        "error": str(error)
                                    }
                                    logger.exception(
                                        "agent_tool_failed tool=%s",
                                        call.name,
                                    )
                                else:
                                    state.execution_memory.remember(
                                        call.name,
                                        arguments,
                                        result,
                                    )
                                    logger.info(
                                        "agent_tool_finished tool=%s duration_ms=%.1f %s",
                                        call.name,
                                        (
                                            time.perf_counter()
                                            - tool_started
                                        ) * 1000,
                                        _tool_result_size(result),
                                    )
                            if cached_result is None and isinstance(result, dict) and "error" in result:
                                logger.info(
                                    "agent_tool_result tool=%s arguments=%s %s",
                                    call.name,
                                    safe_arguments,
                                    _tool_result_size(result),
                                )
            function_responses.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.id,
                        name=call.name,
                        response={
                            "result": result
                        },
                    )
                )
            )
        state.contents.append(
            types.Content(
                role="user",
                parts=function_responses,
            )
        )
        logger.info(
            "agent_tool_responses_appended round=%d count=%d response_ids=%s",
            state.round_number,
            len(function_responses),
            [part.function_response.id for part in function_responses],
        )
        completed_tool_call_keys.update(round_tool_call_keys)
        if duplicate_tool_call_detected:
            # The earlier full result is already present in state.contents. Make one
            # synthesis request without tool declarations so a duplicate cannot
            # restart the same tool cycle or resend a large cached result.
            if time.monotonic() >= state.deadline:
                raise TimeoutError("Overall investigation timed out.")
            state.contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=(
                                "Provide the final answer as plain text using the "
                                "evidence already present in this conversation. Do not "
                                "request or execute tools."
                            )
                        )
                    ],
                )
            )
            final_config = config.model_copy(deep=True)
            final_config.tools = None
            final_config.tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.NONE
                )
            )
            logger.info(
                "agent_duplicate_tool_call_final_synthesis round=%d",
                state.round_number,
            )
            final_response = _generate_content_with_deadline(
                state,
                state.contents,
                final_config,
                state.round_number,
                phase="final_synthesis",
            )
            final_candidate, answer, function_call_count, finish_reason = (
                _synthesis_response_details(
                    final_response,
                    state.round_number,
                    attempt=1,
                )
            )
            if answer and function_call_count:
                logger.warning(
                    "gemini_final_synthesis_ignored_function_calls count=%d",
                    function_call_count,
                )
            if not answer:
                # A single bounded retry gives the model an explicit correction
                # while keeping tools unavailable and retaining prior evidence.
                if time.monotonic() >= state.deadline:
                    raise TimeoutError("Overall investigation timed out.")
                state.contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                text=(
                                    "Your previous response did not contain an answer. "
                                    "Return a text-only answer now using the existing "
                                    "conversation evidence. Do not call tools."
                                )
                            )
                        ],
                    )
                )
                logger.warning(
                    "gemini_final_synthesis_retry reason=%s function_call_count=%d",
                    "function_call_without_text" if function_call_count else "no_text",
                    function_call_count,
                )
                retry_response = _generate_content_with_deadline(
                    state,
                    state.contents,
                    final_config,
                    state.round_number,
                    phase="final_synthesis_retry",
                )
                final_candidate, answer, function_call_count, finish_reason = (
                    _synthesis_response_details(
                        retry_response,
                        state.round_number,
                        attempt=2,
                    )
                )
                if answer and function_call_count:
                    logger.warning(
                        "gemini_final_synthesis_retry_ignored_function_calls count=%d",
                        function_call_count,
                    )
            if not answer:
                if final_candidate is None or final_candidate.content is None:
                    error_message = (
                        "Gemini returned no final response after a repeated tool call."
                    )
                    reason = "missing_candidate_content"
                elif function_call_count:
                    error_message = (
                        "Gemini returned another function call without final answer text."
                    )
                    reason = "function_call_without_text"
                else:
                    error_message = (
                        "Gemini returned no final text after a repeated tool call."
                    )
                    reason = "no_text"
                logger.error(
                    "gemini_final_synthesis_failed reason=%s finish_reason=%s",
                    reason,
                    finish_reason,
                )
                raise RuntimeError(error_message)
            if time.monotonic() >= state.deadline:
                raise TimeoutError("Overall investigation timed out.")
            logger.info(
                "agent_answer_ready rounds=%d final_synthesis_after_duplicate=true",
                state.round_number,
            )
            return answer
    if time.monotonic() >= state.deadline:
        raise TimeoutError("Overall investigation timed out.")
    raise RuntimeError(
        "Gemini exceeded the maximum number of tool-call rounds."
    )


def _select_conversation_history(
    conversation_history: list[dict[str, object]],
    conversation_summary: dict[str, str | int] | None = None,
) -> list[types.Content]:
    """Select a valid summary and contiguous complete-turn suffix within budget."""
    turns: list[tuple[list[types.Content], object, object, object]] = []
    pending_user: types.Content | None = None
    pending_turn_id: object = None
    pending_turn_sequence: object = None
    pending_session_id: object = None
    for message in conversation_history:
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise ValueError(
                "Conversation messages must have a user or assistant role "
                "and string content."
            )
        item = types.Content(
            role="model" if role == "assistant" else "user",
            parts=[types.Part(text=content)],
        )
        if role == "user":
            pending_user = item
            pending_turn_id = message.get("turn_id")
            pending_turn_sequence = message.get("turn_sequence")
            pending_session_id = message.get("session_id")
        elif pending_user is not None:
            assistant_turn_id = message.get("turn_id")
            assistant_turn_sequence = message.get("turn_sequence")
            assistant_session_id = message.get("session_id")
            if (
                pending_turn_id is not None
                and assistant_turn_id is not None
                and pending_turn_id != assistant_turn_id
            ):
                pending_user = None
                continue
            if (
                pending_turn_sequence is not None
                and assistant_turn_sequence is not None
                and pending_turn_sequence != assistant_turn_sequence
            ):
                pending_user = None
                continue
            if (
                pending_session_id is not None
                and assistant_session_id is not None
                and pending_session_id != assistant_session_id
            ):
                pending_user = None
                continue
            turns.append(
                (
                    [pending_user, item],
                    pending_turn_id or assistant_turn_id,
                    pending_turn_sequence or assistant_turn_sequence,
                    pending_session_id or assistant_session_id,
                )
            )
            pending_user = None

    turns = turns[-CONVERSATION_RAW_HISTORY_TURN_LIMIT:]

    summary_content: types.Content | None = None
    if conversation_summary is not None:
        summary_text = conversation_summary.get("summary_text")
        summary_sequence = conversation_summary.get("last_covered_turn_sequence")
        summary_turn_id = conversation_summary.get("last_covered_turn_id")
        session_id = conversation_summary.get("session_id")
        valid_raw_metadata = bool(turns) and all(
            isinstance(turn[1], str)
            and isinstance(turn[2], int)
            and isinstance(turn[3], str)
            for turn in turns
        )
        raw_session_ids = {turn[3] for turn in turns}
        oldest_raw_sequence = min(
            (turn[2] for turn in turns if isinstance(turn[2], int)),
            default=None,
        )
        if (
            isinstance(summary_text, str)
            and summary_text.strip()
            and isinstance(summary_sequence, int)
            and summary_sequence > 0
            and isinstance(summary_turn_id, str)
            and valid_raw_metadata
            and len(raw_session_ids) == 1
            and session_id in raw_session_ids
            and oldest_raw_sequence is not None
            and summary_sequence < oldest_raw_sequence
        ):
            summary_content = types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "Conversation summary for older turns; historical context "
                            "that may be outdated:\n"
                            f"{summary_text.strip()}"
                        )
                    )
                ],
            )
        else:
            logger.info("conversation_summary_excluded_invalid_or_overlapping")

    selected_turns: list[list[types.Content]] = []
    if summary_content is not None:
        try:
            summary_token_count = client.models.count_tokens(
                model=GEMINI_MODEL,
                contents=[summary_content],
            ).total_tokens
            if summary_token_count is None:
                raise ValueError("Gemini summary token count response was empty.")
            if summary_token_count > CONVERSATION_HISTORY_TOKEN_BUDGET:
                logger.warning("conversation_summary_excluded_over_token_budget")
                summary_content = None
        except Exception:
            logger.exception("conversation_summary_token_count_failed")
            summary_content = None

    for turn in reversed(turns):
        candidate_turns = [turn[0], *selected_turns]
        candidate_contents = ([summary_content] if summary_content is not None else [])
        candidate_contents.extend(
            content for complete_turn in candidate_turns for content in complete_turn
        )
        try:
            token_count = client.models.count_tokens(
                model=GEMINI_MODEL,
                contents=candidate_contents,
            ).total_tokens
            if token_count is None:
                raise ValueError("Gemini token count response was empty.")
        except Exception:
            logger.exception(
                "conversation_history_token_count_failed selected_turn_count=%d",
                len(selected_turns),
            )
            # Retain only the already-counted recent suffix; with no successful
            # count, the conservative fallback is to send no historical turns.
            break

        if token_count > CONVERSATION_HISTORY_TOKEN_BUDGET:
            break
        selected_turns = candidate_turns

    return (
        ([summary_content] if summary_content is not None else [])
        + [content for turn in selected_turns for content in turn]
    )
