from pathlib import Path
import logging
import time
from collections.abc import Callable
from google import genai
from google.genai import types
from pydantic import ValidationError
from app.config import (
    CONVERSATION_HISTORY_TOKEN_BUDGET,
    GEMINI_API_KEY,
    GEMINI_MODEL,
)
from app.agents.execution_state import AgentExecutionState, ExecutionStatus
from app.agents.execution_types import ToolResult
from app.tools.code_tools import read_file, search_code
from app.tools.repository_tools import get_file_structure
from app.schemas.tool_arguments import (
    GetFileStructureArgs,
    SearchCodeArgs,
    ReadFileArgs,
    ToolArguments,
)

logger = logging.getLogger(__name__)
# client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_TIMEOUT_MS = 60_000
TOOL_TIMEOUT_SECONDS = 15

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


def investigate_repository(
    repo_path: str,
    question: str,
    deadline: float,
    conversation_history: list[dict[str, str]] | None = None,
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
        answer = _run_investigation(state, conversation_history)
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


def _run_investigation(
    state: AgentExecutionState,
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    selected_history = _select_conversation_history(conversation_history or [])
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
    )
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
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=state.contents,
                config=config,
            )
        except Exception:
            logger.exception(
                "gemini_call_failed round=%d",
                state.round_number,
            )
            raise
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
            "agent_tool_calls_received round=%d count=%d",
            state.round_number,
            len(calls),
        )
        function_responses: list[types.Part] = []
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
                        cached_result = state.execution_memory.get(
                            call.name,
                            arguments,
                        )
                        if cached_result is not None:
                            result = cached_result
                            logger.info(
                                "agent_tool_memory_hit tool=%s",
                                call.name,
                            )
                        else:
                            tool_started = time.perf_counter()
                            logger.info(
                                "agent_tool_started tool=%s",
                                call.name,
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
                                    "agent_tool_finished tool=%s duration_ms=%.1f result_type=%s",
                                    call.name,
                                    (
                                        time.perf_counter()
                                        - tool_started
                                    ) * 1000,
                                    type(result).__name__,
                                )
            function_responses.append(
                types.Part(
                    function_response=types.FunctionResponse(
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
    if time.monotonic() >= state.deadline:
        raise TimeoutError("Overall investigation timed out.")
    raise RuntimeError(
        "Gemini exceeded the maximum number of tool-call rounds."
    )


def _select_conversation_history(
    conversation_history: list[dict[str, str]],
) -> list[types.Content]:
    """Select a contiguous suffix of complete turns within the history budget."""
    turns: list[list[types.Content]] = []
    pending_user: types.Content | None = None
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
        elif pending_user is not None:
            turns.append([pending_user, item])
            pending_user = None

    selected_turns: list[list[types.Content]] = []
    for turn in reversed(turns):
        candidate_turns = [turn, *selected_turns]
        candidate_contents = [
            content for complete_turn in candidate_turns for content in complete_turn
        ]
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

    return [content for turn in selected_turns for content in turn]
