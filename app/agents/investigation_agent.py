from pathlib import Path
import logging
import time

from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.tools.code_tools import read_file, search_code
from app.tools.repository_tools import get_file_structure


logger = logging.getLogger(__name__)
client = genai.Client(api_key=GEMINI_API_KEY)

tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_file_structure",
                description="Get the list of files in the repository.",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "repo_path": {
                            "type": "STRING",
                            "description": "Path of the cloned repository"
                        }
                    },
                    "required": ["repo_path"]
                }
            ),

            types.FunctionDeclaration(
                name="search_code",
                description="Search for a keyword in Python files.",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "repo_path": {
                            "type": "STRING",
                            "description": "Path of the cloned repository"
                        },
                        "keyword": {
                            "type": "STRING",
                            "description": "Keyword to search for"
                        }
                    },
                    "required": ["repo_path", "keyword"]
                }
            ),

            types.FunctionDeclaration(
                name="read_file",
                description="Read a file from the repository with line numbers.",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "repo_path": {
                            "type": "STRING",
                            "description": "Path of the cloned repository"
                        },
                        "file_path": {
                            "type": "STRING",
                            "description": "Relative path of the file to read"
                        }
                    },
                    "required": ["repo_path", "file_path"]
                }
            )
        ]
    )
]

TOOL_FUNCTIONS = {
    "get_file_structure": get_file_structure,
    "search_code": search_code,
    "read_file": read_file,
}
SYSTEM_INSTRUCTION = (
    Path(__file__).resolve().parents[2] / "prompts" / "system_prompt.txt"
).read_text(encoding="utf-8")


def investigate_repository(repo_path: str, question: str, run_id: str | None = None) -> str:
    """Ask Gemini to investigate a repository using the local read-only tools."""
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        f"Repository path: {repo_path}\n"
                        f"Question: {question}"
                    )
                )
            ],
        )
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=tools,
        temperature=0.2,
    )

    # Bound tool rounds to prevent an unending model/tool cycle.
    for round_number in range(1, 9):
        call_started = time.perf_counter()
        logger.info(
            "gemini_call_started run_id=%s round=%d model=%s",
            run_id or "-",
            round_number,
            GEMINI_MODEL,
        )
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=config,
            )
        except Exception:
            logger.exception(
                "gemini_call_failed run_id=%s round=%d",
                run_id or "-",
                round_number,
            )
            raise
        logger.info(
            "gemini_call_finished run_id=%s round=%d duration_ms=%.1f",
            run_id or "-",
            round_number,
            (time.perf_counter() - call_started) * 1000,
        )
        candidate = response.candidates[0] if response.candidates else None
        if candidate is None or candidate.content is None:
            logger.warning(
                "gemini_empty_response run_id=%s round=%d",
                run_id or "-",
                round_number,
            )
            raise RuntimeError("Gemini returned an empty response.")

        model_content = candidate.content
        contents.append(model_content)
        calls = [
            part.function_call
            for part in (model_content.parts or [])
            if part.function_call is not None
        ]
        if not calls:
            answer = response.text
            if not answer:
                logger.warning("gemini_empty_text run_id=%s round=%d", run_id or "-", round_number)
                raise RuntimeError("Gemini returned no text answer.")
            logger.info("agent_answer_ready run_id=%s rounds=%d", run_id or "-", round_number)
            return answer

        logger.info(
            "agent_tool_calls_received run_id=%s round=%d count=%d",
            run_id or "-",
            round_number,
            len(calls),
        )
        function_responses = []
        for call in calls:
            function = TOOL_FUNCTIONS.get(call.name)
            if function is None:
                result = {"error": f"Unknown tool: {call.name}"}
                logger.warning(
                    "agent_tool_rejected run_id=%s tool=%s reason=not_allowlisted",
                    run_id or "-",
                    call.name,
                )
            else:
                # The repository path is controlled by the server, never by Gemini.
                arguments = dict(call.args or {})
                arguments["repo_path"] = repo_path
                tool_started = time.perf_counter()
                logger.info("agent_tool_started run_id=%s tool=%s", run_id or "-", call.name)
                try:
                    result = function(**arguments)
                except Exception as error:
                    result = {"error": str(error)}
                    logger.exception(
                        "agent_tool_failed run_id=%s tool=%s",
                        run_id or "-",
                        call.name,
                    )
                else:
                    logger.info(
                        "agent_tool_finished run_id=%s tool=%s duration_ms=%.1f result_type=%s",
                        run_id or "-",
                        call.name,
                        (time.perf_counter() - tool_started) * 1000,
                        type(result).__name__,
                    )
            function_responses.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=call.name,
                        response={"result": result},
                    )
                )
            )
        contents.append(types.Content(role="user", parts=function_responses))

    raise RuntimeError("Gemini exceeded the maximum number of tool-call rounds.")
