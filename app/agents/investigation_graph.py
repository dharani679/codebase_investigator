"""Initial placeholder LangGraph structure for repository investigations.

The production investigation flow remains in ``investigation_agent``. These
nodes intentionally perform no Gemini requests, repository reads, or tool calls.
"""

from collections.abc import Callable
from typing import Literal

from google.genai.types import Content
from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from app.agents.execution_types import ToolResult
from app.agents.graph_state import (
    GraphToolExecutionResult,
    InvestigationGraphState,
)
from app.schemas.tool_arguments import (
    GetFileStructureArgs,
    ReadFileArgs,
    SearchCodeArgs,
    ToolArguments,
)
from app.tools.code_tools import read_file, search_code
from app.tools.repository_tools import get_file_structure

TOOL_HANDLERS: dict[
    str,
    tuple[type[ToolArguments], Callable[..., ToolResult]],
] = {
    "get_file_structure": (GetFileStructureArgs, get_file_structure),
    "search_code": (SearchCodeArgs, search_code),
    "read_file": (ReadFileArgs, read_file),
}


def prepare_context(
    state: InvestigationGraphState,
) -> dict[str, list[Content]]:
    """Keep the supplied Gemini conversation contents unchanged for now."""
    return {"contents": state["contents"]}


def call_gemini(
    state: InvestigationGraphState,
) -> dict[str, object]:
    """Use controlled state as the placeholder Gemini routing decision."""
    return {
        "answer": state["answer"],
        "tool_execution_required": state["tool_execution_required"],
        "tool_results": state["tool_results"],
    }


def execute_tools(
    state: InvestigationGraphState,
) -> dict[str, object]:
    """Run allowlisted tools with the existing Pydantic argument schemas."""
    results: list[GraphToolExecutionResult] = []
    for request in state["tool_requests"]:
        name = request.get("name")
        handler = TOOL_HANDLERS.get(name) if isinstance(name, str) else None
        if handler is None:
            tool_result: ToolResult = {"error": f"Unknown tool: {name}"}
        else:
            schema, function = handler
            raw_arguments = request.get("arguments", {})
            try:
                validated_arguments = schema.model_validate(raw_arguments or {})
                arguments = validated_arguments.model_dump()
            except ValidationError as error:
                tool_result = {
                    "error": "Invalid tool arguments",
                    "details": error.errors(include_input=False),
                }
            except (TypeError, ValueError):
                tool_result = {
                    "error": "Invalid tool arguments",
                    "details": [
                        {
                            "loc": ["arguments"],
                            "msg": "Tool arguments must be an object.",
                            "type": "dict_type",
                        }
                    ],
                }
            else:
                try:
                    tool_result = function(
                        repo_path=state["repo_path"],
                        **arguments,
                    )
                except Exception as error:
                    tool_result = {"error": str(error)}

        results.append({"name": str(name), "result": tool_result})

    return {
        "round_number": state["round_number"] + 1,
        "tool_execution_required": False,
        "tool_requests": [],
        "tool_results": [*state["tool_results"], *results],
    }


def route_after_gemini(
    state: InvestigationGraphState,
) -> Literal["execute_tools", "__end__"]:
    """Choose the tool node or finish based on the controlled state flag."""
    if state["tool_execution_required"]:
        return "execute_tools"
    return END


builder = StateGraph(InvestigationGraphState)
builder.add_node("prepare_context", prepare_context)
builder.add_node("call_gemini", call_gemini)
builder.add_node("execute_tools", execute_tools)
builder.set_entry_point("prepare_context")
builder.add_edge("prepare_context", "call_gemini")
builder.add_conditional_edges(
    "call_gemini",
    route_after_gemini,
    {"execute_tools": "execute_tools", END: END},
)
builder.add_edge("execute_tools", "call_gemini")

investigation_graph = builder.compile()
