"""State schema for the initial LangGraph investigation workflow."""

from typing import TypedDict

from google.genai.types import Content

from app.agents.execution_types import ToolResult


class GraphToolRequest(TypedDict):
    """A graph-local tool request represented as a name and JSON arguments."""

    name: str
    arguments: dict[str, object]


class GraphToolExecutionResult(TypedDict):
    """A tool result associated with the requested tool name."""

    name: str
    result: ToolResult


class InvestigationGraphState(TypedDict):
    """Values passed between nodes in one graph invocation."""

    repo_path: str
    question: str
    contents: list[Content]
    round_number: int
    answer: str | None
    tool_execution_required: bool
    tool_requests: list[GraphToolRequest]
    tool_results: list[GraphToolExecutionResult]
