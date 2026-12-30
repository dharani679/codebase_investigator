from pathlib import Path

from google.genai.types import Content, Part

from app.agents.graph_state import InvestigationGraphState
from app.agents.investigation_graph import call_gemini, investigation_graph


SAMPLE_REPOSITORY = Path(__file__).resolve().parent / "fixtures" / "graph_repository"


def make_state(repo_path, *, tool_requests=None, tool_execution_required=False):
    return InvestigationGraphState(
        repo_path=str(repo_path),
        question="Where is the application entry point?",
        contents=[Content(role="user", parts=[Part(text="Earlier context")])],
        round_number=0,
        answer=None,
        tool_execution_required=tool_execution_required,
        tool_requests=tool_requests or [],
        tool_results=[],
    )


def test_graph_state_uses_google_genai_content_type():
    sample_content = Content(role="user", parts=[Part(text="Earlier context")])
    state = make_state("sample/repository")
    state["contents"] = [sample_content]

    assert state["contents"] == [sample_content]


def test_graph_ends_when_tool_execution_is_not_required():
    state = make_state(SAMPLE_REPOSITORY)

    result = investigation_graph.invoke(state)

    assert result == state


def test_graph_executes_one_tool_round_then_routes_to_end():
    state = make_state(SAMPLE_REPOSITORY, tool_execution_required=True)

    result = investigation_graph.invoke(state)

    assert result["round_number"] == 1
    assert result["tool_execution_required"] is False
    assert result["answer"] is None


def test_graph_executes_read_file():
    state = make_state(
        SAMPLE_REPOSITORY,
        tool_execution_required=True,
        tool_requests=[{"name": "read_file", "arguments": {"file_path": "sample.py"}}],
    )

    result = investigation_graph.invoke(state)

    assert result["tool_results"][0]["result"] == "1: def investigate():\n2:     return 42"


def test_graph_executes_search_code():
    state = make_state(
        SAMPLE_REPOSITORY,
        tool_execution_required=True,
        tool_requests=[{"name": "search_code", "arguments": {"keyword": "investigate"}}],
    )

    result = investigation_graph.invoke(state)

    assert result["tool_results"][0]["result"] == [
        {"file": "sample.py", "line_number": 1, "code": "def investigate():"}
    ]


def test_graph_executes_get_file_structure():
    state = make_state(
        SAMPLE_REPOSITORY,
        tool_execution_required=True,
        tool_requests=[{"name": "get_file_structure", "arguments": {}}],
    )

    result = investigation_graph.invoke(state)

    assert result["tool_results"][0]["result"] == ["sample.py"]


def test_graph_returns_error_for_unsupported_tool():
    state = make_state(
        ".",
        tool_execution_required=True,
        tool_requests=[{"name": "delete_repository", "arguments": {}}],
    )

    result = investigation_graph.invoke(state)

    assert result["tool_results"][0]["result"] == {"error": "Unknown tool: delete_repository"}


def test_graph_returns_validation_error_for_missing_or_invalid_arguments():
    state = make_state(
        SAMPLE_REPOSITORY,
        tool_execution_required=True,
        tool_requests=[
            {"name": "read_file"},
            {"name": "search_code", "arguments": {"keyword": "  "}},
        ],
    )

    result = investigation_graph.invoke(state)

    assert len(result["tool_results"]) == 2
    assert all(item["result"]["error"] == "Invalid tool arguments" for item in result["tool_results"])


def test_graph_captures_tool_execution_errors():
    state = make_state(
        SAMPLE_REPOSITORY,
        tool_execution_required=True,
        tool_requests=[{"name": "read_file", "arguments": {"file_path": "missing.py"}}],
    )

    result = investigation_graph.invoke(state)

    assert result["tool_results"][0]["result"] == {"error": "File not found"}


def test_tool_results_are_available_to_next_call_gemini_node():
    state = make_state(
        SAMPLE_REPOSITORY,
        tool_execution_required=True,
        tool_requests=[{"name": "read_file", "arguments": {"file_path": "sample.py"}}],
    )

    result = investigation_graph.invoke(state)
    next_node_update = call_gemini(result)

    assert next_node_update["tool_results"] == result["tool_results"]
