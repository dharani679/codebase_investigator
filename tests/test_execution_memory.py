from app.agents.execution_memory import ExecutionMemory


def test_execution_memory_hits_only_same_tool_and_arguments():
    memory = ExecutionMemory()
    result = ["match"]
    memory.remember("search_code", {"keyword": "FastAPI"}, result)

    assert memory.get("search_code", {"keyword": "FastAPI"}) is result
    assert memory.get("search_code", {"keyword": "WebSocket"}) is None
    assert memory.get("read_file", {"keyword": "FastAPI"}) is None
