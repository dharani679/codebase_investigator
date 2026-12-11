"""Typed state for a single repository investigation run."""

from dataclasses import dataclass, field

from google.genai import types

from app.agents.execution_memory import ExecutionMemory


@dataclass
class AgentExecutionState:
    repo_path: str
    question: str
    deadline: float
    contents: list[types.Content] = field(default_factory=list)
    execution_memory: ExecutionMemory = field(default_factory=ExecutionMemory)
    round_number: int = 0
