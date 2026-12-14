"""Typed state for a single repository investigation run."""

from dataclasses import dataclass, field
from enum import Enum
from uuid import UUID, uuid4

from google.genai import types

from app.agents.execution_memory import ExecutionMemory


class ExecutionStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"


@dataclass
class AgentExecutionState:
    repo_path: str
    question: str
    deadline: float
    investigation_id: UUID = field(default_factory=uuid4)
    status: ExecutionStatus = ExecutionStatus.PENDING
    error: str | None = None
    contents: list[types.Content] = field(default_factory=list)
    execution_memory: ExecutionMemory = field(default_factory=ExecutionMemory)
    round_number: int = 0
