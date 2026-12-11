"""Request-scoped memory for repository investigation tool executions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from collections.abc import Mapping

from app.agents.execution_types import ToolResult


@dataclass
class ExecutionMemory:
    """Keep successful tool results available for the current investigation.

    The model conversation already contains tool responses. This cache prevents
    repeated read-only operations from redoing the same repository work, while
    its per-investigation lifetime avoids leaking data between requests.
    """

    _results: dict[str, ToolResult] = field(default_factory=dict)

    @staticmethod
    def _key(tool_name: str, arguments: Mapping[str, object]) -> str:
        return json.dumps(
            [tool_name, arguments],
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    def get(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
    ) -> ToolResult | None:
        key = self._key(tool_name, arguments)
        return self._results.get(key)

    def remember(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        result: ToolResult,
    ) -> None:
        self._results[self._key(tool_name, arguments)] = result
