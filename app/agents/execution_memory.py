"""Request-scoped memory for repository investigation tool executions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExecutionMemory:
    """Keep successful tool results available for the current investigation.

    The model conversation already contains tool responses. This cache prevents
    repeated read-only operations from redoing the same repository work, while
    its per-investigation lifetime avoids leaking data between requests.
    """

    _results: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _key(tool_name: str, arguments: dict[str, Any]) -> str:
        return json.dumps(
            [tool_name, arguments],
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    def get(self, tool_name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
        key = self._key(tool_name, arguments)
        if key not in self._results:
            return False, None
        return True, self._results[key]

    def remember(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        result: Any,
    ) -> None:
        self._results[self._key(tool_name, arguments)] = result
