"""Shared types for agent tool results and cache entries."""

from typing import TypedDict


class SearchCodeMatch(TypedDict):
    file: str
    line_number: int
    code: str


class ToolError(TypedDict):
    error: str


class ToolValidationError(TypedDict):
    error: str
    details: list[dict[str, object]]


ToolResult = str | list[str] | list[SearchCodeMatch] | ToolError | ToolValidationError
