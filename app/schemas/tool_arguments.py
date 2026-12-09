
from pathlib import PurePosixPath, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetFileStructureArgs(ToolArguments):
    pass


class SearchCodeArgs(ToolArguments):
    keyword: str = Field(min_length=1, max_length=100)

    @field_validator("keyword")
    @classmethod
    def validate_keyword(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Keyword cannot be empty.")

        return value


class ReadFileArgs(ToolArguments):
    file_path: str = Field(min_length=1, max_length=500)

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("File path cannot be empty.")

        normalized = value.replace("\\", "/")

        if (
            normalized.startswith("/")
            or PurePosixPath(normalized).is_absolute()
            or PureWindowsPath(value).is_absolute()
            or ".." in normalized.split("/")
        ):
            raise ValueError("Invalid repository file path.")

        return value
