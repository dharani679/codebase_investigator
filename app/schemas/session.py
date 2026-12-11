from datetime import datetime
from enum import Enum
from urllib.parse import urlparse
from uuid import UUID

from pydantic import BaseModel, ConfigDict, HttpUrl, field_validator


class SessionStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    EXPIRED = "EXPIRED"


class RepositoryStatus(str, Enum):
    PENDING = "PENDING"
    CLONING = "CLONING"
    READY = "READY"
    FAILED = "FAILED"


class SessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    github_url: HttpUrl

    @field_validator("github_url")
    @classmethod
    def validate_github_url(cls, value: HttpUrl) -> HttpUrl:
        parsed_url = urlparse(str(value))
        repository_parts = [part for part in parsed_url.path.strip("/").split("/") if part]
        if (
            parsed_url.scheme != "https"
            or parsed_url.hostname != "github.com"
            or len(repository_parts) != 2
        ):
            raise ValueError("github_url must be an HTTPS GitHub repository URL (owner/repository).")
        return value


class SessionResponse(BaseModel):
    session_id: UUID
    github_url: HttpUrl
    status: SessionStatus
    repository_status: RepositoryStatus
    local_repository_path: str
    created_at: datetime
