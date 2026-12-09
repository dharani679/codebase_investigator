
from pydantic import BaseModel, HttpUrl, Field, field_validator, ConfigDict


class InvestigationRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    github_url: HttpUrl = Field(
        description="GitHub repository URL to investigate"
    )

    question: str = Field(
        min_length=5,
        max_length=2000,
        description="Question about the repository"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value
