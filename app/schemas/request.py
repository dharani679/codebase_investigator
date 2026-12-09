from pydantic import BaseModel, HttpUrl, Field


class InvestigationRequest(BaseModel):
    github_url: HttpUrl = Field(
        description="GitHub repository URL to investigate"
    )

    question: str = Field(
        min_length=5,
        description="Question about the repository"
    )