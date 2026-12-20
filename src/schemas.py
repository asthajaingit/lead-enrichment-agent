from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TeamMember(BaseModel):
    """A single leadership / team member."""

    name: str = Field(description="Full name of the person")
    role: Optional[str] = Field(
        default=None, description="Job title, e.g. 'CEO', 'Co-founder & CTO'"
    )
    linkedin_url: Optional[str] = Field(
        default=None,
        description="LinkedIn profile URL, only if explicitly present in the content. Never guess.",
    )


class CompanyIntel(BaseModel):
    """Structured data extracted by the LLM (the 5 required assignment fields)."""

    company_overview: str = Field(
        description="Concise summary of what the company does, in exactly 2 sentences."
    )
    target_audience: str = Field(
        description="Who the product is built for (ICP), e.g. 'Developers building backend applications'."
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Public generic emails found in the content (contact@, sales@, support@). Empty list if none.",
    )
    leadership: list[TeamMember] = Field(
        default_factory=list,
        description="Key leadership / team members found in the content. Empty list if none.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Between 0.0 and 1.0: how complete and reliable the extracted data is.",
    )

    @field_validator("contact_emails")
    @classmethod
    def clean_emails(cls, emails: list[str]) -> list[str]:
        # Lowercase, drop duplicates, and do a basic '@' sanity check
        seen: list[str] = []
        for email in emails:
            email = email.strip().lower()
            if "@" in email and email not in seen:
                seen.append(email)
        return seen


class CostInfo(BaseModel):
    """Bonus: token aur cost tracking."""

    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class DomainResult(BaseModel):
    """Final result for one domain, written to output.json."""

    domain: str
    status: Literal["success", "partial", "failed"]
    data: Optional[CompanyIntel] = None
    pages_scraped: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    cost: Optional[CostInfo] = None

class LeadershipExtraction(BaseModel):
    """Structured output of the web-search based leadership lookup."""

    people: list[TeamMember] = Field(
        default_factory=list,
        description="Founders and top executives explicitly named in the content. Empty list if none.",
    )