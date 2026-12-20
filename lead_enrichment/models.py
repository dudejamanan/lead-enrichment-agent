from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Citation(StrictModel):
    source_id: str = Field(pattern=r"^P[1-9][0-9]*$")
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)


class Overview(StrictModel):
    sentences: list[str] = Field(min_length=2, max_length=2)
    evidence: list[Citation] = Field(min_length=1, max_length=2)


class Audience(StrictModel):
    description: str = Field(min_length=4, max_length=350)
    evidence: list[Citation] = Field(min_length=1, max_length=2)


class Person(StrictModel):
    name: str = Field(min_length=2, max_length=100)
    role: str = Field(min_length=2, max_length=130)
    linkedin_url: str | None
    evidence: Citation


class Extraction(StrictModel):
    company_overview: Overview | None
    target_audience: Audience | None
    leadership: list[Person] = Field(max_length=6)


class Evidence(StrictModel):
    url: str
    quote: str


class Contact(StrictModel):
    email: str
    source_url: str


class Leader(StrictModel):
    name: str
    role: str
    linkedin_url: str | None
    evidence: Evidence


class Usage(StrictModel):
    provider: str = "ollama"
    model: str
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_api_cost_usd: float = 0.0


class Coverage(StrictModel):
    overview: bool
    audience: bool
    public_contact: bool
    leadership: bool
    linkedin: bool

    def score(self) -> float:
        weights = {"overview": 30, "audience": 25, "public_contact": 20,
                   "leadership": 20, "linkedin": 5}
        return sum(points for field, points in weights.items() if getattr(self, field)) / 100


class Lead(StrictModel):
    domain: str
    status: Literal["ok", "partial", "error"]
    company_overview: str | None = None
    target_audience: str | None = None
    contact_points: list[Contact] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)
    data_confidence_score: float = Field(ge=0, le=1, default=0)
    coverage: Coverage = Coverage(overview=False, audience=False, public_contact=False,
                                  leadership=False, linkedin=False)
    overview_evidence: list[Evidence] = Field(default_factory=list)
    audience_evidence: list[Evidence] = Field(default_factory=list)
    pages_crawled: list[str] = Field(default_factory=list)
    pages_attempted: int = 0
    context_characters: int = 0
    usage: Usage
    issues: list[str] = Field(default_factory=list)
