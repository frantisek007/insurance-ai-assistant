from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Insurance policy question in German, English, or Slovak.",
        examples=["Ist ein Wasserschaden durch eine defekte Waschmaschine versichert?"],
    )
    top_k: int = Field(default=4, ge=1, le=10, description="Number of top chunks to retrieve.")
    max_distance: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Maximum cosine distance threshold (lower means more similar).",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
        description="Optional override for the Claude model name.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class SourcePassage(BaseModel):
    chunk_id: int
    document_name: str
    section_title: str
    chunk_index: int
    cosine_distance: float
    similarity_score: float
    excerpt: str


class LatencyMetrics(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    question: str
    answered: bool
    refusal_reason: str | None = None
    answer: str
    model: str
    sources: list[SourcePassage]
    latency: LatencyMetrics


class HealthResponse(BaseModel):
    status: str
    database: str
    llm_provider: str
    embedding_model: str
    chunk_count: int
