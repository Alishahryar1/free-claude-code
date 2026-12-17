"""OpenAI-compatible embeddings response models."""

from pydantic import BaseModel, ConfigDict, Field


class Embedding(BaseModel):
    """One embedding vector returned for a single input item."""

    model_config = ConfigDict(extra="allow")

    object: str = "embedding"
    embedding: list[float] = Field(min_length=1)
    index: int = Field(ge=0)


class EmbeddingsUsage(BaseModel):
    """Token usage reported by the embedding provider."""

    prompt_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class EmbeddingsResponse(BaseModel):
    """The complete OpenAI-compatible embeddings response."""

    model_config = ConfigDict(extra="allow")

    object: str = "list"
    data: list[Embedding]
    model: str
    usage: EmbeddingsUsage | None = None
