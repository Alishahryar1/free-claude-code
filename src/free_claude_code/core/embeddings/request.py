"""OpenAI-compatible embeddings request model."""

from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EmbeddingsRequest(BaseModel):
    """A single embeddings request, validated before provider routing."""

    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    model: str | None = Field(default=None)
    input: str | list[str] = Field(min_length=1)
    user: str | None = None
    encoding_format: str | None = None
    dimensions: int | None = Field(default=None, gt=0)
    # Provider-specific extra parameters passed through to the upstream
    # embeddings endpoint (e.g. NVIDIA NIM's modality / input_type / truncate).
    extra_body: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_input(self) -> Self:
        if isinstance(self.input, list):
            if not self.input:
                raise ValueError("input must not be empty")
            for item in self.input:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("input items must be non-empty strings")
        elif not isinstance(self.input, str) or not self.input.strip():
            raise ValueError("input must be a non-empty string")
        if self.encoding_format is not None and self.encoding_format not in {
            "float",
            "base64",
        }:
            raise ValueError("encoding_format must be 'float' or 'base64'")
        if self.model is not None and not self.model.strip():
            raise ValueError("model must not be blank")
        return self

    def body(self) -> dict:
        return self.model_dump(mode="json", exclude_unset=True)
