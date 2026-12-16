"""Provider contract: what the rest of the system knows about an LLM."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMModelSpec:
    """Identity of the model that produced an answer (returned to the client)."""

    provider: str
    model_name: str


@dataclass(frozen=True, slots=True)
class LLMCompletion:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMProvider(Protocol):
    @property
    def model(self) -> LLMModelSpec: ...

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
    ) -> LLMCompletion:
        """Return one completion for the conversation."""
        ...
