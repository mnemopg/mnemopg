"""Public interface of the generation module. Other modules import only from here."""

from mnemopg.generation.answer import INSUFFICIENT_ANSWER
from mnemopg.generation.context import build_context
from mnemopg.generation.errors import (
    GenerationError,
    InvalidQuestionError,
    LLMRequestError,
    LLMResponseError,
    LLMUnavailableError,
)
from mnemopg.generation.factory import build_llm_provider
from mnemopg.generation.models import (
    AnswerSource,
    GeneratedAnswer,
    GenerationOptions,
    SourceChunk,
)
from mnemopg.generation.openai_compat import OpenAICompatibleLLMProvider
from mnemopg.generation.prompt import PROMPT_VERSION
from mnemopg.generation.provider import (
    ChatMessage,
    LLMCompletion,
    LLMModelSpec,
    LLMProvider,
)
from mnemopg.generation.service import generate_answer

__all__ = [
    "INSUFFICIENT_ANSWER",
    "PROMPT_VERSION",
    "AnswerSource",
    "ChatMessage",
    "GeneratedAnswer",
    "GenerationError",
    "GenerationOptions",
    "InvalidQuestionError",
    "LLMCompletion",
    "LLMModelSpec",
    "LLMProvider",
    "LLMRequestError",
    "LLMResponseError",
    "LLMUnavailableError",
    "OpenAICompatibleLLMProvider",
    "SourceChunk",
    "build_context",
    "build_llm_provider",
    "generate_answer",
]
