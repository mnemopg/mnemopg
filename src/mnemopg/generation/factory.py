"""Create the chat provider from caller-supplied settings."""

from typing import TYPE_CHECKING

from mnemopg.generation.openai_compat import OpenAICompatibleLLMProvider
from mnemopg.generation.provider import LLMProvider

if TYPE_CHECKING:
    from mnemopg.config import MnemopgSettings


def build_llm_provider(settings: "MnemopgSettings") -> LLMProvider | None:
    """Return None if chat generation is disabled."""
    cfg = settings.llm
    if cfg is None:
        return None
    return OpenAICompatibleLLMProvider(
        provider_name=cfg.provider_name,
        base_url=str(cfg.base_url),
        api_key=cfg.api_key.get_secret_value() if cfg.api_key else None,
        model_name=cfg.model_name,
        timeout_seconds=cfg.timeout_seconds,
        max_attempts=cfg.max_attempts,
    )
