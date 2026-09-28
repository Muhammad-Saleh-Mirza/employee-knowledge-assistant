from __future__ import annotations

from ..config import SETTINGS
from .base import BaseGenerator, build_prompt
from .template_generator import TemplateGenerator


def get_generator(backend: str | None = None) -> BaseGenerator:
    backend = backend or SETTINGS.generator_backend
    if backend == "template":
        return TemplateGenerator()
    if backend == "anthropic":
        from .anthropic_generator import AnthropicGenerator

        return AnthropicGenerator()
    if backend == "openai":
        from .openai_generator import OpenAIGenerator

        return OpenAIGenerator()
    raise ValueError(f"Unknown generator backend: {backend!r}")


__all__ = ["BaseGenerator", "TemplateGenerator", "build_prompt", "get_generator"]
