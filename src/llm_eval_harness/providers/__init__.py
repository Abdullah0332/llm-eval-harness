"""Provider adapters and the factory that builds one from a model entry."""

from __future__ import annotations

from ..config import ModelSpec
from .base import Completion, Provider, ProviderError
from .mock import MockProvider

PROVIDER_NAMES = ("mock", "anthropic", "openai_compatible")


def build_provider(spec: ModelSpec) -> Provider:
    # The real adapters are imported lazily so the mock path loads no HTTP client.
    if spec.provider == "mock":
        return MockProvider.from_options(spec.options)
    if spec.provider == "anthropic":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider.from_options(spec.options)
    if spec.provider == "openai_compatible":
        from .openai_compatible import OpenAICompatibleProvider

        return OpenAICompatibleProvider.from_options(spec.options)
    raise ProviderError(
        f"unknown provider '{spec.provider}' for model '{spec.name}' "
        f"(expected one of: {', '.join(PROVIDER_NAMES)})"
    )


__all__ = ["Completion", "Provider", "ProviderError", "build_provider", "PROVIDER_NAMES"]
