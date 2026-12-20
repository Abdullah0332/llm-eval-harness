"""The interface every provider adapter implements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class ProviderError(RuntimeError):
    """A call failed or the adapter could not be set up."""


@dataclass(frozen=True)
class Completion:
    text: str
    # Token counts are None when the provider reports no usage; no cost is computed then.
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None


class Provider(Protocol):
    def complete(self, model: str, prompt: str, system: str | None = None) -> Completion:
        """Send one user prompt and return the model's text reply."""
        ...
