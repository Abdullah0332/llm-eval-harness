"""Adapter for the Anthropic Messages API, using the official SDK."""

from __future__ import annotations

import os
from typing import Any

import anthropic

from .base import Completion, ProviderError

# Current Claude models think before answering and thinking tokens count
# towards max_tokens, so a small limit can cut off even a one-word answer.
DEFAULT_MAX_TOKENS = 16000
DEFAULT_API_KEY_ENV = "ANTHROPIC_API_KEY"


class AnthropicProvider:
    def __init__(
        self,
        client: Any,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        effort: str | None = None,
        key_env: str = DEFAULT_API_KEY_ENV,
    ) -> None:
        # `client` is an anthropic.Anthropic instance; tests pass a stand-in.
        self._client = client
        self._max_tokens = max_tokens
        self._effort = effort
        self._key_env = key_env

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> AnthropicProvider:
        key_env = options.get("api_key_env", DEFAULT_API_KEY_ENV)
        api_key = os.environ.get(key_env)
        if not api_key:
            raise ProviderError(f"anthropic: environment variable {key_env} is not set")
        return cls(
            client=anthropic.Anthropic(api_key=api_key),
            max_tokens=int(options.get("max_tokens", DEFAULT_MAX_TOKENS)),
            effort=options.get("effort"),
            key_env=key_env,
        )

    def complete(self, model: str, prompt: str, system: str | None = None) -> Completion:
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            request["system"] = system
        if self._effort:
            request["output_config"] = {"effort": self._effort}

        try:
            response = self._client.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise ProviderError(f"anthropic: authentication failed, check {self._key_env}") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("anthropic: rate limited after SDK retries") from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"anthropic: HTTP {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"anthropic: connection failed: {exc}") from exc

        # A refusal is HTTP 200 with stop_reason "refusal" and usually no text: scored as wrong.
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason,
        )
