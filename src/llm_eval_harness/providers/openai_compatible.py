"""Adapter for any server that implements POST {base_url}/chat/completions."""

from __future__ import annotations

import os
from typing import Any

import httpx

from .base import Completion, ProviderError

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_TIMEOUT_SECONDS = 120.0


class OpenAICompatibleProvider:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        max_tokens: int | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # `transport` exists so tests can answer requests in-process.
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )
        self._max_tokens = max_tokens

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> OpenAICompatibleProvider:
        key_env = options.get("api_key_env", DEFAULT_API_KEY_ENV)
        api_key = os.environ.get(key_env) if key_env else None
        # Local servers often need no key: set `api_key_env: null` for those.
        if key_env and not api_key:
            raise ProviderError(f"openai_compatible: environment variable {key_env} is not set")
        max_tokens = options.get("max_tokens")
        return cls(
            base_url=options.get("base_url", DEFAULT_BASE_URL),
            api_key=api_key,
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            timeout=float(options.get("timeout", DEFAULT_TIMEOUT_SECONDS)),
        )

    def complete(self, model: str, prompt: str, system: str | None = None) -> Completion:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {"model": model, "messages": messages}
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens

        try:
            response = self._http.post("/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:200]
            raise ProviderError(
                f"openai_compatible: HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"openai_compatible: request failed: {exc}") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError("openai_compatible: unexpected response shape") from exc

        usage = body.get("usage") or {}
        return Completion(
            text=text,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            stop_reason=choice.get("finish_reason"),
        )
