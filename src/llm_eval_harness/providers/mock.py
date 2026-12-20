"""Deterministic offline provider: the first rule whose `contains` text is in the prompt replies."""

from __future__ import annotations

from typing import Any

from .base import Completion, ProviderError


class MockProvider:
    def __init__(self, rules: list[dict[str, str]] | None = None, default_reply: str = "") -> None:
        self._rules: list[tuple[str, str]] = []
        for rule in rules or []:
            if not isinstance(rule, dict) or "contains" not in rule or "reply" not in rule:
                raise ProviderError("mock: each rule needs 'contains' and 'reply'")
            self._rules.append((str(rule["contains"]), str(rule["reply"])))
        self._default_reply = default_reply

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> MockProvider:
        return cls(rules=options.get("rules"), default_reply=str(options.get("default_reply", "")))

    def complete(self, model: str, prompt: str, system: str | None = None) -> Completion:
        reply = self._default_reply
        for needle, text in self._rules:
            if needle in prompt:
                reply = text
                break
        # No tokenizer here: whitespace-separated words stand in for tokens.
        return Completion(
            text=reply,
            input_tokens=_word_count(prompt) + _word_count(system or ""),
            output_tokens=_word_count(reply),
            stop_reason="end_turn",
        )


def _word_count(text: str) -> int:
    return len(text.split())
