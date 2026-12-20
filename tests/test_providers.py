import json
from types import SimpleNamespace

import anthropic
import httpx
import httpx2
import pytest

from llm_eval_harness.config import ModelSpec
from llm_eval_harness.providers import build_provider
from llm_eval_harness.providers.anthropic_provider import AnthropicProvider
from llm_eval_harness.providers.base import ProviderError
from llm_eval_harness.providers.mock import MockProvider
from llm_eval_harness.providers.openai_compatible import OpenAICompatibleProvider


def test_mock_first_matching_rule_wins_and_is_repeatable():
    provider = MockProvider(
        rules=[{"contains": "France", "reply": "Paris"}, {"contains": "capital", "reply": "?"}],
        default_reply="unknown",
    )
    first = provider.complete("m", "capital of France")
    assert first.text == "Paris"
    assert provider.complete("m", "capital of France") == first
    assert provider.complete("m", "capital of Spain").text == "?"
    assert provider.complete("m", "weather").text == "unknown"


def test_mock_counts_words_as_tokens():
    provider = MockProvider(default_reply="one two three")
    completion = provider.complete("m", "four words right here", system="two words")
    assert (completion.input_tokens, completion.output_tokens) == (6, 3)


def test_mock_rejects_malformed_rules():
    with pytest.raises(ProviderError):
        MockProvider(rules=[{"contains": "x"}])


class FakeMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.requests = response, error, []

    def create(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.response


def anthropic_response(blocks, stop_reason="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(**b) for b in blocks],
        usage=SimpleNamespace(input_tokens=12, output_tokens=34),
        stop_reason=stop_reason,
    )


def test_anthropic_builds_request_and_reads_text_blocks_only():
    messages = FakeMessages(
        anthropic_response(
            [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Paris"}]
        )
    )
    provider = AnthropicProvider(SimpleNamespace(messages=messages), max_tokens=500, effort="low")

    completion = provider.complete("claude-haiku-5-5", "Capital of France?", system="Be brief.")

    assert completion.text == "Paris"
    assert (completion.input_tokens, completion.output_tokens) == (12, 34)
    assert messages.requests == [
        {
            "model": "claude-haiku-5-5",
            "max_tokens": 500,
            "messages": [{"role": "user", "content": "Capital of France?"}],
            "system": "Be brief.",
            "output_config": {"effort": "low"},
        }
    ]


def test_anthropic_omits_optional_fields():
    messages = FakeMessages(anthropic_response([{"type": "text", "text": "x"}]))
    AnthropicProvider(SimpleNamespace(messages=messages)).complete("claude-opus-5-5", "hi")
    assert set(messages.requests[0]) == {"model", "max_tokens", "messages"}


def test_anthropic_refusal_gives_empty_text_and_keeps_the_reason():
    messages = FakeMessages(anthropic_response([], stop_reason="refusal"))
    completion = AnthropicProvider(SimpleNamespace(messages=messages)).complete("m", "hi")
    assert completion.text == "" and completion.stop_reason == "refusal"


def sdk_error(cls, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("nope", response=httpx2.Response(status, request=request), body=None)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (sdk_error(anthropic.AuthenticationError, 401), "authentication failed"),
        (sdk_error(anthropic.RateLimitError, 429), "rate limited"),
        (sdk_error(anthropic.InternalServerError, 500), "HTTP 500"),
        (
            anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x.invalid")),
            "connection failed",
        ),
    ],
)
def test_anthropic_sdk_errors_become_provider_errors(error, message):
    provider = AnthropicProvider(SimpleNamespace(messages=FakeMessages(error=error)))
    with pytest.raises(ProviderError, match=message):
        provider.complete("m", "hi")


def test_anthropic_auth_error_names_the_configured_key_variable():
    error = sdk_error(anthropic.AuthenticationError, 401)
    client = SimpleNamespace(messages=FakeMessages(error=error))
    provider = AnthropicProvider(client, key_env="TEAM_KEY")
    with pytest.raises(ProviderError, match="check TEAM_KEY"):
        provider.complete("claude-opus-5-5", "hi")


def test_anthropic_needs_its_key_before_any_call(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    spec = ModelSpec(name="c", provider="anthropic", model="claude-haiku-5-5")
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY is not set"):
        build_provider(spec)


def openai_provider(handler, **kwargs):
    return OpenAICompatibleProvider(
        base_url="https://llm.test/v1", transport=httpx.MockTransport(handler), **kwargs
    )


def test_openai_compatible_request_and_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "43"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 1},
            },
        )

    provider = openai_provider(handler, api_key="test-key", max_tokens=64)
    completion = provider.complete("some-model", "17 + 26?", system="Number only.")

    assert seen["url"] == "https://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"] == {
        "model": "some-model",
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": "Number only."},
            {"role": "user", "content": "17 + 26?"},
        ],
    }
    assert completion.text == "43" and completion.stop_reason == "stop"
    assert (completion.input_tokens, completion.output_tokens) == (20, 1)


def test_openai_compatible_without_usage_or_key():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        assert "max_tokens" not in json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    completion = openai_provider(handler).complete("m", "hi")
    assert completion.text == "ok"
    assert completion.input_tokens is None and completion.output_tokens is None


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(429, text="slow down"), "HTTP 429: slow down"),
        (httpx.Response(200, json={"choices": []}), "unexpected response shape"),
        (httpx.Response(200, text="<html>"), "unexpected response shape"),
    ],
)
def test_openai_compatible_failures_become_provider_errors(response, message):
    with pytest.raises(ProviderError, match=message):
        openai_provider(lambda request: response).complete("m", "hi")


def test_openai_compatible_network_failure_becomes_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderError, match="request failed"):
        openai_provider(handler).complete("m", "hi")


def test_openai_compatible_key_env_handling(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    spec = ModelSpec(name="o", provider="openai_compatible", model="m")
    with pytest.raises(ProviderError, match="OPENAI_API_KEY is not set"):
        build_provider(spec)
    keyless = ModelSpec(
        name="local", provider="openai_compatible", model="m", options={"api_key_env": None}
    )
    assert isinstance(build_provider(keyless), OpenAICompatibleProvider)


def test_unknown_provider_is_rejected():
    with pytest.raises(ProviderError, match="unknown provider 'nope'"):
        build_provider(ModelSpec(name="x", provider="nope", model="m"))
