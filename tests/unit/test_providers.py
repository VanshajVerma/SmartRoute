"""Provider behavior using the real SDK with an offline HTTP transport."""

import json
import math
import traceback
from collections.abc import Callable
from typing import Any

import httpx
import openai
import pytest

from smartroute.core.schemas import ChatMessage
from smartroute.exceptions import SmartRouteError
from smartroute.models.metadata import ModelMetadata
from smartroute.providers import (
    AuthenticationProviderError,
    InvalidRequestProviderError,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
    ProviderError,
    ProviderResponse,
    RecoverableProviderError,
)


def model(provider: str = "openai") -> ModelMetadata:
    return ModelMetadata(
        name="friendly-name",
        provider=provider,
        model="upstream-id",
        tier="simple",
        input_price_per_million=1,
        output_price_per_million=2,
        context_window=1024,
    )


MESSAGES = [
    ChatMessage(role="system", content="secret system prompt"),
    ChatMessage(role="user", content="secret user prompt"),
    ChatMessage(role="assistant", content="previous answer"),
]


def offline_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> list[dict[str, Any]]:
    real_client = openai.OpenAI
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> openai.OpenAI:
        calls.append(kwargs)
        return real_client(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))
        )

    monkeypatch.setattr(openai, "OpenAI", factory)
    return calls


def response_json(*, usage: bool = True, content: object = "answer") -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": "request-id",
        "object": "chat.completion",
        "created": 1,
        "model": "upstream-id",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
    }
    if usage:
        result["usage"] = {
            "prompt_tokens": 12,
            "completion_tokens": 4,
            "total_tokens": 16,
        }
    return result


def test_mock_is_offline_and_supports_configured_failure() -> None:
    provider = MockProvider(response="deterministic")
    assert provider.supports_model(model("mock"))
    assert not provider.supports_model(model())
    first = provider.completion(
        model("mock"), MESSAGES, max_output_tokens=16, timeout=1
    )
    second = provider.completion(
        model("mock"), MESSAGES, max_output_tokens=16, timeout=1
    )
    assert first.content == second.content == "deterministic"
    assert first.input_tokens is first.output_tokens is None
    assert first.latency_ms >= 0
    assert first.raw_metadata == {}
    with pytest.raises(RecoverableProviderError):
        MockProvider(error=RecoverableProviderError("offline test")).completion(
            model("mock"), MESSAGES, max_output_tokens=16, timeout=1
        )


def test_response_metadata_defaults_are_independent() -> None:
    first = ProviderResponse(content="x", latency_ms=0)
    second = ProviderResponse(content="y", latency_ms=0)
    first.raw_metadata["key"] = "value"
    assert second.raw_metadata == {}


def test_mock_structured_output_is_a_json_object() -> None:
    response = MockProvider(response='text with "quotes"').completion(
        model("mock"),
        MESSAGES,
        max_output_tokens=16,
        timeout=1,
        requires_structured_output=True,
    )
    assert json.loads(response.content) == {"content": 'text with "quotes"'}


@pytest.mark.parametrize("provider_kind", ["openai", "ollama"])
@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("usage", [False, True])
def test_openai_compatible_execution(
    monkeypatch: pytest.MonkeyPatch, provider_kind: str, structured: bool, usage: bool
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=response_json(usage=usage))

    calls = offline_client(monkeypatch, handler)
    monkeypatch.setenv("MY_OPENAI_KEY", "sensitive-key")
    provider = (
        OpenAIProvider(api_key_env="MY_OPENAI_KEY", base_url="https://example.test/v1")
        if provider_kind == "openai"
        else OllamaProvider()
    )
    result = provider.completion(
        model(provider_kind),
        MESSAGES,
        max_output_tokens=32,
        timeout=2.5,
        requires_structured_output=structured,
    )
    assert provider.supports_model(model(provider_kind))
    assert not provider.supports_model(model("other"))
    assert len(requests) == 1
    request = requests[0]
    body = json.loads(request.content)
    assert body["model"] == "upstream-id"
    assert body["messages"] == [m.model_dump() for m in MESSAGES]
    token_field = "max_completion_tokens" if provider_kind == "openai" else "max_tokens"
    assert body[token_field] == 32
    assert (
        "max_tokens" if provider_kind == "openai" else "max_completion_tokens"
    ) not in body
    assert body.get("response_format") == (
        {"type": "json_object"} if structured else None
    )
    assert request.extensions["timeout"]["read"] == 2.5
    assert calls[0]["max_retries"] == 0
    assert request.headers["authorization"] == (
        "Bearer sensitive-key" if provider_kind == "openai" else "Bearer ollama"
    )
    assert str(request.url).startswith(
        "https://example.test/v1"
        if provider_kind == "openai"
        else "http://localhost:11434/v1"
    )
    assert result.content == "answer"
    assert result.input_tokens == (12 if usage else None)
    assert result.output_tokens == (4 if usage else None)
    assert result.latency_ms >= 0
    assert result.raw_metadata == {"finish_reason": "stop"}
    assert "secret" not in repr(result.raw_metadata)
    assert "sensitive-key" not in repr(result.raw_metadata)


def test_credentials_are_read_at_execution_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LATE_KEY", raising=False)
    provider = OpenAIProvider(api_key_env="LATE_KEY")
    with pytest.raises(AuthenticationProviderError):
        provider.completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    monkeypatch.setenv("LATE_KEY", "late-key")
    calls = offline_client(
        monkeypatch, lambda req: httpx.Response(200, json=response_json())
    )
    provider.completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    assert calls[0]["api_key"] == "late-key"


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({}, (None, None)),
        ({"prompt_tokens": 7}, (7, None)),
        ({"completion_tokens": 3}, (None, 3)),
    ],
)
def test_partial_usage_remains_unknown(
    monkeypatch: pytest.MonkeyPatch,
    usage: dict[str, int],
    expected: tuple[int | None, int | None],
) -> None:
    data = response_json()
    data["usage"] = usage
    offline_client(monkeypatch, lambda req: httpx.Response(200, json=data))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    response = OpenAIProvider().completion(
        model(), MESSAGES, max_output_tokens=1, timeout=1
    )
    assert (response.input_tokens, response.output_tokens) == expected


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": -1},
        {"completion_tokens": "secret provider content"},
        "secret provider content",
    ],
)
def test_invalid_usage_is_explicit_and_private(
    monkeypatch: pytest.MonkeyPatch, usage: Any
) -> None:
    data = response_json()
    data["usage"] = usage
    offline_client(monkeypatch, lambda req: httpx.Response(200, json=data))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(ProviderError, match="invalid usage") as caught:
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    assert "secret" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    ("messages", "tokens", "timeout", "structured"),
    [
        ([], 1, 1, False),
        ([ChatMessage(role="tool", content="x")], 1, 1, False),
        (MESSAGES, 0, 1, False),
        (MESSAGES, 1025, 1, False),
        (MESSAGES, True, 1, False),
        (MESSAGES, 1, 0, False),
        (MESSAGES, 1, math.inf, False),
        (MESSAGES, 1, math.nan, False),
        (MESSAGES, 1, True, False),
        (MESSAGES, 1, 1, "yes"),
    ],
)
def test_invalid_requests_fail_before_network(
    monkeypatch: pytest.MonkeyPatch,
    messages: Any,
    tokens: Any,
    timeout: Any,
    structured: Any,
) -> None:
    calls = offline_client(monkeypatch, lambda req: pytest.fail("unexpected request"))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    for provider, candidate in (
        (MockProvider(), model("mock")),
        (OpenAIProvider(), model()),
        (OllamaProvider(), model("ollama")),
    ):
        with pytest.raises(InvalidRequestProviderError):
            provider.completion(
                candidate,
                messages,
                max_output_tokens=tokens,
                timeout=timeout,
                requires_structured_output=structured,
            )
    assert not calls


def test_wrong_provider_and_unsafe_base_urls_are_rejected() -> None:
    with pytest.raises(InvalidRequestProviderError):
        MockProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    for url in (
        "file:///etc/passwd",
        "https://user:secret@example.com/v1",
        "https://example.com/v1?key=secret",
        "https://example.com:invalid/v1",
    ):
        with pytest.raises(InvalidRequestProviderError):
            OpenAIProvider(base_url=url)


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, InvalidRequestProviderError),
        (401, AuthenticationProviderError),
        (403, AuthenticationProviderError),
        (404, RecoverableProviderError),
        (408, RecoverableProviderError),
        (409, RecoverableProviderError),
        (422, InvalidRequestProviderError),
        (429, RecoverableProviderError),
        (500, RecoverableProviderError),
        (418, ProviderError),
    ],
)
def test_sdk_http_errors_are_normalized_without_sensitive_details(
    monkeypatch: pytest.MonkeyPatch, status: int, error: type[ProviderError]
) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            status, json={"error": {"message": "secret prompt and key"}}
        )

    offline_client(monkeypatch, handler)
    monkeypatch.setenv("OPENAI_API_KEY", "sensitive-key")
    with pytest.raises(error) as caught:
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    assert type(caught.value) is error
    assert isinstance(caught.value, SmartRouteError)
    assert len(attempts) == 1
    assert "secret" not in "".join(traceback.format_exception(caught.value))
    assert "sensitive-key" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("exception", [httpx.ReadTimeout, httpx.ConnectError])
def test_network_errors_are_recoverable_without_retries(
    monkeypatch: pytest.MonkeyPatch, exception: type[httpx.RequestError]
) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        raise exception("secret", request=request)

    offline_client(monkeypatch, handler)
    monkeypatch.setenv("OPENAI_API_KEY", "sensitive-key")
    with pytest.raises(RecoverableProviderError) as caught:
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    assert len(attempts) == 1
    assert "secret" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "choices",
    [
        [],
        [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": None},
            }
        ],
    ],
)
def test_missing_text_fails_explicitly(
    monkeypatch: pytest.MonkeyPatch, choices: list[dict[str, Any]]
) -> None:
    data = response_json()
    data["choices"] = choices
    offline_client(monkeypatch, lambda req: httpx.Response(200, json=data))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(ProviderError, match="no text completion"):
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)


def test_unexpected_errors_are_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_client(**kwargs: Any) -> Any:
        raise RuntimeError("bug")

    monkeypatch.setattr(openai, "OpenAI", broken_client)
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(RuntimeError, match="bug"):
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(
            200, text="<html>proxy</html>", headers={"content-type": "text/html"}
        ),
        httpx.Response(200, json=[1, 2]),
        httpx.Response(
            200, content=b"{not json", headers={"content-type": "application/json"}
        ),
    ],
)
def test_malformed_success_responses_are_recoverable(
    monkeypatch: pytest.MonkeyPatch, reply: httpx.Response
) -> None:
    offline_client(monkeypatch, lambda req: reply)
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(RecoverableProviderError, match="malformed"):
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)


def test_filtered_and_truncated_json_are_not_successes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    filtered = response_json(content="")
    filtered["choices"][0]["finish_reason"] = "content_filter"
    truncated = response_json(content='{"a": "tru')
    truncated["choices"][0]["finish_reason"] = "length"
    replies = iter([filtered, truncated])
    offline_client(monkeypatch, lambda req: httpx.Response(200, json=next(replies)))
    provider = OpenAIProvider()
    with pytest.raises(RecoverableProviderError, match="filtered"):
        provider.completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    with pytest.raises(ProviderError, match="truncated"):
        provider.completion(
            model(),
            MESSAGES,
            max_output_tokens=1,
            timeout=1,
            requires_structured_output=True,
        )


def test_client_is_reused_across_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = offline_client(
        monkeypatch, lambda req: httpx.Response(200, json=response_json())
    )
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    provider = OpenAIProvider()
    for _ in range(3):
        provider.completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    assert len(calls) == 1
    provider.close()


def test_content_filter_with_null_content_is_recoverable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = response_json(content=None)
    data["choices"][0]["finish_reason"] = "content_filter"
    offline_client(monkeypatch, lambda req: httpx.Response(200, json=data))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(RecoverableProviderError, match="filtered"):
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)


def test_budget_spent_without_text_is_not_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = response_json(content="")
    data["choices"][0]["finish_reason"] = "length"
    offline_client(monkeypatch, lambda req: httpx.Response(200, json=data))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(ProviderError, match="expected_output_tokens"):
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)


def sse(*events: dict[str, Any] | str) -> httpx.Response:
    lines = [e if isinstance(e, str) else json.dumps(e) for e in events]
    body = "".join(f"data: {line}\n\n" for line in lines)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=body.encode()
    )


def part(content: str | None = None, reason: str | None = None) -> dict[str, Any]:
    delta = {} if content is None else {"content": content}
    return {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "upstream-id",
        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
    }


def read(provider: OpenAIProvider, kind: str = "openai", **options: Any) -> list[Any]:
    return list(
        provider.stream(
            model(kind), MESSAGES, max_output_tokens=9, timeout=1, **options
        )
    )


@pytest.mark.parametrize("kind", ["openai", "ollama"])
def test_stream_yields_text_usage_and_finish_reason(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bodies: list[dict[str, Any]] = []
    usage = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        final = {**part(), "choices": [], "usage": usage}
        return sse(part("Hel"), part("lo"), part(reason="stop"), final, "[DONE]")

    offline_client(monkeypatch, handler)
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    provider = OpenAIProvider() if kind == "openai" else OllamaProvider()
    chunks = read(provider, kind, temperature=0.3)
    assert "".join(c.content for c in chunks) == "Hello"
    assert chunks[-1].finish_reason == "stop"
    assert [c.input_tokens for c in chunks if c.input_tokens] == [12]
    assert bodies[0]["stream"] is True and bodies[0]["temperature"] == 0.3
    assert bodies[0]["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    ("reply", "error", "match"),
    [
        (sse(part("Hel")), RecoverableProviderError, "early"),
        (sse(part(reason="length")), ProviderError, "expected_output_tokens"),
        (sse(part(reason="content_filter")), RecoverableProviderError, "filtered"),
        (sse("{broken"), RecoverableProviderError, "malformed"),
        (sse('"oops"'), RecoverableProviderError, "malformed"),
        (sse({"error": {"message": "secret"}}), ProviderError, "unexpected"),
        (
            sse({"error": {"message": "secret", "code": "rate_limit_exceeded"}}),
            RecoverableProviderError,
            "temporarily",
        ),
    ],
)
def test_broken_streams_are_classified(
    monkeypatch: pytest.MonkeyPatch,
    reply: httpx.Response,
    error: type[Exception],
    match: str,
) -> None:
    offline_client(monkeypatch, lambda req: reply)
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(error, match=match):
        read(OpenAIProvider())


def test_interrupted_stream_is_recoverable(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken(httpx.SyncByteStream):
        def __iter__(self):  # type: ignore[no-untyped-def]
            yield f"data: {json.dumps(part('Hel'))}\n\n".encode()
            raise httpx.ReadError("private")

    offline_client(monkeypatch, lambda req: httpx.Response(200, stream=Broken()))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(RecoverableProviderError, match="interrupted"):
        read(OpenAIProvider())


@pytest.mark.parametrize(
    ("status", "headers", "code", "retryable", "wait"),
    [
        (429, {"retry-after": "2"}, None, True, 2.0),
        (429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None, True, None),
        (429, {"retry-after": "nan"}, None, True, None),
        (429, {}, "insufficient_quota", False, None),
        (503, {}, None, True, None),
        (404, {}, None, False, None),
    ],
)
def test_retry_hints_from_error_responses(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    headers: dict[str, str],
    code: str | None,
    retryable: bool,
    wait: float | None,
) -> None:
    body = {"error": {"message": "secret", "code": code}}
    offline_client(
        monkeypatch, lambda req: httpx.Response(status, headers=headers, json=body)
    )
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(RecoverableProviderError) as caught:
        OpenAIProvider().completion(model(), MESSAGES, max_output_tokens=1, timeout=1)
    assert caught.value.retryable is retryable
    assert caught.value.retry_after == wait


def test_stream_rejects_truncated_json(monkeypatch: pytest.MonkeyPatch) -> None:
    offline_client(monkeypatch, lambda req: sse(part('{"a": "tr'), part("", "length")))
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    with pytest.raises(ProviderError, match="truncated"):
        read(OpenAIProvider(), requires_structured_output=True)
    assert read(OpenAIProvider())[-1].finish_reason == "length"
