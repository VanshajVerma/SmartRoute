"""HTTP contract tests, using only in-process mock providers."""

import asyncio
import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import smartroute.api as api_module
from smartroute.api import create_app, create_app_from_env
from smartroute.config import load_config
from smartroute.core.router import SmartRouter
from smartroute.core.schemas import ChatMessage
from smartroute.models.metadata import ModelMetadata
from smartroute.providers.base import (
    BaseProvider,
    ProviderResponse,
    RecoverableProviderError,
)

CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"
KEY = "test-key-not-a-secret"
HEADERS = {"Authorization": f"Bearer {KEY}"}
MESSAGES = [{"role": "user", "content": "Hello"}]


class RecordingProvider(BaseProvider):
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.error: Exception | None = None
        self.finish_reason: object = "stop"

    def supports_model(self, model: ModelMetadata) -> bool:
        return model.provider == "mock"

    def completion(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        *,
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool = False,
    ) -> ProviderResponse:
        self.calls.append(model.name)
        if self.error:
            raise self.error
        assert max_output_tokens == 256
        assert 0 < timeout <= 30
        return ProviderResponse(
            content="mock answer",
            input_tokens=2,
            output_tokens=3,
            latency_ms=1,
            raw_metadata={"finish_reason": self.finish_reason},
        )


@pytest.fixture
def api() -> tuple[TestClient, SmartRouter, RecordingProvider]:
    provider = RecordingProvider()
    router = SmartRouter(load_config(CONFIG), providers={"mock": provider})
    return TestClient(create_app(router=router, api_key=KEY)), router, provider


def test_endpoints_reuse_router_and_only_chat_calls_provider(
    api: tuple[TestClient, SmartRouter, RecordingProvider],
) -> None:
    client, router, provider = api
    assert client.get("/health", headers=HEADERS).json() == {"status": "ok"}
    models = client.get("/v1/models", headers=HEADERS).json()
    assert [model["id"] for model in models["data"]] == ["fast", "balanced", "powerful"]
    analysis = client.post("/v1/analyze", headers=HEADERS, json={"messages": MESSAGES})
    assert analysis.status_code == 200
    assert (
        analysis.json()
        == router._analyze(
            [ChatMessage(**message) for message in MESSAGES],
            requires_tool_use=False,
            requires_structured_output=False,
            requires_multimodal=False,
        )[1].model_dump()
    )
    decision = client.post("/v1/route", headers=HEADERS, json={"messages": MESSAGES})
    assert decision.status_code == 200
    assert decision.json() == router.route(MESSAGES).model_dump()
    assert provider.calls == []
    result = client.post(
        "/v1/chat/completions",
        headers=HEADERS,
        json={"model": "auto", "messages": MESSAGES},
    )
    assert result.status_code == 200
    payload = result.json()
    assert payload["object"] == "chat.completion"
    assert payload["model"] == decision.json()["selected_model"]
    assert payload["choices"][0]["message"] == {
        "role": "assistant",
        "content": "mock answer",
    }
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"] == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }
    assert provider.calls == [payload["model"]]
    assert client.get("/v1/metrics", headers=HEADERS).json() == {
        "requests": 5,
        "errors": 0,
    }


def test_override_and_policy_cannot_be_bypassed(
    api: tuple[TestClient, SmartRouter, RecordingProvider],
) -> None:
    client, router, provider = api
    response = client.post(
        "/v1/chat/completions",
        headers=HEADERS,
        json={"model": "balanced", "messages": MESSAGES},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "balanced"
    router.config.router.constraints.allowed_providers = []
    assert client.get("/v1/models", headers=HEADERS).json()["data"] == []
    response = client.post(
        "/v1/chat/completions",
        headers=HEADERS,
        json={"model": "balanced", "messages": MESSAGES},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_eligible_model"
    assert provider.calls == ["balanced"]


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "auto", "messages": MESSAGES, "stream": True},
        {"model": "auto", "messages": MESSAGES, "stream": 0},
        {"model": "auto", "messages": MESSAGES, "temperature": 0.5},
        {"model": "auto", "messages": MESSAGES, "max_tokens": 1},
        {"model": "auto", "messages": MESSAGES, "tools": []},
        {"model": "auto", "messages": []},
        {"model": "auto", "messages": [{"role": "tool", "content": "x"}]},
        {"model": "auto", "messages": [{"role": "user", "content": ["x"]}]},
        {"model": "auto", "messages": [{"role": "user", "content": ""}]},
        {"model": "auto", "messages": [{"role": "user", "content": "x" * 16385}]},
        {"model": "auto", "messages": MESSAGES * 65},
        {"model": "auto", "messages": MESSAGES, "extra-secret": "sensitive"},
    ],
)
def test_invalid_and_unsupported_chat_parameters_are_rejected(
    api: tuple[TestClient, SmartRouter, RecordingProvider], payload: dict[str, object]
) -> None:
    client, _, provider = api
    response = client.post("/v1/chat/completions", headers=HEADERS, json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert "sensitive" not in response.text
    assert not provider.calls


def test_authentication_and_errors_do_not_echo_sensitive_data(
    api: tuple[TestClient, SmartRouter, RecordingProvider],
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _, provider = api
    for headers in ({}, {"Authorization": "Bearer wrong-secret"}):
        response = client.get("/health", headers=headers)
        assert response.status_code == 401
        assert "wrong-secret" not in response.text
    provider.error = RecoverableProviderError("secret provider error")
    response = client.post(
        "/v1/chat/completions",
        headers=HEADERS,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "private prompt"}],
        },
    )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_error"
    assert "secret provider error" not in response.text
    assert "private prompt" not in response.text
    assert "secret provider error" not in caplog.text
    assert "private prompt" not in caplog.text
    assert KEY not in caplog.text
    provider.error = RuntimeError("unexpected private error")
    response = client.post(
        "/v1/chat/completions",
        headers=HEADERS,
        json={"model": "auto", "messages": MESSAGES},
    )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "unexpected private error" not in response.text
    assert "unexpected private error" not in caplog.text
    records = [r for r in caplog.records if r.name == "smartroute.api"]
    assert [r.getMessage() for r in records] == [
        "Unexpected API failure: error_type=RuntimeError"
    ]
    assert all(r.exc_info is None and r.stack_info is None for r in records)
    assert (
        client.get("/not-found", headers=HEADERS).json()["error"]["code"]
        == "http_error"
    )
    invalid = client.post(
        "/v1/route", headers=HEADERS, content='{"messages": "private prompt"}'
    )
    assert invalid.status_code == 422
    assert "private prompt" not in invalid.text


@pytest.mark.parametrize("after_start", [False, True])
def test_guard_logs_safe_exception_type_before_and_after_response(
    after_start: bool, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "private prompt"
    state = api_module._HTTPState()

    async def failing_app(scope: object, receive: object, send: object) -> None:
        if after_start:
            await send({"type": "http.response.start", "status": 200, "headers": []})  # type: ignore[operator]
        # A dynamically named exception must not leak its class name either.
        raise type(KEY, (Exception,), {})(secret)

    app = api_module._Guard(failing_app, api_key=KEY, state=state)  # type: ignore[arg-type]
    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": secret.encode(), "more_body": False}

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    with caplog.at_level(logging.ERROR, logger="smartroute.api"):
        asyncio.run(
            app(
                {  # type: ignore[typeddict-item]
                    "type": "http",
                    "headers": [(b"authorization", HEADERS["Authorization"].encode())],
                },
                receive,  # type: ignore[arg-type]
                send,  # type: ignore[arg-type]
            )
        )
    assert sent[0]["status"] == (200 if after_start else 500)
    if not after_start:
        assert json.loads(sent[1]["body"]) == {  # type: ignore[arg-type]
            "error": {"code": "internal_error", "message": "Internal server error."}
        }
    else:
        assert len(sent) == 1
    records = [r for r in caplog.records if r.name == "smartroute.api"]
    assert [r.getMessage() for r in records] == [
        "Unexpected API failure: error_type=Exception"
    ]
    assert all(r.exc_info is None and r.stack_info is None for r in records)
    assert secret not in caplog.text
    assert KEY not in caplog.text


def test_guard_handles_unexpected_body_read_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(config=load_config(CONFIG), api_key=KEY)
    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        raise RuntimeError(f"private prompt {KEY}")

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    with caplog.at_level(logging.ERROR, logger="smartroute.api"):
        asyncio.run(
            app(
                {  # type: ignore[typeddict-item]
                    "type": "http",
                    "headers": [(b"authorization", HEADERS["Authorization"].encode())],
                },
                receive,  # type: ignore[arg-type]
                send,  # type: ignore[arg-type]
            )
        )
    assert sent[0]["status"] == 500
    assert json.loads(sent[1]["body"]) == {  # type: ignore[arg-type]
        "error": {"code": "internal_error", "message": "Internal server error."}
    }
    assert [r.getMessage() for r in caplog.records if r.name == "smartroute.api"] == [
        "Unexpected API failure: error_type=RuntimeError"
    ]
    assert "private prompt" not in caplog.text
    assert KEY not in caplog.text


def test_internal_exception_handler_logs_without_sensitive_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(config=load_config(CONFIG), api_key=KEY)

    @app.middleware("http")
    async def failing_middleware(request: object, call_next: object) -> object:
        raise RuntimeError(f"private prompt {KEY}")

    with caplog.at_level(logging.ERROR, logger="smartroute.api"):
        response = TestClient(app, raise_server_exceptions=False).get(
            "/health", headers=HEADERS
        )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    records = [r for r in caplog.records if r.name == "smartroute.api"]
    assert [r.getMessage() for r in records] == [
        "Unexpected API failure: error_type=RuntimeError"
    ]
    assert all(r.exc_info is None and r.stack_info is None for r in records)
    assert "private prompt" not in caplog.text
    assert KEY not in caplog.text


def test_body_limit_and_strict_flags(
    api: tuple[TestClient, SmartRouter, RecordingProvider],
) -> None:
    client, _, provider = api
    too_large = client.post("/v1/route", headers=HEADERS, content=b"x" * 262145)
    assert too_large.status_code == 413
    invalid = client.post(
        "/v1/route",
        headers=HEADERS,
        json={"messages": MESSAGES, "requires_tool_use": "false"},
    )
    assert invalid.status_code == 422
    assert not provider.calls


def test_factory_requires_explicit_secure_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(CONFIG)
    with pytest.raises(ValueError):
        create_app(api_key=KEY)
    with pytest.raises(ValueError):
        create_app(config=config, router=SmartRouter(config), api_key=KEY)
    with pytest.raises(ValueError):
        create_app(config=config, api_key="")
    app = create_app(config=config, api_key=KEY)
    config.router.constraints.allowed_providers = []
    assert TestClient(app).get("/v1/models", headers=HEADERS).json()["data"]
    config.router.constraints.expected_output_tokens = 4097
    with pytest.raises(ValueError):
        create_app(config=config, api_key=KEY)
    monkeypatch.delenv("SMARTROUTE_CONFIG", raising=False)
    monkeypatch.delenv("SMARTROUTE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        create_app_from_env()
    monkeypatch.setenv("SMARTROUTE_CONFIG", str(CONFIG))
    monkeypatch.setenv("SMARTROUTE_API_KEY", KEY)
    assert (
        TestClient(create_app_from_env()).get("/health", headers=HEADERS).status_code
        == 200
    )


def test_chunked_body_limit_without_content_length() -> None:
    app = create_app(config=load_config(CONFIG), api_key=KEY)
    sent: list[dict[str, object]] = []
    chunks = iter(
        [
            {"type": "http.request", "body": b"x" * 200_000, "more_body": True},
            {"type": "http.request", "body": b"x" * 100_000, "more_body": False},
        ]
    )

    async def receive() -> dict[str, object]:
        return next(chunks)

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    asyncio.run(
        app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/route",
                "raw_path": b"/v1/route",
                "query_string": b"",
                "headers": [(b"authorization", f"Bearer {KEY}".encode())],
                "client": ("127.0.0.1", 1),
                "server": ("127.0.0.1", 8000),
            },
            receive,  # type: ignore[arg-type]
            send,  # type: ignore[arg-type]
        )
    )
    assert sent[0]["status"] == 413


def test_body_timeout_and_concurrency_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_module, "_BODY_TIMEOUT_SECONDS", 0.01)
    app = create_app(config=load_config(CONFIG), api_key=KEY)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/route",
        "raw_path": b"/v1/route",
        "query_string": b"",
        "headers": [(b"authorization", f"Bearer {KEY}".encode())],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8000),
    }

    async def run() -> None:
        results: list[list[dict[str, object]]] = [[] for _ in range(33)]
        release = asyncio.Event()

        async def receive() -> dict[str, object]:
            await release.wait()
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: dict[str, object], index: int) -> None:
            results[index].append(message)

        async def request(index: int) -> None:
            async def send_for_request(message: dict[str, object]) -> None:
                await send(message, index)

            await app(scope, receive, send_for_request)  # type: ignore[arg-type]

        first = [asyncio.create_task(request(i)) for i in range(32)]
        await asyncio.sleep(0)
        await request(32)
        assert results[32][0]["status"] == 429
        await asyncio.gather(*first)
        assert all(result[0]["status"] == 408 for result in results[:32])

    asyncio.run(run())


def test_ordinary_prompts_with_capability_keywords_complete(
    api: tuple[TestClient, SmartRouter, RecordingProvider],
) -> None:
    client, _, provider = api
    for content in (
        "Generate a Python CSV parser function",
        "Explain how to use the API for pagination",
        "Describe how image compression works",
        "How do I run the script at boot on Linux?",
        "Return the answer as XML",
    ):
        body = {"model": "auto", "messages": [{"role": "user", "content": content}]}
        response = client.post("/v1/chat/completions", headers=HEADERS, json=body)
        assert response.status_code == 200, (content, response.json())
    assert len(provider.calls) == 5


def test_lowercase_bearer_scheme_and_validation_config(
    api: tuple[TestClient, SmartRouter, RecordingProvider],
) -> None:
    client, _, _ = api
    lower = {"Authorization": f"bearer {KEY}"}
    assert client.get("/health", headers=lower).status_code == 200
    config = load_config(CONFIG)
    config.router.validation.enabled = True
    with pytest.raises(ValueError, match="validation"):
        create_app(config=config, api_key=KEY)


def test_unknown_finish_reasons_are_not_exposed(
    api: tuple[TestClient, SmartRouter, RecordingProvider],
) -> None:
    client, _, provider = api
    for value in ("private detail", ["stop"], None):
        provider.finish_reason = value
        body = {"model": "auto", "messages": MESSAGES}
        payload = client.post("/v1/chat/completions", headers=HEADERS, json=body)
        assert payload.json()["choices"][0]["finish_reason"] is None
