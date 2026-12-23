"""Authenticated, bounded HTTP interface to the SmartRouter SDK.

``create_app`` requires an explicit router or config and a bearer key.
``create_app_from_env`` is the Uvicorn factory; it requires SMARTROUTE_CONFIG
and SMARTROUTE_API_KEY. Bind to loopback unless deployment is secured separately.
Chat supports text messages, model aliases (or ``auto``), streaming, temperature,
and an output token limit. Other OpenAI features are rejected.
Metrics are process-local HTTP counters, not persistent billing information.
"""

import asyncio
import builtins
import hmac
import json
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from typing import Literal

try:
    import anyio
    from fastapi import FastAPI, Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse, StreamingResponse
except ImportError as exc:
    raise ImportError(
        "The HTTP API needs FastAPI and Uvicorn; install smartroute's 'server' extra"
    ) from exc
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from smartroute.config import SmartRouteConfig, load_config
from smartroute.core.router import SmartRouter
from smartroute.core.schemas import ChatMessage, CompletionResponse
from smartroute.core.streaming import CompletionStream
from smartroute.exceptions import (
    ConfigurationError,
    NoEligibleModelError,
    ValidationFailedError,
)
from smartroute.providers.base import InvalidRequestProviderError, ProviderError

_MAX_BODY_BYTES = 262_144
_MAX_MESSAGES = 64
_MAX_MESSAGE_CHARS = 16_384
_MAX_OUTPUT_TOKENS = 4096
_MAX_IN_FLIGHT = 32
_BODY_TIMEOUT_SECONDS = 10
_FINISH_REASONS = frozenset({"stop", "length"})
_BUILTIN_EXCEPTION_TYPES = {
    value: name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, Exception)
}
logger = logging.getLogger(__name__)


def _log_unexpected(exc: Exception) -> None:
    # Custom exception type names can themselves contain sensitive data.
    error_type = _BUILTIN_EXCEPTION_TYPES.get(type(exc), "Exception")
    logger.error("Unexpected API failure: error_type=%s", error_type)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": {"code": code, "message": message}}
    )


class _HTTPState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_flight = 0
        self.requests = 0
        self.errors = 0


class _Guard:
    """Authenticate and bound request bodies before FastAPI parses them."""

    def __init__(self, app: ASGIApp, *, api_key: str, state: _HTTPState) -> None:
        self.app = app
        self.key = api_key.encode("utf-8")
        self.state = state

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        auth = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
        if (
            len(auth) != 1
            or len(auth[0]) > 1024
            or auth[0][:7].lower() != b"bearer "
            or not hmac.compare_digest(auth[0][7:], self.key)
        ):
            response = _error(401, "unauthorized", "Authentication required.")
            response.headers["WWW-Authenticate"] = "Bearer"
            await response(scope, receive, send)
            return
        with self.state.lock:
            accepted = self.state.in_flight < _MAX_IN_FLIGHT
            if accepted:
                self.state.in_flight += 1
        if not accepted:
            await _error(429, "busy", "Server is busy.")(scope, receive, send)
            return
        status = 500
        started = False
        disconnected = False

        async def send_counted(message: Message) -> None:
            nonlocal status, started
            if message["type"] == "http.response.start":
                status = message["status"]
                started = True
            await send(message)

        async def read_body() -> bytes | None:
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return None
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > _MAX_BODY_BYTES:
                    raise OverflowError
                body.extend(chunk)
                if not message.get("more_body", False):
                    return bytes(body)

        try:
            try:
                body = await asyncio.wait_for(read_body(), _BODY_TIMEOUT_SECONDS)
            except TimeoutError:
                await _error(408, "request_timeout", "Request body timed out.")(
                    scope, receive, send_counted
                )
                return
            except OverflowError:
                await _error(413, "request_too_large", "Request body is too large.")(
                    scope, receive, send_counted
                )
                return
            if body is None:
                disconnected = True
                return
            delivered = False

            async def replay() -> Message:
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, send_counted)
        except Exception as exc:
            _log_unexpected(exc)
            if not started:
                try:
                    await _error(500, "internal_error", "Internal server error.")(
                        scope, receive, send_counted
                    )
                except Exception as send_exc:
                    _log_unexpected(send_exc)
        finally:
            with self.state.lock:
                self.state.in_flight -= 1
                if not disconnected:
                    self.state.requests += 1
                    if status >= 400:
                        self.state.errors += 1


class _InputMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=_MAX_MESSAGE_CHARS)


class _AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    messages: list[_InputMessage] = Field(min_length=1, max_length=_MAX_MESSAGES)
    requires_tool_use: bool = False
    requires_structured_output: bool = False
    requires_multimodal: bool = False


class _RouteRequest(_AnalysisRequest):
    model_override: str | None = Field(default=None, min_length=1, max_length=128)


class _StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    include_usage: bool = False


class _ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str = Field(min_length=1, max_length=128)
    messages: list[_InputMessage] = Field(min_length=1, max_length=_MAX_MESSAGES)
    stream: bool = False
    stream_options: _StreamOptions | None = None
    temperature: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_options(self) -> "_ChatRequest":
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("Use only one of max_tokens and max_completion_tokens")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options requires stream")
        return self


def _messages(messages: list[_InputMessage]) -> list[ChatMessage]:
    return [
        ChatMessage(role=message.role, content=message.content) for message in messages
    ]


def _usage(result: CompletionResponse) -> dict[str, int | None]:
    return {
        "prompt_tokens": result.usage.input_tokens,
        "completion_tokens": result.usage.output_tokens,
        "total_tokens": result.usage.total_tokens,
    }


async def _events(
    stream: CompletionStream, first: str | None, *, include_usage: bool
) -> AsyncIterator[str]:
    """Format a started completion as OpenAI-style server-sent events."""
    routing = stream.routing
    base: dict[str, object] = {
        "id": stream.request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": routing.selected_model if routing else None,
    }
    if include_usage:
        base["usage"] = None

    def event(delta: dict[str, str], finish_reason: str | None = None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return f"data: {json.dumps({**base, 'choices': [choice]})}\n\n"

    def failure(message: str) -> str:
        error = {"code": "provider_error", "message": message}
        return f"data: {json.dumps({'error': error})}\n\n"

    size = 0
    part = first
    try:
        yield event({"role": "assistant", "content": ""})
        while part is not None:
            size += len(part.encode("utf-8"))
            if size > _MAX_BODY_BYTES:
                yield failure("The provider response was too large.")
                return
            yield event({"content": part})
            part = await run_in_threadpool(next, stream, None)
        result = stream.response
        assert result is not None
        yield event({}, _finish_reason(result))
        if include_usage:
            tail = {**base, "choices": [], "usage": _usage(result)}
            yield f"data: {json.dumps(tail)}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as exc:
        # The 200 status is already sent, so report the failure in the stream.
        if not isinstance(exc, ProviderError):
            _log_unexpected(exc)
        yield failure("The provider request failed.")


class _CompletionStreamingResponse(StreamingResponse):
    """End the provider request with the response, even if the client disconnects."""

    def __init__(
        self, stream: CompletionStream, first: str | None, *, include_usage: bool
    ) -> None:
        super().__init__(
            _events(stream, first, include_usage=include_usage),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self._stream.close)


def _finish_reason(result: CompletionResponse) -> str | None:
    # Custom adapters control this metadata, so only known values are exposed.
    reason = result.execution_metadata.get("finish_reason")
    return reason if isinstance(reason, str) and reason in _FINISH_REASONS else None


def create_app(
    *,
    api_key: str,
    config: SmartRouteConfig | None = None,
    router: SmartRouter | None = None,
) -> FastAPI:
    """Create an app with exactly one explicit router or configuration."""
    if not isinstance(api_key, str) or not 16 <= len(api_key.encode("utf-8")) <= 1000:
        raise ValueError("API bearer key must contain 16 to 1000 UTF-8 bytes")
    if any(ord(char) < 33 or ord(char) > 126 for char in api_key):
        raise ValueError("API bearer key must consist of visible ASCII characters")
    if (config is None) == (router is None):
        raise ValueError("Provide exactly one of config or router")
    if router is None:
        assert config is not None
        router = SmartRouter(SmartRouteConfig.model_validate(config.model_dump()))
    active_router = router
    if any(model.name == "auto" for model in active_router.registry.models):
        raise ValueError("'auto' is reserved for automatic routing")
    output_tokens = active_router.config.router.constraints.expected_output_tokens
    if not 1 <= output_tokens <= _MAX_OUTPUT_TOKENS:
        raise ValueError("Configured output token limit must be between 1 and 4096")
    if active_router.config.router.validation.enabled:
        raise ValueError(
            "router.validation requires a Python validator and is not available "
            "over HTTP; disable it in the API configuration"
        )

    state = _HTTPState()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_Guard, api_key=api_key, state=state)

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error(
            422, "invalid_request", "Invalid or unsupported request parameters."
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(
            exc.status_code, "http_error", "HTTP request could not be served."
        )

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        _log_unexpected(exc)
        return _error(500, "internal_error", "Internal server error.")

    def run[T](operation: Callable[[], T]) -> T | JSONResponse:
        try:
            return operation()
        except NoEligibleModelError:
            return _error(400, "no_eligible_model", "No eligible model is available.")
        except InvalidRequestProviderError:
            return _error(400, "invalid_request", "The request cannot be executed.")
        except NotImplementedError:
            return _error(400, "unsupported_request", "The request is not supported.")
        except ProviderError:
            return _error(502, "provider_error", "The provider request failed.")
        except ValidationFailedError:
            return _error(502, "validation_failed", "Completion validation failed.")
        except ConfigurationError:
            return _error(500, "configuration_error", "Router configuration error.")
        except ValueError:
            return _error(400, "invalid_request", "The request cannot be processed.")
        except Exception as exc:
            _log_unexpected(exc)
            return _error(500, "internal_error", "Internal server error.")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, object]:
        allowed = active_router.config.router.constraints.allowed_providers
        return {
            "object": "list",
            "data": [
                {"id": model.name, "object": "model", "owned_by": model.provider}
                for model in active_router.registry.models
                if model.enabled and (allowed is None or model.provider in allowed)
            ],
        }

    @app.post("/v1/analyze")
    def analyze(body: _AnalysisRequest) -> object:
        def operation() -> object:
            _, result = active_router._analyze(
                _messages(body.messages),
                requires_tool_use=body.requires_tool_use,
                requires_structured_output=body.requires_structured_output,
                requires_multimodal=body.requires_multimodal,
            )
            return result

        return run(operation)

    @app.post("/v1/route")
    def route(body: _RouteRequest) -> object:
        return run(
            lambda: active_router.route(
                _messages(body.messages),
                requires_tool_use=body.requires_tool_use,
                requires_structured_output=body.requires_structured_output,
                requires_multimodal=body.requires_multimodal,
                model_override=body.model_override,
            )
        )

    @app.post("/v1/chat/completions")
    def chat(body: _ChatRequest) -> object:
        def operation() -> object:
            requested = body.max_completion_tokens or body.max_tokens
            # Clients may lower the configured output limit but not raise it.
            limit = min(requested, output_tokens) if requested else None
            messages = _messages(body.messages)
            override = None if body.model == "auto" else body.model
            if body.stream:
                stream = active_router.stream(
                    messages,
                    model_override=override,
                    max_output_tokens=limit,
                    temperature=body.temperature,
                )
                # Wait for the first text so that failures get a real status code.
                first = next(stream, None)
                options = body.stream_options
                return _CompletionStreamingResponse(
                    stream,
                    first,
                    include_usage=options is not None and options.include_usage,
                )
            result = active_router.completion(
                messages,
                model_override=override,
                max_output_tokens=limit,
                temperature=body.temperature,
            )
            if len(result.content.encode("utf-8")) > _MAX_BODY_BYTES:
                return _error(
                    502, "provider_error", "The provider response was too large."
                )
            return {
                "id": result.request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": result.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.content},
                        "finish_reason": _finish_reason(result),
                    }
                ],
                "usage": _usage(result),
            }

        return run(operation)

    @app.get("/v1/metrics")
    def metrics() -> dict[str, int]:
        with state.lock:
            return {"requests": state.requests, "errors": state.errors}

    return app


def create_app_from_env() -> FastAPI:
    """Uvicorn factory requiring an explicit configuration path and bearer key."""
    path = os.environ.get("SMARTROUTE_CONFIG")
    key = os.environ.get("SMARTROUTE_API_KEY")
    if not path or not key:
        raise ValueError("SMARTROUTE_CONFIG and SMARTROUTE_API_KEY are required")
    return create_app(config=load_config(path), api_key=key)
