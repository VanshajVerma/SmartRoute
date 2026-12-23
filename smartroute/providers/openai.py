"""OpenAI-compatible text completions, whole or streamed."""

import json
import math
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import NotRequired, TypedDict
from urllib.parse import urlsplit

import httpx
import openai
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessageParam,
)
from openai.types.shared_params import ResponseFormatJSONObject

from smartroute.core.schemas import ChatMessage
from smartroute.models.metadata import ModelMetadata
from smartroute.providers.base import (
    AuthenticationProviderError,
    BaseProvider,
    InvalidRequestProviderError,
    ProviderError,
    ProviderResponse,
    RecoverableProviderError,
    StreamChunk,
)

_FINISH_REASONS = {"stop", "length", "content_filter", "tool_calls", "function_call"}


_TRANSIENT_CODES = {"rate_limit_exceeded", "server_error", "overloaded_error"}
_BUDGET_MESSAGE = (
    "Provider used the entire output budget without returning text; "
    "raise router.constraints.expected_output_tokens"
)


class _CompletionArgs(TypedDict):
    model: str
    messages: list[ChatCompletionMessageParam]
    timeout: float
    max_tokens: NotRequired[int]
    max_completion_tokens: NotRequired[int]
    response_format: NotRequired[ResponseFormatJSONObject]
    temperature: NotRequired[float]


def _retry_after(headers: httpx.Headers) -> float | None:
    """Read a wait in seconds; HTTP dates and invalid values are ignored."""
    try:
        seconds = float(headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


@contextmanager
def _translated_errors() -> Iterator[None]:
    """Replace SDK and transport errors, whose text can include private data."""
    try:
        yield
    except openai.APIStatusError as exc:
        status = exc.status_code
        if status in {401, 403}:
            raise AuthenticationProviderError(
                "Provider authentication or authorization failed"
            ) from None
        if status in {400, 422}:
            raise InvalidRequestProviderError("Provider rejected the request") from None
        if status in {404, 408, 409, 429} or status >= 500:
            raise RecoverableProviderError(
                "Provider is temporarily unavailable or model was not found",
                # Waiting does not fix a missing model or an exhausted quota.
                retryable=status != 404 and exc.code != "insufficient_quota",
                retry_after=_retry_after(exc.response.headers),
            ) from None
        raise ProviderError("Provider returned an unexpected HTTP error") from None
    except openai.APITimeoutError:
        # Not retryable: the slow call may still be running and billed.
        raise RecoverableProviderError(
            "Provider connection failed or timed out"
        ) from None
    except openai.APIConnectionError:
        raise RecoverableProviderError(
            "Provider connection failed or timed out", retryable=True
        ) from None
    except openai.APIError as exc:
        # Errors sent inside a started stream carry a code but no HTTP status.
        if _TRANSIENT_CODES & {exc.code, exc.type}:
            raise RecoverableProviderError(
                "Provider is temporarily unavailable", retryable=True
            ) from None
        raise ProviderError("Provider returned an unexpected API error") from None
    except httpx.HTTPError:
        # The SDK does not wrap transport errors raised while reading a stream.
        raise RecoverableProviderError("Provider connection was interrupted") from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise RecoverableProviderError(
            "Provider returned a malformed response"
        ) from None


def _check_truncated(content: str, requires_json: bool) -> None:
    """Reject a reply cut off by the output limit if it is unusable."""
    if not content.strip():
        # Reasoning models can spend the whole budget before writing any text.
        raise ProviderError(_BUDGET_MESSAGE)
    if requires_json:
        try:
            json.loads(content)
        except ValueError:
            raise ProviderError(
                "Provider response was truncated before valid JSON"
            ) from None


def _usage(usage: object) -> tuple[int | None, int | None]:
    if usage is None:
        return None, None
    if not isinstance(usage, CompletionUsage):
        raise ProviderError("Provider returned invalid usage")
    counts = (usage.prompt_tokens, usage.completion_tokens)
    if any(
        value is not None
        and (isinstance(value, bool) or not isinstance(value, int) or value < 0)
        for value in counts
    ):
        raise ProviderError("Provider returned invalid usage")
    return counts


class OpenAIProvider(BaseProvider):
    """Call OpenAI using an environment variable for credentials."""

    provider_name = "openai"

    def __init__(
        self, api_key_env: str = "OPENAI_API_KEY", base_url: str | None = None
    ) -> None:
        self.api_key_env = api_key_env
        if base_url is not None:
            try:
                parsed = urlsplit(base_url)
                _ = parsed.port
            except ValueError:
                raise InvalidRequestProviderError("Invalid provider base_url") from None
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                raise InvalidRequestProviderError(
                    "base_url must be an HTTP(S) URL without credentials or query"
                )
        self.base_url = base_url
        self._client: openai.OpenAI | None = None
        self._client_key: str | None = None
        self._lock = threading.Lock()

    def supports_model(self, model: ModelMetadata) -> bool:
        return model.provider == self.provider_name

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key or not key.strip():
            raise AuthenticationProviderError("Provider API key is missing")
        return key

    def _get_client(self, key: str) -> openai.OpenAI:
        # One pooled client per key; per-request timeouts are passed to create().
        with self._lock:
            if self._client is None or self._client_key != key:
                self._client = openai.OpenAI(
                    api_key=key, base_url=self.base_url, max_retries=0
                )
                self._client_key = key
            return self._client

    def close(self) -> None:
        """Release pooled HTTP connections."""
        with self._lock:
            if self._client is not None:
                self._client.close()
            self._client = None
            self._client_key = None

    def _limit_output(self, arguments: _CompletionArgs, max_output_tokens: int) -> None:
        arguments["max_completion_tokens"] = max_output_tokens

    def _arguments(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool,
        temperature: float | None,
    ) -> _CompletionArgs:
        self._validate_request(
            model, messages, max_output_tokens, timeout, requires_structured_output
        )
        request_messages: list[ChatCompletionMessageParam] = []
        for message in messages:
            if message.role == "system":
                request_messages.append({"role": "system", "content": message.content})
            elif message.role == "user":
                request_messages.append({"role": "user", "content": message.content})
            else:
                request_messages.append(
                    {"role": "assistant", "content": message.content}
                )
        arguments: _CompletionArgs = {
            "model": model.model_id,
            "messages": request_messages,
            "timeout": timeout,
        }
        self._limit_output(arguments, max_output_tokens)
        if requires_structured_output:
            arguments["response_format"] = {"type": "json_object"}
        if temperature is not None:
            arguments["temperature"] = temperature
        return arguments

    def stream(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        *,
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool = False,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        arguments = self._arguments(
            model,
            messages,
            max_output_tokens,
            timeout,
            requires_structured_output,
            temperature,
        )
        client = self._get_client(self._api_key())
        finish_reason: str | None = None
        parts: list[str] = []
        with _translated_errors():
            with client.chat.completions.create(
                **arguments, stream=True, stream_options={"include_usage": True}
            ) as chunks:
                for chunk in chunks:
                    if not isinstance(chunk, ChatCompletionChunk):
                        raise RecoverableProviderError(
                            "Provider returned a malformed response"
                        )
                    if chunk.usage is not None:
                        input_tokens, output_tokens = _usage(chunk.usage)
                        yield StreamChunk(
                            input_tokens=input_tokens, output_tokens=output_tokens
                        )
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    finish_reason = choice.finish_reason or finish_reason
                    text = choice.delta.content if choice.delta else None
                    text = text if isinstance(text, str) else ""
                    if text:
                        parts.append(text)
                    # Pass empty parts on too, so the router can enforce its deadline
                    # while a model is still reasoning.
                    yield StreamChunk(content=text)
        if finish_reason is None:
            raise RecoverableProviderError("Provider ended the stream early")
        if finish_reason == "content_filter":
            raise RecoverableProviderError("Provider filtered the response")
        if finish_reason == "length":
            _check_truncated("".join(parts), requires_structured_output)
        yield StreamChunk(
            finish_reason=finish_reason if finish_reason in _FINISH_REASONS else None
        )

    def completion(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        *,
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool = False,
        temperature: float | None = None,
    ) -> ProviderResponse:
        arguments = self._arguments(
            model,
            messages,
            max_output_tokens,
            timeout,
            requires_structured_output,
            temperature,
        )
        key = self._api_key()
        start = perf_counter()
        client = self._get_client(key)
        with _translated_errors():
            result = client.chat.completions.create(**arguments)

        latency_ms = (perf_counter() - start) * 1000
        if not isinstance(result, ChatCompletion):
            raise RecoverableProviderError("Provider returned a malformed response")
        if not isinstance(result.choices, list) or not result.choices:
            raise ProviderError("Provider returned no text completion")
        choice = result.choices[0]
        completion_message = getattr(choice, "message", None)
        content = getattr(completion_message, "content", None)
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason == "content_filter":
            raise RecoverableProviderError("Provider filtered the response")
        if not isinstance(content, str):
            raise ProviderError("Provider returned no text completion")
        input_tokens, output_tokens = _usage(result.usage)
        metadata: dict[str, object] = {}
        if finish_reason == "length":
            _check_truncated(content, requires_structured_output)
        if isinstance(finish_reason, str) and finish_reason in _FINISH_REASONS:
            metadata["finish_reason"] = finish_reason
        return ProviderResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_metadata=metadata,
        )
