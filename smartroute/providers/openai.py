"""OpenAI-compatible synchronous text completions."""

import json
import os
import threading
from time import perf_counter
from typing import TypedDict
from urllib.parse import urlsplit

import openai
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from smartroute.core.schemas import ChatMessage
from smartroute.models.metadata import ModelMetadata
from smartroute.providers.base import (
    AuthenticationProviderError,
    BaseProvider,
    InvalidRequestProviderError,
    ProviderError,
    ProviderResponse,
    RecoverableProviderError,
)

_FINISH_REASONS = {"stop", "length", "content_filter", "tool_calls", "function_call"}


class _CompletionArgs(TypedDict):
    model: str
    messages: list[ChatCompletionMessageParam]
    timeout: float


class _OutputTokenArgs(TypedDict, total=False):
    max_tokens: int
    max_completion_tokens: int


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

    def _output_token_args(self, max_output_tokens: int) -> _OutputTokenArgs:
        return {"max_completion_tokens": max_output_tokens}

    def completion(
        self,
        model: ModelMetadata,
        messages: list[ChatMessage],
        *,
        max_output_tokens: int,
        timeout: float,
        requires_structured_output: bool = False,
    ) -> ProviderResponse:
        self._validate_request(
            model, messages, max_output_tokens, timeout, requires_structured_output
        )
        key = self._api_key()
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
        completion_args: _CompletionArgs = {
            "model": model.model_id,
            "messages": request_messages,
            "timeout": timeout,
        }
        output_args = self._output_token_args(max_output_tokens)
        start = perf_counter()
        client = self._get_client(key)
        try:
            if requires_structured_output:
                result = client.chat.completions.create(
                    **completion_args,
                    **output_args,
                    response_format={"type": "json_object"},
                )
            else:
                result = client.chat.completions.create(
                    **completion_args, **output_args
                )
        except openai.APIStatusError as exc:
            status = exc.status_code
            if status in {401, 403}:
                raise AuthenticationProviderError(
                    "Provider authentication or authorization failed"
                ) from None
            if status in {400, 422}:
                raise InvalidRequestProviderError(
                    "Provider rejected the request"
                ) from None
            if status in {404, 408, 409, 429} or status >= 500:
                raise RecoverableProviderError(
                    "Provider is temporarily unavailable or model was not found"
                ) from None
            raise ProviderError("Provider returned an unexpected HTTP error") from None
        except openai.APIConnectionError:
            raise RecoverableProviderError(
                "Provider connection failed or timed out"
            ) from None
        except openai.APIError:
            raise ProviderError("Provider returned an unexpected API error") from None
        except json.JSONDecodeError:
            raise RecoverableProviderError(
                "Provider returned a malformed response"
            ) from None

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
        usage = result.usage
        if usage is not None and not isinstance(usage, CompletionUsage):
            raise ProviderError("Provider returned invalid usage")
        input_tokens = usage.prompt_tokens if usage is not None else None
        output_tokens = usage.completion_tokens if usage is not None else None
        if any(
            value is not None
            and (isinstance(value, bool) or not isinstance(value, int) or value < 0)
            for value in (input_tokens, output_tokens)
        ):
            raise ProviderError("Provider returned invalid usage")
        metadata: dict[str, object] = {}
        if finish_reason == "length" and not content.strip():
            # Reasoning models can spend the whole budget before writing any text.
            raise ProviderError(
                "Provider used the entire output budget without returning text; "
                "raise router.constraints.expected_output_tokens"
            )
        if finish_reason == "length" and requires_structured_output:
            try:
                json.loads(content)
            except ValueError:
                raise ProviderError(
                    "Provider response was truncated before valid JSON"
                ) from None
        if isinstance(finish_reason, str) and finish_reason in _FINISH_REASONS:
            metadata["finish_reason"] = finish_reason
        return ProviderResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_metadata=metadata,
        )
