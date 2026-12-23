"""Streaming, same-model retries, late answers, and the async interface."""

import asyncio
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from smartroute import SmartRouter, StreamChunk, load_config
from smartroute.config.schemas import RetrySettings
from smartroute.core import router as router_module
from smartroute.exceptions import ConfigurationError
from smartroute.providers.base import (
    BaseProvider,
    InvalidRequestProviderError,
    ProviderResponse,
    RecoverableProviderError,
)

CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"
MESSAGES = [{"role": "user", "content": "Hello"}]
BUSY = RecoverableProviderError("busy", retryable=True)


class Scripted(BaseProvider):
    """Each outcome is a list of text parts; an exception ends that attempt."""

    def __init__(self, *outcomes: list[str | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[str] = []
        self.closed = 0

    def supports_model(self, model) -> bool:
        return True

    def completion(self, model, messages, **options) -> ProviderResponse:
        self.calls.append(model.name)
        parts = self.outcomes.pop(0)
        for part in parts:
            if isinstance(part, Exception):
                raise part
        return ProviderResponse(
            content="".join(parts), input_tokens=2, output_tokens=3, latency_ms=1
        )

    def stream(self, model, messages, **options) -> Iterator[StreamChunk]:
        self.calls.append(model.name)
        try:
            for part in self.outcomes.pop(0):
                if isinstance(part, Exception):
                    raise part
                yield StreamChunk(content=part)
            yield StreamChunk(finish_reason="stop", input_tokens=2, output_tokens=3)
        finally:
            self.closed += 1


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    clock = [0.0]

    def sleep(seconds: float) -> None:
        recorded.append(seconds)
        clock[0] += seconds

    fake = SimpleNamespace(sleep=sleep, monotonic=lambda: clock[0])
    monkeypatch.setattr(router_module, "time", fake)
    return recorded


def make(tmp_path: Path, provider: BaseProvider, *, retries: int = 0) -> SmartRouter:
    config = load_config(CONFIG)
    config.logging.enabled = True
    config.logging.database_path = str(tmp_path / "records.db")
    config.router.retry = RetrySettings(max_retries=retries)
    return SmartRouter(config, providers={"mock": provider})


def test_stream_yields_parts_then_a_full_response(tmp_path: Path) -> None:
    router = make(tmp_path, Scripted(["Hel", "lo"]))
    stream = router.stream(MESSAGES)
    assert stream.routing is None and stream.response is None
    assert list(stream) == ["Hel", "lo"]
    assert stream.response is not None
    assert stream.response.content == "Hello"
    assert stream.response.usage.total_tokens == 5
    assert stream.response.execution_metadata["finish_reason"] == "stop"
    record = router.usage_records()[0]
    assert record.request_id == stream.request_id and record.success


def test_adapters_without_streaming_yield_the_whole_reply() -> None:
    stream = SmartRouter.from_config(CONFIG).stream(MESSAGES)
    assert list(stream) == ["Mock response"]


def test_stream_falls_back_only_before_the_first_text(tmp_path: Path) -> None:
    provider = Scripted([BUSY], ["ok"], ["partial", BUSY], ["unused"])
    router = make(tmp_path, provider, retries=0)
    router.config.router.fallback.enabled = True
    assert list(router.stream(MESSAGES)) == ["ok"]
    assert provider.calls == ["fast", "balanced"]
    router.config.router.retry = RetrySettings(max_retries=3)
    stream = router.stream(MESSAGES)
    assert next(stream) == "partial"
    with pytest.raises(RecoverableProviderError):
        next(stream)
    assert provider.calls == ["fast", "balanced", "fast"]
    assert router.usage_records()[-1].success is False


def test_closing_a_stream_early_stops_the_provider_and_is_recorded(
    tmp_path: Path,
) -> None:
    provider = Scripted(["one", "two"])
    router = make(tmp_path, provider)
    with router.stream(MESSAGES) as stream:
        assert next(stream) == "one"
    assert provider.closed == 1
    record = router.usage_records()[0]
    assert not record.success and record.error_type == "StreamClosed"
    assert record.attempts[0].error_type == "StreamClosed"


def test_stream_refuses_validation(tmp_path: Path) -> None:
    router = make(tmp_path, Scripted())
    router.config.router.validation.enabled = True
    with pytest.raises(ConfigurationError, match="streaming"):
        next(router.stream(MESSAGES))


def test_retry_reuses_the_model_with_growing_waits(
    tmp_path: Path, waits: list[float]
) -> None:
    provider = Scripted([BUSY], [BUSY], ["ok"])
    router = make(tmp_path, provider, retries=2)
    result = router.completion(MESSAGES, model_override="fast")
    assert result.content == "ok"
    assert provider.calls == ["fast"] * 3
    assert [a.trigger for a in result.attempts] == ["initial", "retry", "retry"]
    assert 0.25 <= waits[0] <= 0.5 <= waits[1] <= 1
    assert router.usage_records()[0].fallback_count == 0


def test_retries_are_off_by_default_and_skip_permanent_failures(
    tmp_path: Path, waits: list[float]
) -> None:
    for retries, error in ((0, BUSY), (3, RecoverableProviderError("missing"))):
        provider = Scripted([error], ["unused"])
        with pytest.raises(RecoverableProviderError):
            make(tmp_path, provider, retries=retries).completion(MESSAGES)
        assert len(provider.calls) == 1
    assert waits == []


def test_retry_honours_the_requested_wait_or_moves_on(
    tmp_path: Path, waits: list[float]
) -> None:
    def busy(seconds: float) -> RecoverableProviderError:
        return RecoverableProviderError("x", retryable=True, retry_after=seconds)

    provider = Scripted([busy(3)], ["ok"], [busy(60)], ["other"])
    router = make(tmp_path, provider, retries=2)
    router.config.router.fallback.enabled = True
    router.completion(MESSAGES)
    assert waits == [3]
    result = router.completion(MESSAGES)
    assert waits == [3]
    assert [a.trigger for a in result.attempts] == ["initial", "fallback"]


def test_fallback_still_runs_after_retries_are_used_up(
    tmp_path: Path, waits: list[float]
) -> None:
    provider = Scripted([BUSY], [BUSY], ["ok"])
    router = make(tmp_path, provider, retries=1)
    router.config.router.fallback.enabled = True
    assert router.completion(MESSAGES).content == "ok"
    assert provider.calls == ["fast", "fast", "balanced"]


def test_retry_respects_the_cost_budget(tmp_path: Path, waits: list[float]) -> None:
    provider = Scripted([BUSY], ["unused"])
    router = make(tmp_path, provider, retries=2)
    cost = router.route(MESSAGES).estimated_cost
    router.config.router.constraints.max_cost_per_request = cost * 1.5
    with pytest.raises(RecoverableProviderError):
        router.completion(MESSAGES)
    assert len(provider.calls) == 1


def test_late_answer_is_returned_and_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = make(tmp_path, Scripted(["late"]))
    times = iter([0.0, 0.0, 31.0, 31.0])
    fake = SimpleNamespace(monotonic=lambda: next(times))
    monkeypatch.setattr(router_module, "time", fake)
    result = router.completion(MESSAGES)
    assert result.content == "late"
    assert result.execution_metadata["deadline_exceeded"] is True


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_output_limits_are_rejected(value: object) -> None:
    router = SmartRouter.from_config(CONFIG)
    with pytest.raises(ValueError, match="max_output_tokens"):
        router.completion(MESSAGES, max_output_tokens=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-0.1, 2.1, True, float("nan")])
def test_invalid_temperatures_are_rejected(value: float) -> None:
    router = SmartRouter.from_config(CONFIG)
    with pytest.raises(ValueError, match="temperature"):
        router.completion(MESSAGES, temperature=value)


def test_output_limit_changes_the_estimate_for_one_request() -> None:
    router = SmartRouter.from_config(CONFIG)
    larger = router.route(MESSAGES, max_output_tokens=1000).estimated_cost
    assert larger > router.route(MESSAGES).estimated_cost
    assert router.config.router.constraints.expected_output_tokens == 256


def test_async_calls_do_not_block_the_event_loop(tmp_path: Path) -> None:
    both_running = threading.Barrier(2, timeout=5)

    class Slow(Scripted):
        def completion(self, model, messages, **options) -> ProviderResponse:
            both_running.wait()
            return super().completion(model, messages, **options)

    router = make(tmp_path, Slow(["a"], ["b"], ["x", "y"], ["z", "never"]))

    async def scenario() -> None:
        results = await asyncio.gather(
            router.acompletion(MESSAGES), router.acompletion(MESSAGES)
        )
        assert sorted(r.content for r in results) == ["a", "b"]
        assert (await router.aroute(MESSAGES)).selected_model == "fast"
        stream = router.astream(MESSAGES)
        assert [part async for part in stream] == ["x", "y"]
        assert stream.response is not None and stream.response.content == "xy"
        async with router.astream(MESSAGES) as partial:
            assert await anext(partial) == "z"

    asyncio.run(scenario())
    assert router.usage_records(limit=1)[0].error_type == "StreamClosed"


def streaming_router(tmp_path: Path, stream, *, seconds: float = 10) -> SmartRouter:
    class Custom(Scripted):
        def stream(self, model, messages, **options) -> Iterator[StreamChunk]:
            self.calls.append(model.name)
            return stream(model.name)

    router = make(tmp_path, Custom())
    router.config.router.request_timeout_seconds = seconds
    router.config.router.fallback.enabled = True
    return router


def test_slow_reader_does_not_use_up_the_deadline(
    tmp_path: Path, waits: list[float]
) -> None:
    def parts(_: str) -> Iterator[StreamChunk]:
        yield from (StreamChunk(content=text) for text in "abc")

    stream = streaming_router(tmp_path, parts).stream(MESSAGES)
    for _ in stream:
        router_module.time.sleep(60)
    assert stream.response is not None and stream.response.content == "abc"
    assert "deadline_exceeded" not in stream.response.execution_metadata


def test_late_text_finishes_but_an_endless_stream_is_cut(
    tmp_path: Path, waits: list[float]
) -> None:
    def parts(count: int) -> Iterator[StreamChunk]:
        for _ in range(count):
            router_module.time.sleep(6)
            yield StreamChunk(content="x")

    late = streaming_router(tmp_path, lambda _: parts(2)).stream(MESSAGES)
    assert list(late) == ["x", "x"]
    assert late.response is not None
    assert late.response.execution_metadata["deadline_exceeded"] is True
    endless = streaming_router(tmp_path, lambda _: parts(99)).stream(MESSAGES)
    with pytest.raises(RecoverableProviderError, match="deadline"):
        list(endless)


def test_silent_stream_is_abandoned_for_a_fallback(
    tmp_path: Path, waits: list[float]
) -> None:
    def parts(name: str) -> Iterator[StreamChunk]:
        while name == "fast":
            router_module.time.sleep(1)
            yield StreamChunk()
        yield StreamChunk(content="answer")

    router = streaming_router(tmp_path, parts)
    router.config.router.fallback.attempt_timeout_seconds = 3
    assert list(router.stream(MESSAGES)) == ["answer"]
    assert sum(waits) == 3


def test_cancelling_a_waiting_stream_returns_at_once(tmp_path: Path) -> None:
    release = threading.Event()
    closed = threading.Event()

    def parts(_: str) -> Iterator[StreamChunk]:
        try:
            release.wait(10)
            yield StreamChunk(content="late")
        finally:
            closed.set()

    router = streaming_router(tmp_path, parts)

    async def scenario() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                async with router.astream(MESSAGES) as stream:
                    await anext(stream)
        assert not closed.is_set()
        release.set()
        assert await asyncio.to_thread(closed.wait, 5)

    asyncio.run(scenario())
    assert router.usage_records()[0].error_type == "StreamClosed"


def test_older_custom_exceptions_and_adapters_keep_working(
    tmp_path: Path, waits: list[float]
) -> None:
    class Legacy(RecoverableProviderError):
        def __init__(self) -> None:
            Exception.__init__(self, "legacy")

    router = make(tmp_path, Scripted([Legacy()], ["ok"]), retries=1)
    router.config.router.fallback.enabled = True
    assert router.completion(MESSAGES).content == "ok"

    class Old(Scripted):
        def completion(  # type: ignore[override]
            self,
            model,
            messages,
            *,
            max_output_tokens,
            timeout,
            requires_structured_output=False,
        ) -> ProviderResponse:
            return ProviderResponse(content="old", latency_ms=1)

        stream = BaseProvider.stream

    router = make(tmp_path, Old())
    assert router.completion(MESSAGES).content == "old"
    assert list(router.stream(MESSAGES)) == ["old"]
    with pytest.raises(InvalidRequestProviderError, match="temperature"):
        router.completion(MESSAGES, temperature=1)
    with pytest.raises(InvalidRequestProviderError, match="temperature"):
        list(router.stream(MESSAGES, temperature=1))


def test_negative_retry_after_means_no_wait(tmp_path: Path, waits: list[float]) -> None:
    error = RecoverableProviderError("x", retryable=True, retry_after=-1)
    assert make(tmp_path, Scripted([error], ["ok"]), retries=1).completion(MESSAGES)
    assert waits == [0]
