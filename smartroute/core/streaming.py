"""Iterators over a streamed completion."""

import asyncio
import threading
from collections.abc import Callable, Generator

from smartroute.core.schemas import CompletionResponse, RoutingDecision


class CompletionStream:
    """Yield text as it arrives, then expose the full ``response``.

    Use it as a context manager, or call ``close()``, if you may stop early:
    that ends the provider request and writes the usage record.
    """

    def __init__(
        self,
        parts: Generator[str, None, CompletionResponse],
        request_id: str,
        routing: Callable[[], RoutingDecision | None],
    ) -> None:
        self._parts = parts
        self._routing = routing
        self._lock = threading.Lock()
        self._closing = False
        self.request_id = request_id
        self.response: CompletionResponse | None = None

    @property
    def routing(self) -> RoutingDecision | None:
        """The current decision, final once the first text has arrived."""
        return self._routing()

    def __iter__(self) -> "CompletionStream":
        return self

    def __next__(self) -> str:
        try:
            with self._lock:
                try:
                    return next(self._parts)
                except StopIteration as stop:
                    if stop.value is not None:
                        self.response = stop.value
                    raise StopIteration from None
        finally:
            if self._closing:
                self.close()

    def close(self) -> None:
        """Stop the request. A read in progress in another thread ends it instead."""
        # Set the flag first: whoever holds the lock checks it after releasing.
        self._closing = True
        if self._lock.acquire(blocking=False):
            try:
                self._parts.close()
            finally:
                self._lock.release()

    def __enter__(self) -> "CompletionStream":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AsyncCompletionStream:
    """Async view of a ``CompletionStream`` that reads it in worker threads."""

    def __init__(self, stream: CompletionStream) -> None:
        self._stream = stream

    @property
    def request_id(self) -> str:
        return self._stream.request_id

    @property
    def routing(self) -> RoutingDecision | None:
        return self._stream.routing

    @property
    def response(self) -> CompletionResponse | None:
        return self._stream.response

    def __aiter__(self) -> "AsyncCompletionStream":
        return self

    async def __anext__(self) -> str:
        # StopIteration cannot cross a thread boundary into a coroutine.
        part = await asyncio.to_thread(next, self._stream, None)
        if part is None:
            raise StopAsyncIteration
        return part

    async def aclose(self) -> None:
        await asyncio.to_thread(self._stream.close)

    async def __aenter__(self) -> "AsyncCompletionStream":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
