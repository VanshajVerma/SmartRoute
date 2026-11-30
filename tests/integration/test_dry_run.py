"""Dry-run routing integration tests."""

import socket
from pathlib import Path

import pytest

from smartroute import SmartRouter

EXAMPLE_CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"


def test_dry_run_is_deterministic_and_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("dry-run attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    router = SmartRouter.from_config(EXAMPLE_CONFIG)
    messages = [{"role": "user", "content": "Explain binary search."}]

    first = router.route(messages)
    second = router.route(messages)
    assert first == second
    assert first.selected_model
    assert first.reason
    assert 0 <= first.complexity_score <= 1


def test_explicit_capability_overrides_are_enforced() -> None:
    router = SmartRouter.from_config(EXAMPLE_CONFIG)
    result = router.route(
        [{"role": "user", "content": "List records."}],
        requires_tool_use=True,
    )
    assert result.selected_model in {"balanced", "powerful"}
    assert any(item["model"] == "fast" for item in result.rejected_candidates)


def test_empty_request_is_rejected() -> None:
    router = SmartRouter.from_config(EXAMPLE_CONFIG)
    with pytest.raises(ValueError, match="messages must not be empty"):
        router.route([])
