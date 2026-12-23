"""Offline CLI coverage using the real router and benchmark APIs."""

import json
import os
import socket
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from smartroute.benchmark import BenchmarkReport, report_json, run_benchmark
from smartroute.benchmark.datasets import load_dataset
from smartroute.cli import app
from smartroute.config import load_config
from smartroute.core.analyzer import analyze
from smartroute.core.router import SmartRouter
from smartroute.core.schemas import ChatMessage
from smartroute.models import ModelRegistry

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "configs/example.yaml"
runner = CliRunner()


@pytest.fixture(autouse=True)
def forbid_connections_and_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("CLI must not execute providers or connect to a network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(SmartRouter, "completion", forbidden)
    monkeypatch.setattr(SmartRouter, "_provider", forbidden)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "input.jsonl"
    path.write_text(
        '{"id":"1","prompt":"SECRET PROMPT", "task_type":"general"}\n'
        '{"id":"2","prompt":"Classify this.", "task_type":"classification"}\n',
        encoding="utf-8",
    )
    return path


def invoke(*args: object):
    return runner.invoke(app, [str(arg) for arg in args])


def test_init_validation_and_models(tmp_path: Path) -> None:
    config = tmp_path / "smartroute.yaml"
    assert invoke("init", "--output", config).exit_code == 0
    before = config.read_text()
    assert invoke("init", "-o", config).exit_code != 0
    assert config.read_text() == before
    assert invoke("init", "-o", config, "--force").exit_code == 0
    assert invoke("config", "validate", "-c", config).exit_code == 0
    result = invoke("models", "validate", "-c", config)
    assert result.exit_code == 0 and "offline" in result.output
    result = invoke("models", "list", "-c", config, "--json")
    assert result.exit_code == 0
    assert json.loads(result.output)[0]["model_id"] == "mock-model"


def test_provider_settings_are_not_exposed_and_bad_config_is_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "secret.yaml"
    data = yaml.safe_load(EXAMPLE.read_text())
    data["providers"]["mock"] = {
        "base_url": "https://user:SECRET@host/v1",
        "api_key_env": "SECRET_KEY",
    }
    monkeypatch.setenv("SECRET_KEY", "sensitive-value")
    config.write_text(yaml.safe_dump(data))
    for args in (("config", "validate"), ("models", "validate"), ("models", "list")):
        result = invoke(*args, "-c", config)
        assert result.exit_code == 0
        assert "SECRET" not in result.output
        assert "sensitive-value" not in result.output
    data["models"][0]["provider"] = "SECRET-invalid"
    config.write_text(yaml.safe_dump(data))
    result = invoke("config", "validate", "-c", config)
    assert result.exit_code != 0
    assert "Invalid configuration" in result.output and "SECRET" not in result.output


def test_analyze_and_dry_run_match_core() -> None:
    prompt = "Explain binary search"
    config = load_config(EXAMPLE)
    expected = analyze(
        [ChatMessage(role="user", content=prompt)],
        config.router.complexity.to_engine_config(),
        context_window=max(m.context_window for m in config.models),
    )
    result = invoke("analyze", prompt, "-c", EXAMPLE, "--json")
    assert result.exit_code == 0
    assert json.loads(result.output) == expected.model_dump(mode="json")
    result = invoke("route", "--dry-run", prompt, "-c", EXAMPLE, "--json")
    assert result.exit_code == 0
    assert json.loads(result.output) == SmartRouter(config).route(
        [{"role": "user", "content": prompt}]
    ).model_dump(mode="json")
    result = invoke("route", prompt, "-c", EXAMPLE)
    assert result.exit_code == 0
    assert "Model       fast (mock)" in result.output
    assert "Complexity  simple" in result.output
    result = invoke("route", "--dry-run", prompt, "-c", EXAMPLE, "--model", "absent")
    assert result.exit_code != 0 and "eligible" in result.output
    assert invoke("analyze", " ", "-c", EXAMPLE).exit_code != 0


def test_benchmark_run_compare_and_render(dataset: Path, tmp_path: Path) -> None:
    single = tmp_path / "single.json"
    result = invoke("bench", "run", "--dataset", dataset, "-c", EXAMPLE, "-o", single)
    assert result.exit_code == 0, result.output
    config = load_config(EXAMPLE)
    expected = run_benchmark(
        load_dataset(dataset),
        ModelRegistry(config.models),
        strategies=["complexity"],
        baseline="complexity",
        constraints=config.router.constraints,
        complexity_config=config.router.complexity.to_engine_config(),
        advanced_objective=config.router.objective,
        advanced_weights=config.router.weights,
    )
    assert single.read_text() == report_json(expected) + "\n"
    assert "SECRET PROMPT" not in single.read_text()
    metrics = expected.results[0].metrics
    assert metrics.quality_count == metrics.latency_count == 0

    comparison = tmp_path / "comparison.json"
    args = (
        "bench",
        "compare",
        "--dataset",
        dataset,
        "-c",
        EXAMPLE,
        "--strategies",
        "static,complexity",
        "--seed",
        42,
        "-o",
        comparison,
    )
    result = invoke(*args)
    assert result.exit_code == 0, result.output
    report = BenchmarkReport.model_validate_json(comparison.read_text())
    assert report.baseline == "always_cheap"
    assert [r.strategy for r in report.results] == ["always_cheap", "complexity"]
    first = comparison.read_bytes()
    assert invoke(*args).exit_code != 0
    assert comparison.read_bytes() == first
    assert invoke(*args, "--force").exit_code == 0
    assert comparison.read_bytes() == first

    html = tmp_path / "report.html"
    result = invoke(
        "bench", "report", "--input", comparison, "--format", "html", "-o", html
    )
    assert result.exit_code == 0, result.output
    assert "SmartBench offline report" in html.read_text()
    assert "SECRET PROMPT" not in html.read_text()
    result = invoke("bench", "report", "--input", comparison, "--format", "json")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "comparison.report.json").exists()


def test_rejects_bad_inputs_and_unsupported_strategies(
    dataset: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out.json"
    for strategies in ("oracle", "random,random", "static,always_cheap", "bad"):
        result = invoke(
            "bench",
            "compare",
            "--dataset",
            dataset,
            "-c",
            EXAMPLE,
            "--strategies",
            strategies,
            "-o",
            out,
        )
        assert result.exit_code != 0 and not out.exists()
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id":"SECRET","prompt": null}\n')
    result = invoke("bench", "run", "--dataset", bad, "-c", EXAMPLE, "-o", out)
    assert result.exit_code != 0 and "SECRET" not in result.output
    result = invoke("bench", "report", "--input", bad, "-o", out)
    assert result.exit_code != 0 and "SECRET" not in result.output
    assert invoke("config", "validate", "-c", tmp_path / "missing.yaml").exit_code != 0
    missing = invoke("route", "--dry-run", "hi", "-c", tmp_path / "missing.yaml")
    assert missing.exit_code != 0 and "smartroute init" in missing.output
    result = invoke(
        "bench", "run", "--dataset", tmp_path / "none.jsonl", "-c", EXAMPLE, "-o", out
    )
    assert result.exit_code != 0 and "--dataset" in result.output


def test_output_refuses_input_overwrite_and_symlinks(
    dataset: Path, tmp_path: Path
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(EXAMPLE.read_text())
    before_config = config.read_bytes()
    before_dataset = dataset.read_bytes()
    result = invoke("analyze", "test", "-c", config, "-o", config, "--force")
    assert result.exit_code != 0 and config.read_bytes() == before_config
    result = invoke(
        "bench",
        "run",
        "--dataset",
        dataset,
        "-c",
        config,
        "-o",
        dataset,
        "--force",
    )
    assert result.exit_code != 0 and dataset.read_bytes() == before_dataset
    alias = tmp_path / "hardlink"
    os.link(config, alias)
    result = invoke("models", "list", "-c", config, "-o", alias, "--force")
    assert result.exit_code != 0 and config.read_bytes() == before_config
    alias.unlink()
    alias.symlink_to(config)
    result = invoke("init", "-o", alias, "--force")
    assert result.exit_code != 0 and config.read_bytes() == before_config


def test_html_escapes_untrusted_metadata(dataset: Path, tmp_path: Path) -> None:
    sidecar = dataset.with_suffix(".meta.json")
    sidecar.write_text(json.dumps({"name": "<script>alert(1)</script>"}))
    result_path = tmp_path / "result.json"
    assert (
        invoke(
            "bench", "run", "--dataset", dataset, "-c", EXAMPLE, "-o", result_path
        ).exit_code
        == 0
    )
    html = tmp_path / "result.html"
    assert invoke("bench", "report", "-i", result_path, "-o", html).exit_code == 0
    text = html.read_text()
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text


def test_quality_history_behavior_is_explicit(dataset: Path, tmp_path: Path) -> None:
    config = tmp_path / "history.yaml"
    data = yaml.safe_load(EXAMPLE.read_text())
    database = tmp_path / "quality.db"
    data["router"]["quality_history"] = {
        "enabled": True,
        "database_path": str(database),
    }
    config.write_text(yaml.safe_dump(data))
    result = invoke("route", "--dry-run", "Hello", "-c", config, "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["decision_metadata"]["quality_source"] == (
        "task_history"
    )
    assert database.exists()
    before = database.read_bytes()
    result = invoke(
        "route",
        "--dry-run",
        "Hello",
        "-c",
        config,
        "--output",
        database,
        "--force",
    )
    assert result.exit_code != 0 and database.read_bytes() == before
    output = tmp_path / "bench.json"
    result = invoke(
        "bench",
        "compare",
        "--dataset",
        dataset,
        "-c",
        config,
        "--strategies",
        "advanced,complexity",
        "-o",
        output,
    )
    assert result.exit_code == 0, result.output
    assert "history was not loaded" in result.output
    report = BenchmarkReport.model_validate_json(output.read_text())
    assert not report.advanced_history_enabled
    assert any(
        "does not load configured quality history" in a for a in report.assumptions
    )


def test_symlink_loop_and_database_errors_are_reported(
    tmp_path: Path,
) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    result = invoke("analyze", "test", "-c", EXAMPLE, "-o", loop)
    assert result.exit_code != 0 and "symlink" in result.output
    data = yaml.safe_load(EXAMPLE.read_text())
    data["router"]["quality_history"] = {
        "enabled": True,
        "database_path": str(tmp_path),
    }
    config = tmp_path / "broken.yaml"
    config.write_text(yaml.safe_dump(data))
    result = invoke("route", "--dry-run", "test", "-c", config)
    assert result.exit_code != 0 and "quality-history database" in result.output


def test_bench_tiers_reports_agreement_and_requires_labels(tmp_path: Path) -> None:
    evaluation = EXAMPLE.parents[1] / "datasets/routing_eval.jsonl"
    result = invoke("bench", "tiers", "--dataset", evaluation, "-c", EXAMPLE)
    assert result.exit_code == 0, result.output
    assert "Matched 59 of 60 labels." in result.output
    result = invoke(
        "bench", "tiers", "--dataset", evaluation, "-c", EXAMPLE, "--tag", "absent"
    )
    assert result.exit_code != 0
    unlabelled = tmp_path / "unlabelled.jsonl"
    unlabelled.write_text('{"id":"1","prompt":"Hi","task_type":"general"}\n')
    result = invoke("bench", "tiers", "--dataset", unlabelled, "-c", EXAMPLE)
    assert result.exit_code != 0 and "difficulty" in result.output


def test_default_datasets_do_not_depend_on_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert invoke("bench", "tiers", "-c", EXAMPLE).exit_code == 0
    result = invoke("bench", "run", "-c", EXAMPLE, "-o", tmp_path / "out.json")
    assert result.exit_code == 0, result.output
