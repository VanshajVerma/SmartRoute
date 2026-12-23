"""Offline command-line access to routing and SmartBench."""

import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Annotated, NoReturn, cast

import typer
from pydantic import ValidationError

from smartroute.benchmark import (
    STRATEGIES,
    BenchmarkReport,
    Strategy,
    load_dataset,
    report_html,
    report_json,
    run_benchmark,
)
from smartroute.config import load_config
from smartroute.core.analyzer import analyze as analyze_request
from smartroute.core.router import SmartRouter
from smartroute.core.schemas import ChatMessage, RoutingDecision
from smartroute.exceptions import ConfigurationError, NoEligibleModelError
from smartroute.models import ModelRegistry

app = typer.Typer(no_args_is_help=True, help="Offline routing and benchmarking.")
config_app = typer.Typer(no_args_is_help=True, help="Manage configuration.")
models_app = typer.Typer(no_args_is_help=True, help="Inspect configured models.")
bench_app = typer.Typer(no_args_is_help=True, help="Run offline benchmarks.")
app.add_typer(config_app, name="config")
app.add_typer(models_app, name="models")
app.add_typer(bench_app, name="bench")

_DEFAULT_CONFIG = Path("smartroute.yaml")


def _bundled_dataset(name: str) -> Path:
    """Find a bundled dataset in an installed package or a source checkout."""
    package = Path(__file__).resolve().parent
    installed = package / "data" / name
    return installed if installed.exists() else package.parent / "datasets" / name


_DEFAULT_DATASET = _bundled_dataset("sample_prompts.jsonl")
_EVALUATION_DATASET = _bundled_dataset("routing_eval.jsonl")
_DEFAULT_REPORT = Path("smartbench.json")
_DIFFICULTY = {"easy": "simple", "medium": "medium", "hard": "complex"}
_TEMPLATE = """\
# Offline starter configuration. Prices are illustrative, not actual charges.
router:
  objective: balanced
models:
  - name: local-mock
    provider: mock
    model: mock-model
    tier: simple
    input_price_per_million: 0
    output_price_per_million: 0
    context_window: 8192
    capabilities: [structured_output, tool_use]
providers:
  mock: {}
"""

ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="YAML configuration file.")
]
OutputOption = Annotated[
    Path | None, typer.Option("--output", "-o", help="Write output to a file.")
]
ForceOption = Annotated[
    bool, typer.Option("--force", help="Replace an existing regular output file.")
]
JsonOption = Annotated[
    bool, typer.Option("--json", help="Emit compact JSON instead of indented JSON.")
]


def _fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(1)


def _config(path: Path) -> SmartRouter:
    if not path.exists():
        _fail(
            f"Configuration {path} not found. Run 'smartroute init' to create one "
            "or pass --config PATH (for example configs/example.yaml)."
        )
    try:
        return SmartRouter(load_config(path))
    except ConfigurationError as exc:
        # Validation errors can contain arbitrary values from the config.
        if str(exc).startswith("Invalid configuration"):
            _fail(f"Invalid configuration {path}. Check required fields and values.")
        _fail(str(exc))


def _write(path: Path, text: str, *, force: bool, protected: tuple[Path, ...]) -> None:
    """Write without following symlinks, clobbering inputs, or replacing by default."""
    try:
        for source in protected:
            if path.resolve() == source.resolve():
                _fail(f"Output {path} must not replace an input file.")
    except (OSError, RuntimeError):
        _fail(f"Cannot resolve output path {path}. Check the path and symlinks.")
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    if not force:
        flags |= os.O_EXCL
    try:
        if path.is_symlink():
            _fail(f"Output {path} must not be a symlink.")
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            output_stat = os.fstat(file.fileno())
            if not stat.S_ISREG(output_stat.st_mode):
                _fail(f"Output {path} must be a regular file.")
            for source in protected:
                try:
                    source_stat = source.stat()
                except FileNotFoundError:
                    continue
                if (output_stat.st_dev, output_stat.st_ino) == (
                    source_stat.st_dev,
                    source_stat.st_ino,
                ):
                    _fail(f"Output {path} must not replace an input file.")
            os.ftruncate(file.fileno(), 0)
            file.write(text)
    except FileExistsError:
        _fail(f"Output {path} already exists; choose another path or use --force.")
    except OSError as exc:
        _fail(f"Cannot write {path}: {exc.strerror or 'filesystem error'}.")


def _emit(
    value: object,
    *,
    compact: bool,
    output: Path | None,
    force: bool,
    protected: tuple[Path, ...] = (),
) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=None if compact else 2) + "\n"
    if output is None:
        typer.echo(text, nl=False)
    else:
        _write(output, text, force=force, protected=protected)
        typer.echo(f"Wrote {output}")


@app.command()
def init(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="New configuration path.")
    ] = _DEFAULT_CONFIG,
    force: ForceOption = False,
) -> None:
    """Create an offline mock-provider starter configuration."""
    _write(output, _TEMPLATE, force=force, protected=())
    typer.echo(f"Created {output}. Edit model settings before production use.")


@config_app.command("validate")
def config_validate(config: ConfigOption = _DEFAULT_CONFIG) -> None:
    """Validate a YAML configuration without contacting providers."""
    _config(config)
    typer.echo(f"Configuration {config} is valid (offline).")


@models_app.command("list")
def models_list(
    config: ConfigOption = _DEFAULT_CONFIG,
    json_output: JsonOption = False,
    output: OutputOption = None,
    force: ForceOption = False,
) -> None:
    """List model metadata; provider connection settings are never displayed."""
    router = _config(config)
    _emit(
        [model.model_dump(mode="json") for model in router.registry.models],
        compact=json_output,
        output=output,
        force=force,
        protected=(config,),
    )


@models_app.command("validate")
def models_validate(config: ConfigOption = _DEFAULT_CONFIG) -> None:
    """Validate model metadata and references offline; no connectivity checks."""
    router = _config(config)
    typer.echo(
        f"Validated {len(router.registry.models)} models (offline; no connections)."
    )


@app.command()
def analyze(
    prompt: Annotated[str, typer.Argument(help="Prompt to analyze.")],
    config: ConfigOption = _DEFAULT_CONFIG,
    json_output: JsonOption = False,
    output: OutputOption = None,
    force: ForceOption = False,
) -> None:
    """Analyze a prompt using the configured complexity engine."""
    if not prompt.strip():
        _fail("Prompt must not be blank.")
    router = _config(config)
    analysis = analyze_request(
        [ChatMessage(role="user", content=prompt)],
        router.config.router.complexity.to_engine_config(),
        context_window=max(model.context_window for model in router.registry.models),
    )
    _emit(
        analysis.model_dump(mode="json"),
        compact=json_output,
        output=output,
        force=force,
        protected=(config,),
    )


def _decision_summary(decision: RoutingDecision) -> str:
    signals = decision.decision_metadata["signals"]
    assert isinstance(signals, dict)
    active = sorted(
        ((name, value) for name, value in signals.items() if value >= 0.01),
        key=lambda item: (-item[1], item[0]),
    )
    lines = [
        f"Model       {decision.selected_model} ({decision.selected_provider})",
        f"Complexity  {decision.complexity_tier} ({decision.complexity_score:.2f})",
        "Signals     " + ", ".join(f"{name} {value:.2f}" for name, value in active),
        f"Est. cost   {decision.estimated_cost:.6f}",
    ]
    lines += [
        f"Rejected    {item['model']}: {item['reason']}"
        for item in decision.rejected_candidates
    ]
    return "\n".join([*lines, f"Why         {decision.reason}"])


@app.command()
def route(
    prompt: Annotated[str, typer.Argument(help="Prompt to route.")],
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Accepted for clarity; route never calls a provider."
        ),
    ] = False,
    config: ConfigOption = _DEFAULT_CONFIG,
    model: Annotated[
        str | None, typer.Option("--model", help="Require a specific model name.")
    ] = None,
    json_output: JsonOption = False,
    output: OutputOption = None,
    force: ForceOption = False,
) -> None:
    """Preview which model a prompt would be sent to, without calling it."""
    if not prompt.strip():
        _fail("Prompt must not be blank.")
    router = _config(config)
    try:
        decision = router.route(
            [ChatMessage(role="user", content=prompt)], model_override=model
        )
    except NoEligibleModelError:
        _fail("No eligible model. Check model capabilities, constraints, and --model.")
    except (OSError, ValueError, sqlite3.Error):
        _fail("Routing failed. Check the configuration and quality-history database.")
    if output is None and not json_output:
        typer.echo(_decision_summary(decision))
        return
    _emit(
        decision.model_dump(mode="json"),
        compact=json_output,
        output=output,
        force=force,
        protected=(config, Path(router.config.router.quality_history.database_path)),
    )


def _strategies(value: str) -> list[Strategy]:
    names = [
        "always_cheap" if name.strip() == "static" else name.strip()
        for name in value.split(",")
    ]
    supported = set(STRATEGIES) - {"oracle"}
    if not names or any(name not in supported for name in names):
        _fail(f"Choose offline strategies from: {', '.join(sorted(supported))}.")
    if len(set(names)) != len(names):
        _fail("Strategies must be unique.")
    return cast(list[Strategy], names)


def _benchmark(
    config: Path, dataset: Path, strategies: list[Strategy], seed: int
) -> BenchmarkReport:
    router = _config(config)
    if not dataset.exists():
        _fail(f"Dataset {dataset} not found. Pass --dataset PATH to a JSONL file.")
    try:
        data = load_dataset(dataset)
    except (ValueError, ValidationError, OSError, UnicodeError):
        _fail(
            f"Cannot load dataset {dataset}. Check JSONL records, unique IDs, "
            "and optional metadata."
        )
    try:
        report = run_benchmark(
            data,
            ModelRegistry(router.config.models),
            strategies=strategies,
            baseline=strategies[0],
            seed=seed,
            constraints=router.config.router.constraints,
            complexity_config=router.config.router.complexity.to_engine_config(),
            advanced_objective=router.config.router.objective,
            advanced_weights=router.config.router.weights,
        )
        if router.config.router.quality_history.enabled:
            report.assumptions.append(
                "CLI simulation does not load configured quality history."
            )
        return report
    except (ValueError, ValidationError):
        _fail("Benchmark failed. Check the dataset and routing configuration.")


def _save_benchmark(
    config: Path,
    dataset: Path,
    strategies: list[Strategy],
    seed: int,
    output: Path,
    force: bool,
) -> None:
    report = _benchmark(config, dataset, strategies, seed)
    _write(
        output,
        report_json(report) + "\n",
        force=force,
        protected=(config, dataset, dataset.with_suffix(".meta.json")),
    )
    typer.echo(
        f"Wrote offline simulation to {output}. Costs are estimates; "
        "quality and latency are not measured."
    )
    if any("does not load configured quality history" in a for a in report.assumptions):
        typer.echo(
            "Note: configured quality history was not loaded for this simulation."
        )


@bench_app.command("run")
def bench_run(
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset", help="Input JSONL dataset.", show_default="bundled sample"
        ),
    ] = _DEFAULT_DATASET,
    config: ConfigOption = _DEFAULT_CONFIG,
    strategy: Annotated[
        str, typer.Option("--strategy", help="Offline strategy.")
    ] = "complexity",
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="JSON result path.")
    ] = _DEFAULT_REPORT,
    force: ForceOption = False,
) -> None:
    """Simulate one strategy without provider calls."""
    strategies = _strategies(strategy)
    if len(strategies) != 1:
        _fail("Use exactly one --strategy for bench run.")
    _save_benchmark(config, dataset, strategies, seed, output, force)


@bench_app.command("compare")
def bench_compare(
    strategies: Annotated[
        str,
        typer.Option(
            "--strategies",
            help="Comma-separated offline strategies; static means always_cheap.",
        ),
    ] = "always_cheap,complexity",
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset", help="Input JSONL dataset.", show_default="bundled sample"
        ),
    ] = _DEFAULT_DATASET,
    config: ConfigOption = _DEFAULT_CONFIG,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="JSON result path.")
    ] = _DEFAULT_REPORT,
    force: ForceOption = False,
) -> None:
    """Compare strategies on a shared offline dataset; the first is the baseline."""
    _save_benchmark(config, dataset, _strategies(strategies), seed, output, force)


@bench_app.command("tiers")
def bench_tiers(
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            help="JSONL dataset with difficulty labels.",
            show_default="bundled evaluation set",
        ),
    ] = _EVALUATION_DATASET,
    config: ConfigOption = _DEFAULT_CONFIG,
    tag: Annotated[
        str | None, typer.Option("--tag", help="Only score prompts with this tag.")
    ] = None,
) -> None:
    """Compare predicted complexity tiers with a dataset's difficulty labels."""
    router = _config(config)
    try:
        items = load_dataset(dataset).items
    except (ValueError, OSError):
        _fail(f"Cannot load dataset {dataset}. Check the path and JSONL records.")
    if tag is not None:
        items = [item for item in items if tag in item.tags]
    if not items or any(item.difficulty not in _DIFFICULTY for item in items):
        _fail("Every scored prompt needs a difficulty of easy, medium, or hard.")
    tiers = list(_DIFFICULTY.values())
    counts = {(label, tier): 0 for label in _DIFFICULTY for tier in tiers}
    window = max(model.context_window for model in router.registry.models)
    for item in items:
        analysis = analyze_request(
            [ChatMessage(role="user", content=item.prompt)],
            router.config.router.complexity.to_engine_config(),
            context_window=window,
        )
        counts[str(item.difficulty), analysis.complexity_tier] += 1
    typer.echo("label " + "".join(f"{tier:>9}" for tier in tiers))
    for label in _DIFFICULTY:
        row = "".join(f"{counts[label, tier]:>9}" for tier in tiers)
        typer.echo(f"{label:<6}{row}")
    matched = sum(counts[label, tier] for label, tier in _DIFFICULTY.items())
    typer.echo(f"Matched {matched} of {len(items)} labels.")


@bench_app.command("report")
def bench_report(
    input_path: Annotated[
        Path, typer.Option("--input", "-i", help="Benchmark JSON result.")
    ] = _DEFAULT_REPORT,
    format: Annotated[str, typer.Option("--format", help="html or json.")] = "html",
    output: OutputOption = None,
    force: ForceOption = False,
) -> None:
    """Render a saved benchmark as standalone HTML or normalized JSON."""
    if format not in {"html", "json"}:
        _fail("Report format must be html or json.")
    try:
        report = BenchmarkReport.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError):
        _fail(
            f"Cannot load benchmark report {input_path}. "
            "Supply a valid result JSON file."
        )
    destination = output or (
        input_path.with_suffix(".html")
        if format == "html"
        else input_path.with_name(input_path.stem + ".report.json")
    )
    text = report_html(report) if format == "html" else report_json(report) + "\n"
    _write(destination, text, force=force, protected=(input_path,))
    typer.echo(f"Wrote {format} report to {destination}.")


if __name__ == "__main__":
    app()
