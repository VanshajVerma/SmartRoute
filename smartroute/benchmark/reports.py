"""Deterministic JSON and standalone HTML reports with no scripts or CDN assets."""

import html
import json

from smartroute.benchmark.runner import BenchmarkReport

_LABELS = {
    "always_cheap": "Always cheap",
    "always_strong": "Always strong",
    "random": "Random",
    "complexity": "Complexity",
    "quality_aware": "Quality aware",
    "oracle": "Oracle (offline only)",
    "advanced": "Advanced",
}
_STYLE = """
:root { color-scheme: light dark; --surface: #ffffff; --text: #191919;
  --muted: #666666; --line: #e4e4e4; --bar: #257de0; }
@media (prefers-color-scheme: dark) { :root { --surface: #191919;
  --text: #efefef; --muted: #9c9c9c; --line: #383838; --bar: #338ced; } }
body { background: var(--surface); color: var(--text); margin: 0 auto;
  max-width: 60rem; padding: 2rem 1rem; font: 16px/1.5 system-ui, sans-serif; }
h1 { font-size: 1.6rem; } h2 { font-size: 1.15rem; margin-top: 2.5rem; }
p, th { color: var(--muted); }
.row { display: grid; grid-template-columns: 11rem 1fr; align-items: center;
  gap: .75rem; padding: .3rem 0; }
.track { display: flex; align-items: center; gap: .5rem; padding-right: 7rem; }
.bar { background: var(--bar); height: 20px; border-radius: 0 4px 4px 0;
  flex: none; min-width: 2px; }
.value { font-variant-numeric: tabular-nums; white-space: nowrap; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid var(--line); padding: .5rem .75rem .5rem 0;
  text-align: left; vertical-align: top; }
.num { font-variant-numeric: tabular-nums; text-align: right; }
pre { overflow-x: auto; font-size: .8rem; }
@media (max-width: 40rem) { .row { grid-template-columns: 1fr; gap: 0; } }
"""


def report_json(report: BenchmarkReport) -> str:
    """Serialize the report deterministically; no prompt or response text is stored."""
    return json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True)


def _number(value: float | None, pattern: str) -> str:
    return "unknown" if value is None else format(value, pattern)


def report_html(report: BenchmarkReport) -> str:
    """Render a standalone page; every caller-supplied label is escaped."""
    costs = [r.metrics.total_simulated_cost for r in report.results]
    largest = max((cost for cost in costs if cost is not None), default=0.0)
    bars: list[str] = []
    rows: list[str] = []
    for result, cost in zip(report.results, costs, strict=True):
        label = _LABELS[result.strategy]
        shown = _number(cost, ".6f")
        width = 100 * cost / largest if cost is not None and largest > 0 else 0
        bar = "" if cost is None else f'<div class="bar" style="width:{width:.2f}%">'
        bars.append(
            f'<div class="row" title="{label}: {shown}"><div>{label}</div>'
            f'<div class="track">{bar}{"</div>" if bar else ""}'
            f'<span class="value">{shown}</span></div></div>'
        )
        routed = ", ".join(
            f"{html.escape(model)} {count}"
            for model, count in result.metrics.routing_distribution.items()
        )
        savings = result.comparison.simulated_cost_savings_percent
        change = None if savings is None else 0.0 - savings
        rows.append(
            f'<tr><td>{label}</td><td class="num">{shown}</td>'
            f'<td class="num">{_number(change, "+.1f")}</td>'
            f"<td>{routed or 'none'}</td>"
            f'<td class="num">{_number(result.metrics.average_quality, ".3f")}</td>'
            f'<td class="num">{_number(result.metrics.p95_latency_ms, ".0f")}</td></tr>'
        )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>SmartBench offline report</title><style>{_STYLE}</style></head>"
        "<body><h1>SmartBench offline report</h1>"
        f"<p>{report.dataset_size} prompts from "
        f"{html.escape(report.dataset_metadata.name)}, {report.mode} mode, seed "
        f"{report.seed}. Costs are simulated estimates, not actual charges. "
        "Simulation does not measure quality or latency. Replay values are "
        "supplied observations. Oracle is an offline reference, not a deployable "
        "strategy.</p><h2>Simulated cost, all prompts</h2>"
        + "".join(bars)
        + '<h2>Strategies</h2><div class="scroll"><table><thead><tr>'
        '<th>Strategy</th><th class="num">Simulated cost</th>'
        f'<th class="num">% vs {_LABELS[report.baseline].lower()}</th>'
        '<th>Prompts per model</th><th class="num">Mean quality</th>'
        '<th class="num">p95 latency (ms)</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div><h2>Provenance and limitations</h2><ul>"
        + "".join(f"<li>{html.escape(item)}</li>" for item in report.assumptions)
        + "</ul><details><summary>Full report data (JSON)</summary><pre>"
        + html.escape(report_json(report), quote=True)
        + "</pre></details></body></html>"
    )
