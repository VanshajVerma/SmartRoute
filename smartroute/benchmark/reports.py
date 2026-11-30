"""Deterministic JSON and standalone, offline Plotly HTML reports."""

import html
import json

import plotly.graph_objects as go  # type: ignore[import-untyped]
import plotly.io as pio  # type: ignore[import-untyped]

from smartroute.benchmark.runner import BenchmarkReport


def report_json(report: BenchmarkReport) -> str:
    """Serialize the report deterministically; no prompt or response text is stored."""
    return json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True)


def report_html(report: BenchmarkReport) -> str:
    """Render a standalone report with bundled Plotly JS and escaped report data."""
    # Only the closed strategy enum and numeric values are placed in Plotly's
    # script context. All caller-supplied labels are escaped in the text view.
    safe_labels = {
        "always_cheap": "Always cheap",
        "always_strong": "Always strong",
        "random": "Random",
        "complexity": "Complexity",
        "quality_aware": "Quality aware",
        "oracle": "Oracle (offline only)",
        "advanced": "Advanced",
    }
    labels = [safe_labels[result.strategy] for result in report.results]
    costs = [result.metrics.total_simulated_cost for result in report.results]
    figure = go.Figure(go.Bar(x=labels, y=costs))
    figure.update_layout(
        title="Total simulated cost (unknown if incomplete)",
        xaxis_title="Strategy",
        yaxis_title="Simulated cost",
    )
    chart = str(
        pio.to_html(
            figure,
            full_html=False,
            include_plotlyjs=True,
            div_id="smartbench-cost-chart",
        )
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        "<title>SmartBench offline report</title></head><body>"
        "<h1>SmartBench offline report</h1>"
        "<p>Costs are simulated estimates, not actual charges. Simulation does "
        "not measure quality or latency. Replay values are supplied observations. "
        "Oracle is an offline reference, not a deployable strategy.</p>"
        + chart
        + "<h2>Results, provenance and limitations</h2><pre>"
        + html.escape(report_json(report), quote=True)
        + "</pre></body></html>"
    )
