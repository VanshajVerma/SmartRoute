# Architecture

The SDK keeps request analysis, model selection, provider execution, and
tracking separate:

1. The configuration loader validates YAML into Pydantic contracts.
2. The analyzer computes deterministic signals and a normalized complexity
   score. Token counts are heuristic estimates.
3. The provider-independent registry and selector filter ineligible models
   before ranking them and return an explainable decision.
4. A provider adapter executes a supported text request and normalizes its
   response. Dry-run routing never invokes a provider.
5. Optional SQLite tracking records request metadata and usage without prompt
   text by default.

SmartBench uses the same analyzer, registry, and eligibility checks. Its
simulation and replay modes do not execute providers. Benchmark outputs
separate simulated cost from recorded usage and actual charges; they do not
infer missing model quality or latency.

Provider credentials come from environment variables at execution time.
Model prices are supplied by configuration and must be maintained by the
operator; sample prices are fictional.

See [routing strategies](routing-strategies.md) and
[benchmarking methodology](benchmarking.md) for limitations and usage.
