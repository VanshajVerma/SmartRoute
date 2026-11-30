# Changelog

## 0.1.0 (unreleased)

- Added explainable routing, model constraints, configurable scoring, and
  optional evaluator-derived quality history and validation escalation.
- Added mock, OpenAI, and Ollama text completion adapters and optional SQLite
  request tracking.
- Added offline benchmark simulation and replay, with reproducible reports.
- Added a developer CLI and a local HTTP interface.

### Hardening before release

- Prompts that only mention tools, images, APIs, or XML now execute as text
  instead of failing; inferred capability hints no longer block routing when
  no model matches them.
- Fixed quadratic-time analyzer patterns that let crafted input stall the API.
- A failed usage-record write is logged instead of replacing a paid response.
- OpenAI-compatible adapter: reuses one HTTP client, treats malformed 200
  responses and content-filtered replies as recoverable failures, and rejects
  truncated JSON-mode output.
- SQLite tracking: WAL mode, busy timeout, timestamp index, race-free schema
  migration, `~` expansion, and owner-only file permissions.
- API: case-insensitive bearer scheme, refuses to start with validation
  enabled, and does not count client disconnects as errors.
- Unknown provider adapters are rejected when the router is created.
- Clearer CLI errors for missing configuration or dataset files.
- Added `configs/openai.example.yaml` and a shorter README.

Costs are estimates, not invoices. The HTTP interface exposes only a documented
subset of OpenAI's API. See the documentation for security and limitations.
