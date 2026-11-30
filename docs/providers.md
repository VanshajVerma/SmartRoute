# Provider integration

The bundled configuration uses the deterministic mock provider and needs no
network or credentials. `SmartRouter.route()` is always an offline preview;
`SmartRouter.completion()` invokes the selected provider.

OpenAI execution requires a model entry with `provider: openai` and a matching
`providers.openai` configuration. Set `api_key_env` to the **name** of an
environment variable containing the credential (the default name is
`OPENAI_API_KEY`). Do not put its value in YAML, prompts, logs, or source
control. Verify the configured model ID, context window, capabilities, and
prices against the provider before use.

Ollama execution requires a model entry with `provider: ollama` and
`providers.ollama`. The default endpoint is `http://localhost:11434/v1`;
`base_url` can override it. The model must already be available to Ollama.

Provider execution supports text messages and JSON-object mode; tools,
multimodal content, and streaming are not supported. Authentication errors
and invalid requests do not trigger fallback. When explicitly enabled,
fallback only retries recoverable errors against eligible models and stays
within configured attempt and estimated-budget limits. Estimates and per-I/O
timeouts do not guarantee charges or a hard wall-clock deadline. No live
provider is contacted by the project's tests.
