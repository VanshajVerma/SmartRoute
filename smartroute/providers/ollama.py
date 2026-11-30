"""Ollama adapter using its OpenAI-compatible endpoint."""

from smartroute.providers.openai import OpenAIProvider, _OutputTokenArgs


class OllamaProvider(OpenAIProvider):
    """Call a local Ollama endpoint without external credentials."""

    provider_name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434/v1") -> None:
        super().__init__(base_url=base_url)

    def _api_key(self) -> str:
        return "ollama"

    def _output_token_args(self, max_output_tokens: int) -> _OutputTokenArgs:
        return {"max_tokens": max_output_tokens}
