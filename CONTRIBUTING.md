# Contributing

SmartRoute welcomes focused changes and reproducible bug reports. Please
describe the problem and expected behavior before proposing a large change.

## Development

Install Python 3.12 or newer and [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy smartroute
```

Add focused offline tests for behavior changes. Provider integration tests must
use mocks rather than require credentials or paid requests. Update documentation
when public behavior changes, and use `uv lock` when dependencies change.

Never commit credentials, private prompts, local databases, or `.env` files.

If you change complexity scoring, run
`uv run smartroute bench tiers -c configs/example.yaml` and include the result in the
pull request. Change the scorer to follow a general rule, not to fit one prompt.

See the benchmark methodology before reporting savings or quality comparisons:
simulated costs are estimates and are not measurements of quality or latency.
