# Preparing a release

The package version is declared in `pyproject.toml`. Before tagging, run the
checks in [CONTRIBUTING.md](../CONTRIBUTING.md), review the changelog and
documentation, and verify that no credentials or private data are included.

The release workflow runs manually or when a `v*` tag is pushed. For tag
pushes, the tag must equal `v` plus the package version. It runs tests, lint,
format and type checks, builds a wheel and source distribution, and uploads
them as a GitHub Actions artifact. It does **not** create a GitHub release or
publish to a package index; those are separate, deliberate maintainer actions.

To build the distributions locally:

```bash
uv sync --locked
uv build
```
