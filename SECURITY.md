# Security policy

Only the latest version on `main` receives security fixes.

Please don't open a public issue for a vulnerability. Use
[GitHub's private reporting form](https://github.com/VanshajVerma/SmartRoute/security/advisories/new)
and include the affected version, steps to reproduce, and the impact.

The HTTP API is designed for local, trusted use. It has no TLS or sustained rate
limiting; see [CLI and local HTTP API](docs/interfaces.md) before exposing it.
