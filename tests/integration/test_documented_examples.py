"""Run the documented Python examples without contacting providers."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_python_examples(tmp_path: Path) -> None:
    for directory in ("configs", "datasets"):
        (tmp_path / directory).symlink_to(ROOT / directory, target_is_directory=True)

    script = (ROOT / "examples/quickstart.py").read_text(encoding="utf-8")
    snippets = [script]
    for document in (
        "README.md",
        "docs/benchmarking.md",
        "docs/benchmark-results.md",
        "docs/providers.md",
    ):
        text = (ROOT / document).read_text(encoding="utf-8")
        snippets.extend(re.findall(r"```python\n(.*?)```", text, re.DOTALL))

    for snippet in snippets:
        subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
