"""Smoke tests for the installed package."""

import subprocess
import sys
from pathlib import Path


def test_editable_install_imports_outside_repository(tmp_path: Path) -> None:
    """The editable package is importable without the repository on sys.path."""
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import smartroute; print(smartroute.__file__)"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert Path(result.stdout.strip()).resolve() == (
        Path(__file__).resolve().parents[2] / "smartroute" / "__init__.py"
    )
