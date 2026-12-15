"""The README quick start runs as published and prints the output the README shows."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"
"""The repository README."""


def _quick_start() -> tuple[str, str]:
    """Return the quick start's Python code and the output block that follows it."""
    text = README.read_text(encoding="utf-8")
    section = text[text.index("## Quick Start"):text.index("## Documentation")]
    match = re.search(r"```python\n(.*?)```\s*```\n(.*?)```", section, re.DOTALL)
    assert match, "The quick start needs a python block followed by its output block."
    return match.group(1), match.group(2)


def test_readme_quick_start_runs_and_prints_its_output() -> None:
    """The quick start code runs in a fresh interpreter and prints exactly the README's output."""
    code, expected = _quick_start()
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected
