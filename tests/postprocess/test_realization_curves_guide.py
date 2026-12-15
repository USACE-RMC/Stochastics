"""The realization-curves guide's Python blocks run as written, in order, and print what the guide states."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guides" / "realization-curves.md"


def test_guide_blocks_run_and_print_their_stated_output() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    pairs = re.findall(r"```python\n(.*?)```\n\n```text\n(.*?)```", text, flags=re.S)
    assert len(pairs) == 2
    namespace: dict = {}
    for code, stated in pairs:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(code, str(GUIDE), "exec"), namespace)  # noqa: S102  (the guide's own code)
        assert output.getvalue() == stated
