"""The post-processor guide's Python blocks run as written, in order, and print what the guide states."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guides" / "postprocess.md"


def test_guide_blocks_run() -> None:
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), flags=re.S)
    assert len(blocks) >= 5
    namespace: dict = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for block in blocks:
            exec(compile(block, str(GUIDE), "exec"), namespace)  # noqa: S102  (the guide's own code)
    lines = output.getvalue().splitlines()
    assert lines[0] == "[0.82, 0.28, 0.0667]"
    assert lines[2] == "[0.6737]"
    assert lines[-1].startswith("1.5 beta-erl 40.0")
