"""Every file that holds ported third-party code carries the source's copyright line and licence text in its header.

The package is 0BSD; the MIT and BSD-3-Clause notices of the ported code are shown where that code lives: in a
comment header above each file's module docstring, word for word as ``LICENSES/*.txt`` beside the code carries them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src" / "stochastics"

SLAM_SIGSIM = "domain/LICENSES/SLAM-SIGSIM.txt"
SLAM_PLUGIN = "domain/LICENSES/slam-plugin.txt"
NUMPY = "gridded/mirror/LICENSES/numpy-BSD-3.txt"
DOTNET = "_dotnet/LICENSES/dotnet-runtime-MIT.txt"

PORTED: dict[str, tuple[str, ...]] = {
    "domain/_kernels.py": (SLAM_SIGSIM,),
    "domain/domains.py": (SLAM_SIGSIM,),
    "domain/similarity.py": (SLAM_SIGSIM,),
    "domain/watershed.py": (SLAM_SIGSIM,),
    "domain/grid.py": (SLAM_PLUGIN,),
    "domain/stages.py": (SLAM_SIGSIM, SLAM_PLUGIN),
    "domain/pipeline.py": (SLAM_SIGSIM, SLAM_PLUGIN),
    "gridded/mirror/ranking.py": (NUMPY,),
    "_dotnet/introsort.py": (DOTNET,),
    "_dotnet/introsort_kernel.py": (DOTNET,),
}
"""Each file holding ported code, with the licence texts of the projects that code comes from."""


def _words(text: str) -> str:
    return " ".join(text.split())


def _header(path: Path) -> str:
    """The comment lines above the module docstring, without their ``#`` markers."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line[1:].strip())
    return _words(" ".join(lines))


@pytest.mark.parametrize("relative", sorted(PORTED))
def test_a_ported_file_carries_each_licence_text_in_its_header(relative: str) -> None:
    header = _header(SOURCE / relative)
    for licence in PORTED[relative]:
        text = (SOURCE / licence).read_text(encoding="utf-8")
        copyright_line = next(line for line in text.splitlines() if line.startswith("Copyright (c)"))
        body = text[text.index(copyright_line) + len(copyright_line):]
        assert _words(copyright_line) in header, f"{relative} does not carry {copyright_line!r}"
        assert _words(body) in header, f"{relative} does not carry the text of {licence}"


def test_every_file_that_names_a_port_is_listed() -> None:
    """A module that says it ports or transcribes third-party code is one of ``PORTED`` (or the package page)."""
    named = set()
    for folder in ("domain", "gridded/mirror"):
        for path in sorted((SOURCE / folder).glob("*.py")):
            text = path.read_text(encoding="utf-8")
            if "MIT licence" in text and "port" in text.lower() or "Copyright (c) 2005-2023, NumPy" in text:
                named.add(path.relative_to(SOURCE).as_posix())
    assert named - {"domain/__init__.py", "gridded/mirror/__init__.py"} <= set(PORTED)
