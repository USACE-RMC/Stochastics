"""The loaded RMC.Numerics is the release ``pyproject.toml`` pins."""

import re
from pathlib import Path

import pynumerics


def test_the_loaded_assembly_is_the_pinned_numerics_release() -> None:
    identity = pynumerics.numerics_identity()
    assert identity.is_packaged
    assert identity.sha256 == pynumerics.NUMERICS_SHA256
    pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    pinned = re.search(r'"pynumerics==([^"]+)"', pyproject).group(1)
    assert pynumerics.__version__ == pinned
    assert pynumerics.NUMERICS_VERSION == pinned.replace(".dev", "-dev.")
