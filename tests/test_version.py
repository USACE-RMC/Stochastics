"""The distribution version is the module constant, and it is a PEP 440 version."""

from importlib.metadata import version

import stochastics


def test_version_matches_distribution() -> None:
    assert stochastics.__version__ == version("hydrostochastics")


def test_version_starts_with_a_digit() -> None:
    assert stochastics.__version__[0].isdigit()
