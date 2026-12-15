"""Shared fixtures for the frequency data-plane tests: the recorded Atlas 14 replays (no network)."""
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parent / "assets"
BLAKELY = ASSETS / "blakely-watershed-boundary.geojson"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "atlas14" / "blakely"


@pytest.fixture(scope="session")
def blakely_curve():
    """The Blakely 72-hour Atlas 14 curve built offline from the recorded fixtures."""
    from stochastics.frequency import atlas14_curve

    return atlas14_curve(BLAKELY, duration_hours=72.0, unit_system="us", cache_dir=FIXTURES, offline=True)
