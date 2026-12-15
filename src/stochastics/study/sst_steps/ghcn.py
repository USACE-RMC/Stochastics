"""GHCN-Daily stations: the station list of a local cache and the station files, fetched when missing.

The cache holds ``ghcnd-stations.txt``, ``ghcnd-inventory.txt`` and ``by_station/<id>.csv.gz``, as NOAA serves them; a missing file is fetched unless
the run is offline. The reading is Stochastics' (``stochastics.records.ghcn``); the annual maxima are
``stochastics.frequency.ghcn_regional.csv_annual_maxima``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any



__all__ = ["BASE_URL", "Station", "fetch", "read_stations"]

BASE_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily"
"""The GHCN-Daily directory the cache mirrors: the metadata files and ``by_station``."""

_MISSING_ELEVATION = -999.9
"""The station list's missing elevation, which ``Station.elevation_m`` keeps as written."""

_METADATA = ("ghcnd-inventory.txt", "ghcnd-stations.txt")
"""The metadata files, in the order they are checked."""


def _ghcn() -> Any:
    """Return ``stochastics.records.ghcn``, imported at first use."""
    from stochastics.records import ghcn as records

    return records


@dataclass(frozen=True)
class Station:
    """A GHCN-Daily station with a precipitation record.

    Parameters
    ----------
    id : str
        The station's id.
    name : str
        The station's name.
    latitude, longitude : float
        Its position, degrees.
    elevation_m : float
        Its elevation; -999.9 where the station list has none.
    first_year, last_year : int
        The span of its PRCP record in the inventory.
    """

    id: str
    name: str
    latitude: float
    longitude: float
    elevation_m: float
    first_year: int
    last_year: int

    @property
    def span_years(self) -> int:
        """The years the inventory spans."""
        return self.last_year - self.first_year + 1


def _metadata(folder: Path, offline: bool) -> None:
    """Make sure the cache holds both metadata files, fetching a missing one unless the run is offline."""
    for name in _METADATA:
        path = folder / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(f"{path} is not in the GHCN cache and the run is offline.")
            _ghcn().fetch_ghcn_metadata(folder, base_url=BASE_URL, overwrite=False)
            return


def read_stations(folder: Path, offline: bool = False) -> list[Station]:
    """Return the stations with a PRCP record, in the station list's order.

    Parameters
    ----------
    folder : pathlib.Path
        The GHCN cache.
    offline : bool, optional
        True reads the cache only.

    Returns
    -------
    list of Station
        The stations.
    """
    ghcn = _ghcn()
    _metadata(folder, offline)
    inventory = ghcn.read_ghcn_inventory(folder / "ghcnd-inventory.txt")
    spans = {identifier: (int(first), int(last)) for identifier, element, first, last
             in zip(inventory.ids, inventory.elements, inventory.first_year, inventory.last_year, strict=True)
             if element == "PRCP"}
    table = ghcn.read_ghcn_stations(folder / "ghcnd-stations.txt", sort=False)
    out = []
    for k, identifier in enumerate(table.ids):
        if identifier in spans:
            elevation = float(table.elevation_m[k])
            out.append(Station(identifier, table.names[k], float(table.latitude[k]), float(table.longitude[k]),
                               _MISSING_ELEVATION if math.isnan(elevation) else elevation, *spans[identifier]))
    return out


def fetch(folder: Path, ids: list[str], offline: bool = False) -> list[Path]:
    """Return the station files of ``ids``, fetching those the cache lacks.

    Parameters
    ----------
    folder : pathlib.Path
        The GHCN cache.
    ids : list of str
        The stations.
    offline : bool, optional
        True reads the cache only.

    Returns
    -------
    list of pathlib.Path
        The files, in ``ids`` order.
    """
    target = folder / "by_station"
    target.mkdir(parents=True, exist_ok=True)
    paths = [target / f"{name}.csv.gz" for name in ids]
    for name, path in zip(ids, paths, strict=True):
        if not path.exists():
            if offline:
                raise FileNotFoundError(f"{path} is not in the GHCN cache and the run is offline.")
            _ghcn().fetch_ghcn_station_csv(name, path, base_url=BASE_URL)
    return paths
