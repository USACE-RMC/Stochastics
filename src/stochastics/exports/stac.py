"""Write the STAC metadata of a storm catalog as a stormhub build publishes it, with content hashes of the exports.

A stormhub 0.5.0 build, run by the storm-cloud ``process-storms`` action, describes a storm catalog
with a static, self-contained STAC tree (STAC 1.0.0) that storm-cloud uploads as it is:

- ``catalog.json``: the catalog, linking the hydrologic domains and the storm collection;
- ``hydro_domains/<id>.json``: one item per domain (the watershed, the transposition region and
  the valid transposition region), with the polygon, ``hydro_domain:type`` and ``proj:epsg``;
- ``<D>hr-events/collection.json``: the storm collection of one duration ``D``, with the extent of
  its items, the range of the storm means as a summary, and assets for the domains, the ranking
  table and two GeoJSON feature collections;
- ``<D>hr-events/<rank>/<rank>.json``: one item per ranked storm, identified by its rank, with
  ``start_datetime`` and ``end_datetime`` (the window), ``aorc:statistics`` (smallest, mean and
  largest depth over the watershed at its best placement, in inches), ``aorc:transform`` (the
  placement shift), ``aorc:max_precip_location``, the moved watershed centroid as a Point geometry,
  the bounds of the valid transposition region as its ``bbox``, and the AORC source and thumbnail
  assets;
- ``<D>hr-events/transposed_watershed_centroids.geojson`` and ``max_precip_locations.geojson``.

``storm_catalog_documents`` builds that tree from values the caller supplies and
``write_storm_catalog`` writes it. Every document equals the one stormhub writes from the same
values key for key and value for value, and the files are byte-identical apart from the
creation times of the domain items (tested against a tree written by stormhub itself; the fixture
README under ``tests/exports/fixtures/stac/`` names the reference commit and command). Two values
differ by design and can be set back: the collection's ``Processing`` link names the source of the
writer (``SOURCE_CODE_URL``; pass ``STORMHUB_SOURCE_CODE_URL`` for stormhub's), and the domain items
are dated by the caller instead of the wall clock when ``created`` is given.

Additions to stormhub's tree, absent unless asked for: ``ExportFile`` assets on the items and the
collection for the files written from the catalog (HEC-DSS grids, HEC-HMS ``.grid`` and ``.met``
files, NetCDF archives, storms tables). Each carries ``file:checksum``, the SHA-256 multihash of the
file's bytes, and ``file:size`` (STAC file extension 2.1.0), which tie the item to the immutable
artifact it describes.

The module formats values; it computes no statistics, centroids or placements. The only arithmetic
is Python ``round(value, 4)`` of the location of the largest accumulation, which stormhub applies
when it writes that location, and the smallest and largest of given numbers for bounds, extents and
the summary. The statistics must already be rounded as stormhub rounds them
(``round(depth_in_inches, 2)``, as ``stochastics.gridded.mirror.stats`` computes them).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.gridded._files import sha256_file

__all__ = [
    "AORC_BASE_URL",
    "EXPORT_MEDIA_TYPES",
    "FILE_EXTENSION",
    "HYDRO_DOMAIN_TYPES",
    "PROJECTION_EXTENSION",
    "SOURCE_CODE_URL",
    "STAC_VERSION",
    "STORAGE_EXTENSION",
    "STORMHUB_SOURCE_CODE_URL",
    "ExportFile",
    "HydroDomain",
    "StormItem",
    "file_checksum",
    "meteorological_season",
    "storm_catalog_documents",
    "storm_collection_id",
    "storm_item_document",
    "write_storm_catalog",
    "write_storm_item",
]

STAC_VERSION = "1.0.0"
"""The STAC version of every document, as pystac 1.10 (stormhub's pin) writes it."""

PROJECTION_EXTENSION = "https://stac-extensions.github.io/projection/v1.1.0/schema.json"
"""Schema of the projection extension that stormhub declares on every item."""

STORAGE_EXTENSION = "https://stac-extensions.github.io/storage/v1.0.0/schema.json"
"""Schema of the storage extension that stormhub declares on storm items (``storage:platform``)."""

FILE_EXTENSION = "https://stac-extensions.github.io/file/v2.1.0/schema.json"
"""Schema of the file extension (``file:checksum``, ``file:size``), declared only when export assets are present."""

AORC_BASE_URL = "s3://noaa-nws-aorc-v1-1-1km"
"""The AORC bucket that stormhub names in each storm item's ``AORC`` asset (its ``NOAA_AORC_S3_BASE_URL``)."""

SOURCE_CODE_URL = "https://github.com/USACE-RMC/Stochastics"
"""Target of the collection's ``Processing`` link by default: the source of this writer."""

STORMHUB_SOURCE_CODE_URL = "https://github.com/Dewberry/stormhub"
"""Target of the ``Processing`` link that stormhub writes."""

HYDRO_DOMAIN_TYPES = ("watershed", "transposition_region", "valid_transposition_region")
"""Values of ``hydro_domain:type``, the three domains of a storm catalog."""

EXPORT_MEDIA_TYPES = {
    ".dss": "application/x-dss",
    ".grid": "text/plain",
    ".met": "text/plain",
    ".nc": "application/netcdf",
    ".csv": "text/csv",
    ".json": "application/json",
    ".geojson": "application/geo+json",
    ".png": "image/png",
}
"""Media type of an export asset by file suffix (``application/x-dss`` as stormhub's DSS assets carry it)."""

_JSON = "application/json"
_GEOJSON = "application/geo+json"
_STAC_TIME = "%Y-%m-%dT%H:%M:%SZ"
_HOUR = datetime.timedelta(hours=1)
_SHA256_MULTIHASH_PREFIX = "1220"
# No whitespace, no path separators and none of the characters Windows reserves in file names.
_IDENTIFIER = re.compile(r'[^/\\\s:*?"<>|]+')
_RANKED_STORMS = "ranked-storms.csv"
_CENTROIDS = "transposed_watershed_centroids.geojson"
_MAX_PRECIPITATION = "max_precip_locations.geojson"


def _text(value: object, name: str) -> str:
    """Return a non-empty string, or raise ValueError naming it."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string; got {value!r}.")
    return value


def _identifier(value: object, name: str) -> str:
    """Return an identifier usable as a file name on every platform: non-empty, no whitespace, no path
    separators and none of the Windows-reserved ``: * ? " < > |``."""
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"{name} must be a non-empty name without whitespace, path separators or any of "
                         f"':*?\"<>|'; got {value!r}.")
    return value


def _finite(value: object, name: str) -> float:
    """Return a finite real number as a float, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {number!r}.")
    return number


def _pair(value: object, name: str) -> tuple[float, float]:
    """Return two finite numbers, or raise ValueError naming them."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{name} must be a pair of numbers; got {value!r}.")
    return _finite(value[0], f"{name}[0]"), _finite(value[1], f"{name}[1]")


def _integer(value: object, name: str, minimum: int) -> int:
    """Return an integer that is not a boolean and is at least ``minimum``, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}; got {value!r}.")
    return int(value)


def _whole_hour(value: object, name: str) -> datetime.datetime:
    """Return a naive whole-hour ``datetime.datetime`` (UTC) from a datetime or ``numpy.datetime64``."""
    if isinstance(value, np.datetime64):
        seconds = value.astype("datetime64[s]")
        if seconds != value:
            # The conversion below truncates to whole seconds; a fraction would pass the whole-hour check.
            raise ValueError(f"{name} must be a whole hour; got {value}.")
        value = seconds.astype(datetime.datetime)
    if not isinstance(value, datetime.datetime) or value.tzinfo is not None:
        raise ValueError(f"{name} must be a naive datetime (UTC); got {value!r}.")
    if (value.minute, value.second, value.microsecond) != (0, 0, 0):
        raise ValueError(f"{name} must be a whole hour; got {value.isoformat()}.")
    return value


def _stac_datetime(value: datetime.datetime) -> str:
    """Return a datetime as pystac writes it: UTC, ``isoformat`` (microseconds when present) and ``Z``."""
    if value.tzinfo is not None:
        value = value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return value.isoformat() + "Z"


def file_checksum(path: str | os.PathLike[str]) -> str:
    """Return the ``file:checksum`` of a file: the SHA-256 multihash of its bytes, in lower-case hexadecimal.

    Parameters
    ----------
    path : str or os.PathLike
        The file.

    Returns
    -------
    str
        ``"1220"`` followed by the 64 hexadecimal digits of the SHA-256 digest.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    return _SHA256_MULTIHASH_PREFIX + sha256_file(path)


def meteorological_season(month: int) -> str:
    """Return the meteorological season of a month, as stormhub labels the largest accumulations.

    Parameters
    ----------
    month : int
        The month, 1 to 12.

    Returns
    -------
    str
        ``"Winter"`` (December to February), ``"Spring"``, ``"Summer"`` or ``"Autumn"``.

    Raises
    ------
    ValueError
        If ``month`` is not an integer from 1 to 12.

    Examples
    --------
    >>> meteorological_season(12)
    'Winter'
    """
    number = _integer(month, "month", 1)
    if number > 12:
        raise ValueError(f"month must be from 1 to 12; got {month!r}.")
    return ("Winter", "Spring", "Summer", "Autumn")[(number % 12) // 3]


def storm_collection_id(duration_hours: int) -> str:
    """Return the identifier of the storm collection of a duration, ``<D>hr-events`` as stormhub names it.

    Parameters
    ----------
    duration_hours : int
        The storm duration in hours, at least 1.

    Returns
    -------
    str
        The collection identifier, also the name of its directory.

    Examples
    --------
    >>> storm_collection_id(72)
    '72hr-events'
    """
    return f"{_integer(duration_hours, 'duration_hours', 1)}hr-events"


@dataclass(frozen=True)
class HydroDomain:
    """One hydrologic domain of a storm catalog: the watershed, the transposition region or its valid part.

    Parameters
    ----------
    identifier : str
        The item identifier and file name stem (stormhub uses the configured ids, and
        ``<transposition id>_valid`` for the valid region): no whitespace, no path separators and none of
        ``: * ? " < > |``, which Windows refuses in file names.
    domain_type : {"watershed", "transposition_region", "valid_transposition_region"}
        The ``hydro_domain:type``.
    geometry : mapping
        A GeoJSON Polygon in longitude and latitude (EPSG:4326): ``{"type": "Polygon",
        "coordinates": [exterior, *holes]}``. The coordinates are written as given.
    title : str
        The item title and the title of the catalog's link; stormhub writes ``"Watershed"``,
        ``"Transposition Region"`` and ``"Valid Transposition Region"``, and finds the domains by
        these titles when it reopens a catalog.
    description : str
        The item description.

    Raises
    ------
    ValueError
        If a field is empty or malformed.
    """

    identifier: str
    domain_type: str
    geometry: Mapping[str, Any]
    title: str
    description: str

    def __post_init__(self) -> None:
        """Check the fields and keep a plain copy of the polygon."""
        _identifier(self.identifier, "identifier")
        if self.domain_type not in HYDRO_DOMAIN_TYPES:
            raise ValueError(f"domain_type must be one of {HYDRO_DOMAIN_TYPES}; got {self.domain_type!r}.")
        _text(self.title, "title")
        _text(self.description, "description")
        object.__setattr__(self, "geometry", _polygon(self.geometry, f"{self.identifier} geometry"))

    @property
    def bounds(self) -> list[float]:
        """The polygon's bounds ``[west, south, east, north]``, the smallest and largest exterior coordinates."""
        exterior = self.geometry["coordinates"][0]
        longitudes = [point[0] for point in exterior]
        latitudes = [point[1] for point in exterior]
        return [min(longitudes), min(latitudes), max(longitudes), max(latitudes)]


def _polygon(geometry: object, name: str) -> dict[str, Any]:
    """Return a GeoJSON Polygon as plain lists of floats, or raise ValueError naming it."""
    if not isinstance(geometry, Mapping) or geometry.get("type") != "Polygon":
        raise ValueError(f"{name} must be a GeoJSON Polygon mapping.")
    rings = geometry.get("coordinates")
    if isinstance(rings, (str, bytes)) or not isinstance(rings, Sequence) or not rings:
        raise ValueError(f"{name} must hold at least an exterior ring.")
    plain = []
    for index, ring in enumerate(rings):
        if isinstance(ring, (str, bytes)) or not isinstance(ring, Sequence) or len(ring) < 4:
            raise ValueError(f"{name} ring {index} must hold at least four positions.")
        points = [list(_pair(point, f"{name} ring {index} position {position}")) for position, point in enumerate(ring)]
        if points[0] != points[-1]:
            raise ValueError(f"{name} ring {index} must be closed.")
        plain.append(points)
    return {"type": "Polygon", "coordinates": plain}


@dataclass(frozen=True)
class ExportFile:
    """A file written from the catalog, listed as an asset with its SHA-256 multihash and size.

    Parameters
    ----------
    key : str
        The asset key; stormhub keys a storm's DSS asset by its file name.
    path : str or os.PathLike
        The file on disk, read to compute ``file:checksum`` and ``file:size``.
    href : str
        The asset location as written, relative to the document that lists it (for example
        ``../../data/20151229_72hr_st1_r001.dss`` from a storm item to storm-cloud's data
        directory) or absolute.
    media_type : str
        The asset ``type``; ``from_path`` takes it from ``EXPORT_MEDIA_TYPES``.
    roles : tuple of str, default ("data",)
        The asset roles.
    title : str, optional
        The asset title.
    description : str, optional
        The asset description.

    Raises
    ------
    ValueError
        If a text field is empty or ``roles`` is empty.
    """

    key: str
    path: str | os.PathLike[str]
    href: str
    media_type: str
    roles: tuple[str, ...] = ("data",)
    title: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        _text(self.key, "key")
        _text(self.href, "href")
        _text(self.media_type, "media_type")
        if isinstance(self.roles, str) or not self.roles:
            raise ValueError(f"roles must be a non-empty sequence of strings; got {self.roles!r}.")
        object.__setattr__(self, "roles", tuple(_text(role, "role") for role in self.roles))
        for name in ("title", "description"):
            if getattr(self, name) is not None:
                _text(getattr(self, name), name)

    @classmethod
    def from_path(cls, path: str | os.PathLike[str], href: str, *, key: str | None = None,
                  roles: Sequence[str] = ("data",), title: str | None = None,
                  description: str | None = None) -> ExportFile:
        """Return the export asset of a file, keyed by its file name and typed by its suffix.

        A DSS file gets stormhub's title (its file name) and description unless they are given.

        Parameters
        ----------
        path : str or os.PathLike
            The file on disk.
        href : str
            The asset location as written.
        key : str, optional
            The asset key; the file name by default.
        roles : sequence of str, default ("data",)
            The asset roles.
        title : str, optional
            The asset title.
        description : str, optional
            The asset description.

        Returns
        -------
        ExportFile
            The asset.

        Raises
        ------
        ValueError
            If the suffix is not in ``EXPORT_MEDIA_TYPES``.
        """
        file = Path(path)
        suffix = file.suffix.lower()
        if suffix not in EXPORT_MEDIA_TYPES:
            raise ValueError(f"No media type is known for {file.name}; give ExportFile a media_type.")
        if suffix == ".dss":
            title = file.name if title is None else title
            if description is None:
                description = "DSS file containing meteorological data for storm period."
        return cls(key=file.name if key is None else key, path=path, href=href, media_type=EXPORT_MEDIA_TYPES[suffix],
                   roles=tuple(roles), title=title, description=description)

    def asset(self) -> dict[str, Any]:
        """Return the asset object, reading the file for its checksum and size.

        Returns
        -------
        dict
            ``href``, ``type``, the title and description when set, ``file:checksum``,
            ``file:size`` and ``roles``, in pystac's order.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        document: dict[str, Any] = {"href": self.href, "type": self.media_type}
        if self.title is not None:
            document["title"] = self.title
        if self.description is not None:
            document["description"] = self.description
        document["file:checksum"] = file_checksum(self.path)
        document["file:size"] = Path(self.path).stat().st_size
        document["roles"] = list(self.roles)
        return document


@dataclass(frozen=True)
class StormItem:
    """One ranked storm of a catalog, the values its STAC item holds.

    Parameters
    ----------
    rank : int
        The storm's period-of-record rank (``por_rank``), at least 1; the item identifier.
    start : datetime.datetime or numpy.datetime64
        The window start, a naive whole hour in UTC; the window is ``(start, start + D h]``.
    statistics : sequence of float
        ``(min, mean, max)``: the smallest, mean and largest depth over the watershed at its best
        placement, in inches, already rounded to two decimals as stormhub rounds them.
    centroid : sequence of float
        ``(longitude, latitude)`` of the watershed centroid moved to the best placement.
    transposition_shift : sequence of float, optional
        ``(x, y)``: the placement shift in degrees, written as the translation ``aorc:transform``.
        stormhub always writes it; without it the item lacks ``aorc:transform``.
    max_precipitation_location : sequence of float, optional
        ``(longitude, latitude)`` of the cell with the largest accumulation inside the moved
        watershed; written rounded to four decimals. stormhub always writes it; without it the item
        lacks ``aorc:max_precip_location`` and the storm is left out of
        ``max_precip_locations.geojson``, as stormhub leaves out such items.
    thumbnail : bool, default True
        List ``<rank>.thumbnail.png`` as the item's ``thumbnail`` asset, as stormhub does
        (``stochastics.exports.thumbnails`` draws it).
    exports : sequence of ExportFile, default ()
        Files written for this storm, listed after stormhub's assets.

    Raises
    ------
    ValueError
        If a value is missing, not finite or malformed, or two exports share a key.
    """

    rank: int
    start: datetime.datetime
    statistics: tuple[float, float, float]
    centroid: tuple[float, float]
    transposition_shift: tuple[float, float] | None = None
    max_precipitation_location: tuple[float, float] | None = None
    thumbnail: bool = True
    exports: tuple[ExportFile, ...] = field(default=())

    def __post_init__(self) -> None:
        """Check and normalize the values."""
        object.__setattr__(self, "rank", _integer(self.rank, "rank", 1))
        object.__setattr__(self, "start", _whole_hour(self.start, "start"))
        values = self.statistics
        if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, (Sequence, np.ndarray)) or len(
                values) != 3:
            raise ValueError(f"statistics must be (min, mean, max); got {values!r}.")
        object.__setattr__(self, "statistics", tuple(
            _finite(value, f"statistics[{key!r}]") for value, key in zip(values, ("min", "mean", "max"))))
        object.__setattr__(self, "centroid", _pair(self.centroid, "centroid"))
        if self.transposition_shift is not None:
            object.__setattr__(self, "transposition_shift", _pair(self.transposition_shift, "transposition_shift"))
        if self.max_precipitation_location is not None:
            object.__setattr__(self, "max_precipitation_location",
                               _pair(self.max_precipitation_location, "max_precipitation_location"))
        if not isinstance(self.thumbnail, bool):
            raise ValueError(f"thumbnail must be True or False; got {self.thumbnail!r}.")
        exports = tuple(self.exports)
        if not all(isinstance(export, ExportFile) for export in exports):
            raise ValueError("exports must hold ExportFile objects.")
        keys = [export.key for export in exports]
        if len(set(keys)) != len(keys) or {"AORC", "thumbnail"} & set(keys):
            raise ValueError(f"export keys must be distinct and must not be AORC or thumbnail; got {keys}.")
        object.__setattr__(self, "exports", exports)

    @property
    def identifier(self) -> str:
        """The item identifier, the rank as text."""
        return str(self.rank)

    def aorc_statistics(self) -> dict[str, Any]:
        """Return the item's ``aorc:statistics``.

        Returns
        -------
        dict
            ``min``, ``mean`` and ``max`` in inches, and ``units`` (``"inches"``).
        """
        minimum, mean, maximum = self.statistics
        return {"min": minimum, "mean": mean, "max": maximum, "units": "inches"}


def _hydro_domain_item(domain: HydroDomain, created: datetime.datetime) -> dict[str, Any]:
    """Return the item of a hydrologic domain, as stormhub's ``HydroDomain`` writes it."""
    return {
        "type": "Feature",
        "stac_version": STAC_VERSION,
        "id": domain.identifier,
        "properties": {
            "title": domain.title,
            "description": domain.description,
            "hydro_domain:type": domain.domain_type,
            "datetime_info": "Creation date of the item",
            "proj:epsg": 4326,
            "datetime": _stac_datetime(created),
        },
        "geometry": domain.geometry,
        "links": [],
        "assets": {},
        "bbox": domain.bounds,
        "stac_extensions": [PROJECTION_EXTENSION],
    }


def _aorc_asset(base_url: str, end: datetime.datetime) -> dict[str, Any]:
    """Return a storm item's ``AORC`` asset.

    stormhub adds one asset per calendar year of the window under the one key ``AORC``, so the
    asset of the window's last year replaces the others: the item names the year of the window end.
    """
    year = end.year
    return {
        "href": f"{base_url}/{year}.zarr",
        "type": "application/vnd+zarr",
        "start_datetime": f"{year:04d}-01-01T00:00:00+00:00",
        "end_datetime": f"{year + 1:04d}-01-01T00:00:00+00:00",
        "storage:platform": "AWS",
        "roles": ["application/vnd+zarr"],
    }


def storm_item_document(storm: StormItem, *, duration_hours: int, collection_id: str | None = None,
                        bounds: Sequence[float] | None = None,
                        aorc_base_url: str | None = AORC_BASE_URL) -> dict[str, Any]:
    """Return the STAC item of one ranked storm, as stormhub's ``AORCItem`` writes it.

    ``storm_catalog_documents`` builds every storm item of a catalog with this function, and
    ``stochastics.exports.dss.export_storm`` builds the item of its ``stormhub-tree`` layout.

    Parameters
    ----------
    storm : StormItem
        The storm's values and assets.
    duration_hours : int
        The storm duration in hours, at least 1; the window end is the start plus this duration.
    collection_id : str, optional
        The identifier of the storm collection the item belongs to. When given, the item carries
        stormhub's ``root``, ``collection`` and ``parent`` links (``../../catalog.json`` and
        ``../collection.json``) and its ``collection`` field; without it the item stands alone,
        with no links and no ``collection``.
    bounds : sequence of float, optional
        The item's ``bbox``, ``[west, south, east, north]``: stormhub writes the bounds of the valid
        transposition region. The point's own bounds when omitted.
    aorc_base_url : str or None, default AORC_BASE_URL
        The bucket named by the ``AORC`` asset, or None to leave the asset out.

    Returns
    -------
    dict
        The item, in pystac's key order.

    Raises
    ------
    TypeError
        If ``storm`` is not a ``StormItem``.
    ValueError
        If ``duration_hours``, ``collection_id``, ``bounds`` or ``aorc_base_url`` is malformed.
    FileNotFoundError
        If an export file is missing.
    """
    if not isinstance(storm, StormItem):
        raise TypeError(f"storm must be a StormItem; got {type(storm).__name__}.")
    hours = _integer(duration_hours, "duration_hours", 1)
    if collection_id is not None:
        _identifier(collection_id, "collection_id")
    if aorc_base_url is not None:
        _text(aorc_base_url, "aorc_base_url")
    if bounds is None:
        bbox = [storm.centroid[0], storm.centroid[1], storm.centroid[0], storm.centroid[1]]
    else:
        if isinstance(bounds, (str, bytes)) or not isinstance(bounds, (Sequence, np.ndarray)) or len(bounds) != 4:
            raise ValueError(f"bounds must be [west, south, east, north]; got {bounds!r}.")
        bbox = [_finite(value, f"bounds[{index}]") for index, value in enumerate(bounds)]
    end = storm.start + hours * _HOUR
    properties: dict[str, Any] = {
        "start_datetime": storm.start.strftime(_STAC_TIME),
        "end_datetime": end.strftime(_STAC_TIME),
        "aorc:statistics": storm.aorc_statistics(),
    }
    if storm.transposition_shift is not None:
        properties["aorc:transform"] = {"a": 1.0, "b": 0.0, "c": storm.transposition_shift[0], "d": 0.0, "e": 1.0,
                                        "f": storm.transposition_shift[1]}
    if storm.max_precipitation_location is not None:
        longitude, latitude = storm.max_precipitation_location
        properties["aorc:max_precip_location"] = {"latitude": round(latitude, 4), "longitude": round(longitude, 4)}
    properties["datetime"] = storm.start.strftime(_STAC_TIME)
    assets: dict[str, Any] = {}
    if aorc_base_url is not None:
        assets["AORC"] = _aorc_asset(aorc_base_url, end)
    if storm.thumbnail:
        assets["thumbnail"] = {"href": f"{storm.identifier}.thumbnail.png", "type": "image/png",
                               "roles": ["thumbnail"]}
    for export in storm.exports:
        assets[export.key] = export.asset()
    extensions = [PROJECTION_EXTENSION, STORAGE_EXTENSION] + ([FILE_EXTENSION] if storm.exports else [])
    links = [] if collection_id is None else [
        {"rel": "root", "href": "../../catalog.json", "type": _JSON},
        {"rel": "collection", "href": "../collection.json", "type": _JSON},
        {"rel": "parent", "href": "../collection.json", "type": _JSON}]
    document = {
        "type": "Feature",
        "stac_version": STAC_VERSION,
        "id": storm.identifier,
        "properties": properties,
        "geometry": {"type": "Point", "coordinates": list(storm.centroid)},
        "links": links,
        "assets": assets,
        "bbox": bbox,
        "stac_extensions": extensions,
    }
    if collection_id is not None:
        document["collection"] = collection_id
    return document


def write_storm_item(path: str | os.PathLike[str], document: Mapping[str, Any]) -> Path:
    """Write a STAC item as pystac writes it: two-space indentation, UTF-8, no final newline.

    Parameters
    ----------
    path : str or os.PathLike
        The JSON file; its directory must exist.
    document : mapping
        The item, for example from ``storm_item_document``.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    output = Path(path)
    output.write_bytes(_serialize(output.name, dict(document)))
    return output


def _domain_asset(domain: HydroDomain, title: str, description: str, role: str) -> dict[str, Any]:
    """Return a collection asset pointing at a domain item."""
    return {"href": f"../hydro_domains/{domain.identifier}.json", "type": _GEOJSON, "title": title,
            "description": description, "roles": [role]}


def _summary_asset(file_name: str, media_type: str, title: str, description: str) -> dict[str, Any]:
    """Return a collection asset for one of stormhub's storm summaries."""
    return {"href": f"./{file_name}", "type": media_type, "title": title, "description": description,
            "roles": ["storm_summary"]}


def _collection(collection_id: str, storms: Sequence[StormItem], items: Sequence[dict[str, Any]],
                watershed: HydroDomain, valid_region: HydroDomain, source_code_url: str, ranked_storms: bool,
                exports: Sequence[ExportFile]) -> dict[str, Any]:
    """Return the storm collection, as stormhub's ``StormCollection`` writes it in a saved catalog."""
    means = [storm.statistics[1] for storm in storms]
    boxes = [item["bbox"] for item in items]
    starts = [item["properties"]["start_datetime"] for item in items]
    ends = [item["properties"]["end_datetime"] for item in items]
    links = [{"rel": "Processing", "href": source_code_url, "type": "text/html", "title": "Source Code",
              "Description": "Source code used to generate STAC objects"}]
    links += [{"rel": "item", "href": f"./{item['id']}/{item['id']}.json", "type": _JSON} for item in items]
    links += [{"rel": "root", "href": "../catalog.json", "type": _JSON},
              {"rel": "parent", "href": "../catalog.json", "type": _JSON}]
    assets = {
        "valid-transposition-region": _domain_asset(
            valid_region, "Valid Transposition Region", f"Valid transposition region for {watershed.identifier} watershed",
            "valid_transposition_region"),
        "watershed": _domain_asset(watershed, "Watershed", f"{watershed.identifier} watershed", "watershed"),
    }
    if ranked_storms:
        assets["ranked_storms"] = {"href": f"./{_RANKED_STORMS}", "type": "text/csv", "title": "ranked_storms",
                                   "description": "CSV file containing ranked storm events.",
                                   "roles": ["storm_summary"]}
    assets["transposed_watershed_centroids"] = _summary_asset(
        _CENTROIDS, _GEOJSON, "Transposed Watershed Centroids",
        "Feature collection of Transposed Watershed Centroids from each storm event.")
    assets["max_precip_locations"] = _summary_asset(
        _MAX_PRECIPITATION, _GEOJSON, "Max Precipitation Locations",
        "Feature collection of max precipitation locations within transposed watershed from each storm event.")
    for export in exports:
        if export.key in assets:
            raise ValueError(f"The collection export key {export.key!r} is one of stormhub's collection assets.")
        assets[export.key] = export.asset()
    document: dict[str, Any] = {
        "type": "Collection",
        "id": collection_id,
        "stac_version": STAC_VERSION,
        "description": "STAC collection generated from storm items",
        "links": links,
        "summaries": {"aorc:statistics precip (inches)": {"minimum": min(means), "maximum": max(means)}},
        "extent": {
            "spatial": {"bbox": [[min(box[0] for box in boxes), min(box[1] for box in boxes),
                                  max(box[2] for box in boxes), max(box[3] for box in boxes)]]},
            "temporal": {"interval": [[min(starts), max(ends)]]},
        },
        "license": "proprietary",
        "assets": assets,
    }
    if exports:
        document["stac_extensions"] = [FILE_EXTENSION]
    return document


def _catalog(catalog_id: str, description: str, domains: Sequence[HydroDomain], collection_id: str) -> dict[str, Any]:
    """Return the catalog, as stormhub's ``StormCatalog`` writes it."""
    links: list[dict[str, Any]] = [{"rel": "root", "href": "./catalog.json", "type": _JSON}]
    for domain in domains:
        links.append({"rel": "item", "href": f"./hydro_domains/{domain.identifier}.json", "type": _GEOJSON,
                      "title": domain.title, "Name": domain.identifier,
                      "Description": f"Input {domain.identifier} used to generate this catalog"})
    links.append({"rel": "child", "href": f"./{collection_id}/collection.json", "type": _JSON, "title": collection_id})
    return {"type": "Catalog", "id": catalog_id, "stac_version": STAC_VERSION, "description": description,
            "links": links}


def _feature_collections(storms: Sequence[StormItem], items: Sequence[dict[str, Any]]) -> tuple[dict, dict]:
    """Return stormhub's two GeoJSON summaries: moved watershed centroids and largest accumulations."""
    centroids, largest = [], []
    for storm, item in zip(storms, items):
        start = item["properties"]["start_datetime"]
        centroids.append({"type": "Feature", "geometry": dict(item["geometry"]),
                          "properties": {"id": item["id"], "storm_start_date": start,
                                         "aorc:statistics": storm.aorc_statistics()}})
        location = item["properties"].get("aorc:max_precip_location")
        if location is None:
            continue
        largest.append({"type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [location["longitude"], location["latitude"]]},
                        "properties": {"id": item["id"], "storm_start_date": start,
                                       "aorc:statistics": storm.aorc_statistics(),
                                       "season": meteorological_season(storm.start.month)}})
    return ({"type": "FeatureCollection", "features": centroids},
            {"type": "FeatureCollection", "features": largest})


def storm_catalog_documents(*, catalog_id: str, description: str, watershed: HydroDomain,
                            transposition_region: HydroDomain, valid_transposition_region: HydroDomain,
                            duration_hours: int, storms: Sequence[StormItem],
                            created: datetime.datetime | None = None, source_code_url: str = SOURCE_CODE_URL,
                            aorc_base_url: str | None = AORC_BASE_URL, ranked_storms: bool = True,
                            collection_exports: Sequence[ExportFile] = ()) -> dict[str, dict[str, Any]]:
    """Return every document of a storm catalog's STAC tree, keyed by its path in the tree.

    Parameters
    ----------
    catalog_id : str
        The catalog identifier.
    description : str
        The catalog description.
    watershed, transposition_region, valid_transposition_region : HydroDomain
        The three domains, of types ``watershed``, ``transposition_region`` and
        ``valid_transposition_region``.
    duration_hours : int
        The storm duration in hours, at least 1; names the collection ``<D>hr-events``.
    storms : sequence of StormItem
        The ranked storms, at least one, with distinct ranks; written in rank order.
    created : datetime.datetime, optional
        The ``datetime`` of the domain items (naive values are UTC). stormhub writes the time the
        items were made; the current time is used when omitted.
    source_code_url : str, default SOURCE_CODE_URL
        Target of the collection's ``Processing`` link.
    aorc_base_url : str or None, default AORC_BASE_URL
        The bucket named by each storm's ``AORC`` asset, or None to leave the asset out.
    ranked_storms : bool, default True
        List ``ranked-storms.csv`` (written beside ``collection.json``, for example by
        ``stochastics.gridded.mirror.ranking.write_ranked_storms``) as the ``ranked_storms`` asset.
    collection_exports : sequence of ExportFile, default ()
        Files written for the whole catalog (an HEC-HMS ``.grid`` file, a storms table, NetCDF
        archives), listed on the collection with their checksums.

    Returns
    -------
    dict of str to dict
        ``catalog.json``, ``hydro_domains/<id>.json`` for each domain,
        ``<D>hr-events/collection.json``, ``<D>hr-events/<rank>/<rank>.json`` for each storm,
        ``<D>hr-events/transposed_watershed_centroids.geojson`` and
        ``<D>hr-events/max_precip_locations.geojson``.

    Raises
    ------
    ValueError
        If a domain has the wrong type, two domains share an identifier, there is no storm, two
        storms share a rank, or a text argument is empty.
    TypeError
        If a domain or a storm has the wrong type.
    FileNotFoundError
        If an export file is missing.
    """
    _identifier(catalog_id, "catalog_id")
    _text(description, "description")
    _text(source_code_url, "source_code_url")
    if aorc_base_url is not None:
        _text(aorc_base_url, "aorc_base_url")
    domains = (watershed, transposition_region, valid_transposition_region)
    for domain, expected in zip(domains, HYDRO_DOMAIN_TYPES):
        if not isinstance(domain, HydroDomain):
            raise TypeError(f"The {expected} must be a HydroDomain; got {type(domain).__name__}.")
        if domain.domain_type != expected:
            raise ValueError(f"The {expected} domain has type {domain.domain_type!r}.")
    if len({domain.identifier for domain in domains}) != 3:
        raise ValueError("The three domains must have distinct identifiers.")
    hours = _integer(duration_hours, "duration_hours", 1)
    storms = list(storms)
    if not storms:
        raise ValueError("A storm collection needs at least one storm.")
    if not all(isinstance(storm, StormItem) for storm in storms):
        raise TypeError("storms must hold StormItem objects.")
    ranks = [storm.rank for storm in storms]
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"Storm ranks must be distinct; got {sorted(ranks)}.")
    storms.sort(key=lambda storm: storm.rank)
    exports = tuple(collection_exports)
    if not all(isinstance(export, ExportFile) for export in exports):
        raise TypeError("collection_exports must hold ExportFile objects.")
    if len({export.key for export in exports}) != len(exports):
        raise ValueError("collection_exports must have distinct keys.")
    if created is None:
        created = datetime.datetime.now(datetime.timezone.utc)
    elif not isinstance(created, datetime.datetime):
        raise ValueError(f"created must be a datetime; got {created!r}.")

    collection_id = storm_collection_id(hours)
    bbox = valid_transposition_region.bounds
    items = [storm_item_document(storm, duration_hours=hours, collection_id=collection_id, bounds=bbox,
                                 aorc_base_url=aorc_base_url) for storm in storms]
    documents: dict[str, dict[str, Any]] = {"catalog.json": _catalog(catalog_id, description, domains, collection_id)}
    for domain in domains:
        documents[f"hydro_domains/{domain.identifier}.json"] = _hydro_domain_item(domain, created)
    documents[f"{collection_id}/collection.json"] = _collection(collection_id, storms, items, watershed,
                                                               valid_transposition_region, source_code_url,
                                                               ranked_storms, exports)
    for item in items:
        documents[f"{collection_id}/{item['id']}/{item['id']}.json"] = item
    centroids, largest = _feature_collections(storms, items)
    documents[f"{collection_id}/{_CENTROIDS}"] = centroids
    documents[f"{collection_id}/{_MAX_PRECIPITATION}"] = largest
    return documents


def _serialize(path: str, document: dict[str, Any]) -> bytes:
    """Return a document's bytes as stormhub writes them.

    STAC documents are written by pystac (with orjson, which stac-geoparquet installs): two-space
    indentation, UTF-8 without escapes, no final newline. The GeoJSON summaries are written by
    ``json.dump`` with four-space indentation, also without a final newline.
    """
    if path.endswith(".geojson"):
        return json.dumps(document, indent=4).encode("utf-8")
    return json.dumps(document, indent=2, ensure_ascii=False).encode("utf-8")


def write_storm_catalog(directory: str | os.PathLike[str], *, catalog_id: str, description: str,
                        watershed: HydroDomain, transposition_region: HydroDomain,
                        valid_transposition_region: HydroDomain, duration_hours: int, storms: Sequence[StormItem],
                        created: datetime.datetime | None = None, source_code_url: str = SOURCE_CODE_URL,
                        aorc_base_url: str | None = AORC_BASE_URL, ranked_storms: bool = True,
                        collection_exports: Sequence[ExportFile] = (), overwrite: bool = False) -> Path:
    """Write a storm catalog's STAC tree into a directory, the catalog root.

    The directory receives ``catalog.json``, ``hydro_domains/``, and ``<D>hr-events/`` with the
    collection, one directory per storm and the two GeoJSON summaries
    (``storm_catalog_documents`` lists them). The files that the tree only references are the
    caller's: ``ranked-storms.csv`` beside the collection, each storm's thumbnail beside its item
    (``stochastics.exports.thumbnails``) and the export files.

    Parameters
    ----------
    directory : str or os.PathLike
        The catalog root; created when missing.
    catalog_id : str
        The catalog identifier.
    description : str
        The catalog description.
    watershed, transposition_region, valid_transposition_region : HydroDomain
        The three domains.
    duration_hours : int
        The storm duration in hours.
    storms : sequence of StormItem
        The ranked storms.
    created : datetime.datetime, optional
        The ``datetime`` of the domain items; the current time when omitted.
    source_code_url : str, default SOURCE_CODE_URL
        Target of the collection's ``Processing`` link.
    aorc_base_url : str or None, default AORC_BASE_URL
        The bucket named by each storm's ``AORC`` asset, or None to leave the asset out.
    ranked_storms : bool, default True
        List ``ranked-storms.csv`` as a collection asset.
    collection_exports : sequence of ExportFile, default ()
        Files written for the whole catalog, listed on the collection.
    overwrite : bool, default False
        Replace documents that already exist, and remove the rank directories under ``<D>hr-events/``
        (the all-digit directory names) of storms that are not in ``storms``, with their contents, so the tree
        holds the new storms only. No other file or directory is removed.

    Returns
    -------
    pathlib.Path
        The path of ``catalog.json``.

    Raises
    ------
    FileExistsError
        If a document already exists and ``overwrite`` is False; nothing is written then.
    ValueError
        As ``storm_catalog_documents``.
    TypeError
        As ``storm_catalog_documents``.
    """
    documents = storm_catalog_documents(
        catalog_id=catalog_id, description=description, watershed=watershed,
        transposition_region=transposition_region, valid_transposition_region=valid_transposition_region,
        duration_hours=duration_hours, storms=storms, created=created, source_code_url=source_code_url,
        aorc_base_url=aorc_base_url, ranked_storms=ranked_storms, collection_exports=collection_exports)
    root = Path(directory)
    if not overwrite:
        existing = [name for name in documents if (root / name).exists()]
        if existing:
            raise FileExistsError(f"{root / existing[0]} already exists.")
    for name, document in documents.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_serialize(name, document))
    if overwrite:
        collection_id = storm_collection_id(duration_hours)
        written = {name.split("/")[1] for name in documents if name.count("/") == 2
                   and name.startswith(f"{collection_id}/")}
        _remove_stale_rank_directories(root / collection_id, written)
    return root / "catalog.json"


def _remove_stale_rank_directories(events: Path, current: set[str]) -> None:
    """Remove the rank directories under ``events`` whose names are not in ``current``.

    Readers of a STAC tree list storms by their rank directories, so a directory left from an earlier,
    longer catalog would read back as a storm. Only directories with an all-digit name are rank
    directories; every other file and directory, and a linked directory, is left in place.
    """
    for child in events.iterdir():
        stale = child.name.isdigit() and child.name not in current
        if stale and child.is_dir() and not child.is_symlink() and not _is_junction(child):
            shutil.rmtree(child)


def _is_junction(path: Path) -> bool:
    """Return True when ``path`` is a Windows directory junction (always False elsewhere)."""
    is_junction = getattr(os.path, "isjunction", None)
    return bool(is_junction(path)) if is_junction is not None else False
