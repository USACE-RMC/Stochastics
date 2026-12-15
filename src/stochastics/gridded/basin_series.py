"""Extract hourly area-weighted AORC series (precipitation and 2-m temperature) for a fixed basin.

A fixed-basin scan (``stochastics.gridded.basin``) keeps duration totals and annual maxima; a chain
record needs the hourly series themselves. ``extract_basin_series`` reads the cached AORC counts of a
prepared basin once per variable and reduces every hourly field at once to the basin and named
sub-basin series, using the same sparse cell order and normalized weights as the scan:

- precipitation: the area-weighted mean depth in millimetres per hour (the basin total divided by its
  area, as the scan and the storm templates report it): ``sum_j w_j u_j`` over the cells' exact
  accumulation units ``u_j`` of the chosen decode convention, converted once to millimetres;
- temperature: the area-weighted mean 2-m air temperature in kelvin, ``sum_j w_j k_j`` over the cell
  counts ``k_j``, scaled once by the store's ``scale_factor``.

Each weighted sum adds the products in the basin's sparse cell order from zero (a compiled
sequential loop), so the series are bitwise reproducible across platforms.

An hour is valid for a variable when the source holds the stamp and every positive-support cell has an
observed count; anything else (an unseen stamp, an absent chunk, one fill count) marks the hour invalid
and its basin value NaN. Each sub-basin has its own validity: an hour is valid for a sub-basin when the
stamp is seen and every cell of the sub-basin's positive support is observed, so a fill count in one
sub-basin leaves the other sub-basins' values in place. The basin series and its validity are those of
version 1.0; ``BasinSeries.basin_masked_subbasin_values`` returns the sub-basin series masked by the
basin validity, the version 1.0 view. Stamps are AORC interval ends in UTC: the value at stamp ``tau``
covers ``(tau - 1 h, tau]``.

No data is fetched implicitly: ``plan_basin_series`` lists the chunks to fetch (with
``StoreFetcher.fetch``), and the extraction reads the cache only. ``write_basin_series`` and
``read_basin_series`` keep the result as a digest-checked JSON and NPZ pair (contract
``stochastics.gridded.basin-series`` 1.1, the basin-forcing contracts; 1.0 documents still read).
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from stochastics._kernels.gridded import weighted_cell_sums
from stochastics.gridded._basin_artifacts import _plain, digest
from stochastics.gridded._files import canonical_json_bytes, sha256_file, write_atomically
from stochastics.gridded.aorc import PRECIPITATION_VARIABLE, TEMPERATURE_VARIABLE
from stochastics.gridded.basin import _millimetres, _units
from stochastics.gridded.basin_geometry import BasinDefinition, _frozen
from stochastics.gridded.basin_reader import BasinBlockReader, _basin_chunk_plan
from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR, DecodeConvention
from stochastics.gridded.scan import parse_hour
from stochastics.gridded.scan_geometry import GeometryGrid

__all__ = [
    "BASIN_SERIES_CONTRACT",
    "BASIN_SERIES_VERSION",
    "VARIABLES",
    "BasinSeries",
    "extract_basin_series",
    "plan_basin_series",
    "read_basin_series",
    "write_basin_series",
]

BASIN_SERIES_CONTRACT = "stochastics.gridded.basin-series"
"""Contract identifier of the saved basin series (version 1.1 written; 1.0 and 1.1 read)."""

BASIN_SERIES_VERSION = "1.1"
"""The contract version ``write_basin_series`` writes (1.1 adds the per-sub-basin validity arrays)."""

VARIABLES: Mapping[str, str] = MappingProxyType({"precipitation": PRECIPITATION_VARIABLE,
                                                 "temperature": TEMPERATURE_VARIABLE})
"""The extractable variables and their AORC array names."""

_UNITS = MappingProxyType({"precipitation": "mm", "temperature": "K"})
_HOUR = np.timedelta64(3600, "s")


@dataclass(frozen=True, eq=False)
class BasinSeries:
    """Hourly area-weighted AORC series of a basin and its named sub-basins.

    Parameters
    ----------
    basin : BasinDefinition
        The prepared basin whose weights reduced the fields.
    end_stamps : numpy.ndarray
        ``datetime64[s]`` UTC interval-end stamps, one per hour, consecutive.
    variables : tuple of str
        The extracted variables, a subset of ``("precipitation", "temperature")`` in that order.
    basin_values : Mapping of str to numpy.ndarray
        Per variable, the basin series, shape ``(hours,)``, NaN at invalid hours.
    subbasin_values : Mapping of str to numpy.ndarray
        Per variable, the sub-basin series, shape ``(hours, subbasins)`` in the basin's declared
        sub-basin order (zero columns without sub-basins), NaN where the sub-basin is invalid.
    valid : Mapping of str to numpy.ndarray
        Per variable, the boolean hourly validity of the basin series.
    units : Mapping of str to str
        Per variable, ``"mm"`` (depth per hour) or ``"K"``.
    decode_convention : str
        The precipitation decode convention; temperature always uses the store-declared scale.
    input_entries : tuple
        ``(year, key, sha256)`` identities of every source object read.
    fingerprint : str
        SHA-256 of the settings, the source identities and the arrays.
    subbasin_valid : Mapping of str to numpy.ndarray, optional
        Per variable, the boolean validity of each sub-basin, shape ``(hours, subbasins)``. When
        omitted it is the basin validity repeated for every sub-basin (the version 1.0 semantics).

    Notes
    -----
    The sub-basin validity is the finiteness pattern of the sub-basin series (an extraction never
    yields a non-finite value at a valid hour), so the fingerprint, whose formula is that of version
    1.0, covers it through the sub-basin arrays. A series with no partial sub-basin gap has the same
    arrays and fingerprint as under version 1.0.
    """

    basin: BasinDefinition
    end_stamps: np.ndarray
    variables: tuple
    basin_values: Mapping
    subbasin_values: Mapping
    valid: Mapping
    units: Mapping
    decode_convention: str
    input_entries: tuple
    fingerprint: str
    subbasin_valid: Mapping | None = None

    def __post_init__(self) -> None:
        """Derive the version 1.0 sub-basin validity when none is given."""
        if self.subbasin_valid is None:
            count = len(self.basin.subbasin_weights)
            derived = {name: _frozen(np.repeat(np.asarray(self.valid[name], dtype=bool)[:, None], count, axis=1),
                                     bool)
                       for name in self.variables}
            object.__setattr__(self, "subbasin_valid", MappingProxyType(derived))

    def basin_masked_subbasin_values(self, variable: str) -> np.ndarray:
        """Return one variable's sub-basin series masked by the basin validity (the version 1.0 view).

        Parameters
        ----------
        variable : str
            ``"precipitation"`` or ``"temperature"``, one of ``variables``.

        Returns
        -------
        numpy.ndarray
            A new ``(hours, subbasins)`` array, NaN at every hour the basin series is invalid.

        Raises
        ------
        KeyError
            If the series does not hold ``variable``.
        """
        if variable not in self.variables:
            raise KeyError(f"the series holds no {variable!r}; it holds {list(self.variables)}.")
        values = np.array(self.subbasin_values[variable], dtype=np.float64, copy=True)
        values[~np.asarray(self.valid[variable], dtype=bool)] = np.nan
        return values

    @property
    def subbasin_names(self) -> tuple[str, ...]:
        """The sub-basin names, in column order."""
        return tuple(self.basin.subbasin_weights)

    @property
    def hours(self) -> int:
        """The number of hourly stamps."""
        return int(self.end_stamps.size)


def _variables(variables: object) -> tuple[str, ...]:
    """Return the requested variables in canonical order, refusing unknown or empty requests."""
    if isinstance(variables, str):
        variables = (variables,)
    requested = tuple(variables)
    unknown = [name for name in requested if name not in VARIABLES]
    if unknown or not requested:
        raise ValueError(f"variables must name at least one of {list(VARIABLES)}; got {list(requested)}.")
    return tuple(name for name in VARIABLES if name in requested)


def _stamp_range(first_stamp: object, last_stamp: object) -> tuple[np.datetime64, np.datetime64]:
    """Parse and order the inclusive end-stamp range."""
    first, last = parse_hour(str(first_stamp)), parse_hour(str(last_stamp))
    if last < first:
        raise ValueError("last_stamp must not precede first_stamp.")
    return first, last


def plan_basin_series(basin: BasinDefinition, first_stamp: object, last_stamp: object, *,
                      cache: ChunkCache | None = None,
                      variables: Sequence[str] = ("precipitation", "temperature")) -> dict[int, list[str]]:
    """List the cached-or-to-fetch AORC chunks an extraction reads, store by store.

    Only chunks intersecting positive basin support are listed (the scan's sparse tile rule). No
    precipitation or temperature chunk is read and the network is never used: the stores must be
    probed and their metadata cached (``StoreFetcher.probe_stores`` and ``ensure_metadata``).

    Parameters
    ----------
    basin : BasinDefinition
        The prepared basin.
    first_stamp, last_stamp : str or numpy.datetime64
        Inclusive whole-hour UTC interval-end stamps.
    cache : ChunkCache, optional
        The source cache; the default cache root when omitted.
    variables : sequence of str, default ("precipitation", "temperature")
        The variables to plan.

    Returns
    -------
    dict of int to list of str
        Store year to the sorted chunk keys of every requested variable; pass it to
        ``StoreFetcher.fetch``.

    Raises
    ------
    ValueError
        If the stamps or variables are invalid, or a store's temperature array is not laid out like
        its precipitation array.
    LookupError
        If a touched store has not been probed.
    """
    cache = cache or ChunkCache()
    names = _variables(variables)
    first, last = _stamp_range(first_stamp, last_stamp)
    plan: dict[int, set[str]] = {}
    for name in names:
        keys, _ = _basin_chunk_plan(cache, basin, first - _HOUR, last - _HOUR, 1, variable=VARIABLES[name])
        for year, year_keys in keys.items():
            plan.setdefault(year, set()).update(year_keys)
    return {year: sorted(keys) for year, keys in sorted(plan.items())}


def _decoded(counts: np.ndarray, name: str, convention: str) -> np.ndarray:
    """Return one block's per-cell accumulation values: exact integer units or float counts, fill as zero."""
    if name == "precipitation":
        return _units(counts, convention)[0]
    return np.where(counts != FILL_VALUE, counts, 0).astype(np.float64)


def _scaled(sums: np.ndarray, name: str, convention: str) -> np.ndarray:
    """Turn weighted count sums into millimetres or kelvin with one binary64 operation."""
    return _millimetres(sums, convention) if name == "precipitation" else sums * SCALE_FACTOR


def extract_basin_series(basin: BasinDefinition, first_stamp: object, last_stamp: object, *,
                         cache: ChunkCache | None = None,
                         variables: Sequence[str] = ("precipitation", "temperature"),
                         decode_convention: DecodeConvention | str = "store-declared") -> BasinSeries:
    """Reduce cached AORC fields to hourly basin and sub-basin series.

    Parameters
    ----------
    basin : BasinDefinition
        The prepared basin and optional sub-basins (its weights and sparse cell order).
    first_stamp, last_stamp : str or numpy.datetime64
        Inclusive whole-hour UTC interval-end stamps, for example ``"1979-02-01T01"`` (the first AORC
        stamp) and ``"2024-12-31T23"``.
    cache : ChunkCache, optional
        Cache holding every planned chunk (or its recorded absence); the network is never used.
    variables : sequence of str, default ("precipitation", "temperature")
        The variables to extract.
    decode_convention : DecodeConvention or str, default "store-declared"
        Precipitation count decoding (``stochastics.gridded.conventions``).

    Returns
    -------
    BasinSeries
        The hourly series, validity and source identities.

    Raises
    ------
    ValueError
        If an argument is invalid, a planned chunk is not cached, or an observed precipitation count
        is negative.
    MissingChunkError
        If a chunk the extraction reads is neither cached nor recorded absent.
    """
    cache = cache or ChunkCache()
    names = _variables(variables)
    convention = decode_convention.value if isinstance(decode_convention, DecodeConvention) else decode_convention
    DecodeConvention.from_token(convention)
    first, last = _stamp_range(first_stamp, last_stamp)
    hours = int((last - first) / _HOUR) + 1
    stamps = first + np.arange(hours) * _HOUR
    years = sorted({int(str(year)) for year in np.unique(stamps.astype("datetime64[Y]"))})
    entries: set[tuple[int, str, str]] = set()
    basin_values, subbasin_values, valid, subbasin_valid = {}, {}, {}, {}
    for name in names:
        _, coordinate_entries = _basin_chunk_plan(cache, basin, first - _HOUR, last - _HOUR, 1,
                                                  variable=VARIABLES[name])
        entries.update(coordinate_entries)
        reader = BasinBlockReader(cache, basin, years=years, variable=VARIABLES[name])
        weights = np.ascontiguousarray(np.vstack([basin.weights, *basin.subbasin_weights.values()]))
        supports = [part > 0 for part in basin.subbasin_weights.values()]
        sums = np.empty((hours, weights.shape[0]), dtype=np.float64)
        good = np.empty(hours, dtype=bool)
        good_parts = np.empty((hours, len(supports)), dtype=bool)
        offset = 0
        for _, counts in reader.blocks(first, last):
            length = counts.shape[0]
            weighted_cell_sums(np.ascontiguousarray(_decoded(counts, name, convention)), weights,
                               sums[offset:offset + length])
            observed = counts != FILL_VALUE
            good[offset:offset + length] = observed.all(axis=1)
            for column, support in enumerate(supports):
                good_parts[offset:offset + length, column] = observed[:, support].all(axis=1)
            offset += length
        scaled = _scaled(sums, name, convention)
        totals, parts = scaled[:, 0].copy(), scaled[:, 1:].copy()
        totals[~good] = np.nan
        parts[~good_parts] = np.nan
        entries.update(reader.input_entries())
        basin_values[name], subbasin_values[name], valid[name] = totals, parts, good
        subbasin_valid[name] = good_parts
    entries_tuple = tuple(sorted(entries))
    return _build(basin, stamps, names, basin_values, subbasin_values, valid, convention, entries_tuple,
                  subbasin_valid)


def _build(basin, stamps, names, basin_values, subbasin_values, valid, convention, entries,
           subbasin_valid=None) -> BasinSeries:
    """Freeze the arrays and compute the content fingerprint (the version 1.0 formula).

    The sub-basin validity is not hashed separately: it is the finiteness pattern of the sub-basin
    arrays, which the fingerprint covers, so series without a partial sub-basin gap keep their 1.0
    fingerprints. ``subbasin_valid`` of ``None`` derives the 1.0 validity from the basin validity.
    """
    frozen_sub_valid = None if subbasin_valid is None else MappingProxyType(
        {name: _frozen(subbasin_valid[name], bool) for name in names})
    frozen_basin = MappingProxyType({name: _frozen(basin_values[name]) for name in names})
    frozen_parts = MappingProxyType({name: _frozen(subbasin_values[name]) for name in names})
    frozen_valid = MappingProxyType({name: _frozen(valid[name], bool) for name in names})
    document = _settings(basin, stamps, names, convention)
    document["inputs_fingerprint"] = inputs_fingerprint(entries)
    hasher = hashlib.sha256(canonical_json_bytes(_plain(document)))
    for name in names:
        hasher.update(np.ascontiguousarray(frozen_basin[name], dtype="<f8").tobytes())
        hasher.update(np.ascontiguousarray(frozen_parts[name], dtype="<f8").tobytes())
        hasher.update(frozen_valid[name].astype(np.uint8).tobytes())
    return BasinSeries(basin, _frozen(stamps, stamps.dtype), tuple(names), frozen_basin, frozen_parts, frozen_valid,
                       MappingProxyType({name: _UNITS[name] for name in names}), convention, tuple(entries),
                       hasher.hexdigest(), frozen_sub_valid)


def _settings(basin, stamps, names, convention) -> dict:
    """Return the canonical settings document of an extraction."""
    return dict(basin=basin.fingerprint, first_stamp=str(stamps[0]), last_stamp=str(stamps[-1]),
                variables=list(names), units={name: _UNITS[name] for name in names}, decode_convention=convention,
                subbasins=list(basin.subbasin_weights))


def write_basin_series(series: BasinSeries, path: str | Path) -> str:
    """Write basin series as a digest-checked JSON and NPZ pair; the JSON is the completion marker.

    The pair is contract version 1.1: version 1.0 plus one ``<variable>_subbasin_valid`` array per
    variable. A version 1.0 reader (which checks the major version only) still reads it: the arrays it
    knows keep their layout and the series fingerprint keeps the 1.0 formula.

    Parameters
    ----------
    series : BasinSeries
        The extracted series.
    path : path-like
        Destination stem; ``<path>.npz`` and ``<path>.json`` are written atomically.

    Returns
    -------
    str
        The series fingerprint.

    Raises
    ------
    TypeError
        If ``series`` is not a ``BasinSeries``.
    """
    if not isinstance(series, BasinSeries):
        raise TypeError("series must be a BasinSeries.")
    path = Path(path)
    basin = series.basin
    arrays = {"end_stamps": series.end_stamps.astype(np.int64), "fractions": basin.fractions,
              "cell_areas_m2": basin.cell_areas_m2}
    arrays.update({f"sub_{i}": values for i, values in enumerate(basin.subbasin_fractions.values())})
    for name in series.variables:
        arrays[f"{name}_basin"] = series.basin_values[name]
        arrays[f"{name}_subbasins"] = series.subbasin_values[name]
        arrays[f"{name}_valid"] = series.valid[name]
        arrays[f"{name}_subbasin_valid"] = series.subbasin_valid[name]
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    data = buffer.getvalue()
    document = dict(_settings(basin, series.end_stamps, series.variables, series.decode_convention),
                    contract=BASIN_SERIES_CONTRACT, version=BASIN_SERIES_VERSION, grid=asdict(basin.grid),
                    weighting=basin.weighting, input_entries=[list(entry) for entry in series.input_entries],
                    inputs_fingerprint=inputs_fingerprint(series.input_entries), series_fingerprint=series.fingerprint,
                    arrays_sha256=hashlib.sha256(data).hexdigest())
    document["fingerprint"] = digest(document)
    write_atomically(path.with_suffix(".npz"), data)
    write_atomically(path.with_suffix(".json"), canonical_json_bytes(document))
    return series.fingerprint


def read_basin_series(path: str | Path) -> BasinSeries:
    """Read basin series written by ``write_basin_series``, refusing damaged metadata or arrays.

    Version 1.0 and 1.1 documents are read. A 1.0 document has no sub-basin validity arrays; its
    sub-basin validity is the basin validity repeated for every sub-basin, which is what its NaN
    pattern records. A 1.1 document's sub-basin validity must equal the finiteness of its sub-basin
    series and hold at every hour the basin series is valid.

    Parameters
    ----------
    path : path-like
        The stem passed to ``write_basin_series``.

    Returns
    -------
    BasinSeries
        The series, with its geometry rebuilt and its fingerprint re-derived from the arrays.

    Raises
    ------
    ValueError
        If the contract, version, metadata digest, array digest, geometry fingerprint or series
        fingerprint does not match, or a 1.1 document's sub-basin validity is missing or inconsistent.
    """
    path = Path(path)
    document = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    fingerprint = document.pop("fingerprint", None)
    if (document.get("contract") != BASIN_SERIES_CONTRACT or str(document.get("version", "")).split(".")[0] != "1"
            or digest(document) != fingerprint):
        raise ValueError(f"Invalid basin series metadata: {path}")
    if sha256_file(path.with_suffix(".npz")) != document["arrays_sha256"]:
        raise ValueError(f"Invalid basin series array digest: {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    names = tuple(document["subbasins"])
    basin = BasinDefinition(GeometryGrid(**document["grid"]), arrays["fractions"], arrays["cell_areas_m2"],
                            {name: arrays[f"sub_{i}"] for i, name in enumerate(names)}, document["weighting"])
    if basin.fingerprint != document["basin"]:
        raise ValueError(f"Basin series geometry fingerprint differs from its metadata: {path}")
    variables = tuple(document["variables"])
    stamps = arrays["end_stamps"].astype("datetime64[s]")
    subbasin_valid = _subbasin_validity(document, arrays, variables, path)
    series = _build(basin, stamps, variables, {n: arrays[f"{n}_basin"] for n in variables},
                    {n: arrays[f"{n}_subbasins"] for n in variables}, {n: arrays[f"{n}_valid"] for n in variables},
                    document["decode_convention"], tuple(tuple(entry) for entry in document["input_entries"]),
                    subbasin_valid)
    if series.fingerprint != document["series_fingerprint"]:
        raise ValueError(f"Basin series fingerprint differs from its metadata: {path}")
    return series


def _subbasin_validity(document: dict, arrays: dict, variables: tuple, path: Path) -> dict | None:
    """Return a 1.1-or-later document's checked sub-basin validity, or ``None`` for a 1.0 document."""
    parts = str(document.get("version", "")).split(".")
    if len(parts) < 2 or parts[1] in ("", "0"):
        return None
    result = {}
    for name in variables:
        key = f"{name}_subbasin_valid"
        if key not in arrays:
            raise ValueError(f"Basin series {document['version']} lacks the {key} array: {path}")
        mask, values, basin = arrays[key], arrays[f"{name}_subbasins"], arrays[f"{name}_valid"]
        if (mask.dtype != np.bool_ or mask.shape != values.shape or not np.array_equal(mask, np.isfinite(values))
                or not mask[np.asarray(basin, dtype=bool)].all()):
            raise ValueError(f"Basin series sub-basin validity of {name} is inconsistent with its arrays: {path}")
        result[name] = mask
    return result
