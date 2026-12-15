"""The daily-mean 2-m air temperature blocks of a storm catalog, aligned with its storms.

A version 2.0 catalog blob carries, per storm, a block of daily-mean temperatures in kelvin on the
storm's footprint: ``block[d, r, c]`` is the mean of the 24 hourly AORC ``TMP_2maboveground`` values
stamped ``B + (24 d + 1) h`` through ``B + 24 (d + 1) h`` at footprint cell ``(r, c)``, where ``B`` is 00:00
of the calendar day holding the event window start, the storm date minus ``antecedent_hours`` (contracts
Section 9.8). The blocks cover the storm's own calendar days; they transpose with the storm, at the
placement of its precipitation (``stochastics.apply.temperature``). ``in_working_units`` converts them to the
catalog's working degrees and ``attach`` returns the catalog carrying them (``CatalogStorm.with_temperature``), whose
content fingerprint covers them.

``CatalogTemperature`` holds those blocks for the storms of a loaded catalog, in its catalog order:
``CatalogTemperature.from_blob`` maps them read-only from the blob file (no copy; a full catalog
with temperature runs to tens of gigabytes), or reads a compressed blob's blocks on demand, for the
storms ``stochastics.catalog.blob.load_blob`` keeps, and ``CatalogTemperature.from_arrays`` holds
blocks given in memory (tests and synthetic catalogs). ``check_catalog`` confirms that a catalog is
the one the blocks belong to.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stochastics.catalog.blob import (
    DECODED_CACHE_BYTES,
    BlobIntegrityError,
    _EncodedBlock,
    _encoded_temperature_block,
    _FrameCache,
    _temperature_blocks,
    block_start,
    read_blob_header,
    temperature_fingerprint,
)
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import _check_unit_system, _working_temperature
from stochastics.gridded._files import is_sha256
from stochastics.identity import dotnet_ticks

__all__ = ["CatalogTemperature"]


def _frozen(array: np.ndarray) -> np.ndarray:
    """Return a read-only view."""
    view = array.view()
    view.setflags(write=False)
    return view


class CatalogTemperature:
    """Daily-mean temperature blocks (kelvin) of a catalog's storms, in catalog order.

    Build one with ``from_blob`` or ``from_arrays``.

    Parameters
    ----------
    blocks : sequence of numpy.ndarray
        One float32 ``(days_j, rows_j, columns_j)`` block per storm, on the storm's footprint (or, from a
        compressed blob, the block's location, decoded when read).
    storm_dates : sequence of datetime.datetime
        The storms' dates (window starts of their precipitation), in the same order.
    antecedent_hours : int
        Hours from the event window start to the storm date; not negative.
    days : int
        The configured window length in days; every block holds at most this many.
    fingerprint : str
        The temperature fingerprint of the source (contracts Section 9.8), or of the arrays.
    content_fingerprint : str
        The content fingerprint of the catalog the blocks belong to.

    Raises
    ------
    ValueError
        If a block is not a three-dimensional float32 array, the lengths differ, or a count is out of range.
    """

    def __init__(self, blocks: Sequence[np.ndarray], storm_dates: Sequence[datetime], antecedent_hours: int,
                 days: int, fingerprint: str, content_fingerprint: str) -> None:
        blocks = tuple(blocks)
        dates = tuple(storm_dates)
        if len(blocks) != len(dates) or not blocks:
            raise ValueError("blocks and storm_dates must hold one entry per storm, at least one.")
        antecedent, window = int(antecedent_hours), int(days)
        if antecedent != antecedent_hours or antecedent < 0:
            raise ValueError(f"antecedent_hours must be a non-negative integer; got {antecedent_hours!r}.")
        if window != days or window < 1:
            raise ValueError(f"days must be a positive integer; got {days!r}.")
        for name, value in (("fingerprint", fingerprint), ("content_fingerprint", content_fingerprint)):
            if not is_sha256(value):
                raise ValueError(f"{name} must be 64 lower-case hexadecimal characters; got {value!r}.")
        checked = []
        for index, block in enumerate(blocks):
            if not isinstance(block, (np.ndarray, _EncodedBlock)) or block.ndim != 3 or block.dtype != np.float32:
                raise ValueError(f"Temperature block {index} must be a three-dimensional float32 array.")
            if not 1 <= block.shape[0] <= window:
                raise ValueError(f"Temperature block {index} holds {block.shape[0]} days; 1 to {window} are allowed.")
            checked.append(block if isinstance(block, _EncodedBlock) else _frozen(block))
        for index, date in enumerate(dates):
            if not isinstance(date, datetime) or date.tzinfo is not None:
                raise ValueError(f"storm_dates[{index}] must be a naive datetime.")
        self._blocks = tuple(checked)
        self._dates = dates
        self._antecedent = antecedent
        self._days = window
        self._fingerprint = fingerprint
        self._content = content_fingerprint
        # The rate the blocks' catalog carried (None for the record-count default) and its source: the
        # rate-independent check of ``check_catalog`` recomputes a re-rated catalog's fingerprint at it.
        self._rate_basis: tuple[float | None, str] | None = None
        # From a blob the blocks are memory maps: ``attach`` then converts them on read instead of holding a
        # converted copy of every block.
        self._file_backed = False

    @classmethod
    def from_blob(cls, path: str | os.PathLike[str], *, top: int | None = None,
                  verify: bool = True, verified_fingerprint: str | None = None,
                  decoded_cache_bytes: int = DECODED_CACHE_BYTES) -> CatalogTemperature:
        """Map the temperature blocks of a version 2.0 (or compressed 3.0) blob for the storms ``load_blob`` keeps.

        Parameters
        ----------
        path : str or os.PathLike
            The blob file.
        top : int, optional
            Keep the ``top`` deepest storms, selected as ``load_blob(path, top=top)`` selects them.
            None, the default, keeps every storm.
        verify : bool, default True
            Recompute the temperature fingerprint from the file and compare it with the header's
            (one pass over the temperature payload).
        verified_fingerprint : str, optional
            The temperature fingerprint an earlier verification of this unchanged file recomputed (a
            verification receipt). Given, the header's fingerprint must equal it and the payload is not
            hashed again, whatever ``verify`` says. None, the default, leaves ``verify`` in charge.
        decoded_cache_bytes : int, default ``stochastics.catalog.blob.DECODED_CACHE_BYTES``
            The decoded bytes a compressed blob's blocks keep cached; at least 0.

        Returns
        -------
        CatalogTemperature
            The blocks, as read-only memory maps of the file; a compressed (version 3.0) blob's
            blocks cannot be mapped and are read on demand instead: ``block`` decodes one when it is
            read, through a cache of at most ``decoded_cache_bytes`` decoded bytes, checking its frame's
            zstd checksum, so memory holds the cache rather than every decoded block.

        Raises
        ------
        ValueError
            If the blob carries no temperature or ``read_blob_header`` refuses it.
        BlobIntegrityError
            If ``verify`` and the recomputed fingerprint differs from the header's, or the header's
            fingerprint differs from ``verified_fingerprint``.
        OSError
            If the file cannot be read.
        """
        source = Path(path)
        header = read_blob_header(source)
        layout = header.temperature
        if layout is None:
            raise ValueError(f"{source} is a version {header.version} blob without temperature; rebuild it with "
                             "`stochastics gridded catalog-temperature`.")
        if verified_fingerprint is not None:
            if layout.fingerprint != verified_fingerprint:
                raise BlobIntegrityError(f"The header of {source} records the temperature fingerprint "
                                         f"{layout.fingerprint}, not the verified {verified_fingerprint}; verify the "
                                         "file again.")
        elif verify:
            recomputed = temperature_fingerprint(source)
            if recomputed != layout.fingerprint:
                raise BlobIntegrityError(f"The temperature of {source} has fingerprint {recomputed}, but its header "
                                         f"records {layout.fingerprint}.")
        kept = range(len(header.storms)) if top is None else header.top_storm_indices(top)
        if header.codec == "float32":
            blocks = list(_temperature_blocks(source, header, kept))  # read-only memory maps
        else:
            cache = _FrameCache(source, decoded_cache_bytes)
            blocks = [_encoded_temperature_block(cache, header, index) for index in kept]
        result = cls(blocks, [header.storms[index].storm_date for index in kept], layout.antecedent_hours, layout.days,
                     layout.fingerprint, header.content_fingerprint)
        result._rate_basis = (None if header.arrival_rate_source == "record_count" else header.arrival_rate,
                              header.arrival_rate_source)
        result._file_backed = True
        return result

    @classmethod
    def from_arrays(cls, catalog: StormCatalog, blocks: Sequence[np.ndarray], *, antecedent_hours: int,
                    days: int) -> CatalogTemperature:
        """Hold temperature blocks given in memory for a catalog's storms.

        The input blocks are copied into owned storage. Caller mutations cannot change the fingerprinted bytes.
        The fingerprint is computed over the blocks as a blob would record it, so the same
        blocks written into a blob carry the same temperature fingerprint.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The catalog the blocks belong to; one block per storm, on the storm's footprint.
        blocks : sequence of array_like
            One ``(days_j, rows_j, columns_j)`` block of daily-mean kelvin per storm (stored as float32).
        antecedent_hours : int
            Hours from the event window start to the storm date.
        days : int
            The configured window length in days.

        Returns
        -------
        CatalogTemperature
            The blocks, checked against the catalog.

        Raises
        ------
        ValueError
            If a block does not fit its storm's footprint or the counts are out of range.
        """
        from stochastics.catalog.blob import _stream_temperature_storm, _temperature_stream  # noqa: PLC0415

        arrays = [np.array(block, dtype="<f4", order="C", copy=True) for block in blocks]
        if len(arrays) != len(catalog.storms):
            raise ValueError(f"blocks holds {len(arrays)} blocks; the catalog has {len(catalog.storms)} storms.")
        stream = _temperature_stream(catalog.content_fingerprint, int(antecedent_hours), int(days), len(arrays))

        for index, (storm, array) in enumerate(zip(catalog.storms, arrays)):
            if array.ndim != 3 or array.shape[1:] != (storm.footprint_rows, storm.footprint_columns):
                raise ValueError(f"Temperature block {index} has shape {array.shape}; storm {index}'s footprint is "
                                 f"{(storm.footprint_rows, storm.footprint_columns)}.")
            _stream_temperature_storm(stream, block_start(storm.storm_date, int(antecedent_hours)), *array.shape)
            stream.raw(array.reshape(-1).view(np.uint8))
        result = cls(arrays, [storm.storm_date for storm in catalog.storms], antecedent_hours, days,
                     stream.hexdigest(), catalog.content_fingerprint)
        result._rate_basis = (None if catalog.arrival_rate_source == "record_count" else catalog.arrival_rate,
                              catalog.arrival_rate_source)
        result.check_catalog(catalog)
        return result

    # -- properties ---------------------------------------------------------------------------

    @property
    def storm_count(self) -> int:
        """The number of storms."""
        return len(self._blocks)

    @property
    def antecedent_hours(self) -> int:
        """Hours from the event window start to the storm date."""
        return self._antecedent

    @property
    def days(self) -> int:
        """The configured window length in days."""
        return self._days

    @property
    def fingerprint(self) -> str:
        """The temperature fingerprint (contracts Section 9.8)."""
        return self._fingerprint

    @property
    def content_fingerprint(self) -> str:
        """The content fingerprint of the catalog the blocks belong to."""
        return self._content

    @property
    def storm_days(self) -> np.ndarray:
        """The days each storm's block holds, ``int32``."""
        return np.array([block.shape[0] for block in self._blocks], dtype=np.int32)

    def block(self, storm_index: int) -> np.ndarray:
        """Return one storm's read-only ``(days, rows, columns)`` float32 block.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.

        Returns
        -------
        numpy.ndarray
            The block (decoded when the blocks are read on demand from a compressed blob).
        """
        block = self._blocks[int(storm_index)]
        return block.array() if isinstance(block, _EncodedBlock) else block

    def window_start(self, storm_index: int) -> datetime:
        """Return the event window start ``E`` of a storm: its date minus the antecedent hours.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.

        Returns
        -------
        datetime.datetime
            ``E``.
        """
        return self._dates[int(storm_index)] - timedelta(hours=self._antecedent)

    def block_start(self, storm_index: int) -> datetime:
        """Return the calendar day (00:00) of a storm's first temperature day, the day holding ``E``.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.

        Returns
        -------
        datetime.datetime
            The start of day 0 of the storm's block.
        """
        return block_start(self._dates[int(storm_index)], self._antecedent)

    def block_start_ticks(self) -> np.ndarray:
        """Return every storm's block start as .NET ticks, ``int64``.

        Returns
        -------
        numpy.ndarray
            One tick count per storm.
        """
        return np.array([dotnet_ticks(self.block_start(index)) for index in range(self.storm_count)],
                        dtype=np.int64)

    def in_working_units(self, unit_system: str) -> list[np.ndarray]:
        """Return every block in the catalog's working temperature unit, float32.

        Degrees Celsius are ``float32(float64(K) - 273.15)``; degrees Fahrenheit
        ``float32((float64(K) - 273.15) * 1.8 + 32)`` (contracts Section 9.8), the values a holder passes to its model.

        Parameters
        ----------
        unit_system : {"USCustomary", "Metric"}
            Fahrenheit or Celsius.

        Returns
        -------
        list of numpy.ndarray
            One ``(days, rows, columns)`` float32 block per storm.
        """
        _check_unit_system(unit_system)
        return [_working_temperature(block, unit_system) for block in self._blocks]

    def attach(self, catalog: StormCatalog, unit_system: str) -> StormCatalog:
        """Return the catalog with every storm carrying its temperature in working units (``with_temperature``).

        Its content fingerprint is the reference fingerprint of the same catalog with the same temperature
        attached; the rainfall fingerprint is unchanged. The catalog may carry another arrival rate than the one the
        blocks were written with (``StormCatalog.with_arrival_rate``, a calibrated rate) or selection weights
        (``StormCatalog.with_selection_weights``): the binding is checked against the storm identity
        (``check_catalog``) and the result carries the catalog's rate and weights.

        Blocks mapped from a blob (``from_blob``) are not converted here: each storm keeps its kelvin map and
        converts it whenever its ``temperature_block`` is read, so the attached catalog holds no converted copy of
        the temperature (a full catalog's runs to tens of gigabytes). Blocks held in memory (``from_arrays``) are
        converted once. Either way the values, and the fingerprints over them, are the same bit for bit,
        and only the temperature is hashed: the catalog's kept precipitation stream is continued.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The catalog the blocks belong to (``check_catalog``).
        unit_system : {"USCustomary", "Metric"}
            The working unit.

        Returns
        -------
        stochastics.catalog.StormCatalog
            The catalog with temperature.

        Raises
        ------
        ValueError
            If ``check_catalog`` refuses the catalog or the unit system is unknown.
        """
        self.check_catalog(catalog)
        if self._file_backed:
            _check_unit_system(unit_system)
            storms = [storm._with_kelvin_temperature(block, block.shape[0], self.block_start(index), unit_system)
                      for index, (storm, block) in enumerate(zip(catalog.storms, self._blocks))]
        else:
            blocks = self.in_working_units(unit_system)
            storms = [storm.with_temperature(block, block.shape[0], self.block_start(index))
                      for index, (storm, block) in enumerate(zip(catalog.storms, blocks))]
        return catalog._with_temperature_attached(storms)

    def attaches(self, catalog: StormCatalog, unit_system: str) -> bool:
        """Return whether a catalog carries exactly these blocks, attached by ``attach`` in a unit system.

        A cheap identity check (no block is read) for a catalog whose storms were attached from this object's
        mapped blocks; False for any other catalog, which ``attach`` and a fingerprint comparison then settle.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The catalog.
        unit_system : {"USCustomary", "Metric"}
            The working unit.

        Returns
        -------
        bool
            True when every storm's temperature is this object's block of the same storm in that unit.
        """
        if len(catalog.storms) != self.storm_count:
            return False
        for index, storm in enumerate(catalog.storms):
            source = storm._temperature_source
            if source is None or source[0] is not self._blocks[index] or source[1] != unit_system \
                    or storm.temperature_start != self.block_start(index):
                return False
        return True

    def check_catalog(self, catalog: StormCatalog) -> None:
        """Confirm that a catalog is the one the blocks belong to.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The catalog bound for transposition.

        Raises
        ------
        ValueError
            If its precipitation fingerprint (the content fingerprint without attached temperature), storm count,
            storm dates or footprints differ from the blocks'.

        Notes
        -----
        The arrival rate and the selection weights are part of the precipitation fingerprint, so a catalog re-rated
        or weighted after the blocks were written (``with_arrival_rate``, ``with_selection_weights``) has another one.
        It is accepted when its storms are the blocks' catalog's: when that catalog is in its lineage (it was derived
        from that catalog, no block read), or when its precipitation fingerprint recomputed at the blocks' rate equals
        theirs (one pass over the precipitation).
        """
        # The lineage first: a catalog derived from the blocks' catalog binds without its own fingerprint, so a deferred
        # catalog (a trusted load) is not hashed here.
        if catalog._changes_since(self._content) is None and catalog.precipitation_fingerprint != self._content \
                and not self._binds_rerated(catalog):
            raise ValueError(f"The temperature belongs to the catalog with content fingerprint {self._content}; the "
                             f"catalog given has {catalog.precipitation_fingerprint}.")
        if len(catalog.storms) != self.storm_count:
            raise ValueError(f"The temperature holds {self.storm_count} storms; the catalog has "
                             f"{len(catalog.storms)}.")
        for index, (storm, block) in enumerate(zip(catalog.storms, self._blocks)):
            if storm.storm_date != self._dates[index]:
                raise ValueError(f"Storm {index} is dated {storm.storm_date} in the catalog and {self._dates[index]} "
                                 "in the temperature.")
            if block.shape[1:] != (storm.footprint_rows, storm.footprint_columns):
                raise ValueError(f"The temperature block of storm {index} is {block.shape[1:]}; its footprint is "
                                 f"{(storm.footprint_rows, storm.footprint_columns)}.")

    def _binds_rerated(self, catalog: StormCatalog) -> bool:
        """Return whether a catalog, recomputed at the blocks' recorded rate, has their content fingerprint."""
        if self._rate_basis is None:
            return False
        rate, source = self._rate_basis
        resolved = len(catalog.storms) / catalog.record_years if rate is None else rate
        if resolved == catalog.arrival_rate and source == catalog.arrival_rate_source:
            return False  # the same rate: the fingerprints already differ in content
        return catalog._precipitation_fingerprint_at(rate, source) == self._content

    def __repr__(self) -> str:
        return (f"CatalogTemperature(storms={self.storm_count}, days={self._days}, "
                f"antecedent_hours={self._antecedent}, fingerprint={self._fingerprint[:12]}...)")
