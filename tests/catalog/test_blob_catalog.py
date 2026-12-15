"""Catalog blobs and the Python ``StormCatalog``: loading, writing, truncated loads, and reader regressions.

The first group reads blobs encoded independently of the writer (compact JSON in a fixed member order), infers
legacy 1.0 masks from nonzero depths, and refuses changed metadata, a changed mask, a corrupt block, a truncated
file and oversized extents. The second group pins ``load_blob`` and ``write_catalog_blob`` on the Python
catalog: the fixture pin, byte-identical round trips, truncated loads equal to ``truncate_to_top``, and
the data-validity identity; ``BlobStream`` streams the blocks ``load_blob`` loads.
"""

from __future__ import annotations

import hashlib
import json
import struct
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stochastics.gridded.assemble import StormBlock
from stochastics.catalog.blob import (
    BlobIntegrityError,
    BlobProvenance,
    BlobStream,
    blob_fingerprint,
    data_validity_fingerprint,
    load_blob,
    read_blob_header,
    verify_blob,
    write_blob,
    write_catalog_blob,
)
from stochastics.catalog.catalog import StormCatalog, make_catalog, make_grid, make_storm
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid

from tied_storms import TIED_STORMS, TIED_TOP

FIXTURE_FINGERPRINT = "74b611c39e4217f36e2d419b891bf8743d69c8df9bc93bb654b14749f40a08ed"
PROVENANCE = BlobProvenance(selection="a catalog test")


# -- reader regressions -----------------------------------------------------------------------------

def _small_catalog() -> StormCatalog:
    """An independent one-storm catalog."""
    storm = CatalogStorm(np.array([[[1.0, 2.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.5, 10.0)
    return StormCatalog(Grid(0.0, 0.0, 1.0, 1.0, 1, 2, "TEST"), [storm], 10.0, 1.0, 1.0)


def _compact(document: dict[str, Any]) -> bytes:
    """Serialize as System.Text.Json does: compact, members in insertion order."""
    return json.dumps(document, separators=(",", ":")).encode("utf-8")


def _encode(legacy: bool = False, integrity: bool = False) -> bytes:
    """Encode the blob layout independently of the writer."""
    header: dict[str, Any] = {
        "contract": "stochastics.forcing.catalog-blob", "version": "1.0" if legacy else "1.2" if integrity else "1.1",
        "grid": {"origin_x": 0, "origin_y": 0, "cell_width": 1, "cell_height": 1, "rows": 1, "columns": 2,
                 "crs_token": "TEST"},
        "record_years": 10, "duration_hours": 1, "time_separation_hours": 1,
        "arrival_rate": {"value": 0.1, "source": "record_count"}, "nominal_occurrence": None,
        "climatology_adjustment": None,
        "storms": [{"storm_date": "2000-01-01T00:00:00", "step_hours": 1, "exposure_years": 10,
                    "source_basin_average_depth": 1.5, "source_row": 0, "source_column": 0, "footprint_row": 0,
                    "footprint_column": 0, "steps": 1, "rows": 1, "columns": 2, "block_offset": 0}],
        "content_fingerprint": _small_catalog().content_fingerprint, "provenance": {"generator": "test"}}
    if not legacy:
        header["data_valid"] = {"offset": 8, "count": 2}
    if integrity:
        header["metadata_sha256"] = "0" * 64
        header["data_valid_sha256"] = hashlib.sha256(struct.pack("<2d", 1.0, 0.0)).hexdigest()
        header["metadata_sha256"] = hashlib.sha256(_compact(header)).hexdigest()
    text = _compact(header)
    data = b"STORMCAT" + struct.pack("<iI", len(text), 0) + text
    data += b" " * (-len(data) % 8) + struct.pack("<2f", 1.0, 2.0)
    if not legacy:
        data += struct.pack("<2d", 1.0, 0.0)
    return data


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    """Write bytes to a file under the test directory."""
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_reads_native_and_legacy(tmp_path: Path) -> None:
    catalog, _, data_valid = load_blob(_write(tmp_path, "native.blob", _encode()))
    assert catalog.content_fingerprint == _small_catalog().content_fingerprint
    assert data_valid.reshape(-1).tolist() == [True, False]
    _, _, legacy_valid = load_blob(_write(tmp_path, "legacy.blob", _encode(legacy=True)))
    assert legacy_valid.reshape(-1).tolist() == [True, True]


def test_new_contract_detects_metadata_and_validity_changes(tmp_path: Path) -> None:
    valid = _encode(integrity=True)
    assert load_blob(_write(tmp_path, "valid.blob", valid))[0].content_fingerprint == \
        _small_catalog().content_fingerprint
    changed = bytearray(valid)
    changed[changed.index(b"generator")] = ord("G")
    with pytest.raises(BlobIntegrityError):
        load_blob(_write(tmp_path, "changed.blob", bytes(changed)))
    mask = valid[:-8] + struct.pack("<d", 1.0)
    with pytest.raises(BlobIntegrityError):
        load_blob(_write(tmp_path, "mask.blob", mask))
    with pytest.raises(BlobIntegrityError):
        verify_blob(tmp_path / "mask.blob")


def test_rejects_corruption_and_truncation(tmp_path: Path) -> None:
    corrupt = bytearray(_encode())
    corrupt[len(corrupt) - 17] = 0x7F
    with pytest.raises(BlobIntegrityError):
        load_blob(_write(tmp_path, "corrupt.blob", bytes(corrupt)))
    with pytest.raises(ValueError, match="truncated"):
        load_blob(_write(tmp_path, "short.blob", _encode()[:-1]))


def test_rejects_oversized_header_and_payload_extents(tmp_path: Path) -> None:
    header = bytearray(_encode())
    header[8:12] = struct.pack("<I", 0xFFFFFFFF)
    with pytest.raises(ValueError, match="truncated"):
        load_blob(_write(tmp_path, "header.blob", bytes(header)))
    extent = _encode().replace(b'"block_offset":0', b'"block_offset":9')
    with pytest.raises(BlobIntegrityError):
        load_blob(_write(tmp_path, "extent.blob", extent))


# -- load_blob and write_catalog_blob on the Python catalog -----------------------------------------

def _fixture_catalog() -> StormCatalog:
    """The interop fixture catalog."""
    grid = make_grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs_token="EPSG:5070")
    one = make_storm((0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3)), 0, 1, 1.0, datetime(2015, 12, 7),
                     2, 3, 15.91, 45.915)
    two = make_storm(np.array([[[1.5, 2.5]]], dtype=np.float32), 1, 0, 1.0, datetime(2016, 1, 2), 0, 0, 3.5, 45.915)
    return make_catalog(grid, [one, two], 45.915, 72.0, 24.0)


def _synthetic_catalog(source: str, seed: int) -> StormCatalog:
    """Six storms with tied depths, unequal exposure, mixed footprints, zero depths and both dense grids."""
    rng = np.random.default_rng(seed)
    storms = []
    for index, depth in enumerate([3.0, 9.0, 5.0, 9.0, 5.0, 1.0]):
        steps, rows, columns = 1 + index % 3, 1 + index % 4, 2 + index % 3
        block = rng.gamma(0.4, 0.3, size=(steps, rows, columns)).astype(np.float32)
        block[block < 0.05] = 0.0
        storms.append(make_storm(block, index % 2, index % 4, 1.0, datetime(1990 + index, 1 + index, 3, index), index,
                                 -index, depth, 30.0 + index))
    rate = None if source == "record_count" else 7.25
    return make_catalog(make_grid(-500.0, 250.0, 2.0, 3.0, 5, 6, "TEST"), storms, 30.5, 48.0, 12.0,
                        nominal_occurrence=rng.uniform(0.5, 1.5, size=(5, 6)),
                        climatology_adjustment=rng.uniform(0.9, 1.1, size=30), arrival_rate=rate,
                        arrival_rate_source=source)


def test_catalog_blob_reproduces_the_pin_in_every_path(tmp_path: Path) -> None:
    catalog = _fixture_catalog()
    path = tmp_path / "fixture.blob"
    header = write_catalog_blob(catalog, path, provenance=PROVENANCE, source_ranks=[1, 2])
    assert header.content_fingerprint == FIXTURE_FINGERPRINT == blob_fingerprint(path) == catalog.content_fingerprint
    loaded, storms, data_valid = load_blob(path)
    assert loaded.content_fingerprint == FIXTURE_FINGERPRINT
    assert loaded.rainfall_fingerprint == catalog.rainfall_fingerprint
    assert [storm.source_rank for storm in storms] == [1, 2]
    assert [s.block.tobytes() for s in loaded.storms] == [s.block.tobytes() for s in catalog.storms]
    assert loaded.arrival_rate == catalog.arrival_rate and loaded.arrival_rate_source == "record_count"
    expected = np.zeros((3, 4), dtype=bool)
    expected[0, 1:4] = expected[1, 0:4] = True
    assert data_valid.tolist() == expected.tolist()
    assert all(s.block.flags.c_contiguous and not s.block.flags.writeable for s in loaded.storms)


def test_catalog_writer_and_block_writer_give_identical_bytes(tmp_path: Path) -> None:
    catalog = _fixture_catalog()
    write_catalog_blob(catalog, tmp_path / "catalog.blob", provenance=PROVENANCE, source_ranks=[4, 8])
    storms = [StormBlock(datetime(2015, 12, 7), (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3)), 0, 1, 2,
                         3, 15.91, source_rank=4),
              StormBlock(datetime(2016, 1, 2), np.array([[[1.5, 2.5]]]), 1, 0, 0, 0, 3.5, source_rank=8)]
    write_blob(tmp_path / "numpy.blob", Grid(10.0, 20.0, 4.0, 4.0, 3, 4, "EPSG:5070"), storms, 45.915,
               provenance=PROVENANCE, time_separation_hours=24.0)
    assert (tmp_path / "catalog.blob").read_bytes() == (tmp_path / "numpy.blob").read_bytes()


@pytest.mark.parametrize("source", ["record_count", "calibrated", "user_specified"])
def test_grids_masks_and_rates_round_trip_byte_for_byte(tmp_path: Path, source: str) -> None:
    catalog = _synthetic_catalog(source, 20260914)
    mask = np.random.default_rng(7).uniform(size=(5, 6)) < 0.6
    path = tmp_path / "synthetic.blob"
    header = write_catalog_blob(catalog, path, provenance=PROVENANCE, data_valid=mask)
    assert header.content_fingerprint == catalog.content_fingerprint == blob_fingerprint(path)
    loaded, entries, data_valid = load_blob(path)
    assert loaded.content_fingerprint == catalog.content_fingerprint
    assert data_valid.tolist() == mask.tolist()
    assert loaded.arrival_rate_source == source
    assert loaded.nominal_occurrence.tobytes() == catalog.nominal_occurrence.tobytes()
    assert [s.block.tobytes() for s in loaded.storms] == [s.block.tobytes() for s in catalog.storms]
    again = tmp_path / "again.blob"
    write_catalog_blob(loaded, again, provenance=PROVENANCE, data_valid=data_valid)
    assert again.read_bytes() == path.read_bytes()


@pytest.mark.parametrize("source", ["record_count", "calibrated", "user_specified"])
def test_top_k_loads_equal_truncation(tmp_path: Path, source: str) -> None:
    catalog = _synthetic_catalog(source, 99)
    path = tmp_path / "synthetic.blob"
    write_catalog_blob(catalog, path, provenance=PROVENANCE)
    _, _, full_valid = load_blob(path)
    header = read_blob_header(path)
    for count in (1, 2, 3, 5, 6):
        truncated = catalog.truncate_to_top(count)
        loaded, storms, data_valid = load_blob(path, top=count)
        assert loaded.content_fingerprint == truncated.content_fingerprint, count
        assert loaded.arrival_rate == truncated.arrival_rate, count
        assert loaded.resident_memory_estimate_bytes == header.resident_bytes(top=count), count
        assert [storm.storm_date for storm in storms] == [header.storms[i].storm_date
                                                          for i in header.top_storm_indices(count)]
        assert data_valid.tolist() == full_valid.tolist()
    assert load_blob(path, top=6)[0].content_fingerprint == catalog.content_fingerprint


@pytest.mark.parametrize("source", ["record_count", "calibrated"])
def test_top_k_loads_keep_the_tied_storms_that_truncation_keeps(tmp_path: Path, source: str) -> None:
    rng = np.random.default_rng(20260915)
    grid = Grid(-120.0, 40.0, 2.0, 2.0, rows=4, columns=5, crs="TEST")
    storms = [StormBlock(date, rng.uniform(0.0, 3.0, size=(index + 1, 2, 3)).astype(np.float32), index % 3, index % 3,
                         index % 4, index % 5, depth, source_rank=rank)
              for index, (date, rank, depth) in enumerate(TIED_STORMS)]
    options: dict[str, Any] = {} if source == "record_count" else {"arrival_rate": 9.5, "arrival_rate_source": source}
    path = tmp_path / "ties.blob"
    header = write_blob(path, grid, storms[::-1], 25.0, provenance=PROVENANCE, **options)
    full = load_blob(path)[0]
    for count, kept in TIED_TOP.items():
        truncated = full.truncate_to_top(count)
        loaded, entries, _ = load_blob(path, top=count)
        assert header.top_storm_indices(count) == kept, count
        assert [s.storm_date for s in loaded.storms] == [s.storm_date for s in truncated.storms], count
        assert loaded.content_fingerprint == truncated.content_fingerprint, count
        assert loaded.arrival_rate == truncated.arrival_rate, count


def test_changed_blocks_raise_on_every_load_path(tmp_path: Path) -> None:
    path = tmp_path / "fixture.blob"
    header = write_catalog_blob(_fixture_catalog(), path, provenance=PROVENANCE)
    data = bytearray(path.read_bytes())
    data[header.payload_offset + 49] ^= 0x80
    path.write_bytes(bytes(data))
    with pytest.raises(BlobIntegrityError, match=FIXTURE_FINGERPRINT):
        load_blob(path)
    with pytest.raises(BlobIntegrityError, match=FIXTURE_FINGERPRINT):
        load_blob(path, top=1)


def test_catalog_writer_refuses_misfit_catalogs(tmp_path: Path) -> None:
    grid = make_grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs_token="TEST")
    block = np.ones((1, 1, 1), dtype=np.float32)
    descending = make_catalog(grid, [make_storm(block, 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 1.0, 10.0),
                                     make_storm(block, 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0)], 10.0, 72.0,
                              24.0)
    with pytest.raises(ValueError, match="catalog order"):
        write_catalog_blob(descending, tmp_path / "dates.blob", provenance=PROVENANCE)
    same_date = make_catalog(grid, [make_storm(block, 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0),
                                    make_storm(block, 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 10.0)], 10.0, 72.0,
                             24.0)
    with pytest.raises(ValueError, match="catalog order"):
        write_catalog_blob(same_date, tmp_path / "ranks.blob", provenance=PROVENANCE, source_ranks=[5, 2])
    with pytest.raises(ValueError, match="ranks for"):
        write_catalog_blob(same_date, tmp_path / "count.blob", provenance=PROVENANCE, source_ranks=[1])
    fraction = make_catalog(grid, [CatalogStorm(block, 0, 0, 1.0, datetime(2000, 1, 1, 0, 0, 0, 5), 0, 0, 1.0, 10.0)],
                            10.0, 72.0, 24.0)
    with pytest.raises(ValueError, match="fraction of a second"):
        write_catalog_blob(fraction, tmp_path / "fraction.blob", provenance=PROVENANCE)
    with pytest.raises(TypeError, match="StormCatalog"):
        write_catalog_blob(object(), tmp_path / "object.blob", provenance=PROVENANCE)  # type: ignore[arg-type]
    write_catalog_blob(same_date, tmp_path / "ok.blob", provenance=PROVENANCE, source_ranks=[2, 5])
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["ok.blob"]


def test_data_validity_fingerprint_hashes_one_byte_per_cell() -> None:
    mask = np.array([[True, False, True], [False, False, True]])
    assert data_validity_fingerprint(mask) == hashlib.sha256(bytes([1, 0, 1, 0, 0, 1])).hexdigest()
    assert data_validity_fingerprint(mask.reshape(-1)) == data_validity_fingerprint(mask)
    with pytest.raises(ValueError, match="boolean"):
        data_validity_fingerprint(np.ones((2, 3)))


# -- the loader's refusals ----------------------------------------------------------------------

def _rewrite_header(path: Path, change: Any) -> None:
    """Rewrite a blob's header as version 1.1 without integrity digests, keeping the payload."""
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 8)[0]
    payload = data[16 + -(-length // 8) * 8:]
    document = json.loads(data[16:16 + length])
    document["version"] = "1.1"
    document.pop("metadata_sha256", None)
    document.pop("data_valid_sha256", None)
    change(document)
    text = json.dumps(document, separators=(",", ":")).encode("utf-8")
    head = b"STORMCAT" + struct.pack("<II", len(text), 0) + text
    path.write_bytes(head + b" " * (-len(head) % 8) + payload)


def test_loader_refuses_masks_that_are_not_zero_or_one(tmp_path: Path) -> None:
    for value in (2.0, float("nan")):
        data = _encode()[:-8] + struct.pack("<d", value)
        with pytest.raises(ValueError, match="other than 0.0 or 1.0"):
            load_blob(_write(tmp_path, "mask.blob", data))


def test_loader_refuses_misfit_grids_and_storm_order(tmp_path: Path) -> None:
    catalog = _synthetic_catalog("user_specified", 5)
    path = tmp_path / "base.blob"
    write_catalog_blob(catalog, path, provenance=PROVENANCE, source_ranks=[10, 20, 30, 40, 50, 60])
    cases = {
        "grid": (lambda d: d["climatology_adjustment"].update(count=29), "29 values"),
        "order": (lambda d: d["storms"].__setitem__(0, dict(d["storms"][0], storm_date="1999-01-01T00:00:00")),
                  "catalog order"),
        "repeat": (lambda d: d["storms"][1].update(source_rank=10), "repeat a source rank"),
    }
    for name, (change, message) in cases.items():
        target = tmp_path / f"{name}.blob"
        target.write_bytes(path.read_bytes())
        _rewrite_header(target, change)
        with pytest.raises(ValueError, match=message):
            load_blob(target)
    untouched = tmp_path / "untouched.blob"
    untouched.write_bytes(path.read_bytes())
    _rewrite_header(untouched, lambda d: None)
    assert load_blob(untouched)[0].content_fingerprint == catalog.content_fingerprint


def test_loaded_blocks_are_read_only(tmp_path: Path) -> None:
    path = tmp_path / "fixture.blob"
    write_catalog_blob(_fixture_catalog(), path, provenance=PROVENANCE)
    for top in (None, 1):
        for storm in load_blob(path, top=top)[0].storms:
            with pytest.raises(ValueError):
                storm.block.flags.writeable = True


# -- the streaming reader --------------------------------------------------------------------------

@pytest.mark.parametrize("source", ["record_count", "calibrated", "user_specified"])
@pytest.mark.parametrize("with_mask", [False, True])
def test_streamed_blocks_equal_the_loaded_catalog(tmp_path: Path, source: str, with_mask: bool) -> None:
    catalog = _synthetic_catalog(source, 31)
    path = tmp_path / "synthetic.blob"
    mask = np.random.default_rng(5).uniform(size=(5, 6)) < 0.7 if with_mask else None
    write_catalog_blob(catalog, path, provenance=PROVENANCE, data_valid=mask)
    for top in (None, 1, 3, 6):
        loaded, entries, data_valid = load_blob(path, top=top)
        for verify in (None, True, False):
            stream = BlobStream(path, top=top, verify=verify)
            blocks = [(storm, block.copy()) for storm, block in stream.blocks()]
            assert [storm for storm, _ in blocks] == entries == list(stream.storms)
            assert [block.tobytes() for _, block in blocks] == [s.block.tobytes() for s in loaded.storms]
            assert stream.data_valid.tolist() == data_valid.tolist()
            assert stream.arrival_rate == (None if source == "record_count" else loaded.arrival_rate)
            assert stream.kept == tuple(range(6) if top is None else read_blob_header(path).top_storm_indices(top))
            assert stream.nominal_occurrence.tobytes() == loaded.nominal_occurrence.tobytes()


def test_streamed_blocks_are_read_only_views_and_a_derived_mask_waits_for_the_end(tmp_path: Path) -> None:
    path = tmp_path / "fixture.blob"
    write_catalog_blob(_fixture_catalog(), path, provenance=PROVENANCE)
    stream = BlobStream(path)
    with pytest.raises(RuntimeError, match="iterate"):
        stream.data_valid  # the property raises before the blocks are read
    for _, block in stream.blocks():
        with pytest.raises(ValueError):
            block[0, 0, 0] = 1.0
    assert stream.data_valid.tolist() == load_blob(path)[2].tolist()


def test_a_verified_stream_refuses_a_changed_block(tmp_path: Path) -> None:
    path = tmp_path / "fixture.blob"
    header = write_catalog_blob(_fixture_catalog(), path, provenance=PROVENANCE)
    data = bytearray(path.read_bytes())
    data[header.payload_offset + 49] ^= 0x80
    path.write_bytes(bytes(data))
    for top in (None, 1):
        with pytest.raises(BlobIntegrityError, match=FIXTURE_FINGERPRINT):
            list(BlobStream(path, top=top, verify=True).blocks())
    assert len(list(BlobStream(path, verify=False).blocks())) == 2  # the consumer checks what it builds


def test_assembled_catalogs_carry_the_blob_fingerprint(tmp_path: Path) -> None:
    from stochastics.gridded.assemble import assemble_catalog
    from stochastics.catalog.blob import catalog_fingerprint

    rng = np.random.default_rng(5)
    grid = Grid(100.0, -40.0, 4000.0, 4000.0, rows=4, columns=5, crs="EPSG:5070")
    dates = [datetime(2001, 3, 4), datetime(1999, 7, 8, 6), datetime(2001, 3, 4), datetime(2010, 1, 1)]
    storms = [StormBlock(date, rng.uniform(0.0, 2.0, size=(3, 2, 2)), index % 3, index % 4, index, index + 1,
                         float(index) + 0.5, source_rank=rank)
              for index, (date, rank) in enumerate(zip(dates, [12, 30, 4, 7]))]
    options: dict[str, Any] = {"duration_hours": 24.0, "arrival_rate": 3.5, "arrival_rate_source": "user_specified",
                               "nominal_occurrence": rng.uniform(size=(4, 5))}
    catalog = assemble_catalog(grid, storms, 20.0, **options)
    assert isinstance(catalog, StormCatalog)
    assert catalog.content_fingerprint == catalog_fingerprint(grid, storms, 20.0, **options)
    assert [storm.source_row for storm in catalog.storms] == [1, 2, 0, 3]
    assert (catalog.arrival_rate, catalog.arrival_rate_source) == (3.5, "user_specified")
    write_blob(tmp_path / "assembled.blob", grid, storms, 20.0, provenance=PROVENANCE, **options)
    assert load_blob(tmp_path / "assembled.blob")[0].content_fingerprint == catalog.content_fingerprint
