"""Unchanged NOAA objects through the bounded archive transport interfaces.

Struct/zstd decoding checks source-byte fidelity and format interpretation.
This is engineering validation, not independent scientific verification. The
short retained window is not an annual catalog or evidence for a calibrated rate.
"""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import zstandard

from stochastics.gridded.aorc import parse_consolidated_metadata, validate_aorc_store
from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.gridded.decode import DomainWindow, assemble_block, decode_chunk
from stochastics.gridded.fetch import HttpObjectSource, StoreFetcher
from stochastics.gridded.stamps import MissingChunkError, StampReader

FIXTURE = Path(__file__).parents[1] / "fixtures/aorc/bounded-2015"


def objects():
    """Read original bytes only after checking the retained retrieval receipt."""
    result = {}
    for item in json.loads((FIXTURE / "provenance.json").read_text())["objects"]:
        data = (FIXTURE / item["file"]).read_bytes()
        assert len(data) == item["bytes"]
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        result[item["key"]] = data
    return result


def test_original_objects_fetch_resume_cache_and_independent_fingerprint(tmp_path, bucket_server):
    bucket, url = bucket_server
    original = objects()
    bucket.objects.update({"2015.zarr/" + key: data for key, data in original.items()})
    cache = ChunkCache(tmp_path / "cache")
    fetcher = StoreFetcher(cache, HttpObjectSource(url, backoff_seconds=0), max_workers=2)
    result = fetcher.fetch({2015: list(original)})
    assert result.fetched == len(original)
    assert result.bytes_fetched == sum(map(len, original.values()))
    assert result.absent == 0
    repeated = fetcher.fetch({2015: list(original)})
    assert repeated.fetched == repeated.bytes_fetched == 0
    assert repeated.skipped == len(original)
    reopened = ChunkCache(tmp_path / "cache")
    entries = []
    for key, data in original.items():
        assert reopened.read_object(2015, key, verify=True) == data
        entries.append((2015, key, hashlib.sha256(data).hexdigest()))
    lines = sorted(f"2015 {key} {hashlib.sha256(data).hexdigest()}" for key, data in original.items())
    assert inputs_fingerprint(entries) == hashlib.sha256("\n".join(lines).encode()).hexdigest()


@pytest.mark.parametrize("day", range(6))
def test_original_metadata_and_bounded_chunk_assembly(day):
    original = objects()
    metadata = parse_consolidated_metadata(original[".zmetadata"])
    validate_aorc_store(metadata)
    spec = metadata.array("APCP_surface")
    key = next(key for key in original if key.startswith("APCP_surface/"))
    time, row, column = map(int, key.split("/")[1].split("."))
    raw = zstandard.ZstdDecompressor().decompress(original[key])
    truth = np.array(struct.unpack("<" + "h" * (len(raw) // 2), raw), dtype=np.int16).reshape(spec.chunks)
    window = DomainWindow(row * spec.chunks[1] + 60, row * spec.chunks[1] + 64,
                          column * spec.chunks[2] + 120, column * spec.chunks[2] + 125)
    decoded = decode_chunk(original[key], spec)
    assembled = assemble_block(spec, window, time, {(row, column): decoded})
    np.testing.assert_array_equal(assembled[day * 24:(day + 1) * 24],
                                  truth[day * 24:(day + 1) * 24, 60:64, 120:125])
    assert assembled.shape[1:] == (4, 5)
    assert assembled.nbytes == spec.chunks[0] * 4 * 5 * 2


def test_incomplete_real_time_axis_is_refused_not_fabricated(tmp_path):
    cache = ChunkCache(tmp_path)
    original = objects()
    for key, data in original.items():
        cache.put_object(2015, key, data, "", "")
    cache.flush(2015)
    cache.write_snapshot({2015: {"zmetadata_sha256": hashlib.sha256(original[".zmetadata"]).hexdigest(),
                                 "etag": "", "last_modified": ""}})
    with pytest.raises(MissingChunkError, match="time/1"):
        StampReader(cache, DomainWindow(0, 1, 0, 1))
