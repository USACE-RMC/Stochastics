"""Original coordinate/rainfall bytes bound to a fixed geographic window.

Engineering source fidelity only: a six-day window is not an annual climate
sample and the rectangular domain is not a delineated hydrological basin.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zstandard

from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.gridded.decode import DomainWindow
from stochastics.gridded.stamps import MissingChunkError, StampReader

ROOT = Path(__file__).parents[1] / "fixtures/aorc"
WINDOW = DomainWindow(12*128+60, 12*128+64, 12*256+120, 12*256+125)


def original_cache(path):
    cache = ChunkCache(path)
    originals = json.loads((ROOT/"bounded-2015/provenance.json").read_text())["objects"]
    axis = json.loads((ROOT/"time-axis-2015/provenance.json").read_text())
    for folder, objects in [("bounded-2015", originals), ("time-axis-2015", axis)]:
        for item in objects:
            data = (ROOT/folder/item["file"]).read_bytes()
            assert len(data) == item["bytes"]
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
            cache.put_object(2015, item["key"], data, "", "")
    cache.flush(2015)
    cache.write_snapshot({2015: {"zmetadata_sha256": originals[0]["sha256"],
                                "etag": "", "last_modified": ""}})
    return cache


def test_original_complete_axis_and_bounded_rainfall_binding(tmp_path):
    cache = original_cache(tmp_path/"cache")
    reader = StampReader(cache, WINDOW)
    raw = zstandard.ZstdDecompressor().decompress((ROOT/"bounded-2015/precipitation.zst").read_bytes())
    counts = np.frombuffer(raw, "<i2").reshape(144, 128, 256)[:, 60:64, 120:125]
    first = np.datetime64("2015-06-18T00:00:00", "s")
    frames = np.stack([reader.frame(first + np.timedelta64(i, "h")) for i in range(144)])
    np.testing.assert_array_equal(frames, counts)
    assert frames.shape == (144, 4, 5)
    assert np.count_nonzero(frames == -32767) == 0
    before = inputs_fingerprint(reader.input_entries())
    reopened = StampReader(ChunkCache(tmp_path/"cache"), WINDOW)
    np.testing.assert_array_equal(reopened.frame(first), frames[0])
    assert inputs_fingerprint(reopened.input_entries()) == before
    with pytest.raises(MissingChunkError, match=r"APCP_surface/29\.12\.12"):
        reader.frame(first + np.timedelta64(144, "h"))
    with pytest.raises(MissingChunkError, match=r"APCP_surface/27\.12\.12"):
        reader.frame(first - np.timedelta64(1, "h"))


def test_bound_coordinates_are_original_and_geographically_coherent():
    decompressor = zstandard.ZstdDecompressor()
    latitude = np.frombuffer(decompressor.decompress((ROOT/"bounded-2015/latitude12.zst").read_bytes()), "<f8")[60:64]
    longitude = np.frombuffer(decompressor.decompress((ROOT/"bounded-2015/longitude12.zst").read_bytes()), "<f8")[120:125]
    assert latitude.shape == (4,) and longitude.shape == (5,)
    assert np.all(np.diff(latitude) > 0) and np.all(np.diff(longitude) > 0)
    assert np.all((latitude >= -90) & (latitude <= 90))
    assert np.all((longitude >= -180) & (longitude <= 180))
    # Coordinates are original centers, not a fabricated projected unit grid.
    assert WINDOW.shape == (len(latitude), len(longitude))
