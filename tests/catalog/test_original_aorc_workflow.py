"""Original NOAA bytes through catalog, exact preparation and independent format readers.

This is a six-day transport/computation fixture, not a complete annual storm catalog.
Exposure is a supplied test parameter; no representativeness or calibrated rate is claimed.
"""
import hashlib
import json
import struct
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import zstandard

from stochastics.gridded.aorc import parse_consolidated_metadata
from stochastics.gridded.decode import decode_chunk
from stochastics.catalog import CatalogStorm, StormCatalog, truncate_to_top
from stochastics.catalog.blob import BlobProvenance, BlobStream, load_blob, write_catalog_blob
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import EnumeratedDepthDesign, UniformTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.prepared import load_prepared_bundle, save_prepared

FIXTURE = Path(__file__).parents[1] / 'fixtures/aorc/bounded-2015'


def original_window(day_index=0):
    """Independently decode retained Zarr bytes, selecting an explicit small spatial window."""
    metadata = json.loads((FIXTURE/'metadata.json').read_text())['metadata']
    provenance = json.loads((FIXTURE/'provenance.json').read_text())
    for item in provenance['objects']:
        raw = (FIXTURE/item['file']).read_bytes()
        assert len(raw) == item['bytes']
        assert hashlib.sha256(raw).hexdigest() == item['sha256']
    spec = metadata['APCP_surface/.zarray']
    raw = zstandard.ZstdDecompressor().decompress((FIXTURE/'precipitation.zst').read_bytes())
    counts = np.frombuffer(raw, '<i2').reshape(spec['chunks'])
    # Fixed window, no selection based on observed rainfall and no filling missing cells.
    selection_hours = slice(day_index*24, (day_index+1)*24)
    selected = counts[selection_hours, 60:64, 120:125]
    assert np.all(selected != -32767)
    scale = metadata['APCP_surface/.zattrs']['scale_factor']
    depths = (selected.astype(np.float64)*scale).astype(np.float32)
    coords = []
    for name, filename, selection in [('latitude','latitude12.zst',slice(60,64)),
                                      ('longitude','longitude12.zst',slice(120,125)),
                                      ('time','time28.zst',selection_hours)]:
        raw = zstandard.ZstdDecompressor().decompress((FIXTURE/filename).read_bytes())
        coords.append(np.array(struct.unpack('<'+'d'*(len(raw)//8), raw))[selection])
    return depths, coords, counts


def test_original_aorc_decoder_and_time_axis():
    _, coords, expected = original_window()
    metadata = parse_consolidated_metadata((FIXTURE/'metadata.json').read_bytes())
    decoded = decode_chunk((FIXTURE/'precipitation.zst').read_bytes(), metadata.arrays['APCP_surface'])
    np.testing.assert_array_equal(decoded, expected)
    np.testing.assert_array_equal(np.diff(coords[2]), np.full(23, 3600.))
    assert datetime.fromtimestamp(coords[2][0], timezone.utc).isoformat() == '2015-06-18T00:00:00+00:00'


@pytest.mark.parametrize('day_index', [0, 1, 2])
def test_original_aorc_catalog_blob_preparation_and_designs(tmp_path, day_index):
    depths, coords, _ = original_window(day_index)
    if day_index == 1:
        assert np.max(depths) > 0
    grid = Grid(0, 0, 1, 1, 4, 5, 'AORC index space; not physical area')
    date = datetime.fromtimestamp(coords[2][0], timezone.utc).replace(tzinfo=None)
    storm = CatalogStorm(depths, 0, 0, 1., date, 0, 0, float(depths[:, 0, 0].sum()), 1.)
    catalog = StormCatalog(grid, [storm], 1., 24., 24.)
    path = tmp_path/'original.cat'
    header = write_catalog_blob(catalog, path, provenance=BlobProvenance(selection='Original AORC fixed window; conditional arithmetic'),
                                data_valid=np.ones((4, 5), dtype=bool))
    loaded, _, valid = load_blob(path)
    assert loaded.content_fingerprint == catalog.content_fingerprint
    assert np.all(valid)
    streamed = list(BlobStream(path).blocks())
    np.testing.assert_array_equal(streamed[0][1], depths)
    # Independent payload read: struct, without the package blob reader.
    with path.open('rb') as handle:
        handle.seek(header.payload_offset + header.storms[0].block_offset)
        values = struct.unpack('<'+'f'*depths.size, handle.read(depths.nbytes))
    np.testing.assert_array_equal(np.asarray(values).reshape(depths.shape), depths)
    assert truncate_to_top(loaded, 1).content_fingerprint == loaded.content_fingerprint
    basin = CellWeightMask(grid, [0], [1.], 1.)
    domain = CellWeightMask(grid, np.arange(20), np.ones(20), 20.)
    region = valid_placements(basin, domain)
    kernels = ResponseKernels(loaded, basin, region).prepare()
    expected = np.array([sum(float(depths[t,r,c]) for t in range(24)) for r in range(4) for c in range(5)])
    table = TranspositionDepthTable.create(kernels)
    np.testing.assert_allclose(table.depths, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(table.nominal_probabilities, np.full(20, .05), rtol=0, atol=1e-15)
    uniform = UniformTranspositionDesign()
    uniform.prepare(loaded, kernels)
    assert [uniform.sample_placement(0,0,(k+.5)/20) for k in range(20)] == list(range(20))
    if day_index == 0:
        design = EnumeratedDepthDesign(2, .1, .1)
        with pytest.raises(ValueError, match='tail-mass cuts collided'):
            design.prepare(loaded, kernels)
    # The unmodified small observed support cannot resolve two strata. Exercise the
    # documented refusal and use a one-stratum design explicitly, never add jitter.
    design = EnumeratedDepthDesign(1)
    design.prepare(loaded, kernels)
    cache = tmp_path/'original.prepared.npz'
    save_prepared(kernels, cache, design=design)
    restored = load_prepared_bundle(cache, loaded, basin, region)
    np.testing.assert_array_equal(TranspositionDepthTable.create(restored.kernels).depths, table.depths)
    assert restored.design.stratification.fingerprint == design.stratification.fingerprint


@pytest.mark.parametrize('day_index', [0, 1, 2])
def test_original_aorc_netcdf_h5netcdf_readback(tmp_path, day_index):
    h5netcdf = pytest.importorskip('h5netcdf')
    from stochastics.exports.rainyday import DailyRainfall, write_rainyday_day
    depths, (lat, lon, seconds), _ = original_window(day_index)
    date = datetime.fromtimestamp(seconds[0], timezone.utc).strftime('%Y-%m-%d')
    day = DailyRainfall(date, lat, lon, depths)
    path = write_rainyday_day(tmp_path/f'AORC.{date.replace("-", "")}.nc', day)
    with h5netcdf.File(path, 'r') as dataset:
        np.testing.assert_array_equal(dataset.variables['rainrate'][:], depths)
        np.testing.assert_array_equal(dataset.variables['latitude'][:], lat)
        np.testing.assert_array_equal(dataset.variables['longitude'][:], lon)
        assert dataset.variables['rainrate'].attrs['units'] == 'mm h-1'
        assert dataset.variables['time'].attrs['calendar'] == 'proleptic_gregorian'
        # Read metadata explicitly; assert actual epoch convention below with raw minutes.
        assert dataset.variables['time'].attrs['units'] == 'minutes since 1970-01-01 00:00:00'
        np.testing.assert_array_equal(dataset.variables['time'][:], seconds/60)
