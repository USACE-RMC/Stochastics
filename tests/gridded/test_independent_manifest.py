"""Independent Parquet consumer checks for event identity and rainfall values."""
import hashlib
import struct

import numpy as np
import pytest

from gridded.test_manifest import _columns, _metadata
from catalog.test_original_aorc_workflow import original_window
from stochastics._salts import EVENT_ID_CONTEXT
from stochastics.gridded.manifest import manifest_table, write_event_manifest


def test_event_manifest_read_by_duckdb_with_original_rainfall(tmp_path):
    duckdb = pytest.importorskip('duckdb')
    columns = _columns()
    for day in range(3):
        depths, _, _ = original_window(day)
        columns['basin_average_depth'][day] = sum(float(x) for x in depths[:,0,0])
    metadata = _metadata()
    metadata['depth_unit'] = 'mm'
    parquet, _ = write_event_manifest(tmp_path/'events', manifest_table(columns), metadata=metadata)
    with duckdb.connect() as connection:
        rows = connection.execute('SELECT event_id, storm_index, placement_index, multiplier, weight, basin_average_depth '
                                  'FROM read_parquet(?) ORDER BY storm_index', [str(parquet)]).fetchall()
    assert len(rows) == 3
    for i, row in enumerate(rows):
        parts = []
        for text in (EVENT_ID_CONTEXT, columns['catalog_fingerprint'][i]):
            encoded = text.encode()
            parts.append(struct.pack('<i',len(encoded)) + encoded)
        expected = hashlib.sha256(b''.join(parts)+struct.pack('<iid',i,(i+1)*100,1.)).hexdigest()
        assert row[:5] == (expected, i, (i+1)*100, 1., 1/3)
        assert row[5] == columns['basin_average_depth'][i]
    assert np.max(columns['basin_average_depth']) > 0
