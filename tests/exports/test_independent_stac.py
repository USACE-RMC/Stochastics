"""Parse generated STAC with PySTAC; format conformance is not forcing acceptance."""
import pytest

from exports.test_stac import _documents


def test_generated_catalog_collection_and_items_read_by_pystac():
    pystac = pytest.importorskip('pystac')
    documents = _documents()
    parsed = []
    for path, document in documents.items():
        kind = document.get('type')
        if kind not in ('Catalog', 'Collection', 'Feature'):
            continue
        if kind == 'Feature' and 'stac_version' not in document:
            continue
        result = pystac.read_dict(document)
        assert result.id == document['id']
        assert result.STAC_OBJECT_TYPE == kind
        if isinstance(result, pystac.Item):
            assert result.geometry == document['geometry']
            assert result.bbox == document['bbox']
            assert result.datetime is not None
            assert {k: v.href for k,v in result.assets.items()} == {
                k: v['href'] for k,v in document.get('assets', {}).items()}
        parsed.append(path)
    assert len(parsed) == 8
