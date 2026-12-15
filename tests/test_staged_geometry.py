"""The Trinity example's staged geometry keeps the bytes its staging manifest pins.

``examples/trinity_above_dallas/gis`` copies the dissolved watershed boundary, the transposition domain and the
Grapevine boundary byte for byte from the reference HEC-HMS tree, with the manifest ``stage_geometry.py`` and
``stage_grapevine_boundary.py`` wrote there; the manifest's ``outputs`` record each file's SHA-256 (the
``.gitattributes`` entry keeps line endings untouched). The Docker image does not copy ``examples``, so the test
skips there.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

GIS = Path(__file__).resolve().parents[1] / "examples" / "trinity_above_dallas" / "gis"
STAGED = ("watershed-boundary.geojson", "transposition-domain.geojson", "grapevine-boundary.geojson")


@pytest.mark.skipif(not GIS.is_dir(), reason="the examples are not in this tree (an installed library without the repository)")
def test_the_staged_files_match_their_manifest_digests() -> None:
    outputs = json.loads((GIS / "MANIFEST.json").read_text(encoding="utf-8"))["outputs"]
    for name in STAGED:
        assert hashlib.sha256((GIS / name).read_bytes()).hexdigest() == outputs[name], name
