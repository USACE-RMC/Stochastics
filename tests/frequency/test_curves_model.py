"""Tests for the Atlas 14 curve wrapper type and its files."""

import pytest

from stochastics.frequency.curves_model import Atlas14Curve
from stochastics.frequency.views import plot_spec, tabular_results

pytest.importorskip("pyarrow")


def test_files_round_trip_bit_identically(blakely_curve, tmp_path):
    """Writing and reading the files reproduces the curve's JSON record and the Atlas 14 record exactly."""
    written = blakely_curve.to_files(tmp_path)
    restored = Atlas14Curve.from_files(tmp_path)
    assert set(written) == {"frequency-curve.json", "atlas14-curve.json", "atlas14.ddf.parquet", "atlas14.ddf.csv",
                            "ddf.json", "cells.geojson", "tabular-results.json", "parameter-sets.csv", "frequency-plot.json"}
    assert restored.cells == blakely_curve.cells
    assert restored.boundary is not None and len(restored.boundary) == len(blakely_curve.boundary)
    assert restored.table.weights == blakely_curve.table.weights
    assert restored.table.weight_fingerprint == blakely_curve.table.weight_fingerprint
    assert (restored.table.mean == blakely_curve.table.mean).all()
    assert restored.curve.to_json() == blakely_curve.curve.to_json()
    assert restored.curve.content_hash() == blakely_curve.curve.content_hash()
    assert restored.record == blakely_curve.record


def test_a_restored_curve_draws_the_same_views(blakely_curve, tmp_path):
    """The stored estimate travels in frequency-curve.json, so a restored curve's views are the original's."""
    blakely_curve.to_files(tmp_path)
    restored = Atlas14Curve.from_files(tmp_path)
    assert tabular_results(restored) == tabular_results(blakely_curve)
    assert plot_spec(restored) == plot_spec(blakely_curve)


def test_a_directory_with_only_an_xml_curve_is_refused_by_name(blakely_curve, tmp_path):
    """A directory holding only frequency-curve.xml, which this package does not read, is refused with a hint."""
    blakely_curve.to_files(tmp_path)
    (tmp_path / "frequency-curve.json").unlink()
    with pytest.raises(FileNotFoundError, match="frequency-curve.json does not exist$"):
        Atlas14Curve.from_files(tmp_path)
    (tmp_path / "frequency-curve.xml").write_text("<FrequencyCurve />\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="an XML form stochastics does not read"):
        Atlas14Curve.from_files(tmp_path)


def test_files_are_byte_deterministic(blakely_curve, tmp_path):
    """Two writes produce identical bytes."""
    a = blakely_curve.to_files(tmp_path / "a")
    b = blakely_curve.to_files(tmp_path / "b")
    for name in a:
        assert a[name].read_bytes() == b[name].read_bytes(), name
