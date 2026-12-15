"""Portable rainfall products retain diagnostics and never execute serialized objects."""
import json
import zipfile

import numpy as np
import pytest

from stochastics.uncertainty import products as rainfall_products


def test_reload_preserves_failures_provenance_and_read_only_arrays(tmp_path):
    product = {"root": np.array([1., np.nan, -2.]),
               "replicate_status": np.array(["finite", "zero-log-depth", "finite"]),
               "interval": np.array([np.nan, np.nan]), "native": object(),
               "metadata": {"qualification_status": "unavailable", "fingerprint": "source-bound",
                            "n": 47, "m": 14, "rate": float("nan")},
               "candidates": [{"native": object(), "status": "unsupported-atom"}]}
    path = tmp_path / "rainfall.zip"
    receipt = rainfall_products.save_rainfall_product(product, path)
    loaded = rainfall_products.load_rainfall_product(path, expected_sha256=receipt["sha256"])
    np.testing.assert_equal(loaded["root"], product["root"])
    np.testing.assert_equal(loaded["replicate_status"], product["replicate_status"])
    assert not loaded["root"].flags.writeable
    assert loaded["metadata"]["fingerprint"] == "source-bound"
    assert np.isnan(loaded["metadata"]["rate"])
    assert loaded["candidates"] == [{"status": "unsupported-atom"}]
    assert "native" not in loaded
    assert receipt["omitted_native_handles"] == ["$.native", "$.candidates[0].native"]
    second = rainfall_products.save_rainfall_product(product, tmp_path / "identical.zip")
    assert second["sha256"] == receipt["sha256"]


def test_corrupt_array_is_rejected_even_with_valid_zip_crc(tmp_path):
    original = tmp_path / "original.zip"
    rainfall_products.save_rainfall_product({"array": np.arange(3)}, original)
    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(changed, "w") as target:
        for name in source.namelist():
            payload = source.read(name)
            if name.endswith(".npy"):
                payload = payload[:-1] + bytes([payload[-1] ^ 1])
            target.writestr(name, payload)
    with pytest.raises(ValueError, match="digest"):
        rainfall_products.load_rainfall_product(changed)


def test_no_overwrite_or_pickle_or_unknown_object(tmp_path):
    path = tmp_path / "kept.zip"
    first = rainfall_products.save_rainfall_product({"a": np.arange(2)}, path)
    with pytest.raises(FileExistsError):
        rainfall_products.save_rainfall_product({"a": np.arange(9)}, path)
    assert rainfall_products.load_rainfall_product(path, expected_sha256=first["sha256"])["a"].size == 2
    with pytest.raises(ValueError, match="object"):
        rainfall_products.save_rainfall_product({"a": np.array([object()], dtype=object)}, tmp_path / "object.zip")
    with pytest.raises(TypeError, match="unsupported"):
        rainfall_products.save_rainfall_product({"unexpected": object()}, tmp_path / "unknown.zip")
    assert not (tmp_path / "object.zip").exists()
    assert not (tmp_path / "unknown.zip").exists()


def test_manifest_payload_corruption_and_external_digest_are_rejected(tmp_path):
    path = tmp_path / "product.zip"
    rainfall_products.save_rainfall_product({"metadata": {"qualified": False}}, path)
    with pytest.raises(ValueError, match="digest"):
        rainfall_products.load_rainfall_product(path, expected_sha256="0" * 64)
    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(path) as source:
        manifest = json.loads(source.read("manifest.json"))
    manifest["payload"]["items"][0][1]["items"][0][1] = True
    with zipfile.ZipFile(changed, "w") as target:
        target.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="digest"):
        rainfall_products.load_rainfall_product(changed)
