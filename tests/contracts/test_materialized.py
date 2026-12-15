"""Immutable materialized-forcing contract and deterministic adapters."""

import importlib.util

import json
import zipfile

import numpy as np
import pytest

from recipe.test_rainfall_generator import generate, prepared


def test_materialized_contract_is_available():
    assert importlib.util.find_spec("stochastics.contracts.materialized") is not None


def product():
    from stochastics.apply.materialized import rainfall_event

    return rainfall_event(generate(), 0, prepared())


def test_rainfall_adapter_replay_and_immutable_ownership(tmp_path):
    from stochastics.contracts.materialized import MaterializedForcing

    forcing = product()
    np.testing.assert_array_equal(forcing.values, [[0, 6.5, 6.5, 0]])
    assert forcing.metadata["units"] == "in"
    assert forcing.metadata["unit_ids"] == ["upper"]
    assert forcing.metadata["recipe_fingerprint"] == generate().fingerprint
    with pytest.raises(ValueError):
        forcing.values.setflags(write=True)
    changed = forcing.metadata
    changed["units"] = "mm"
    assert forcing.metadata["units"] == "in"
    forcing.write(tmp_path / "forcing.npz")
    restored = MaterializedForcing.read(tmp_path / "forcing.npz", recipe=generate())
    assert restored.fingerprint == forcing.fingerprint
    np.testing.assert_array_equal(restored.values, forcing.values)
    np.testing.assert_array_equal(restored.time_bounds, forcing.time_bounds)


def test_identity_is_writer_independent_and_checks_member_bytes(tmp_path):
    from stochastics.contracts.materialized import MaterializedForcing

    forcing = product()
    path = tmp_path / "forcing.npz"
    forcing.write(path)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    with zipfile.ZipFile(tmp_path / "repacked.npz", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in reversed(list(members.items())):
            archive.writestr(name, value)
    assert MaterializedForcing.read(tmp_path / "repacked.npz").fingerprint == forcing.fingerprint
    members["values.npy"] = members["values.npy"][:-1] + bytes([members["values.npy"][-1] ^ 1])
    with zipfile.ZipFile(tmp_path / "bad.npz", "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="hash|SHA|checksum"):
        MaterializedForcing.read(tmp_path / "bad.npz")


@pytest.mark.parametrize("edit", ["version", "missing", "extra", "duplicate"])
def test_malformed_archives_refused(tmp_path, edit):
    from stochastics.contracts.materialized import MaterializedForcing

    path = tmp_path / "forcing.npz"
    product().write(path)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    if edit == "version":
        document = json.loads(members["manifest.json"])
        document["version"] = "1.1"
        members["manifest.json"] = json.dumps(document).encode()
    if edit == "missing":
        del members["time_bounds.npy"]
    if edit == "extra":
        members["extra.npy"] = b"extra"
    with zipfile.ZipFile(tmp_path / "bad.npz", "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
        if edit == "duplicate":
            with pytest.warns(UserWarning):
                archive.writestr("values.npy", members["values.npy"])
    with pytest.raises(ValueError):
        MaterializedForcing.read(tmp_path / "bad.npz")


def test_binding_refusal_and_memory_budget(tmp_path):
    from stochastics.contracts.materialized import MaterializedForcing
    from stochastics.apply.materialized import rainfall_event

    forcing = product()
    with pytest.raises(ValueError, match="recipe"):
        forcing.validate_recipe(generate(master_seed=999))
    with pytest.raises(ValueError, match="budget"):
        rainfall_event(generate(), 0, prepared(), max_bytes=1)
    path = tmp_path / "forcing.npz"
    forcing.write(path)
    with pytest.raises(ValueError, match="budget"):
        MaterializedForcing.read(path, max_bytes=1)


@pytest.mark.parametrize("which", ["units", "time", "nan", "order"])
def test_invalid_materialized_payloads_refused(which):
    from stochastics.contracts.materialized import MaterializedForcing

    forcing = product()
    metadata, values, bounds = forcing.metadata, forcing.values.copy(), forcing.time_bounds.copy()
    if which == "units":
        metadata["units"] = "bananas"
    elif which == "time":
        bounds[1] = bounds[0]
    elif which == "nan":
        values[0, 0] = np.nan
    else:
        metadata["unit_ids"] = ["unknown"]
    with pytest.raises(ValueError):
        MaterializedForcing(metadata, values, bounds)


def test_unknown_manifest_fields_and_overwrite_are_refused(tmp_path):
    from stochastics.contracts.materialized import MaterializedForcing
    forcing = product()
    metadata = forcing.metadata
    metadata["arrays"] = {"untrusted": "value"}
    with pytest.raises(ValueError, match="fields"):
        MaterializedForcing(metadata, forcing.values, forcing.time_bounds)
    path = tmp_path / "original.npz"
    forcing.write(path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        forcing.write(path)
    assert path.read_bytes() == original
