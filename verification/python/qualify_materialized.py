"""Installed-artifact smoke, exact arithmetic and bounded dense-memory measurement.

Run with the installed interpreter from outside the checkout. The receipt is
printed as JSON; this synthetic contract/performance case is not scientific data.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

import stochastics
from stochastics.apply.materialized import rainfall_event
from stochastics.contracts.materialized import MaterializedForcing, bind_forcing
from stochastics.exports.materialized import read_netcdf, stac_item, write_netcdf
from stochastics.frequency.curve import FrequencyCurve
from pynumerics import numerics_identity
from pynumerics.distributions import Uniform
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.sampling.stratify import MagnitudeStratification


def run():
    """Qualify a literal event and an 8 MiB geographic payload in a new directory."""
    grid = GridDeclaration(1., 4, 2.)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"],
        "area": [10.], "area_fraction": [1.], "geometry": [None], "crs": [None], "declared_order": [0]})
    # The period-ending frame: index 0 is the start instant and holds no depth.
    patterns = PreparedStormPatterns(grid, units, [[[0., 1., 1., 0.]]], pattern_keys=["pulse"],
                                     weights=[1.], eligible_months=[[True] * 12])
    recipe = generate_rainfall_frequency(curve=FrequencyCurve.from_distribution(
        Uniform(10., 20.), "PrecipitationDepth", "USCustomary", 2.),
        magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"), grid=grid,
        patterns=patterns.summary, units=units, events_per_bin=2, master_seed=12345,
        seasonality=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    forcing = rainfall_event(recipe, 0, patterns, timezone="UTC")
    np.testing.assert_array_equal(forcing.values, [[0., 6.5, 6.5, 0.]])
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        archive = forcing.write(directory / "forcing.npz")
        netcdf = write_netcdf(forcing, directory / "forcing.nc")
        assert read_netcdf(netcdf, recipe=recipe).fingerprint == forcing.fingerprint
        assert MaterializedForcing.read(archive, recipe=recipe).fingerprint == forcing.fingerprint
        import h5netcdf
        import pystac
        with h5netcdf.File(netcdf) as file:
            np.testing.assert_array_equal(file.variables["precipitation"][:], [[0., 6.5, 6.5, 0.]])
        assert pystac.Item.from_dict(stac_item(forcing, archive, netcdf_path=netcdf)).id == forcing.fingerprint
        artifact_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (archive, netcdf)}
        timings = []
        for _ in range(20):
            start = time.perf_counter()
            rainfall_event(recipe, 0, patterns)
            timings.append(time.perf_counter() - start)
        # Original holder allocation excluded; measure artifact copy/hash/write/read.
        dense = np.arange(1024 * 1024, dtype=np.float64).reshape(4, 512, 512)
        tracemalloc.start()
        started = time.perf_counter()
        big = bind_forcing(recipe, 0, dense, forcing.time_bounds, variable="precipitation", units="in",
            unit_ids=["upper"], source_fingerprints={"prepared_summary": patterns.summary.content_sha256},
            coordinates={"latitude": np.linspace(30, 40, 512).tolist(),
                         "longitude": np.linspace(-110, -100, 512).tolist()}, crs="EPSG:4326",
            provenance={"purpose": "synthetic memory qualification"})
        big.write(directory / "dense.npz")
        assert MaterializedForcing.read(directory / "dense.npz").fingerprint == big.fingerprint
        seconds = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak < 128 * 1024 * 1024, peak
    native = numerics_identity()
    return {"platform": platform.platform(), "python": platform.python_version(),
            "package_file": stochastics.__file__, "numerics": {"version": native.version, "sha256": native.sha256},
            "dependencies": {name: importlib.metadata.version(name) for name in
                ("hydrostochastics", "pynumerics", "numpy", "netCDF4", "h5netcdf", "h5py", "pystac")},
            "semantic_identity": forcing.fingerprint, "artifact_hashes": artifact_hashes,
            "warm_event_median_seconds": float(np.median(timings)), "warm_event_count": 20,
            "dense_payload_bytes": dense.nbytes, "dense_pipeline_seconds": seconds,
            "tracemalloc_peak_bytes": peak, "peak_budget_bytes": 128 * 1024 * 1024,
            "limits": "Synthetic payload. Python tracked allocation, not process RSS. Shared HDF5 backend. No scientific or HEC consumer claim."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = run()
    payload = json.dumps(receipt, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
