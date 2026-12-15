"""The rainfall products, pinned by digest.

The digests were recorded when every rainfall product of the cross-check worlds was saved twice, from these
functions and from the reference-backed implementation, and the bundles compared byte for byte, the workflow
example's whole product included. The same products of the same worlds are saved here and each bundle's digest is compared with ``fixtures/product_pins.json``, recorded on a
tree where the byte comparisons passed (``tests/pins.py`` has the platform rule). The digest covers the bundle's
entries, their names and decompressed bytes in archive order, not the zip's compressed bytes: those depend on the
zlib build (CPython 3.14 on Windows ships zlib-ng, 3.11 to 3.13 classic zlib).
"""

from __future__ import annotations

import hashlib
import importlib.util
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pins import pin_file

from stochastics.gridded.catalog_exposure import analyze_catalog_exposure
from stochastics.uncertainty import exact_curve, uq
from stochastics.uncertainty.products import save_rainfall_product
from uncertainty.worlds import WORLD_NAMES, pure_world, rate_policy, threshold_grid

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sst_rainfall_uq_workflow.py"

pins = pin_file(Path(__file__).resolve().parent / "fixtures" / "product_pins.json")


def _bundle_digest(tmp_path: Path, label: str, product: Any) -> str:
    """Save one product as a bundle and return the SHA-256 of its entries (names and decompressed bytes)."""
    product = product if isinstance(product, dict) else {"value": product}
    path = tmp_path / f"{label}.zip"
    save_rainfall_product(product, path)
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            digest.update(info.filename.encode("utf-8") + b"\0")
            digest.update(archive.read(info))
            digest.update(b"\0")
    return digest.hexdigest()


def _products(name: str) -> list[tuple[str, Any]]:
    """Every rainfall product of one world, labelled as the cross-checks labelled them."""
    world = pure_world(name)
    grid = threshold_grid(world)
    aeps = [0.9, 0.5, 0.2, 0.1, 0.01, 0.0]
    curve = world.curve
    products: list[tuple[str, Any]] = [
        ("curve", exact_curve.evaluate_rainfall_curve(curve, grid, convention="inclusive")),
        ("quantiles", exact_curve.rainfall_quantiles(curve, aeps)),
        ("storms", exact_curve.rainfall_contributions(curve, grid)),
        ("years", exact_curve.rainfall_contributions(curve, grid, by="year")),
        ("support", list(exact_curve.iter_rainfall_support(curve, chunk_size=3))),
    ]
    policy = rate_policy(world)
    bootstrap = uq.prepare_rainfall_bootstrap(curve, rate_policy=policy)
    replicate = uq.resample_rainfall_bootstrap(bootstrap, np.array(bootstrap.years[::-1], dtype=np.int64))
    products += [("bootstrap", uq.run_rainfall_bootstrap(bootstrap, grid, n_bootstrap=20, seed=9)),
                 ("replicate", uq.evaluate_rainfall_replicate(replicate, grid)),
                 ("replicate-quantiles", uq.rainfall_replicate_quantiles(replicate, aeps))]
    jackknife = uq.prepare_rainfall_jackknife(curve, rate_policy=policy, experimental=True)
    deletion = uq.delete_rainfall_years(jackknife, start_index=1, delete_count=3)
    products += [("jackknife", uq.run_rainfall_jackknife(jackknife, aeps[:-1])),
                 ("influence", uq.rainfall_year_influence(jackknife, aeps)),
                 ("deletion", uq.evaluate_rainfall_deletion(deletion, grid)),
                 ("deletion-quantiles", uq.rainfall_deletion_quantiles(deletion, aeps))]
    options = dict(independent_stationary_complete_years=True, positive_finite_year_variance=True,
                   fixed_rate_factor=True, evidence="cross-check", missingness_ignorable=True,
                   year_boundary_independence=True)
    assumptions = uq.make_rainfall_root_assumptions(**options, smooth_interior_slope_magnitude=0.5,
                                                    smooth_interior_evidence="declared")
    for sampling in ("with_replacement", "without_replacement"):
        sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy=policy, sampling=sampling, experimental=True)
        m = max(1, sampler.observation_year_count // 2)
        draws = uq.run_rainfall_smaller_sample(sampler, grid, sample_year_count=m, n_replicates=12, seed=5)
        small = uq.resample_rainfall_smaller_sample(sampler, draws["sampled_years"][0])
        products += [(f"draws-{sampling}", draws),
                     (f"small-{sampling}", uq.evaluate_rainfall_smaller_sample(small, grid)),
                     (f"small-quantiles-{sampling}", uq.rainfall_smaller_sample_quantiles(small, aeps)),
                     (f"selection-{sampling}", uq.select_rainfall_sample_size(
                         sampler, statistic="intensity", ordinate=grid[1], assumptions=assumptions, n_replicates=8))]
        for statistic, ordinate in (("intensity", grid[1]), ("annual_aep", 0.0), ("depth", 0.2), ("log_depth", 0.5)):
            products.append((f"roots-{sampling}-{statistic}",
                             uq.rainfall_normalized_roots(draws, statistic=statistic, ordinate=ordinate,
                                                          assumptions=assumptions)))
    products.append(("candidates", uq.rainfall_sample_size_candidates(12, rule="geometric")))
    parent_options = dict(complete_above_threshold_observation=True, independent_stationary_years=True,
                          poisson_gpd_observation_law=True, evidence="cross-check", missingness_ignorable=True,
                          support_justification="the gap is a declared archive outage")
    parent = uq.prepare_rainfall_fitted_parent(
        world.catalog, curve.history, world.magnitudes, threshold=world.threshold, source_identity=world.source,
        magnitude_definition="source depth", depth_units="mm", hit_probability=1.0,
        assumptions=uq.make_rainfall_parent_assumptions(**parent_options), experimental=True)
    draw_years = np.array(parent.copy_years()[::-1], dtype=np.int64)
    products += [("observations", uq.rainfall_fitted_parent_observations(parent)),
                 ("source-fit", uq.evaluate_rainfall_parent_refit(parent.source_fit, [-1.0, *grid], aeps=aeps)),
                 ("refit", uq.evaluate_rainfall_parent_refit(uq.resample_rainfall_fitted_parent(parent, draw_years),
                                                             grid))]
    for method in ("coupled_year", "parametric"):
        products.append((f"parent-{method}", uq.run_rainfall_fitted_parent(parent, grid, aeps=aeps[:-1],
                                                                           method=method, n_replicates=16)))
    if world.hours is not None and world.catalog.arrival_rate_source == "record_count" and parent.source_fit.is_available:
        products.append(("binding", uq.bind_rainfall_parent_patterns(
            parent.source_fit, curve.depth_table, critical_duration_hours=world.hours, depth_units="mm",
            basin_magnitude_evidence="fixed basin", band_probability_ends=[0.5, 1.0])))
    depths = np.array([[0.0, 2.0, 6.0, 9.0], [0.0, 1.0, 7.0, 8.0], [0.0, 1.0, 3.0, 5.0]])
    for count in (None, 4.0):
        kwargs = {} if count is None else {"effective_event_count": count}
        products.append((f"exposure-{count}", analyze_catalog_exposure(
            depths, arrival_rate=3.0, return_periods=[2.0, 10.0], source_fingerprint="hand catalog", **kwargs)))
    return products


@pytest.mark.parametrize("name", WORLD_NAMES)
def test_rainfall_products(pins: Any, tmp_path: Path, name: str) -> None:
    pins.check(f"world/{name}", {label: _bundle_digest(tmp_path, label, product) for label, product in _products(name)})


@pytest.mark.skipif(not EXAMPLE.is_file(), reason="the workflow example is not in this tree (an installed library without the repository)")
def test_the_workflow_example_product(pins: Any, tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("sst_rainfall_uq_workflow_pins", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pins.check("workflow", _bundle_digest(tmp_path, "workflow", module.build_synthetic_product(n_replicates=32)))
