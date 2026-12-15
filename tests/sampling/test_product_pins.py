"""The SST product directories, pinned by digest.

The digests pin every product directory written under a frozen clock (``numpy.savez`` stamps every archive member
1980-01-01 in any case). The same cases (the product tests' one-storm
fixture and the kernels-fixture catalogs, the same configurations and uniforms) are written here and every file's digest is compared with ``fixtures/product_pins.json``, recorded on
Windows (``tests/pins.py`` has the platform rule).
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from kernel_cases import NAMES, Case
from pins import directory_digests, pin_file
from pynumerics import distributions as dist

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.geometry import CellWeightMask, valid_placements
from stochastics.sampling import events
from stochastics.sampling import parent_strata as strata
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels

FROZEN_CLOCK = 1_760_000_000.0
"""The writing time of every product directory (the archive members' timestamps)."""

pins = pin_file(Path(__file__).resolve().parent / "fixtures" / "product_pins.json")


def _small_fixture() -> ResponseKernels:
    """The product tests' one-storm fixture."""
    grid = make_grid(0, 0, 1, 1, rows=1, columns=3, crs_token="TEST")
    storm = make_storm(np.array([[[0, 2, 8]], [[0, 2, 8]]], dtype=np.float32), 0, 0, 1, datetime(2000, 1, 1), 0, 0,
                       16, 10)
    catalog = make_catalog(grid, [storm], 10, 2, 1, arrival_rate=2, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    return ResponseKernels(catalog, basin, valid_placements(basin, domain), [basin]).prepare()


def _product_cases() -> list[tuple[str, ResponseKernels, float | None, dict[str, Any]]]:
    """(label, kernels, duration, sampler keywords) of the product cases."""
    kernels = _small_fixture()
    cases = [("small-pot", kernels, 2.0,
              {"band_probability_ends": [.2, .8, 1], "proposal_probabilities": [.4, .6, 0],
               "parent": ("pot-gpd", {"threshold": 10, "scale": 2, "shape": 0, "arrival_rate": 2})}),
             ("small-plain", kernels, None, {"band_probability_ends": [.5, 1]})]
    for name in NAMES:
        case = Case(name)
        pure_kernels = case.kernels.prepare()
        hours = max(float(h) for h in case.case["critical_durations"] if h is not None)
        table = TranspositionDepthTable.create(pure_kernels, hours)
        positive = np.sort(table.depths[table.depths > 0])
        median = float(positive[positive.size // 2])
        rate = case.catalog.operative_arrival_rate
        multiplicities = [j % 3 for j in range(len(case.catalog.storms))]
        multiplicities[0] = max(multiplicities[0], 1)
        cases.append((f"{name}-gev", pure_kernels, hours,
                      {"band_probability_ends": [0.2, 0.5, 1.0], "storm_multiplicities": multiplicities,
                       "parent": ("annual-gev", {"location": median, "scale": median / 3, "shape": -0.1})}))
        cases.append((f"{name}-gpd", pure_kernels, hours,
                      {"band_probability_ends": [0.1, 0.6, 1.0], "minimum_pattern_depth": float(positive[0]),
                       "parent": ("pot-gpd", {"threshold": 0.5 * median, "scale": 0.3 * median, "shape": 0.1,
                                              "arrival_rate": rate})}))
    return cases


def _sampler(kernels: ResponseKernels, hours: float | None, keywords: dict[str, Any]) -> events.SstEventSampler:
    """Build one product case's sampler."""
    keywords = dict(keywords)
    parent = keywords.pop("parent", None)
    definition = None if parent is None else events.make_parent(parent[0], critical_duration_hours=hours,
                                                                depth_units="mm", **parent[1])
    # The pinned products were written from the exact pair table.
    return events.create_event_sampler(kernels, depth_units="mm", critical_duration_hours=hours, parent=definition,
                                       depth_method="exact", **keywords, pattern_pairing="rank-band")


def test_event_preparation_and_annual_products(pins: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "time", lambda: FROZEN_CLOCK)
    scan = SimpleNamespace(
        fingerprint="observed-source",
        plan=SimpleNamespace(durations_h=[2], first_start="2000-01-01", last_start="2000-01-02"),
        quality=(MappingProxyType({"incomplete_hours": 1}),), input_entries=({"source_sha256": "source-pin"},),
        starts=np.array(["2000-01-01", "2000-01-02"], dtype="datetime64[h]"), years=np.array([2000], dtype=np.int64),
        eligible_years=np.array([False]), basin_maxima_mm=np.array([[12.0]]),
        cell_maxima_mm=np.array([[[13.0, 14.0]]]), depths_mm={2: np.array([12.0, np.nan])})
    uniforms = np.random.default_rng(1021).random((700, 4))
    annual = np.random.default_rng(1022).random((300, 3))
    annual[:, 0] = np.clip(annual[:, 0], 1e-9, None)
    for label, kernels, hours, keywords in _product_cases():
        sampler = _sampler(kernels, hours, keywords)
        root = tmp_path / label
        events.export_preparation(sampler, root / "preparation", pair_chunk_size=7, diagnostics={"ceiling": np.inf},
                                  calibration={"anchors": np.array([1.0, 2.0])}, provenance={"label": label})
        events.export_preparation(sampler, root / "observed", include_pairs=False, observed_scan=scan)
        events.export_events(sampler, events.sample_events(sampler, uniforms), root / "events",
                             provenance={"seed": 1021})
        if sampler.parent is not None:
            for policy in ("zero-event", "scale"):
                try:
                    batch = events.sample_annual_maxima(sampler, annual, below_threshold=policy)
                except ValueError:
                    continue
                events.export_annual_maxima(sampler, batch, root / f"annual-{policy}")
        pins.check(f"products/{label}", directory_digests(root))


@pytest.mark.parametrize("exponent", [0.0, 1.0])
def test_parent_event_products(pins: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exponent: float) -> None:
    monkeypatch.setattr(time, "time", lambda: FROZEN_CLOCK)
    uniforms = np.random.default_rng(92241).random((240, 3))
    for label, kernels, hours, keywords in _product_cases():
        if "parent" not in keywords:
            continue
        aligned = {**keywords, "band_probability_ends": [1.0]}
        aligned.pop("proposal_probabilities", None)
        sampler = strata.create_parent_sampler(_sampler(kernels, hours, aligned),
                                               strata.make_stratification(number_of_bins=3),
                                               pattern_depth_exponent=exponent)
        root = tmp_path / label
        for scope in ("iid-event", "annual-maximum", "fixed-quota-event", "fixed-quota-annual"):
            for proposal in (None, [0.4, 0.4, 0.2]):
                if proposal is not None and scope.startswith("fixed-quota"):
                    continue
                batch = strata.sample_parent_events(sampler, uniforms, weight_scope=scope,
                                                    proposal_probabilities=proposal)
                strata.export_parent_events(sampler, batch, root / f"{scope}-{proposal is None}",
                                            provenance={"exponent": exponent})
        pins.check(f"parent-events/{exponent}/{label}", directory_digests(root))


def test_generic_parent_products(pins: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "time", lambda: FROZEN_CLOCK)
    definition = RainfallParentDefinition.annual_distribution(dist.Normal(100, 10), 2, "mm")
    sampler = events.create_event_sampler(_small_fixture(), depth_units="mm", critical_duration_hours=2,
                                          band_probability_ends=[1], parent=definition, depth_method="exact", pattern_pairing="rank-band")
    events.export_events(sampler, events.sample_events(sampler, np.random.default_rng(92302).random((30, 4))),
                         tmp_path / "events")
    composed = strata.create_parent_sampler(sampler, strata.make_stratification(number_of_bins=3))
    strata.export_parent_events(composed, strata.sample_parent_events(composed, np.random.default_rng(92301).random(
        (30, 3))), tmp_path / "parent")
    pins.check("generic-parent", directory_digests(tmp_path))
