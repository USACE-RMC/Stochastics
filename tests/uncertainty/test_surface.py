"""The uncertainty surface imports without starting .NET, and no public name reports an equivalent record length.

``stochastics.uncertainty`` (every module) and ``stochastics.catalog.observation`` import and run with
the predecessor package blocked. No public name of the package (module exports, class members, parameters) and no
product key the uncertainty functions return names an equivalent record length: the effective event count of
the Beta intervals is an explicit input, and the only record-length names are the Atlas 14 width solver and the
frequency curve's record-length input in ``stochastics.frequency`` (and the catalog's declared ``record_years``), and the
SST pre-process's measure (``stochastics.uncertainty.erl`` and its study step), the one scoped exception.
"""

from __future__ import annotations

import importlib
import inspect
import re
import subprocess
import sys
import textwrap

import numpy as np
from test_docstrings import PUBLIC_MODULES

UNCERTAINTY_MODULES = ("stochastics.uncertainty", "stochastics.uncertainty.beta_intervals",
                       "stochastics.uncertainty.bootstrap", "stochastics.uncertainty.erl", "stochastics.uncertainty.exact_curve",
                       "stochastics.uncertainty.fitted_parent", "stochastics.uncertainty.jackknife",
                       "stochastics.uncertainty.laws", "stochastics.uncertainty.batched", "stochastics.uncertainty.parent_band",
                       "stochastics.uncertainty.products", "stochastics.uncertainty.smaller_sample",
                       "stochastics.uncertainty.uq")

RECORD_LENGTH_SOLVER = ("stochastics.frequency",)
"""The Atlas 14 width solver and the frequency curve's record-length input live here (not a catalog ERL)."""

RECORD_LENGTH_INPUTS = frozenset({("stochastics.postprocess.uncertainty.beta", "erl_years"),
                                  ("stochastics.postprocess.uncertainty.beta", "erl_provenance"),
                                  ("stochastics.postprocess.uncertainty.beta", "beta_limits_at_erl"),
                                  ("stochastics.postprocess.uncertainty.rate", "erl_years"),
                                  ("stochastics.postprocess.uncertainty.rate", "erl_provenance"),
                                  ("stochastics.recipe.options", "erl"),
                                  ("stochastics.recipe.options", "erl_value"),
                                  ("stochastics.recipe.options", "erl_value_policy"),
                                  ("stochastics.recipe.options", "response_erl_factor")})
"""The Beta limits at an equivalent record length, their required input and its provenance: an input the caller
supplies and the results record as given, never an estimate (the post-processor's Beta-at-ERL-input product and its
storm-rate twin), the recipe's choice of which computed record length an interval reads and the routed curve's stated factor
on it, and a
study's ``uncertainty.erl`` setting (a stated number of years, or ``computed`` by the consumer that routes the study; the
settings of a consumer's estimator are refused by ``RainfallSampling``)."""

STUDY_RECORD_LENGTH_MEASURE = frozenset({("stochastics.study.sst", "erl"),
                                         ("stochastics.study.sst_study", "ERL_MOVED_KEYS"),
                                         ("stochastics.study.sst_study", "ErlMeasureSettings"),
                                         ("stochastics.study.sst_study", "erl_measure"),
                                         ("stochastics.study.report.nonparametric_sst", "erl"),
                                         ("stochastics.uncertainty", "erl")})
"""The one scoped exception: the SST pre-process's effective-record-length measure, its arithmetic
(``stochastics.uncertainty.erl``, also named as a submodule in ``stochastics.uncertainty.__all__``) and its study step
(``stochastics.study.sst_steps.erl``), the study-file block that
sets its seed and draws, and the page's data field that shows the step's ``erl.csv`` (``report.nonparametric_sst.Rain.erl``).
No other uncertainty function estimates or returns a record length."""


def _forbidden(name: str) -> bool:
    """Return whether a name speaks of an equivalent record length (a token ``erl`` or record-length words)."""
    tokens = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower().split("_")
    compact = name.lower().replace("_", "")
    return ("erl" in tokens or "recordlength" in compact or "equivalentrecord" in compact
            or "equivalentyears" in compact)


def test_every_module_imports_and_runs() -> None:
    code = textwrap.dedent("""
        import importlib
        import pkgutil
        from datetime import datetime
        import numpy as np
        import stochastics.uncertainty as package
        names = sorted("stochastics.uncertainty." + info.name for info in pkgutil.iter_modules(package.__path__))
        for name in names:
            importlib.import_module(name)
        from stochastics.catalog.catalog import StormCatalog
        from stochastics.catalog.observation import CatalogObservationHistory, CatalogObservationYear
        from stochastics.catalog.storm import CatalogStorm
        from stochastics.geometry import CellWeightMask, Grid, valid_placements
        from stochastics.transposition.kernels import ResponseKernels
        from stochastics.uncertainty import exact_curve, uq
        grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
        storms = [CatalogStorm(np.array([[[d, 2 * d]]], dtype=np.float32), 0, 0, 1.0, datetime(2000 + i, 3, 1),
                               0, 1, 2 * d, 4.0) for i, d in enumerate((1.0, 3.0, 2.0, 5.0))]
        catalog = StormCatalog(grid, storms, 4.0, 1.0, 1.0)
        basin = CellWeightMask(grid, [0], [1.0], 1.0)
        domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
        kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()
        history = CatalogObservationHistory(catalog, [CatalogObservationYear(y, "complete", "a", "m", "v")
                                                      for y in range(2000, 2004)])
        curve = exact_curve.prepare_exact_rainfall_curve(kernels, depth_units="mm", history=history)
        boot = uq.run_rainfall_bootstrap(uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count"),
                                         [0.0, 2.0], n_bootstrap=4, seed=3)
        jack = uq.run_rainfall_jackknife(uq.prepare_rainfall_jackknife(curve, rate_policy="record_count", experimental=True),
                                         [0.5, 0.1], delete_count=3)
        assert boot["sampled_years"].shape == (4, 4) and jack["status"].shape == (2,)
        print("\\n".join(names))
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert tuple(result.stdout.split()) == tuple(sorted(UNCERTAINTY_MODULES[1:]))


def _public_names(module_name: str) -> list[tuple[str, str]]:
    """Return ``(export, name)`` pairs: every export, its public members and every parameter name."""
    module = importlib.import_module(module_name)
    pairs = []
    for export in getattr(module, "__all__", []):
        obj = getattr(module, export, None)
        names = [export]
        callables = [obj] if callable(obj) else []
        if inspect.isclass(obj):
            members = {k: v for k, v in vars(obj).items() if not k.startswith("_")}
            names += list(members)
            callables += [v for v in members.values() if callable(v)]
        for function in callables:
            try:
                names += list(inspect.signature(function).parameters)
            except (TypeError, ValueError):
                pass
        pairs += [(export, name) for name in names]
    return pairs


def test_no_equivalent_record_length_on_the_public_surface() -> None:
    offenders = []
    for module_name in PUBLIC_MODULES:
        if module_name.startswith(RECORD_LENGTH_SOLVER):
            continue
        try:
            pairs = _public_names(module_name)
        except ImportError:
            continue  # an optional extra; the module is checked where it is installed
        offenders += [(module_name, export, name) for export, name in pairs
                      if _forbidden(name) and (module_name, name) not in RECORD_LENGTH_INPUTS | STUDY_RECORD_LENGTH_MEASURE]
    assert not offenders, offenders
    assert _forbidden("equivalent_record_length") and _forbidden("ERL") and _forbidden("catalog_erl")
    assert not _forbidden("overlapping_storm_windows_justified") and not _forbidden("effective_event_count")


def _keys(value: object) -> set[str]:
    """Return every dictionary key of a nested product."""
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(key)
            if key != "native":
                keys |= _keys(item)
    elif isinstance(value, list | tuple):
        for item in value:
            keys |= _keys(item)
    return keys


def test_no_equivalent_record_length_in_the_products() -> None:
    from uncertainty_world import complete_year_world

    from stochastics.gridded.catalog_exposure import analyze_catalog_exposure
    from stochastics.uncertainty import exact_curve, uq
    world = complete_year_world()
    curve = world.curve
    depths, aeps = [0.0, 4.5, 9.0], [0.5, 0.1, 0.01]
    products = [exact_curve.evaluate_rainfall_curve(curve, depths), exact_curve.rainfall_quantiles(curve, aeps),
                exact_curve.rainfall_contributions(curve, depths, by="year")]
    bootstrap = uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count")
    products += [uq.run_rainfall_bootstrap(bootstrap, depths, n_bootstrap=8),
                 uq.evaluate_rainfall_replicate(uq.resample_rainfall_bootstrap(bootstrap, bootstrap.years), depths)]
    jackknife = uq.prepare_rainfall_jackknife(curve, rate_policy="record_count", experimental=True)
    products += [uq.run_rainfall_jackknife(jackknife, aeps), uq.rainfall_year_influence(jackknife, aeps)]
    sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling="with_replacement", experimental=True)
    assumptions = uq.make_rainfall_root_assumptions(independent_stationary_complete_years=True,
                                                    positive_finite_year_variance=True, fixed_rate_factor=True,
                                                    evidence="test", missingness_ignorable=True)
    draws = uq.run_rainfall_smaller_sample(sampler, depths, sample_year_count=6, n_replicates=8)
    products += [draws, uq.rainfall_normalized_roots(draws, statistic="intensity", ordinate=4.5,
                                                     assumptions=assumptions),
                 uq.select_rainfall_sample_size(sampler, statistic="intensity", ordinate=4.5, assumptions=assumptions,
                                                n_replicates=8)]
    parent_assumptions = uq.make_rainfall_parent_assumptions(
        complete_above_threshold_observation=True, independent_stationary_years=True,
        poisson_gpd_observation_law=True, evidence="test", missingness_ignorable=True, support_justification="gap")
    parent = uq.prepare_rainfall_fitted_parent(world.catalog, world.history, world.magnitudes,
                                               threshold=world.threshold, source_identity=world.source_identity,
                                               magnitude_definition="m", depth_units="mm", hit_probability=1.0,
                                               assumptions=parent_assumptions, experimental=True)
    products += [uq.rainfall_fitted_parent_observations(parent),
                 uq.run_rainfall_fitted_parent(parent, depths, aeps=aeps, n_replicates=8)]
    products.append(analyze_catalog_exposure(np.array([[0.0, 2.0, 6.0], [1.0, 3.0, 8.0]]), arrival_rate=2.0,
                                             return_periods=[2.0, 5.0], source_fingerprint="hand",
                                             effective_event_count=10.0))
    offenders = sorted({key for product in products for key in _keys(product) if _forbidden(key)})
    assert not offenders, offenders
