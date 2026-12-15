"""The ``parametric`` step: the study's parametric SST curve, the pooled-GPD parent's magnitudes on the catalog's patterns.

A study whose recipe sets ``sampling.design parametric`` (with ``parent.kind catalog-pooled-gpd``, the one parent the study
runs it with, ``sst.refused_options``) draws its parametric curves here, after ``normalized_catalog``, from the storms that
step wrote, so the curves are on the study's normalization and QA/QC patch:

1. **Catalog.** The normalized blob (``normalized_catalog.written_path``; a parametric study names one and a normal grid, so
   the storms carry the QA/QC patch), under the seasonal storm law weighted by the study's ``storm_weights_<grid>.csv``, at the rate the ``tables``
   step resolved (``recipe.json``): the catalog a routed recipe of the study composes (``stochastics.recipe.study.study_catalog``).
2. **Kernels** of that catalog on the study's watershed, valid placements and sub-basins (``geometry.npz``,
   ``stochastics.recipe.study.read_bundle_geometry``). The design writes each sub-basin's hyetograph from a partition of the
   watershed; where the study's sub-basin polygons do not partition it (a mask reaching outside the watershed, as polygons
   drawn apart from the watershed's outline can), the curves are drawn on the basin alone, the watershed its one mask, and
   ``parametric.json`` says why (``sub_basins``). The study's own measure reads each scale on its own mask and needs no
   partition.
3. **Parent.** ``stochastics.recipe.study.resolve_parent`` of the recipe's ``catalog-pooled-gpd`` on those kernels: the
   weighted GPD of the pooled (storm, placement) pairs above ``u = parent.threshold`` at the rate ``R S(u)``, and the
   catalog re-rated to it (``BasinParentFit.rated_catalog``).
4. **Design.** ``ParametricTranspositionDesign`` of the parent's definition, its patterns those at or above ``u``
   (``minimum_pattern_depth = u``, the splice ``BasinParentFit`` requires), ``sampling.pattern_pairing`` (kNN by default) and
   ``sampling.pattern_neighbours``, over the alignment bands ``BAND_ENDS``; under the annual scope, ``sampling.bins`` parent
   strata (``stochastics.sampling.parent_strata.make_stratification``).
5. **Curves.** ``stochastics.recipe.parametric.parametric_rainfall_curves`` in ``sampling.scope``: ``sampling.count``
   Poisson years, or ``count / bins`` years in each annual stratum, from ``sampling.seed``, read at the critical duration on
   the basin and every sub-basin at the AEPs of ``curves.csv`` (``tables.AEP_GRID``).

It writes ``parametric_curves.csv`` (each scale's depth, the basin as ``BA`` at each AEP, with its Monte Carlo standard error) and
``parametric.json`` (the parent's record, the design, the recipe's fingerprint, the scale factors by AEP band and the shares
above the deepest pair). The study's ``parent`` step leaves the parent to this step under the parametric design, so the page
shows one fit. The curve is drawn on the page beside the nonparametric curve; every check still reads the
nonparametric curve, which the parent never enters. A recipe of another design skips the step, which removes both tables.
When the normalized blob is not written yet (its step deferred), the step writes nothing and returns a warning that retries. A
catalog with a storm shorter than the critical duration is refused: the parent and its patterns are read at that duration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.study.sst_steps.common import Table, num, omit

__all__ = ["BAND_ENDS", "CHECK", "CURVES", "RECORD", "ParametricResult", "outputs", "parametric_curves", "run", "skip", "write"]

CURVES = "parametric_curves.csv"
"""The step's curve table among the study's tables."""

RECORD = "parametric.json"
"""The step's record among the study's tables."""

WATERSHED = "watershed"
"""The one mask's name when the curves are drawn on the basin alone."""

CHECK = "parametric-curves"
"""The catalog gate's check the step grades when the normalized blob is missing."""

BAND_ENDS = (0.5, 1.0)
"""The design's alignment bands, as quantile ends: the integration strata of rank-band pairing; kNN pairing draws its
patterns from each magnitude's donor set."""


@dataclass(frozen=True, eq=False)
class ParametricResult:
    """The parametric curves of a study's catalog, with what produced them.

    Parameters
    ----------
    curves : stochastics.recipe.parametric.ParametricRainfallCurves
        The curves on every scale.
    parent : stochastics.recipe.study.ParentResult
        The pooled-GPD parent.
    design : stochastics.transposition.designs.ParametricTranspositionDesign
        The design.
    catalog : stochastics.catalog.StormCatalog
        The catalog re-rated to the parent's rate.
    kernels : stochastics.transposition.kernels.ResponseKernels
        Its kernels.
    storm_rate : float
        The catalog's storm rate before re-rating, that of the ``empirical`` rule below the threshold.
    identity : dict
        What the fit ran on: ``catalog_content_fingerprint`` and ``catalog_operative_arrival_rate`` of the catalog at the
        study's rate and storm law, ``pair_table_context_fingerprint`` of its FFT pair table at the critical duration
        (``stochastics.transposition.depth_table.context_fingerprint``) and ``threshold_source`` (``stated`` or
        ``score-test``), so a routed recipe can prove it restored this parent rather than refitting one.
    layout : dict
        The generator and its arguments as passed: ``generator``, ``scope``, ``bins``, ``events_per_stratum`` or
        ``years``, ``master_seed``, ``below_threshold``, ``storm_rate`` and ``band_ends``.
    sub_basins : str or None, optional
        Why the sub-basin curves are not drawn (the kernels' partition message), or None when they are.
    """

    curves: Any
    parent: Any
    design: Any
    catalog: Any
    kernels: Any
    storm_rate: float
    identity: dict
    layout: dict
    sub_basins: str | None = None


def parametric_curves(options: Any, catalog: Any, geometry: Any, *, depth_units: str = "in",
                      aeps: Any = None, parent: Any = None) -> ParametricResult:
    """Return the parametric curves of a catalog under a study's options: the pooled-GPD or regional parent on its patterns.

    Under ``catalog-pooled-gpd`` the parent is fitted here on the catalog's pairs, the catalog re-rated to its counted rate and
    the patterns those at or above its threshold. Under ``regional`` the caller resolves the grown domain's annual law
    (``stochastics.recipe.study.resolve_parent``) and passes it; it is drawn in the annual scope on every pattern of the
    catalog, at the catalog's operative rate.

    Parameters
    ----------
    options : stochastics.recipe.options.SstOptions
        The study's options: ``sampling.design parametric`` and ``parent.kind`` ``catalog-pooled-gpd`` or ``regional``.
    catalog : stochastics.catalog.StormCatalog
        The catalog at the study's rate and storm law, normalized as the study measures it.
    geometry : stochastics.recipe.study.BundleGeometry
        The watershed, valid placements and sub-basins on the catalog's grid.
    depth_units : str, default 'in'
        The catalog's depth units, the parent's.
    aeps : sequence of float, optional
        The AEPs of the curves' depths; default the post-processor's.
    parent : stochastics.recipe.study.ParentResult, optional
        ``regional``: the resolved regional parent (required). Ignored for ``catalog-pooled-gpd``, which is fitted here.

    Returns
    -------
    ParametricResult
        The curves and what produced them.

    Raises
    ------
    ValueError
        If the options are not a parametric design on the pooled or regional parent, a regional parent is not given or is
        asked for in Poisson years, a storm is shorter than the critical duration, or a package step refuses its inputs.
    """
    from stochastics.recipe import GridDeclaration
    from stochastics.recipe.options import PARAMETRIC_BINS
    from stochastics.recipe.parametric import parametric_rainfall_curves
    from stochastics.recipe.study import resolve_parent
    from stochastics.sampling.parent_strata import make_stratification
    from stochastics.transposition.depth_table import context_fingerprint
    from stochastics.transposition.designs import ParametricTranspositionDesign
    from stochastics.transposition.kernels import ResponseKernels

    sampling = options.sampling
    regional = options.parent.kind == "regional"
    if sampling.design != "parametric" or options.parent.kind not in ("catalog-pooled-gpd", "regional"):
        raise ValueError("The parametric step draws sampling.design parametric on parent.kind catalog-pooled-gpd or regional; the "
                         f"options set {sampling.design} and {options.parent.kind}.")
    if regional and (parent is None or parent.kind != "regional"):
        raise ValueError("A regional parametric curve needs the resolved regional parent (resolve_parent on the grown domain); "
                         "pass it as parent.")
    if regional and sampling.scope is not None:
        raise ValueError("The regional parent is an annual law; the parametric design draws it in the annual scope only.")
    hours = float(options.critical_duration_hours)
    short = sum(float(storm.steps) * float(storm.step_hours) < hours for storm in catalog.storms)
    if short:
        raise ValueError(f"The parametric curves read every storm at the {hours:g}-hour critical duration; {short} of the catalog's "
                         f"{len(catalog.storms)} storms are shorter. Rebuild the catalog with storms that cover it, or set "
                         "sampling.design exact.")
    names, masks, dropped = list(geometry.names), list(geometry.sub_basins), None
    valid, messages = ResponseKernels(catalog, geometry.watershed, geometry.region, masks).validate()
    if not valid and any("partition" in message for message in messages):
        # The sub-basins do not tile the watershed: draw the basin alone, the watershed its one mask (a partition of itself).
        dropped = " ".join(message for message in messages if message.startswith("Error"))
        names, masks = [WATERSHED], [geometry.watershed]
    kernels = ResponseKernels(catalog, geometry.watershed, geometry.region, masks).prepare()
    if regional:
        fit = None
        rated = kernels
        minimum_pattern_depth = 0.0  # every pattern: an annual law has no threshold to splice at
        storm_rate = float(catalog.operative_arrival_rate)
    else:
        parent = resolve_parent(options, catalog=catalog, domain=None, depth_units=depth_units, kernels=kernels)
        fit = parent.fit
        rated = kernels.with_catalog(fit.rated_catalog(catalog))
        minimum_pattern_depth = fit.minimum_pattern_depth
        storm_rate = float(fit.operative_storm_rate)
    annual = sampling.scope is None
    bins = sampling.bins or PARAMETRIC_BINS
    design = ParametricTranspositionDesign(parent.definition, depth_units, BAND_ENDS,
                                           magnitude=make_stratification(number_of_bins=bins) if annual else None,
                                           minimum_pattern_depth=minimum_pattern_depth,
                                           pattern_pairing=sampling.pattern_pairing or "knn",
                                           pattern_neighbours=sampling.pattern_neighbours or 50)
    step = float(catalog.storms[0].step_hours)
    window = max(int(storm.steps) for storm in catalog.storms) + 1
    grid = GridDeclaration(step, max(window, round(hours / step)), hours,
                           unit_system="Metric" if depth_units == "mm" else "USCustomary")
    counts = {"events_per_stratum": sampling.count // bins} if annual else {"years": sampling.count}
    curves = parametric_rainfall_curves(design, rated.catalog, rated, grid=grid, scope="annual" if annual else "poisson",
                                        master_seed=sampling.seed, below_threshold=options.parent.below_threshold,
                                        storm_rate=storm_rate, aeps=aeps, sub_basin_names=names,
                                        **counts)
    identity = {"catalog_content_fingerprint": catalog.content_fingerprint,
                "catalog_operative_arrival_rate": float(catalog.operative_arrival_rate),
                "pair_table_context_fingerprint": context_fingerprint(kernels, hours, method="fft"),
                "threshold_source": "regional" if regional else "score-test" if options.parent.threshold == "score-test" else "stated"}
    layout = {"generator": "generate_sst_fixed_quota" if annual else "generate_sst_poisson_years",
              "scope": "annual" if annual else "poisson", "bins": bins if annual else None, **counts,
              "master_seed": sampling.seed, "below_threshold": options.parent.below_threshold,
              "storm_rate": storm_rate, "band_ends": list(BAND_ENDS)}
    return ParametricResult(curves, parent, design, rated.catalog, rated, storm_rate, identity, layout, dropped)


def skip(study: Any) -> str | None:
    """Return why the step has nothing to do: a recipe of another design.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str or None
        The reason, or None when the step runs.
    """
    design = study.recipe.sampling.design
    return None if design == "parametric" else f"the recipe's sampling design is {design}, not parametric"


def outputs(study: Any) -> list[Path]:
    """Return the tables the step writes, which a skipped step removes.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    list of pathlib.Path
        ``parametric_curves.csv`` and ``parametric.json`` where they exist.
    """
    return [path for path in (study.tables / CURVES, study.tables / RECORD) if path.exists()]


def _source(study: Any) -> Path | None:
    """Return the blob the curves are drawn from: the normalized blob its step's record names."""
    from stochastics.study.sst_steps import normalized_catalog

    return normalized_catalog.written_path(study)


def _catalog(study: Any, blob: Path) -> Any:
    """Return the blob's catalog at the study's rate and storm law, as ``recipe.json`` resolves them."""
    from stochastics.catalog.blob import load_blob
    from stochastics.recipe.study import _storm_weights

    resolved = json.loads((study.tables / "recipe.json").read_text("utf-8"))
    catalog = load_blob(blob, mapped=True)[0]
    if study.recipe.storm_sampling.law == "seasonal":
        table = study.tables / (resolved.get("storm_weights") or f"storm_weights_{resolved.get('normal_grid')}.csv")
        catalog = catalog.with_selection_weights(_storm_weights(table, catalog), "study storm_weights: the seasonal storm law")
    kind = "user_specified" if study.recipe.arrivals.rate == "fixed" else "calibrated"
    return catalog.with_arrival_rate(float(resolved["arrival_rate"]), kind)


def _plain(value: Any) -> Any:
    """Return a JSON value: arrays as lists, NumPy scalars as numbers, non-finite numbers as null."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _regional_parent(study: Any) -> Any:
    """Return the study's regional parent on its grown domain: the stated basin index, else the one ``parent.json`` records.

    The parent step (``sst_steps.parent``) tables the regional parent under every design, reading its index from the study's exact
    SST curve when none is stated; this step reuses that index, so the two steps draw one law. None while ``parent.json`` is not
    written.
    """
    from stochastics.recipe.study import resolve_parent
    from stochastics.study.sst_steps.parent import _grown_domain

    index = study.basin_index
    if index is None:
        path = study.tables / "parent.json"
        if not path.exists():
            return None
        index = json.loads(path.read_text("utf-8")).get("basin_index")
        if index is None:
            return None
    return resolve_parent(study.recipe, catalog=None, domain=_grown_domain(study), basin_index=float(index))


def write(study: Any, result: ParametricResult) -> None:
    """Write ``parametric_curves.csv`` and ``parametric.json`` among the study's tables.

    Parameters
    ----------
    study : SstStudy
        The study.
    result : ParametricResult
        The curves.
    """
    curves = result.curves
    fit = result.parent.fit
    scope = "annual strata" if curves.scope == "annual" else "Poisson years"
    if fit is None:
        record = result.parent.record
        law = (f"the grown domain's regional {record.get('distribution', '')} annual law (index {float(record.get('basin_index', 'nan')):g} "
               f"in, {result.parent.qualification or 'unlabelled'}), on every pattern of the catalog at {result.storm_rate:.6g} a year")
    else:
        law = (f"the pooled GPD of the catalog's (storm, placement) pairs above u = {fit.threshold:g} in at {fit.rate:.6g} a year, "
               "on the catalog's patterns at or above u")
    header = [f"generator: {__name__}",
              f"curve: parametric, {law}; {scope} of the study's normalized catalog "
              f"(sampling.count {study.recipe.sampling.count}, seed {study.recipe.sampling.seed})",
              "standard_error_in: the Monte Carlo standard error of the depth at the AEP; the parent's own estimation "
              "uncertainty is not in it"]
    table = Table(CURVES, ["scale", "aep", "depth_in", "standard_error_in"], header)
    from stochastics.study.sst_study import BASIN_SCALE

    if result.sub_basins is not None:
        header.append(f"sub-basins: not drawn, the study's sub-basins do not partition its watershed ({result.sub_basins})")
    for j, name in enumerate(curves.scales):
        if name == WATERSHED and result.sub_basins is not None:
            continue  # the watershed as its own one mask: the basin again
        scale = BASIN_SCALE if name == "basin" else name
        for a, depth, error in zip(curves.aeps.tolist(), curves.level_at_aep[j].tolist(), curves.level_standard_error[j].tolist(),
                                   strict=True):
            table.add(scale=scale, aep=num(float(a)), depth_in=num(round(float(depth), 3)),
                      standard_error_in=num(round(float(error), 4)))
    table.write(study.tables)
    recipe = curves.recipe
    document = {"parent": result.parent.record, "design": result.design.to_dict(), "scope": curves.scope,
                "count": study.recipe.sampling.count, "seed": study.recipe.sampling.seed, "storm_rate": result.storm_rate,
                "recipe_fingerprint": recipe.manifest.fingerprint, "fit_identity": result.identity, "layout": result.layout,
                "deepest_pair_in": curves.deepest_pair_depth,
                "rate_share_above_deepest_pair": curves.rate_share_above_deepest_pair,
                "annual_probability_above_deepest_pair": curves.annual_probability_above_deepest_pair,
                "sampled_share_above_deepest_pair": curves.sampled_share_above_deepest_pair,
                "scale_factors": curves.scale_factors(),
                "sub_basins": "drawn" if result.sub_basins is None else f"not drawn: {result.sub_basins}"}
    path = study.tables / RECORD
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes((json.dumps(_plain(document), indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    temporary.replace(path)


def run(study: Any, progress=None) -> list | None:
    """Write the study's parametric curves, or defer with a warning while the normalized blob is not written.

    Parameters
    ----------
    study : SstStudy
        The study, after ``tables`` (``recipe.json``) and ``normalized_catalog``.
    progress : Progress, optional
        Unused.

    Returns
    -------
    list of GateVerdict or None
        None when the curves are written; a catalog-gate warning that retries when the blob is missing.
    """
    from stochastics.recipe.study import read_bundle_geometry
    from stochastics.study.sst_run import GateVerdict
    from stochastics.study.sst_steps.tables import AEP_GRID

    blob = _source(study)
    if blob is None or not blob.is_file():
        omit(study.tables, CURVES, RECORD)
        return [GateVerdict("catalog", CHECK, "The parametric curves are drawn", "warn", None,
                            "warn and retry while the normalized catalog is not written",
                            "The parametric curves read the normalized catalog, which is not written yet, so they were not drawn.",
                            "See the normalized catalog's check; the next run draws the curves.", retry=True)]
    catalog = _catalog(study, blob)
    parent = None
    if study.recipe.parent.kind == "regional":
        parent = _regional_parent(study)
        if parent is None:
            omit(study.tables, CURVES, RECORD)
            return [GateVerdict("catalog", CHECK, "The parametric curves are drawn", "warn", None,
                                "warn and retry while the regional parent's basin index is not recorded",
                                "The regional parametric curves need the basin index the parent step records in parent.json, which "
                                "is not written yet, so they were not drawn.", "The next run draws the curves.", retry=True)]
    result = parametric_curves(study.recipe, catalog, read_bundle_geometry(study.geometry, catalog.grid), aeps=AEP_GRID, parent=parent)
    study.tables.mkdir(parents=True, exist_ok=True)
    write(study, result)
    return None
