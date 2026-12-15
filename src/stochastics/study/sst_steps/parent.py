"""A parent distribution beside the SST rainfall curve: the annual law ``stochastics.recipe.study.resolve_parent`` returns, tabled.

``parent.kind`` other than ``none`` adds one curve beside the nonparametric SST curve of the basin: the parent's annual-maximum law (a GEV
for a Poisson-GPD parent, Madsen et al. 1997) at every AEP of ``tables.AEP_GRID``, with its band at the study's record length
(``parent.band``): ``refit``, the simulate-and-refit band of ``stochastics.uncertainty.parent_band`` (its numbered realizations in
``parent_realizations.csv``, with the storm-rate interval beside it), for a parent fitted by the point process; ``storm-rate``, the
rate interval through the parent at c = 1 with no overlap curve (a parametric curve counts no catalog storms); or
``annual-beta``, the order-statistic Beta. The parent never enters the SST curve, its rate or a check: every check is still graded
on the nonparametric curve. Splicing a parent into the curve's tail is the parametric design's work.

- ``user``: the stated annual law, or the GEV of a stated Poisson-GPD.
- ``regional``: the grown domain's regional growth curve (its sites' regional L-moment ratios and annual maxima, which the ``domain``
  step keeps in ``region.npz``; the family is chosen by Hosking and Wallis's Z on those sites unless ``parent.regional_family`` states
  it) times the basin index: the study's ``basin_index``, or the mean annual maximum of the study's exact SST curve of the basin
  (``limits.basin_curve``), which the resolver records beside a stated index.
- ``catalog-pooled-gpd``: the basin-average parent of the catalog's pooled (storm, placement) pairs
  (``stochastics.transposition.basin_parent.fit_basin_parent``), fitted to the basin pairs of the study's exact curve
  (``limits.basin_curve``): the pairs the study measured, under its normalization and storm law, at its rate.
- ``catalog-poisson-gpd`` (experimental): the GPD of the catalog's original storms above ``parent.threshold``, stated or chosen by the
  blocked score test, over the catalog's complete observed years (``ObservationSettings``, whose ``parent_assumptions`` declare the
  observation law), as its annual GEV.

``parent.csv`` holds the curve, the basin's scale only (the parent is a law of the basin average), and ``parent.json`` the resolver's
record, qualification and band; a recipe without a parent removes them.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from stochastics.study.sst_steps.common import Table, num, omit

__all__ = ["annual_beta_band", "resolve", "run"]

SCRIPT = "stochastics.study.sst_steps.parent"

PARENT_REPLICATES = 200
"""The simulated records behind the ``refit`` band."""


def _grown_domain(study: Any) -> Any:
    """Return the grown domain as the ``domain`` step wrote it, with its regional ratios and sites' annual maxima.

    None before the step ran or for a user polygon. A ``region.npz`` written without the sites (before they were kept, or by a builder
    that returned none) reads them as None.
    """
    from stochastics.recipe.study import DomainResult

    from stochastics.study.sst_steps import domain as domain_step

    if study.recipe.domain.method != "grow" or not domain_step.region_path(study).exists():
        return None
    with np.load(domain_step.region_path(study)) as data:
        if "version" in data.files and str(data["version"]).split(".")[0] != domain_step.REGION_VERSION.split(".")[0]:
            raise ValueError(f"{domain_step.region_path(study)} is {domain_step.REGION_FORMAT} {data['version']}; this package reads "
                             f"{domain_step.REGION_VERSION}. Rerun the domain step.")
        regional = tuple(float(v) for v in data["regional"])
        qualification = str(data["qualification"]) or None
        sites = data["site_maxima"] if "site_maxima" in data.files else None
    site_maxima = None if sites is None or sites.size == 0 else np.asarray(sites, dtype=np.float64)
    record = json.loads(domain_step.record_path(study).read_text("utf-8")) if domain_step.record_path(study).exists() else None
    return DomainResult("grow", None, domain_step.read_region(domain_step.region_path(study)), record, qualification=qualification,
                        regional=None if any(np.isnan(regional)) else regional, site_maxima=site_maxima)


def resolve(study: Any, rainfall_curve: Any = None) -> Any:
    """Return the study's parent through ``stochastics.recipe.study.resolve_parent``, or None for ``parent.kind`` ``none``.

    Parameters
    ----------
    study : SstStudy
        The study: its recipe; its ``basin_index`` for ``regional``; its catalog and ``observation`` block for ``catalog-poisson-gpd``.
    rainfall_curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve, optional
        The study's exact SST curve of the basin (``limits.basin_curve``). ``regional``: its mean annual maximum is the index
        unless the study states ``basin_index``. ``catalog-pooled-gpd`` (required): its depth table, the basin's (storm, placement)
        pairs as the study measured them, under its normalization and storm law, is the table the parent is fitted to, at the rate
        of its catalog, so nothing is re-read from the blob. Default None.

    Returns
    -------
    stochastics.recipe.study.ParentResult or None
        The parent, its annual law in inches.

    Raises
    ------
    ValueError
        If the resolver refuses the parent, ``catalog-poisson-gpd`` lacks ``observation.parent_assumptions``, or
        ``catalog-pooled-gpd`` is given no ``rainfall_curve``.
    """
    from stochastics.recipe.study import resolve_parent

    kind = study.recipe.parent.kind
    if kind == "none":
        return None
    if kind == "catalog-pooled-gpd":
        if rainfall_curve is None:
            raise ValueError(f"Study {study.name}: parent.kind catalog-pooled-gpd is fitted to the basin pairs of the study's exact curve "
                             "(limits.basin_curve); pass it as rainfall_curve.")
        table = rainfall_curve.depth_table
        return resolve_parent(study.recipe, catalog=table.catalog, domain=None, kernels=table)
    if kind != "catalog-poisson-gpd":
        return resolve_parent(study.recipe, catalog=None, domain=_grown_domain(study), basin_index=study.basin_index,
                              rainfall_curve=rainfall_curve)
    from stochastics.catalog.blob import load_blob
    from stochastics.uncertainty.uq import make_rainfall_parent_assumptions

    from stochastics.study.sst_steps.limits import observation_history

    declared = (study.observation.parent_assumptions if study.observation is not None else None)
    if not declared:
        raise ValueError(f"Study {study.name}: parent.kind catalog-poisson-gpd needs observation.parent_assumptions, the declared "
                         "observation law of the catalog's original storms (stochastics.uncertainty.uq.make_rainfall_parent_assumptions).")
    catalog = load_blob(study.catalog, mapped=True)[0]
    history = observation_history(study, catalog)
    source = history.years[0].source_identity
    return resolve_parent(study.recipe, catalog=catalog, domain=None, history=history, assumptions=make_rainfall_parent_assumptions(**declared),
                          source_identity=source)


def annual_beta_band(quantile: Any, aeps: np.ndarray, points: tuple[float, float], years: float) -> tuple[np.ndarray, ...]:
    """Return the parent's annual Beta band at each AEP: its depth at each limit's AEP, and where a limit is unresolved.

    Each limit's AEP is read on the small side of the law (``annual_beta_limit_aeps``), since ``1 - u`` cancels to 0 in the
    far tail; the parent then gives its depth there. A limit the law cannot resolve at ``years`` (some far-tail AEPs under an
    equivalent record length of 20) is left NaN and reported.

    Parameters
    ----------
    quantile : callable
        The parent's depth at an array of AEPs.
    aeps : numpy.ndarray
        The AEPs.
    points : tuple of float
        The band's lower and upper non-exceedance points of the Beta law, such as (0.05, 0.95).
    years : float
        The equivalent record length ``n``.

    Returns
    -------
    tuple of numpy.ndarray
        The lower and upper depths, and True where either limit is unresolved.
    """
    from stochastics.postprocess.uncertainty.beta import annual_beta_limit_aeps

    out, unresolved = [], np.zeros(aeps.shape, dtype=bool)
    for point in points:
        at = np.asarray(annual_beta_limit_aeps(1.0 - point, aeps, years), dtype=np.float64)
        held = np.isfinite(at) & (at > 0.0) & (at < 1.0)
        depth = np.full(aeps.shape, np.nan)
        depth[held] = np.asarray(quantile(at[held]), dtype=np.float64)
        unresolved |= ~held
        out.append(depth)
    return out[0], out[1], unresolved


def run(study: Any, measures: dict, series: dict) -> None:
    """Write ``parent.csv`` and ``parent.json``; remove them for a recipe without a parent.

    Parameters
    ----------
    study : SstStudy
        The study.
    measures : dict of str to tables.Measure
        The exact measures by variant: a ``regional`` parent's basin curve is built from the recipe's (``limits.basin_curve``).
    series : dict of str to numpy.ndarray
        Each scale's annual maxima; their count is the record's years when the study states no effective record length.
    """
    from stochastics.postprocess.uncertainty.rate import storm_rate_aep_quantiles

    from stochastics.study.sst_steps.limits import basin_curve
    from stochastics.study.sst_steps.tables import AEP_GRID, band_record, band_years
    from stochastics.study.sst_study import BASIN_SCALE

    if study.recipe.sampling.design == "parametric" and study.recipe.parent.kind == "catalog-pooled-gpd":
        # The parametric step fits the pooled parent once, on the normalized catalog it scales (parametric.json); a regional
        # parent is tabled here as under any design, and the parametric step reads its basin index from parent.json.
        omit(study.tables, "parent.csv", "parent.json", "parent_realizations.csv")
        return
    curve = basin_curve(study, measures) if study.recipe.parent.kind in ("regional", "catalog-pooled-gpd") else None
    parent = resolve(study, rainfall_curve=curve)
    if parent is None:
        omit(study.tables, "parent.csv", "parent.json", "parent_realizations.csv")
        return
    record_years = len(next(iter(series.values())))
    policy = study.recipe.parent.band_policy
    level = study.recipe.uncertainty.level_value
    tail = (1.0 - level) / 2.0
    points = (0.05, 0.95) if level == 0.90 else (tail, 1.0 - tail)
    aeps = np.array(AEP_GRID)
    depth = np.asarray(parent.quantile(aeps), dtype=np.float64)

    def read_back(at: np.ndarray) -> np.ndarray:
        """Return the parent's depth at limit AEPs; NaN where an AEP is 0 or 1, which no quantile holds."""
        held = np.isfinite(at) & (at > 0.0) & (at < 1.0)
        out = np.full(aeps.shape, np.nan)
        out[held] = parent.quantile(at[held])
        return out

    n_rate = band_record(study, record_years)
    rate_lower = read_back(np.asarray(storm_rate_aep_quantiles(points[1], aeps, n_rate, 1.0), dtype=np.float64))
    rate_upper = read_back(np.asarray(storm_rate_aep_quantiles(points[0], aeps, n_rate, 1.0), dtype=np.float64))
    expected = np.full(aeps.shape, np.nan)
    band_record_used: dict = {"band": policy, "level": level}
    if policy == "refit" and parent.fit is not None and hasattr(parent.fit, "components"):
        from stochastics.uncertainty.parent_band import ParentLaw, parent_band

        result = parent_band(ParentLaw.from_basin_fit(parent.fit), record_years=n_rate, record=record_years, aeps=aeps, level=level,
                             replicates=PARENT_REPLICATES, master_seed=study.recipe.sampling.rainfall.seed, kind=parent.kind)
        lower, upper, expected = result.lower, result.upper, result.expected_aeps
        band_record_used.update(result.provenance)
        band_line = (f"band: refit, the {100 * tail:g} and {100 * (1 - tail):g} % points of {result.realizations.shape[0]} refits of simulated "
                     f"{result.provenance['record_years']}-year records of the parent (stochastics.uncertainty.parent_band, stream "
                     f"{result.provenance['stream']}); expected_aep the mean of the refits' annual CDFs at depth_in")
        realizations = Table("parent_realizations.csv", ["ku_group", "aep", "depth_in"], [
            f"generator: {SCRIPT}", "ku_group: each refit's number, the knowledge group a routed recipe carries"])
        for g, row in zip(result.groups, result.realizations, strict=True):
            for a, d in zip(aeps, row, strict=True):
                realizations.add(ku_group=int(g), aep=num(float(a)), depth_in=num(round(float(d), 3)))
        realizations.write(study.tables)
    elif policy == "annual-beta":
        omit(study.tables, "parent_realizations.csv")
        years = band_years(study, record_years)
        lower, upper, unresolved = annual_beta_band(parent.quantile, aeps, points, years)
        band_record_used["record_years"] = years
        band_line = (f"band: annual-beta, pointwise {100 * tail:g} and {100 * (1 - tail):g} % points of Beta((n + 1)(1 - aep), (n + 1) aep), "
                     f"n = {years}, read back through the parent"
                     + (f"; {int(unresolved.sum())} AEPs blank, where the Beta law's limit is not resolvable at this n "
                        "(stochastics.postprocess.uncertainty.beta.annual_beta_limit_aeps)" if unresolved.any() else ""))
    else:
        omit(study.tables, "parent_realizations.csv")
        lower, upper = rate_lower, rate_upper
        band_record_used.update(record_years=n_rate, rate_c=1.0, overlap=False)
        band_line = (f"band: storm-rate, pointwise {100 * tail:g} and {100 * (1 - tail):g} % points of Gamma((n + 1) Lambda_p, rate n + 1), "
                     f"n = {n_rate:g}, c = 1, no overlap curve, read back through the parent")
    table = Table("parent.csv", ["kind", "scale", "aep", "depth_in", "lower_in", "upper_in", "expected_aep", "rate_lower_in", "rate_upper_in"], [
        f"generator: {SCRIPT}",
        (f"parent: the annual law of stochastics.recipe.study.resolve_parent, kind {parent.kind}"
         f"{', ' + parent.qualification if parent.qualification else ''}, beside the nonparametric curve; no check reads it"),
        band_line,
        f"rate_lower, rate_upper: the storm-rate interval through the parent at n = {n_rate:g}, c = 1, beside the band"])

    def text(value: float) -> str:
        return num(round(float(value), 3)) if np.isfinite(value) else ""

    for a, d, low, high, e, rl, ru in zip(aeps, depth, lower, upper, expected, rate_lower, rate_upper, strict=True):
        table.add(kind=parent.kind, scale=BASIN_SCALE, aep=num(float(a)), depth_in=num(round(float(d), 3)), lower_in=text(low), upper_in=text(high),
                  expected_aep=num(round(float(e), 6)) if np.isfinite(e) else "", rate_lower_in=text(rl), rate_upper_in=text(ru))
    table.write(study.tables)
    record = {**parent.record, "qualification": parent.qualification, "band": band_record_used}
    (study.tables / "parent.json").write_bytes((json.dumps(record, indent=1, sort_keys=True, default=str) + "\n").encode("utf-8"))
