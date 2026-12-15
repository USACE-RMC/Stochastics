"""The NOAA Atlas 14 curves of the report's Conformance part, averaged over each scale and reduced by the record's ARF.

Atlas 14 is a point product. ``stochastics.frequency`` fetches the annual-maximum table and its published 90 % limits at every
0.05-degree cell a sub-basin covers, and averages the three curves with the cells' area weights; a gage scale takes the area-weighted
mean of its sub-basins, and the basin is averaged over its own watershed. The averages are still point depths, so each is reduced to an areal depth by an ARF from the
AORC record. The record's ARF scatters from scale to scale, because 45 years of cell maxima are few, so one curve in area,
``ARF(A) = min(1, 1 - c log10(A / A0))``, is fitted through every scale at each ARF AEP of ``arf.csv``; a study of too few scales for that curve states its scale's factor by the same curve, from 1 at the smallest area. It holds 1 up to ``A0`` and
falls with log area beyond it, the shape of the record's ratios; a power of area falls too far at the largest scales. AEPs rarer than
the last of them hold its fit, since the record cannot say more.

The point tables are cached in Stochastics' shared Atlas 14 cache (``stochastics.gridded.cache.default_cache_root() / "atlas14"``,
under ``STOCHASTICS_CACHE_DIR`` when it is set), not in the study's folder, so a new study or run folder over the same cells reads
them back in seconds instead of fetching every cell from NOAA again.

Writes, among the study's tables:

``atlas14.csv``   each scale's point and reduced depth, with the limits, at each published AEP.
``arf_fit.csv``   the ARF curve at each fitted AEP.
``arf_nureg.csv``, written by the ``arf_nureg`` step (``run_nureg``), which needs no Atlas 14 file, the record's ARF against the
NUREG/CR-7271 table, for information (``nureg_comparison``).
``arf_trend.csv`` under the study's ``arf.model`` ``trend``: one curve whose fall ``c = c0 + c1 (z - z_0.1)`` varies with the normal
                  score of the AEP, fitted over every ARF AEP together, and under ``arf.uncertainty`` ``bootstrap`` the spread of ``c1``.
``arf_bootstrap.csv`` the trend's parameters on each whole-year bootstrap draw of the record, keyed by its inputs' fingerprint, so a
                  rerun reads it back; the GHCN reference (``gage_reference``) reduces each realization by one draw.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pynumerics.distributions import standard_z

from stochastics.study.sst_steps.common import (
    NO_PROGRESS,
    Table,
    num,
    read_commented_csv,
    separable_least_squares,
)
from stochastics.study.sst_steps.geometry import WHOLE_BASIN
from stochastics.study.sst_steps.measure import scale_table
from stochastics.study.sst_steps.tables import ARF_AEPS, basin_area, subbasin_areas
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

__all__ = ["BOOTSTRAP_COLUMNS", "DURATION_HOURS", "MIN_FIT_SCALES", "NUREG_FAMILIES", "SMALLEST_AREA_MI2", "ArfInputs", "ArfModel", "arf_curve", "arf_inputs",
           "boundary", "factor_at", "fit_arf", "fit_arf_trend", "nureg_comparison", "record_arf_bootstrap", "run_nureg", "record_arf_fits", "record_arf_model",
           "record_arf_ratios", "report_scales", "run", "scale_depths", "single_scale_fit", "trend_factor_at", "weibull_depths", "year_draws"]

SCRIPT = "stochastics.study.sst_steps.atlas14"

MIN_FIT_SCALES = 3
"""The fewest scales that can carry the curve's two parameters and show its fit."""

SMALLEST_AREA_MI2 = 0.1
"""Where the curve of a single scale starts from 1, the lower bound of the fit's ``A0``."""

DURATION_HOURS = 72.0
"""The default duration of the curves; a run reads its recipe's critical duration."""

NUREG_FAMILIES = {24.0: (("ten_year_one_day", 0.1), ("hundred_year_one_day", 0.01)), 48.0: (("hundred_year_two_day", 0.01),),
                  72.0: (("hundred_year_three_day", 0.01),)}
"""The NUREG/CR-7271 families published at each duration, hours, with their AEPs. The mean-AMS family has no AEP to read the record's
ARF at, so it is left out."""


def arf_curve(area: np.ndarray, c: float, a0: float) -> np.ndarray:
    """Return ``min(1, 1 - c log10(A / A0))``, the ARF at area ``A`` in mi².

    Parameters
    ----------
    area : numpy.ndarray
        The areas, mi².
    c : float
        The fall per decade of area, at least 0.
    a0 : float
        The area, mi², up to which the factor is 1.

    Returns
    -------
    numpy.ndarray
        The factors.
    """
    return np.minimum(1.0, 1.0 - c * np.log10(np.asarray(area, dtype=float) / a0))


def _decades_above(area: np.ndarray, a0: float) -> np.ndarray:
    """Return ``max(0, log10(A / A0))``: with a fall ``c`` of at least 0, ``arf_curve`` is 1 less ``c`` times this."""
    return np.maximum(0.0, np.log10(area / a0))


def fit_arf(areas: np.ndarray, factors: np.ndarray) -> tuple[float, float, float]:
    """Return the least-squares ``c``, ``A0`` and root-mean-square error of ``arf_curve``.

    Parameters
    ----------
    areas : numpy.ndarray
        The scales' areas, mi².
    factors : numpy.ndarray
        The scales' factors.

    Returns
    -------
    tuple of float
        ``c``, ``A0`` and the RMSE of the fit.
    """
    upper = float(areas.max())
    start = 50.0 if 0.1 <= 50.0 <= upper else min(max(50.0, 0.1), upper)  # the start must lie inside the bounds
    areas, factors = np.asarray(areas, dtype=float), np.asarray(factors, dtype=float)
    (c,), a0 = separable_least_squares(lambda a0: -_decades_above(areas, a0)[:, None], factors - 1.0, (0.0,), (1.0,), 0.1, upper, start,
                                       knots=areas)
    return float(c), float(a0), float(np.sqrt(np.mean((arf_curve(areas, c, a0) - factors) ** 2)))


def factor_at(fits: dict[float, tuple[float, float, float]], area: float, aep: float) -> float:
    """Return the ARF at an area and AEP; AEPs rarer than the last fit hold it.

    Parameters
    ----------
    fits : dict
        A fitted AEP to its ``fit_arf`` result.
    area : float
        The area, mi².
    aep : float
        The AEP, which must be a fitted AEP or rarer than all of them.

    Returns
    -------
    float
        The factor.
    """
    if aep not in fits and aep > min(fits):
        raise ValueError(f"AEP {aep} lies between the fitted AEPs {sorted(fits)}.")
    c, a0, _ = fits.get(aep, fits[min(fits)])
    return float(arf_curve(area, c, a0))


def nureg_comparison(fits: dict[float, tuple[float, float, float]], area_of: dict[str, float], hours: float, region, model=None) -> tuple[list[dict], str]:
    """Return the record's ARF against the NUREG/CR-7271 factors at each scale above the table's 10 mi² point anchor.

    The screening analysis reduces point depths with the NUREG/CR-7271 table, so the report shows how far the record's ARF lies from it.
    It is information, never graded. The record's ARF is read by ``factor_at``, so at AEP 0.01 it holds the fit of the rarest ARF AEP.

    Parameters
    ----------
    fits : dict
        A fitted AEP to its ``fit_arf`` result.
    area_of : dict
        A scale to its area, mi².
    hours : float
        The study's critical duration.
    region : Huc2Detection or None
        The basin's HUC-2 region (``stochastics.frequency.huc2``); None, or a code of None, outside regions 01–18.
    model : ArfModel, optional
        The study's ARF; its central value replaces ``fits``, and with its bootstrap each row gains ``aorc_lower`` and ``aorc_upper``,
        the 5 and 95 % points of the draws, or the central factor twice when every draw failed. Default None, ``fits`` alone.

    Returns
    -------
    tuple
        The rows (``scale, area_mi2, aep, duration_hours, family, region, aorc_arf, nureg_arf, difference``, the difference AORC
        less NUREG), and the reason the comparison was not made, empty when it was.
    """
    from stochastics.frequency.arf_table import _factor_at_area, areal_reduction_table

    table = areal_reduction_table()
    if region is None or region.code is None:
        return [], "the basin lies outside HUC-2 regions 01–18, where NUREG/CR-7271 publishes no factors"
    if hours not in NUREG_FAMILIES:
        return [], f"NUREG/CR-7271 has no published family at {hours:g} hours (it publishes 1, 2 and 3 days)"
    anchor = table.point_anchor_square_miles
    scales = [scale for scale, area in area_of.items() if area > anchor]
    if not scales:
        return [], f"no scale lies above the table's {anchor:g} mi² point anchor"
    rows = []
    for scale in scales:
        area = area_of[scale]
        for family, aep in NUREG_FAMILIES[hours]:
            nureg = _factor_at_area(table.table(family)[int(region.code) - 1], area)
            aorc = factor_at(fits, area, aep) if model is None else model.factor(area, aep)
            rows.append({"scale": scale, "area_mi2": area, "aep": aep, "duration_hours": hours, "family": family, "region": region.code,
                         "aorc_arf": aorc, "nureg_arf": nureg, "difference": aorc - nureg})
            if model is not None and model.draws is not None:
                found = model.draw_factors(area, aep)
                lower, upper = np.quantile(found, (0.05, 0.95)) if found.size else (aorc, aorc)  # every draw failed: the central factor
                rows[-1] |= {"aorc_lower": float(lower), "aorc_upper": float(upper)}
    return rows, ""


def _z(aep) -> np.ndarray:
    """Return the standard normal quantile of ``1 - aep``, held to the range of AEP 0.5 to the rarest ARF AEP."""
    held = standard_z(1.0 - np.array([max(ARF_AEPS), min(ARF_AEPS)]))
    return np.clip(standard_z(1.0 - np.asarray(aep, dtype=float)), held[0], held[1])


def _rarest_z() -> float:
    """Return the standard normal quantile of the rarest ARF AEP's non-exceedance, the trend's reference score."""
    return float(standard_z(1.0 - min(ARF_AEPS)))


def _trend_curve(x: np.ndarray, c0: float, c1: float, a0: float) -> np.ndarray:
    """Return the trend curve at ``x = (areas, held normal scores)``."""
    return np.minimum(1.0, 1.0 - (c0 + c1 * (x[1] - _rarest_z())) * np.log10(x[0] / a0))


def trend_factor_at(fit: tuple[float, float, float, float], area: float, aep: float) -> float:
    """Return the trend curve's ARF at an area and AEP; AEPs rarer than 0.1 hold its value there, and AEPs of 0.5 and more frequent hold it at 0.5.

    Parameters
    ----------
    fit : tuple of float
        ``fit_arf_trend``'s ``(c0, c1, A0, RMSE)``.
    area : float
        The area, mi².
    aep : float
        The AEP.

    Returns
    -------
    float
        The factor.
    """
    c0, c1, a0, _ = fit
    return float(_trend_curve(np.array([[float(area)], [float(_z(aep))]]), c0, c1, a0)[0])


def fit_arf_trend(areas: np.ndarray, aeps: np.ndarray, factors: np.ndarray) -> tuple[float, float, float, float]:
    """Return the least-squares ``c0``, ``c1``, ``A0`` and RMSE of ``min(1, 1 - (c0 + c1 (z - z_0.1)) log10(A / A0))`` over every AEP together.

    z is the standard normal quantile of ``1 - AEP``. The fit is made in ``c`` at AEP 0.5 and at AEP 0.1, each bounded to [0, 1], so ``c``
    is at least 0 over the whole held range and the ARF never rises above 1; ``c0`` and ``c1`` are derived from them. With fewer than
    ``MIN_FIT_SCALES`` distinct areas, ``A0`` is fixed at
    ``SMALLEST_AREA_MI2`` and only ``c0`` and ``c1`` are fitted, from the largest area's factors.

    Parameters
    ----------
    areas : numpy.ndarray
        Each factor's area, mi².
    aeps : numpy.ndarray
        Each factor's AEP.
    factors : numpy.ndarray
        The record's factors.

    Returns
    -------
    tuple of float
        ``c0``, ``c1``, ``A0`` and the RMSE of the fit.
    """
    areas, factors = np.asarray(areas, dtype=float), np.asarray(factors, dtype=float)
    z = _z(aeps)
    span = _rarest_z() - float(standard_z(1.0 - max(ARF_AEPS)))

    # The fall is c_a at AEP 0.5 and c_b at the rarest AEP, linear in z between: each at least 0, so the fall is at
    # least 0 over the whole held range and the curve is linear in (c_a, c_b) at a given A0.
    chosen = areas == areas.max() if np.unique(areas).size < MIN_FIT_SCALES else np.ones(areas.size, dtype=bool)
    sizes, share = areas[chosen], (_rarest_z() - z[chosen]) / span

    def columns(a0: float) -> np.ndarray:
        fall = -_decades_above(sizes, a0)
        return np.column_stack([share * fall, (1.0 - share) * fall])

    upper = SMALLEST_AREA_MI2 if np.unique(areas).size < MIN_FIT_SCALES else float(areas.max())
    (c_a, c_b), a0 = separable_least_squares(columns, factors[chosen] - 1.0, (0.0, 0.0), (1.0, 1.0), SMALLEST_AREA_MI2, upper,
                                             min(max(50.0, SMALLEST_AREA_MI2), upper), knots=sizes)
    c_a, c_b = float(c_a), float(c_b)
    residual = _trend_curve(np.vstack([sizes, z[chosen]]), c_b, (c_b - c_a) / span, a0) - factors[chosen]
    return c_b, (c_b - c_a) / span, float(a0), float(np.sqrt(np.mean(residual ** 2)))


def weibull_depths(sample: np.ndarray, aeps: np.ndarray) -> np.ndarray:
    """Return ``weibull_anchor_depths`` of every column of a sample at once.

    Parameters
    ----------
    sample : numpy.ndarray
        Annual maxima, years by series.
    aeps : numpy.ndarray
        The AEPs.

    Returns
    -------
    numpy.ndarray
        AEPs by series.
    """
    n = sample.shape[0]
    p = np.arange(1, n + 1) / (n + 1.0)
    y = -np.log(-np.log1p(-p))[::-1]
    basis = np.eye(n)
    weights = np.array([[np.interp(-np.log(-np.log1p(-a)), y, basis[i]) for i in range(n)] for a in np.asarray(aeps, dtype=float)])
    return weights @ np.sort(sample, axis=0)


@dataclass(frozen=True)
class ArfInputs:
    """What the record's ARF of a set of scales is computed from.

    Parameters
    ----------
    scales : list of str
        The scales.
    weights : numpy.ndarray
        Each scale's normalized mask weight on each cell, scales by cells.
    cells : numpy.ndarray
        Each cell's screened annual maxima, years by cells.
    series : numpy.ndarray
        Each scale's annual maxima, years by scales.
    """

    scales: list
    weights: np.ndarray
    cells: np.ndarray
    series: np.ndarray


def arf_inputs(study: SstStudy, scales: list[str]) -> ArfInputs:
    """Return the record's cell maxima, the scales' weights on them and the scales' maxima, as ``tables.write_arf`` reads them.

    Parameters
    ----------
    study : SstStudy
        The study; reads its screened stack, geometry and ``por_ams.csv``.
    scales : list of str
        The scales.

    Returns
    -------
    ArfInputs
        The inputs.

    Raises
    ------
    ValueError
        If the stack is incomplete or its years are not the record's.
    """
    from stochastics.study.sst_steps.tables import record, scale_cell_weights, screened_stack, subbasin_cell_weights

    stack = screened_stack(study)
    if stack is None:
        raise ValueError(f"Study {study.name}: the ARF bootstrap needs the complete AORC stack.")
    series, years, _ = record(study)
    if list(years) != list(range(study.years[0], study.years[1] + 1)):
        raise ValueError(f"Study {study.name}: the record's years {years[0]}–{years[-1]} are not the stack's {study.years[0]}–{study.years[1]}.")
    geometry = np.load(study.geometry)
    weight_of = subbasin_cell_weights(geometry)
    _, members = scale_table(study)
    parts = {name: [name] for name in weight_of} | members
    per_scale = [scale_cell_weights(weight_of, parts[scale]) for scale in scales]
    cells = sorted({c for w in per_scale for c in w})
    column = {c: k for k, c in enumerate(cells)}
    weights = np.zeros((len(scales), len(cells)))
    for j, w in enumerate(per_scale):
        for c, v in w.items():
            weights[j, column[c]] = v
    weights /= weights.sum(axis=1, keepdims=True)
    flat = stack.reshape(stack.shape[0], -1)
    return ArfInputs(list(scales), weights, flat[:, cells].astype(float), np.column_stack([series[s] for s in scales]))


def record_arf_ratios(inputs: ArfInputs, year_index: np.ndarray | None = None) -> np.ndarray:
    """Return each scale's record ARF at ``ARF_AEPS``: its Weibull depth over the weighted mean of its cells' Weibull depths.

    Parameters
    ----------
    inputs : ArfInputs
        The record.
    year_index : numpy.ndarray, optional
        The years to take, one vector for every cell and scale. Default the record as it is.

    Returns
    -------
    numpy.ndarray
        Scales by ``ARF_AEPS``.
    """
    cells, series = (inputs.cells, inputs.series) if year_index is None else (inputs.cells[year_index], inputs.series[year_index])
    aeps = np.array(ARF_AEPS)
    return (weibull_depths(series, aeps) / (weibull_depths(cells, aeps) @ inputs.weights.T)).T


def year_draws(years: int, draws: int, seed: int) -> np.ndarray:
    """Return the bootstrap's whole-year index vectors, draws by years, drawn with replacement.

    Parameters
    ----------
    years : int
        The record's years.
    draws : int
        The draws.
    seed : int
        The seed.

    Returns
    -------
    numpy.ndarray
        The indexes.
    """
    return np.random.default_rng(seed).integers(0, years, size=(draws, years))


BOOTSTRAP_COLUMNS = ("c0", "c1", "a0_mi2", "rmse")
"""The parameters of each draw in ``arf_bootstrap.csv``."""


def _bootstrap_key(study: SstStudy, scales: list[str], area_of: dict[str, float]) -> str:
    """Return the fingerprint of the bootstrap's inputs: the stack's files, the record, the geometry, the scales and the settings."""
    import hashlib
    import json

    from pynumerics.identity import file_sha256

    files = [study.stack / f"ams_{y}.npz" for y in range(study.years[0], study.years[1] + 1)] + [study.tables / "por_ams.csv", Path(study.geometry)]
    if study.scales_csv.exists():
        files.append(study.scales_csv)
    text = json.dumps({"files": [file_sha256(f) for f in files], "scales": scales, "areas": [area_of[s] for s in scales],
                       "draws": study.arf.draws, "seed": study.arf.seed, "version": 2})
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record_arf_bootstrap(study: SstStudy, area_of: dict[str, float], scales: list[str]) -> np.ndarray:
    """Return the trend's parameters on each whole-year bootstrap draw of the record, read back from ``arf_bootstrap.csv`` when its key matches.

    Each draw resamples the record's years with replacement, one vector for every cell and scale, recomputes every scale's ratio
    and refits ``fit_arf_trend``. A draw whose fit fails holds NaN.

    Parameters
    ----------
    study : SstStudy
        The study; its ``arf`` settings give the draws and the seed.
    area_of : dict
        A scale to its area, mi².
    scales : list of str
        The scales of the fit.

    Returns
    -------
    numpy.ndarray
        Draws by ``BOOTSTRAP_COLUMNS``.
    """
    key = _bootstrap_key(study, scales, area_of)
    path = study.tables / "arf_bootstrap.csv"
    if path.exists() and f"# key: {key}" in path.read_text("utf-8").splitlines():
        return np.array([[float(r[c]) if r[c] else np.nan for c in BOOTSTRAP_COLUMNS] for r in read_commented_csv(path)])
    inputs = arf_inputs(study, scales)
    sizes = np.repeat([area_of[s] for s in scales], len(ARF_AEPS))
    aeps = np.tile(ARF_AEPS, len(scales))
    out = np.full((study.arf.draws, len(BOOTSTRAP_COLUMNS)), np.nan)
    for r, index in enumerate(year_draws(inputs.cells.shape[0], study.arf.draws, study.arf.seed)):
        ratios = record_arf_ratios(inputs, index).ravel()
        if np.isfinite(ratios).all():
            try:
                out[r] = fit_arf_trend(sizes, aeps, ratios)
            except (RuntimeError, ValueError):  # a draw the fit cannot carry holds NaN
                pass
    table = Table("arf_bootstrap.csv", ["draw", *BOOTSTRAP_COLUMNS], [
        f"generator: {SCRIPT}", f"key: {key}",
        f"each draw resamples the record's {inputs.cells.shape[0]} years with replacement, the same years for every cell and scale, and refits the trend "
        f"over the scales {' '.join(scales)}; seed {study.arf.seed}; empty: a draw the fit could not carry"])
    for r, row in enumerate(out):
        table.add(draw=r, **{c: (num(float(f"{v:.6g}")) if np.isfinite(v) else "") for c, v in zip(BOOTSTRAP_COLUMNS, row, strict=True)})
    table.write(study.tables)
    return np.array([[float(f"{v:.6g}") if np.isfinite(v) else np.nan for v in row] for row in out])


@dataclass(frozen=True)
class ArfModel:
    """The ARF that reduces the point curves: the per-AEP fits, and under the trend model its central fit and bootstrap draws.

    Parameters
    ----------
    fits : dict
        A fitted AEP to its ``fit_arf`` result.
    trend : tuple of float, optional
        ``fit_arf_trend``'s central fit; None under the per-AEP model.
    draws : numpy.ndarray, optional
        The bootstrap's parameters, draws by ``BOOTSTRAP_COLUMNS``; None without the bootstrap.
    scales : int, optional
        The scales behind the trend fit. Default 0.
    """

    fits: dict
    trend: tuple | None = None
    draws: np.ndarray | None = None
    scales: int = 0

    @property
    def kept(self) -> int:
        """The bootstrap draws whose fit succeeded; 0 without the bootstrap."""
        return 0 if self.draws is None else int(np.isfinite(self.draws).all(axis=1).sum())

    def settings_line(self) -> str:
        """Return the tables' header line that states the active ARF settings.

        Returns
        -------
        str
            ``arf settings: model <m>, uncertainty <u>``, which the report reads so that tables an earlier run left are never taken
            for this run's.
        """
        return f"arf settings: model {'per-aep' if self.trend is None else 'trend'}, uncertainty {'none' if self.draws is None else 'bootstrap'}"

    def factor(self, area: float, aep: float) -> float:
        """Return the central ARF at an area and AEP.

        Parameters
        ----------
        area : float
            The area, mi².
        aep : float
            The AEP.

        Returns
        -------
        float
            The trend's factor, or under the per-AEP model ``factor_at``'s.
        """
        return factor_at(self.fits, area, aep) if self.trend is None else trend_factor_at(self.trend, area, aep)

    def draw_factors(self, area: float, aep: float) -> np.ndarray:
        """Return the ARF of every bootstrap draw whose fit succeeded, at an area and AEP.

        Parameters
        ----------
        area : float
            The area, mi².
        aep : float
            The AEP; as in ``trend_factor_at``, AEPs outside 0.5 to 0.1 hold the nearer end.

        Returns
        -------
        numpy.ndarray
            One factor per kept draw; empty without the bootstrap.
        """
        if self.draws is None:
            return np.empty(0)
        kept = self.draws[np.isfinite(self.draws).all(axis=1)]
        z = np.full(kept.shape[0], float(_z(aep)))
        c = kept[:, 0] + kept[:, 1] * (z - _rarest_z())
        return np.minimum(1.0, 1.0 - c * np.log10(float(area) / kept[:, 2]))


def record_arf_model(study: SstStudy, area_of: dict[str, float]) -> ArfModel:
    """Return the study's ARF: the per-AEP fits, and under ``arf.model`` ``trend`` the joint fit and, under ``bootstrap``, its draws.

    Parameters
    ----------
    study : SstStudy
        The study.
    area_of : dict
        A scale to its area, mi².

    Returns
    -------
    ArfModel
        The model.

    Notes
    -----
    Without the bootstrap, an ``arf_bootstrap.csv`` an earlier run left is deleted, so no reader takes its draws for this run's.
    """
    fits, _ = record_arf_fits(study, area_of)
    if study.arf.uncertainty != "bootstrap":
        (study.tables / "arf_bootstrap.csv").unlink(missing_ok=True)  # an earlier run's draws would describe a band no longer drawn
    if study.arf.model != "trend":
        return ArfModel(fits)
    record = [r for r in read_commented_csv(study.tables / "arf.csv") if r["variant"] == "por" and r["scale"] in area_of and float(r["aep"]) in ARF_AEPS]
    scales = list(dict.fromkeys(r["scale"] for r in record))
    trend = fit_arf_trend(np.array([area_of[r["scale"]] for r in record]), np.array([float(r["aep"]) for r in record]), np.array([float(r["arf"]) for r in record]))
    draws = record_arf_bootstrap(study, area_of, scales) if study.arf.uncertainty == "bootstrap" else None
    return ArfModel(fits, trend, draws, len(scales))


def single_scale_fit(area: float, factor: float) -> tuple[float, float, float]:
    """Return the ``arf_curve`` through one scale's factor, from 1 at ``SMALLEST_AREA_MI2``.

    Parameters
    ----------
    area : float
        The scale's area, mi².
    factor : float
        The scale's factor.

    Returns
    -------
    tuple of float
        ``c``, ``A0`` and the RMSE of the fit, 0 unless the factor lies above 1.
    """
    c = max(0.0, (1.0 - factor) / np.log10(area / SMALLEST_AREA_MI2))
    return c, SMALLEST_AREA_MI2, float(abs(arf_curve(np.array(area), c, SMALLEST_AREA_MI2) - factor))


def named_rings(path: Path, field: str, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the feature of a polygon file labelled ``name`` in ``field`` as ``areal_average`` reads rings: longitude and latitude, each
    exterior counter-clockwise and each hole clockwise, closing vertices dropped.

    Parameters
    ----------
    path : pathlib.Path
        A shapefile, GeoPackage, GeoJSON or other vector file of named polygons, in any CRS it declares.
    field : str
        The attribute that labels a feature.
    name : str
        The feature's label.

    Returns
    -------
    list of tuple
        ``(longitudes, latitudes)`` per ring.

    Raises
    ------
    ValueError
        If the file declares no CRS, has no such field, or no feature carries the label.
    """
    import shapely
    from pyogrio import raw
    from pyproj import Transformer

    meta, _, geometry, values = raw.read(path)
    if meta["crs"] is None:
        raise ValueError(f"{path.name} declares no coordinate reference system; give it a .prj or a CRS.")
    fields = [str(f) for f in meta["fields"]]
    if field not in fields:
        raise ValueError(f"{path.name} has no field {field!r}; its fields are {fields}.")
    labels = [str(v) for v in values[fields.index(field)]]
    if name not in labels:
        raise ValueError(f"{path.name} has no feature labelled {name!r} in {field!r}.")
    project = Transformer.from_crs(meta["crs"], "OGC:CRS84", always_xy=True)
    shape = shapely.transform(shapely.from_wkb(geometry[labels.index(name)]), lambda xy: np.column_stack(project.transform(xy[:, 0], xy[:, 1])))
    rings = []
    for part in getattr(shape, "geoms", [shape]):
        part = shapely.geometry.polygon.orient(part, 1.0)
        for ring in (part.exterior, *part.interiors):
            xy = np.asarray(ring.coords)[:-1]
            rings.append((xy[:, 0].copy(), xy[:, 1].copy()))
    return rings


def boundary(study: SstStudy, name: str) -> Path | list[tuple[np.ndarray, np.ndarray]]:
    """Return a sub-basin's polygon as ``areal_average`` reads it: a GeoJSON file, or a GeoPackage's rings in degrees.

    Parameters
    ----------
    study : SstStudy
        The study.
    name : str
        The sub-basin's name; ``Whole basin`` names the study's watershed.

    Returns
    -------
    pathlib.Path or list of tuple
        The polygon file, or for a GeoPackage its rings as ``(longitudes, latitudes)`` arrays.
    """
    if name != WHOLE_BASIN and getattr(study, "subbasins_file", False):
        return named_rings(Path(study.subbasins), study.subbasin_field, name)
    path = study.watershed if name == WHOLE_BASIN else study.subbasins / f"{name}.geojson"
    if path.suffix.lower() != ".gpkg":
        return path
    from stochastics.catalog.readers import read_geopackage_polygon

    return [(np.asarray(ring.x), np.asarray(ring.y)) for ring in read_geopackage_polygon(path, target_crs="OGC:CRS84").rings]


def scale_depths(tables: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], members: list[str], areas: dict[str, float]) -> tuple[np.ndarray, ...]:
    """Return the area-weighted mean, lower and upper point curves of a scale's sub-basins.

    Parameters
    ----------
    tables : dict
        A sub-basin to its (mean, lower, upper) curves.
    members : list of str
        The scale's sub-basins.
    areas : dict
        A sub-basin to its area, mi².

    Returns
    -------
    tuple of numpy.ndarray
        The three curves.
    """
    weights = np.array([areas[name] for name in members], dtype=float)
    weights /= weights.sum()
    return tuple(sum(w * tables[name][k] for w, name in zip(weights, members, strict=True)) for k in range(3))


def record_arf_fits(study: SstStudy, area_of: dict[str, float]) -> tuple[dict[float, tuple[float, float, float]], dict[float, int]]:
    """Return the ARF curve at each AEP of ``ARF_AEPS``, from the record's ARF of the scales in ``arf.csv``.

    Parameters
    ----------
    study : SstStudy
        The study.
    area_of : dict
        A scale to its area, mi².

    Returns
    -------
    tuple of dict
        An AEP to its ``fit_arf`` result, and to the scales behind it.
    """
    record = [r for r in read_commented_csv(study.tables / "arf.csv") if r["variant"] == "por" and r["scale"] in area_of]
    fits, counts = {}, {}
    for aep in ARF_AEPS:
        chosen = [r for r in record if float(r["aep"]) == aep]
        sizes, factors = np.array([area_of[r["scale"]] for r in chosen]), np.array([float(r["arf"]) for r in chosen])
        fits[aep] = fit_arf(sizes, factors) if len(chosen) >= MIN_FIT_SCALES else single_scale_fit(float(sizes.max()), float(factors[sizes.argmax()]))
        counts[aep] = len(chosen)
    return fits, counts


def report_scales(study: SstStudy) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Return each sub-basin's area, and the sub-basins of each scale the record holds.

    The basin is its own watershed, ``Whole basin``, with its own area, never the sub-basins' mean.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    tuple of dict
        ``(areas, members)``: each sub-basin's area, mi², and for each scale in ``por_ams.csv`` the names of its sub-basins.
    """
    areas = subbasin_areas(study)
    _, members = scale_table(study)
    if not study.basin_only:
        areas, members = areas | {WHOLE_BASIN: basin_area(study)}, members | {BASIN_SCALE: [WHOLE_BASIN]}
    held = {row["scale"] for row in read_commented_csv(study.tables / "por_ams.csv")}
    return areas, {scale: names for scale, names in ({name: [name] for name in areas} | members).items() if scale in held}


def _write_trend(study: SstStudy, model: ArfModel) -> None:
    """Write ``arf_trend.csv``: the trend's central fit and, under the bootstrap, the spread of its slope ``c1``."""
    c0, c1, a0, rmse = model.trend
    columns = ["c0", "c1", "a0_mi2", "rmse", "scales", "draws", "failed", "c1_p05", "c1_p50", "c1_p95", "c1_positive_share"]
    table = Table("arf_trend.csv", columns, [
        f"generator: {SCRIPT}", f"fit: c = c0 + c1 (z - z_{min(ARF_AEPS):g}), z the standard normal quantile of 1 - AEP held to AEP {max(ARF_AEPS):g} to "
        f"{min(ARF_AEPS):g}; ARF(A) = min(1, 1 - c log10(A / A0)) fitted over AEP {', '.join(f'{a:g}' for a in ARF_AEPS)} together",
        "c1 above 0: the ARF falls faster with area at rarer AEPs; c1_*: the 5, 50 and 95 % points over the whole-year bootstrap draws (arf_bootstrap.csv)"])
    spread = {}
    if model.draws is not None:
        slope = model.draws[np.isfinite(model.draws).all(axis=1), 1]
        spread = {"draws": model.draws.shape[0], "failed": int(model.draws.shape[0] - slope.size)}
        if slope.size:
            p05, p50, p95 = np.quantile(slope, (0.05, 0.5, 0.95))
            spread |= {"c1_p05": num(round(float(p05), 5)), "c1_p50": num(round(float(p50), 5)), "c1_p95": num(round(float(p95), 5)),
                       "c1_positive_share": num(round(float(np.mean(slope > 0.0)), 4))}
        else:
            table.header.append("c1_*: empty, every bootstrap draw failed its fit; the central factor alone reduces the curves")
    table.add(c0=num(round(c0, 5)), c1=num(round(c1, 5)), a0_mi2=num(round(a0, 2)), rmse=num(round(rmse, 4)), scales=model.scales,
              **{name: spread.get(name, "") for name in columns[5:]})
    table.write(study.tables)



def run_nureg(study: SstStudy, progress=NO_PROGRESS) -> None:
    """Run the ``arf_nureg`` step: write ``arf_nureg.csv``, the record's ARF against the NUREG/CR-7271 table, for information.

    The comparison reads the record's ARF (``arf.csv``, fitted by ``record_arf_fits`` and ``record_arf_model``) and the scales'
    areas, not Atlas 14, so a study without an Atlas 14 file (``atlas14`` skipped) has it too.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the one table.
    """
    areas, scales = report_scales(study)
    hours = study.recipe.critical_duration_hours
    area_of = {scale: sum(areas[m] for m in names) for scale, names in scales.items()}
    fits, _ = record_arf_fits(study, area_of)
    model = record_arf_model(study, area_of)
    trend = model.trend is not None
    fitted = "arf_fit.csv" if (study.tables / "arf_fit.csv").exists() else "fitted through arf.csv"
    from stochastics.frequency.huc2 import detect_huc2

    region = detect_huc2(boundary(study, WHOLE_BASIN))
    rows, reason = nureg_comparison(fits, area_of, hours, region, model if trend else None)
    booted = model.draws is not None
    nureg = Table("arf_nureg.csv", ["scale", "area_mi2", "aep", "duration_hours", "family", "region", "aorc_arf", "nureg_arf", "difference",
                                    *(["aorc_lower", "aorc_upper"] if booted else [])], [
        f"generator: {SCRIPT}", f"information only, never graded: the record's ARF ({fitted}) against the NUREG/CR-7271 table the screening "
        f"analysis reduces with; difference = aorc_arf - nureg_arf; AEP 0.01 holds the AEP-{min(ARF_AEPS):g} fit",
        *([f"aorc_arf: the trend's central ARF (arf_trend.csv); aorc_lower, aorc_upper: the 5 and 95 % points of its {model.kept} kept "
           "whole-year bootstrap draws" if model.kept else "aorc_arf: the trend's central ARF (arf_trend.csv); aorc_lower, aorc_upper: the "
           "central factor, every bootstrap draw failed its fit"] if booted else ["aorc_arf: the trend's central ARF (arf_trend.csv)"] if trend else []),
        *(["nureg resolution: ±0.01, the half-width of the report figure's 0.02 colour bins it was digitized from; it publishes no sampling interval"]
          if trend else []),
        *(f"region: {warning}" for warning in region.warnings), *([f"na: {reason}"] if reason else [])])
    for r in rows:
        nureg.add(**{k: (num(round(v, 4)) if isinstance(v, float) else v) for k, v in r.items()})
    nureg.write(study.tables)
    progress.count(1, 1)


def run(study: SstStudy, progress=NO_PROGRESS, offline: bool = False) -> None:
    """Run the ``atlas14`` step: average Atlas 14 over each sub-basin, fit the ARF and write the tables.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts sub-basins.
    offline : bool, optional
        True reads the cached point tables only.
    """
    from stochastics.frequency import areal_average, fetch_point_table

    def fetch(latitude: float, longitude: float):
        return fetch_point_table(latitude, longitude, offline=offline)

    areas, scales = report_scales(study)
    hours = study.recipe.critical_duration_hours
    tables, aeps, volume, cells, size = {}, (), set(), 0, 0.0
    for done, name in enumerate(areas):
        average = areal_average(boundary(study, name), fetch)
        if hours not in average.durations_hours:
            raise ValueError(f"Atlas 14's point tables hold {', '.join(f'{h:g}' for h in average.durations_hours)}-hour depths; they cannot "
                             f"supply a critical duration of {hours:g} hours.")
        row = average.durations_hours.index(hours)
        tables[name] = (average.mean[row], average.lower[row], average.upper[row])
        aeps, size = average.aeps, average.cell_size_degrees
        volume.add(average.dataset["volume_version"])
        cells += len(average.weights) if study.basin_only or name != WHOLE_BASIN else 0
        progress.count(done + 1, len(areas))
    area_of = {scale: sum(areas[m] for m in names) for scale, names in scales.items()}

    fits, counts = record_arf_fits(study, area_of)
    model = record_arf_model(study, area_of)
    trend = model.trend is not None
    fitted = Table("arf_fit.csv", ["aep", "c", "a0_mi2", "rmse", "scales", *(["model"] if trend else [])], [
        f"generator: {SCRIPT}", "fit: ARF(A) = min(1, 1 - c log10(A / A0)), A in mi2, least squares through the record's ARF of every scale in arf.csv",
        *([model.settings_line(), "model: per-aep, fitted at each AEP alone; trend, c = c0 + c1 (z - z_0.1) fitted over every AEP together with one A0 "
           "(arf_trend.csv), the curve that reduces the point curves"] if trend else [])])
    for aep in ARF_AEPS:
        c, a0, rmse = fits[aep]
        fitted.add(aep=num(aep), c=num(round(c, 5)), a0_mi2=num(round(a0, 2)), rmse=num(round(rmse, 4)), scales=counts[aep], **({"model": "per-aep"} if trend else {}))
    if trend:
        c0, c1, a0, rmse = model.trend
        for aep in ARF_AEPS:
            c = c0 + c1 * (float(_z(aep)) - _rarest_z())
            fitted.add(aep=num(aep), c=num(round(c, 5)), a0_mi2=num(round(a0, 2)), rmse=num(round(rmse, 4)), scales=model.scales, model="trend")
        _write_trend(study, model)
    else:
        (study.tables / "arf_trend.csv").unlink(missing_ok=True)  # a trend table of an earlier run would describe a curve no longer used
    fitted.write(study.tables)


    table = Table("atlas14.csv", ["scale", "aep", "point_in", "point_lower_in", "point_upper_in", "arf", "mean_in", "lower_in", "upper_in"], [
        f"generator: {SCRIPT}",
        (f"source: {'; '.join(sorted(volume))}, annual maximum series, {hours:g}-hour depths and their 90 % limits, "
         f"{size:g}-degree cells, {cells} sub-basin cells"),
        "point: the area-weighted mean over the scale, of the mean and of each limit with the same weights (not the limits of the mean)",
        (f"arf: the trend's central ARF at the scale's area (arf_trend.csv); AEPs rarer than {min(ARF_AEPS):g} hold its value there; "
         "mean, lower, upper: point times arf" if trend else
         f"arf: arf_fit.csv at the scale's area; AEPs rarer than {min(ARF_AEPS):g} hold its fit; mean, lower, upper: point times arf")])
    for scale, names in scales.items():
        mean, lower, upper = scale_depths(tables, names, areas)
        for k, aep in enumerate(aeps):
            factor = model.factor(area_of[scale], aep)
            table.add(scale=scale, aep=num(aep), point_in=num(round(float(mean[k]), 3)), point_lower_in=num(round(float(lower[k]), 3)),
                      point_upper_in=num(round(float(upper[k]), 3)), arf=num(round(factor, 4)), mean_in=num(round(float(mean[k] * factor), 3)),
                      lower_in=num(round(float(lower[k] * factor), 3)), upper_in=num(round(float(upper[k] * factor), 3)))
    table.write(study.tables)
