"""What the steps of a storm-transposition study share: table writing, the record's reductions, the storm laws' seasonal fit and the grid choice.

Tables are written with ``#`` provenance lines, LF line ends and shortest round-trip number text, and hold no run-dependent value (no time
stamp or timing), so a rerun on the same inputs reproduces them byte for byte.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from stochastics.study.sst import FALLBACK_GRID, PREFERRED_GRID
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

__all__ = [
    "BASIN_SCALE", "FILLED_SHARE_LIMIT", "FLOOR_IN", "HOURS", "NO_PROGRESS", "PRIMARY_WINDOW", "SCALE_GRID", "SCALE_REFINEMENTS", "WEIGHT_DEPTH_IN", "WEIGHT_HARMONICS", "Offset", "Table", "basin_storms", "catalog_blocks",
    "catalog_duration_check", "choose_normal", "data_valid", "day_of_year",
    "existing", "fit_tilt", "harmonics", "normal_covers", "normal_gap_share", "num", "omit", "poisson_interval", "read_commented_csv", "resolved_grid", "separable_least_squares", "stamp", "stored_grid", "trailing_sums", "water_years",
    "weibull_anchor_depths",
]

PRIMARY_WINDOW = (1980, 2024)
"""The comparison water years."""

HOURS = 72
"""The default storm duration and separation (the catalog's ``duration_hours`` and ``time_separation_hours``); a study's own is
``SstStudy.duration_hours``, the recipe's critical duration."""

FLOOR_IN = 1.0
"""The shallowest storm kept (inches)."""

WEIGHT_HARMONICS = 2
"""The default harmonics of the seasonal storm weight (log-linear in day of year); a study's own is ``recipe.storm_sampling.harmonics``."""

WEIGHT_DEPTH_IN = 2.0
"""The default basin depth above which the storm shares are matched; a study's own is ``recipe.storm_sampling.target_depth_in``."""


class _NoProgress:
    """A ``Progress`` that reports nothing, for a caller outside a run."""

    def count(self, completed: int, total: int) -> None:
        """Report nothing."""


NO_PROGRESS = _NoProgress()
"""The default ``progress`` of a function called outside a run."""


class Offset:
    """A stretch of a step's work: its counts, shifted onto the step's own total, so the step's count never goes back.

    Parameters
    ----------
    progress : Progress
        The step's progress.
    start : int
        The work done before this stretch.
    total : int
        The step's whole work.
    """

    def __init__(self, progress, start: int, total: int) -> None:
        self.progress, self.start, self.total = progress, start, total

    def count(self, completed: int, total: int) -> None:
        """Report ``completed`` of this stretch; its own ``total`` is not used.

        Parameters
        ----------
        completed : int
            The work done in this stretch; reported as ``start + completed`` of the step's whole work.
        total : int
            The stretch's own total, ignored.
        """
        self.progress.count(self.start + completed, self.total)


SCALE_GRID = 65
"""The log-spaced scales at which ``separable_least_squares`` first reads its profile."""


def _box_coefficients(design: np.ndarray, y: np.ndarray, lower: tuple[float, ...],
                      upper: tuple[float, ...]) -> tuple[np.ndarray, float]:
    """Return the coefficients in the box that minimize ``sum((design @ c - y) ** 2)``, and that sum.

    One coefficient is the clipped ratio. Two are the unconstrained solution where it lies in the box, otherwise the
    best of the four edges (each a clipped ratio): the minimum of a convex quadratic over a box is one of those.
    """
    if design.shape[1] == 1:
        g = design[:, 0]
        gg = float(g @ g)
        candidates = [(min(max(float(g @ y) / gg, lower[0]), upper[0]) if gg > 0.0 else lower[0],)]
    else:
        g1, g2 = design[:, 0], design[:, 1]
        s11, s12, s22, b1, b2 = float(g1 @ g1), float(g1 @ g2), float(g2 @ g2), float(g1 @ y), float(g2 @ y)
        candidates = []
        determinant = s11 * s22 - s12 * s12
        if determinant > 1e-12 * s11 * s22:
            inside = ((b1 * s22 - b2 * s12) / determinant, (b2 * s11 - b1 * s12) / determinant)
            if lower[0] <= inside[0] <= upper[0] and lower[1] <= inside[1] <= upper[1]:
                candidates.append(inside)
        if not candidates:
            for first in (lower[0], upper[0]):
                candidates.append((first, min(max((b2 - s12 * first) / s22, lower[1]), upper[1]) if s22 > 0.0 else lower[1]))
            for second in (lower[1], upper[1]):
                candidates.append((min(max((b1 - s12 * second) / s11, lower[0]), upper[0]) if s11 > 0.0 else lower[0], second))
    best, best_sum = None, math.inf
    for candidate in candidates:
        coefficients = np.array(candidate, dtype=np.float64)
        residual = design @ coefficients - y
        total = float(residual @ residual)
        if best is None or total < best_sum:
            best, best_sum = coefficients, total
    return best, best_sum


SCALE_REFINEMENTS = 24
"""The most grid intervals ``separable_least_squares`` refines, lowest first."""


def separable_least_squares(columns, y: np.ndarray, lower: Sequence[float], upper: Sequence[float], scale_lower: float,
                            scale_upper: float, scale_start: float, knots: Sequence[float] = ()) -> tuple[np.ndarray, float]:
    """Return the coefficients and the scale that minimize ``sum((columns(scale) @ c - y) ** 2)`` within bounds.

    The study's curves are linear in their coefficients once one positive scale is fixed (the area ``A0`` of an
    areal-reduction curve, the decay length of a correlation), so the fit separates: at each scale the bounded
    coefficients are solved exactly, which leaves a search in the scale alone. The profile is read at ``SCALE_GRID``
    log-spaced scales, at the start and at the knots. Between two knots the readings' local minima are found, a knot
    counting for the stretch on each side of it, and the grid interval on each side of such a minimum is refined by
    Numerics' bounded Brent search (``Numerics.Mathematics.Optimization.BrentSearch``), the lowest
    ``SCALE_REFINEMENTS`` intervals at most; no search spans a knot. Among sums equal to 12 digits the scale nearest
    the start is kept, so data that no scale explains better than another return the start.

    Parameters
    ----------
    columns : callable
        ``columns(scale)``, returning the design matrix: one row per observation, one or two columns.
    y : numpy.ndarray
        The observations, finite.
    lower, upper : collections.abc.Sequence of float
        The bounds of each coefficient.
    scale_lower, scale_upper : float
        The bounds of the scale, positive. Equal bounds fix the scale, and only the coefficients are fitted.
    scale_start : float
        The scale preferred among equal fits, inside its bounds.
    knots : collections.abc.Sequence of float, optional
        Scales at which the design has a kink (the areas of an areal-reduction fit); those outside the bounds are
        ignored.

    Returns
    -------
    coefficients : numpy.ndarray
        The fitted coefficients.
    scale : float
        The fitted scale.

    Raises
    ------
    ValueError
        If an observation or a design value is not finite, the design has more than two columns or does not match
        the bounds, a bound pair is out of order, the scale bounds are not positive, or the start lies outside them.
    """
    from pynumerics.optimization import BrentSearch  # noqa: PLC0415  (only a fitting step needs it)

    y = np.asarray(y, dtype=np.float64)
    low, high = tuple(float(v) for v in lower), tuple(float(v) for v in upper)
    scale_lower, scale_upper, scale_start = float(scale_lower), float(scale_upper), float(scale_start)
    if not np.isfinite(y).all():
        raise ValueError("The observations of a least-squares fit must be finite.")
    if len(low) != len(high) or any(not a <= b for a, b in zip(low, high, strict=True)):
        raise ValueError(f"The coefficient bounds must be ordered pairs; got {low} and {high}.")
    if not 0.0 < scale_lower <= scale_upper < math.inf:
        raise ValueError(f"The scale bounds must be positive and ordered; got [{scale_lower:g}, {scale_upper:g}].")
    if not scale_lower <= scale_start <= scale_upper:
        raise ValueError(f"The start {scale_start:g} lies outside the scale bounds [{scale_lower:g}, {scale_upper:g}].")

    def fit(log_scale: float) -> tuple[np.ndarray, float]:
        design = np.asarray(columns(min(max(math.exp(log_scale), scale_lower), scale_upper)), dtype=np.float64)
        if design.ndim != 2 or design.shape[1] not in (1, 2) or design.shape[1] != len(low) or design.shape[0] != y.size:
            raise ValueError(f"The design must hold one or two columns, one per coefficient bound, and one row per "
                             f"observation; got shape {design.shape} for {len(low)} bounds and {y.size} observations.")
        coefficients, total = _box_coefficients(design, y, low, high)
        if not math.isfinite(total):
            raise ValueError("The design of a least-squares fit must be finite.")
        return coefficients, total

    start = math.log(scale_start)
    if scale_lower == scale_upper:
        return fit(start)[0], scale_start
    inside = [math.log(float(knot)) for knot in knots if scale_lower < float(knot) < scale_upper]
    grid = np.unique(np.concatenate([np.linspace(math.log(scale_lower), math.log(scale_upper), SCALE_GRID), [start], inside]))
    sums = np.array([fit(float(point))[1] for point in grid])

    def level(a: float, b: float) -> bool:  # equal but for the rounding of the sums
        return abs(a - b) <= 1e-12 * max(a, b)

    lowest = float(sums.min())
    nearest = min((i for i in range(grid.size) if level(sums[i], lowest)), key=lambda i: (abs(grid[i] - start), i))
    best, best_sum = float(grid[nearest]), float(sums[nearest])
    ends = [0, *(int(np.searchsorted(grid, knot)) for knot in sorted(set(inside))), grid.size - 1]
    intervals = set()
    for first, final in zip(ends[:-1], ends[1:], strict=True):  # one stretch between knots, its ends included
        for i in range(first, final + 1):
            if ((i == first or sums[i] <= sums[i - 1] or level(sums[i], sums[i - 1]))
                    and (i == final or sums[i] <= sums[i + 1] or level(sums[i], sums[i + 1]))):
                intervals.update(pair for pair in ((i - 1, i), (i, i + 1)) if pair[0] >= first and pair[1] <= final
                                 and not level(sums[pair[0]], sums[pair[1]]))  # a level interval has no minimum to find
    for left, right in sorted(intervals, key=lambda pair: (min(sums[pair[0]], sums[pair[1]]), pair))[:SCALE_REFINEMENTS]:
        low_point, high_point = float(grid[left]), float(grid[right])
        refined = BrentSearch(lambda point: fit(float(np.ravel(point)[0]))[1], low_point, high_point,
                              relative_tolerance=math.sqrt(2.2e-16), absolute_tolerance=1e-11,
                              max_function_evaluations=200, compute_hessian=False, record_traces=False).minimize()
        point = min(max(float(refined.parameters[0]), low_point), high_point)
        total = fit(point)[1]
        if total < best_sum and not level(total, best_sum):
            best, best_sum = point, total
    scale = scale_start if best == start else min(max(math.exp(best), scale_lower), scale_upper)
    return fit(best)[0], scale


def num(value) -> str:
    """Format a number for CSV: shortest round-trip text, empty for missing.

    Parameters
    ----------
    value : float, int or None
        The number.

    Returns
    -------
    str
        A whole number below 1e15 as an integer, any other finite number as its shortest round-trip text, and an empty
        string for None, NaN or an infinity.
    """
    if value is None:
        return ""
    value = float(value)
    if not np.isfinite(value):
        return ""
    return repr(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def stamp(value) -> str:
    """Format a datetime as ISO text to the minute, empty for missing.

    Parameters
    ----------
    value : datetime-like or None
        The time.

    Returns
    -------
    str
        The time as ``YYYY-MM-DDTHH:MM``; an empty string for None or NaT.
    """
    if value is None or np.isnat(np.datetime64(value)):
        return ""
    return str(np.datetime64(value, "m"))


class Table:
    """Collect CSV rows and write them with ``#`` provenance lines.

    Parameters
    ----------
    name : str
        The file name.
    columns : sequence of str
        The column names.
    header : sequence of str
        The provenance lines.
    """

    def __init__(self, name: str, columns: Sequence[str], header: Sequence[str]):
        self.name, self.columns, self.header, self.rows = name, list(columns), list(header), []

    def add(self, **values) -> None:
        """Append one row; missing columns stay empty.

        Parameters
        ----------
        **values
            The row's cells by column name; each is written as ``str(value)``.

        Raises
        ------
        KeyError
            If a name is not one of the table's columns.
        ValueError
            If a cell holds a newline.
        """
        unknown = set(values) - set(self.columns)
        if unknown:
            raise KeyError(f"Unknown columns {sorted(unknown)} for {self.name}.")
        row = [str(values.get(c, "")) for c in self.columns]
        if any("\n" in cell for cell in row):
            raise ValueError(f"A cell of {self.name} holds a newline: {row}")
        self.rows.append(row)

    def text(self) -> str:
        """Return the file text (cells holding a comma or quote are quoted).

        Returns
        -------
        str
            The ``#`` provenance lines, the column names and the rows, LF line ends.
        """
        buffer = io.StringIO()
        for line in self.header:
            buffer.write(f"# {line}\n")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(self.columns)
        writer.writerows(self.rows)
        return buffer.getvalue()

    def write(self, directory: Path) -> Path:
        """Write the file (UTF-8, LF) and return its path.

        Parameters
        ----------
        directory : pathlib.Path
            The folder; it is created when missing.

        Returns
        -------
        pathlib.Path
            The written file.
        """
        path = Path(directory) / self.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.text().encode("utf-8"))
        return path


def catalog_blocks(path: Path):
    """Yield ``(index, storm, block)`` of every storm of a catalog blob, one block at a time, through the Stochastics reader.

    The reader decodes whatever payload the blob stores, so a step never reads blocks off the file itself. The block is the reader's
    reused buffer: copy it to keep it.

    Parameters
    ----------
    path : pathlib.Path
        The catalog blob.

    Yields
    ------
    index : int
        The storm's position in the catalog.
    storm : BlobStorm
        The storm's header entry.
    block : numpy.ndarray
        The storm's precipitation block, the reader's reused buffer.
    """
    from stochastics.catalog.blob import BlobStream

    for index, (storm, block) in enumerate(BlobStream(path, verify=False).blocks()):
        yield index, storm, block


def read_commented_csv(path: Path) -> list[dict[str, str]]:
    """Read a committed CSV with ``#`` provenance lines.

    Parameters
    ----------
    path : pathlib.Path
        The CSV file, UTF-8.

    Returns
    -------
    list of dict
        Each row, column name to cell text; the ``#`` lines are skipped.
    """
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def omit(directory: Path, *names: str) -> None:
    """Remove tables a run leaves out, so an earlier run's copy does not stand in for them.

    Parameters
    ----------
    directory : pathlib.Path
        The tables folder.
    *names : str
        The file names; a missing file is no error.
    """
    for name in names:
        (Path(directory) / name).unlink(missing_ok=True)


def existing(*paths: Path | None) -> list[Path]:
    """Return the paths that exist, a step's ``reads``.

    Parameters
    ----------
    *paths : pathlib.Path or None
        The candidate paths; None is skipped.

    Returns
    -------
    list of pathlib.Path
        The paths that exist, in the order given.
    """
    return [Path(p) for p in paths if p is not None and Path(p).exists()]


def water_years(stamps: np.ndarray) -> np.ndarray:
    """Return the October water year of every stamp (the calendar year it ends in).

    Parameters
    ----------
    stamps : numpy.ndarray
        The times, ``datetime64``.

    Returns
    -------
    numpy.ndarray
        Each stamp's water year: its calendar year, plus one from October on.
    """
    months = stamps.astype("datetime64[M]").astype(np.int64)
    year, month = months // 12 + 1970, months % 12 + 1
    return year + (month >= 10)


def trailing_sums(values: np.ndarray, hours: int) -> np.ndarray:
    """Return the trailing ``hours``-step sums (NaN before the first full window), sequentially summed.

    Parameters
    ----------
    values : numpy.ndarray
        The hourly series.
    hours : int
        The window, steps.

    Returns
    -------
    numpy.ndarray
        At each step the sum of the window ending there, from differences of one cumulative sum; all NaN for a series
        shorter than the window.
    """
    out = np.full(values.size, np.nan)
    if values.size < hours:
        return out
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    out[hours - 1:] = cumulative[hours:] - cumulative[:-hours]
    return out


def weibull_anchor_depths(ams: np.ndarray, anchors_t: np.ndarray) -> np.ndarray:
    """Return the observed anchor depths at the requested return periods (Weibull positions).

    Ranked descending with plotting positions ``p_r = r / (n + 1)``; the depth at
    annual exceedance probability ``1/T`` interpolates linearly on the Gumbel
    reduced variate between the bracketing order statistics. Every requested T
    must lie strictly inside the plotting-position range.

    Parameters
    ----------
    ams : numpy.ndarray
        The annual maxima.
    anchors_t : numpy.ndarray
        The return periods T, years.

    Returns
    -------
    numpy.ndarray
        The depth at each return period, in the annual maxima's units.

    Raises
    ------
    ValueError
        If a return period's ``1/T`` is not strictly inside the plotting positions.
    """
    sample = np.sort(np.asarray(ams, dtype=float))[::-1]
    n = len(sample)
    p = np.arange(1, n + 1) / (n + 1.0)
    y = -np.log(-np.log1p(-p))
    out = np.empty(len(anchors_t))
    for k, t in enumerate(np.asarray(anchors_t, dtype=float)):
        pt = 1.0 / t
        if not (p[0] < pt < p[-1]):
            raise ValueError(f"anchor T={t:g} (p={pt:g}) lies outside the plotting-position "
                             f"range [{p[0]:g}, {p[-1]:g}] of the {n}-year record")
        yt = -np.log(-np.log1p(-pt))
        out[k] = float(np.interp(yt, y[::-1], sample[::-1]))
    return out


def poisson_interval(count: int, confidence: float = 0.90) -> tuple[float, float]:
    """Return the exact (Garwood) two-sided interval of a Poisson mean from one count.

    Parameters
    ----------
    count : int
        The observed count.
    confidence : float, optional
        The interval's coverage. Default 0.90.

    Returns
    -------
    lower : float
        The lower limit of the mean; zero for a count of zero.
    upper : float
        The upper limit of the mean.
    """
    from pynumerics.special import inverse_lower_incomplete_gamma

    alpha = 1.0 - confidence
    lower = 0.0 if count == 0 else inverse_lower_incomplete_gamma(count, alpha / 2)
    upper = inverse_lower_incomplete_gamma(count + 1, 1 - alpha / 2)
    return float(lower), float(upper)


def basin_storms(stamps: np.ndarray, rain: np.ndarray, years: tuple[int, int] = PRIMARY_WINDOW,
                 hours: int = HOURS, floor: float = FLOOR_IN) -> list[dict]:
    """Return every declustered ``hours``-hour storm deeper than ``floor`` whose last step lies in ``years``.

    Windows are taken deepest first (ties by time); a taken window ending at step ``t`` excludes every window
    ending within ``hours - 1`` steps of ``t``, so no two storms share an hour.

    Parameters
    ----------
    stamps : numpy.ndarray
        The hourly end-of-interval stamps, ``datetime64``.
    rain : numpy.ndarray
        The hourly basin rain, inches.
    years : tuple of int, optional
        The first and last water years. Default ``PRIMARY_WINDOW``.
    hours : int, optional
        The storm duration and separation, steps. Default ``HOURS``.
    floor : float, optional
        The shallowest storm kept, inches. Default ``FLOOR_IN``.

    Returns
    -------
    list of dict
        Each storm in time order, with its ``water_year``, its ``first`` and ``last`` stamps, the ``month`` of its first
        step and its ``depth``, inches.
    """
    sums = trailing_sums(rain, hours)
    wy = water_years(stamps)
    inside = (wy >= years[0]) & (wy <= years[1]) & np.isfinite(sums) & (sums > floor)
    candidates = np.flatnonzero(inside)
    order = candidates[np.lexsort((candidates, -sums[candidates]))]
    blocked = np.zeros(rain.size, dtype=bool)
    storms = []
    for last in order.tolist():
        if blocked[last]:
            continue
        blocked[max(0, last - hours + 1):last + hours] = True
        first = last - hours + 1
        storms.append({"water_year": int(wy[last]), "first": stamps[first], "last": stamps[last],
                       "month": int(stamps[first].astype("datetime64[M]").astype(int) % 12 + 1),
                       "depth": float(sums[last])})
    storms.sort(key=lambda s: s["first"])
    return storms


def day_of_year(dates) -> np.ndarray:
    """Return the leap-free day of year (0 to 364) of datetimes; 29 February reads as 28 February.

    Parameters
    ----------
    dates : iterable of datetime.datetime
        The dates.

    Returns
    -------
    numpy.ndarray
        Each date's day of year, 0 for 1 January, with a leap year's days after February shifted back one.
    """
    out = []
    for d in dates:
        start = d.replace(month=1, day=1, hour=0, minute=0, second=0)
        k = (d - start).days
        out.append(58 if (d.month == 2 and d.day == 29) else (k - 1 if d.month > 2 and _leap(d.year) else k))
    return np.minimum(np.array(out, dtype=np.int64), 364)


def _leap(year: int) -> bool:
    """Return whether a year is a leap year."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def harmonics(days: np.ndarray, k: int = WEIGHT_HARMONICS) -> np.ndarray:
    """Return the ``(n, 2k)`` harmonic features cos(h t), sin(h t), h = 1..k, of leap-free days of year.

    Parameters
    ----------
    days : numpy.ndarray
        The leap-free days of year; t = 2 pi day / 365.
    k : int, optional
        The number of harmonics. Default ``WEIGHT_HARMONICS``.

    Returns
    -------
    numpy.ndarray
        The features, ``(n, 2k)``, cosine then sine for each harmonic in turn.
    """
    t = 2.0 * np.pi * np.asarray(days, dtype=float) / 365.0
    return np.column_stack([f(h * t) for h in range(1, k + 1) for f in (np.cos, np.sin)])


def fit_tilt(baseline: np.ndarray, weights: np.ndarray, target: np.ndarray, iterations: int = 100) -> np.ndarray:
    """Return theta of the exponential tilt exp(theta . phi) that moves the baseline's harmonic means onto ``target``.

    The minimum-KL projection of the weighted baseline sample (features ``baseline``, weights ``weights``) onto the
    moment constraints: Newton steps on the convex dual ``log sum w exp(theta . phi) - theta . target``.

    Parameters
    ----------
    baseline : numpy.ndarray
        The sample's features phi, ``(n, m)``.
    weights : numpy.ndarray
        The sample's baseline weights, ``(n,)``.
    target : numpy.ndarray
        The feature means to reach, ``(m,)``.
    iterations : int, optional
        The most Newton steps. Default 100; the steps stop once every mean is within 1e-12 of its target.

    Returns
    -------
    numpy.ndarray
        The tilt theta, ``(m,)``.
    """
    theta = np.zeros(baseline.shape[1])
    for _ in range(iterations):
        e = weights * np.exp(baseline @ theta)
        p = e / e.sum()
        mean = p @ baseline
        gradient = mean - target
        if np.max(np.abs(gradient)) < 1e-12:
            break
        centered = baseline - mean
        hessian = (centered * p[:, None]).T @ centered
        theta -= np.linalg.solve(hessian, gradient)
    return theta


FILLED_SHARE_LIMIT = 0.10
"""The share of the domain's data cells a named normal grid may hold as filled gaps (Atlas 14 over lakes or across a border, say);
the inputs gate warns on any and the grid is refused beyond it."""


def normal_gap_share(name: str, valid: np.ndarray | None, directory: Path) -> float | None:
    """Return the share of a normal grid's data-valid catalog cells that hold a filled gap, not a value of the grid's own source.

    Parameters
    ----------
    name : str
        The grid's name; the file is ``<name>.npz``.
    valid : numpy.ndarray or None
        The catalog's data-valid mask, rows x columns; None reads every cell.
    directory : pathlib.Path
        The study's normal grids folder.

    Returns
    -------
    float or None
        The share, 0 to 1; None when the grid does not exist.
    """
    path = Path(directory) / f"{name}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        gaps = data["gaps"] if "gaps" in data.files else ~np.isfinite(data["raw"])
    cells = np.ones(gaps.shape, dtype=bool) if valid is None else valid
    total = int(cells.sum())
    return float((gaps & cells).sum() / total) if total else 0.0


def normal_covers(name: str, valid: np.ndarray | None, directory: Path) -> bool:
    """Return whether a normal grid exists and has a value on every data-valid catalog cell.

    Parameters
    ----------
    name : str
        The grid's name; the file is ``<name>.npz``.
    valid : numpy.ndarray or None
        The catalog's data-valid mask, rows x columns; None accepts any existing grid.
    directory : pathlib.Path
        The study's normal grids folder.

    Returns
    -------
    bool
        True when the file exists and none of its gaps falls on a data-valid cell.
    """
    path = Path(directory) / f"{name}.npz"
    if not path.exists():
        return False
    with np.load(path) as data:
        gaps = data["gaps"] if "gaps" in data.files else ~np.isfinite(data["raw"])
    return bool(valid is None or not (gaps & valid).any())


def choose_normal(requested: str, valid: np.ndarray | None, directory: Path, preferred: str = PREFERRED_GRID) -> str:
    """Return the grid a choice names: ``default`` takes Atlas 14 (``preferred``) where it covers the catalog, otherwise the fallback.

    Parameters
    ----------
    requested : str
        The recipe's choice: ``none``, ``default`` or a grid's name.
    valid : numpy.ndarray or None
        The catalog's data-valid mask, rows x columns.
    directory : pathlib.Path
        The study's normal grids folder.
    preferred : str, optional
        The grid ``default`` tries first. Default ``PREFERRED_GRID``.

    Returns
    -------
    str
        ``none``, the named grid, or under ``default`` the first of ``preferred`` and ``FALLBACK_GRID`` that covers the
        catalog.

    Raises
    ------
    FileNotFoundError
        If a named grid is missing or does not cover the catalog, or under ``default`` neither grid does.
    """
    if requested == "none":
        return requested
    if requested != "default":
        share = normal_gap_share(requested, valid, directory)
        if share is None or share > FILLED_SHARE_LIMIT:
            raise FileNotFoundError(f"The normal grid {requested} is missing or does not cover the catalog: "
                                    f"filled gaps on more than {FILLED_SHARE_LIMIT:.0%} of its data cells.")
        return requested
    for name in (preferred, FALLBACK_GRID):
        if normal_covers(name, valid, directory):
            return name
    raise FileNotFoundError(f"No normal grid covers the catalog in {directory}: run the normal_grid step, or choose normal_grid none.")


def catalog_duration_check(study: SstStudy, storms) -> None:
    """Refuse a critical duration the catalog's blocks cannot supply: longer than its longest storm block.

    A catalog whose storms are the critical duration (one may lack an hour) is measured by whole blocks, and one of longer blocks by
    each pair's deepest window (``measure.critical_steps``), which also refuses a duration that is not a whole number of steps.

    Parameters
    ----------
    study : SstStudy
        The study.
    storms : sequence of BlobStorm
        The catalog's header entries.

    Raises
    ------
    ValueError
        If every storm block is shorter than the critical duration.
    """
    hours = study.recipe.critical_duration_hours
    longest = max(s.steps * s.step_hours for s in storms)
    if hours > longest:
        raise ValueError(f"The critical duration of {hours:g} hours is longer than the catalog's longest storm block, {longest:g} hours, so the "
                         f"catalog cannot supply it. Choose a critical duration of at most {longest:g} hours, or a catalog of longer blocks.")


def data_valid(study: SstStudy) -> np.ndarray:
    """Return the catalog's data-valid mask, rows x columns; every cell of a blob that stores none.

    Parameters
    ----------
    study : SstStudy
        The study; its catalog blob is read.

    Returns
    -------
    numpy.ndarray
        True on each cell the catalog marks as holding data, rows x columns.
    """
    from stochastics.catalog.blob import read_blob_header

    if not Path(study.catalog).exists() or not Path(study.catalog).stat().st_size:
        from stochastics.study.sst_steps.measure import catalog_grid

        return catalog_grid(study)[1]  # before the catalog is built: the cells its sampling map samples
    header = read_blob_header(study.catalog)
    span, g = header.data_valid, header.grid
    if span is None:
        return np.ones((g.rows, g.columns), dtype=bool)
    return np.fromfile(study.catalog, dtype="<f8", count=span.count, offset=header.payload_offset + span.offset).reshape(g.rows, g.columns) != 0.0


def resolved_grid(study: SstStudy) -> str:
    """Return the normal grid the study's recipe resolves to; ``none`` for the catalog as found.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str
        The grid's name, as ``choose_normal`` resolves the recipe's ``normal_grid``.

    Raises
    ------
    FileNotFoundError
        If the chosen grid is missing or does not cover the catalog.
    """
    grid = study.recipe.normal_grid
    return choose_normal(grid.name, data_valid(study), study.normals, grid.preferred)


def stored_grid(grid: str) -> str:
    """Return the name a resolved grid's work files carry: the catalog as found is ``source``.

    Parameters
    ----------
    grid : str
        The resolved grid, ``none`` for the catalog as found.

    Returns
    -------
    str
        ``source`` for ``none``, otherwise the grid's own name.
    """
    return "source" if grid == "none" else grid
