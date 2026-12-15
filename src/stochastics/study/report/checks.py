"""The grading of the report templates: a rule per diagnostic, thresholds as settings, and a fix for every flag.

A template supplies its rules and a settings dataclass of (warn, fail) pairs, one field per rule's metric. ``evaluate`` grades a run's metrics, and a flagged check
carries the fix its rule computes from the recipe. ``load_settings`` overrides thresholds from a JSON file and refuses an unknown name. A metric missing from a run gives
``na``: the report says the check could not be made and does not count it as passed, and ``verdict`` will not call such a run ready. The rules named ``optional`` belong to
a choice the run may not have made, so without their metric they are left out. The module reads no data, so each rule can be tested on its own.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

__all__ = ["FAIL", "INFO", "NOT_AVAILABLE", "ORDER", "PASS", "WARN", "Check", "Rule", "evaluate", "grade", "load_settings", "settings_from_dict", "summary", "verdict"]

PASS = "pass"
"""The status of a check within its limits."""

WARN = "warn"
"""The status of a check past its warning limit."""

FAIL = "fail"
"""The status of a check past its failing limit."""

NOT_AVAILABLE = "na"
"""The status of a check whose metric the run does not have."""

INFO = "info"
"""The status of a check shown for information only: its value is on the page, but it is not graded and never moves the banner."""

ORDER = {FAIL: 0, WARN: 1, NOT_AVAILABLE: 2, PASS: 3, INFO: 4}
"""The order of a scorecard: what needs attention first."""


@dataclass(frozen=True)
class Check:
    """One graded diagnostic.

    Parameters
    ----------
    key : str
        The rule's key.
    section : str
        The anchor of the report part the check belongs to.
    title : str
        The check's name on the page.
    status : str
        One of ``PASS``, ``WARN``, ``FAIL``, ``NOT_AVAILABLE`` and ``INFO``.
    value : str
        The value as the page shows it.
    limit : str
        The limits as the page shows them.
    meaning : str
        What a flag on this check means.
    fix : str
        What to do about a flag; empty for a check that is not flagged.
    """

    key: str
    section: str
    title: str
    status: str
    value: str
    limit: str
    meaning: str
    fix: str


@dataclass(frozen=True)
class Rule:
    """A check's definition.

    Parameters
    ----------
    key : str
        The check's key.
    section : str
        The anchor of the report part the check belongs to.
    title : str
        The check's name on the page.
    metric : str
        The key of the run's metrics and the settings field of the (warn, fail) limits.
    template : str
        A format string for the value.
    meaning : str
        What a flag on this check means.
    fix : collections.abc.Callable
        Returns what to do about a flag, given the run's recipe.
    low_is_bad : bool, optional
        True when a value below the limits is the flagged side. Default False.
    informational : bool, optional
        True for a check shown for information only: ``evaluate`` gives it ``INFO``, never a warning or fail. Default False.
    """

    key: str
    section: str
    title: str
    metric: str
    template: str
    meaning: str
    fix: Callable[[Any], str]
    low_is_bad: bool = False
    informational: bool = False


def _pair(name: str, value: object) -> tuple[float, float]:
    """Return one threshold entry as two floats, or refuse it by name."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Threshold {name} must be a (warn, fail) pair; got {value!r}.")
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Threshold {name} must hold two numbers; got {value!r}.") from error


def load_settings(settings_type: type, path: str | Path | None) -> Any:
    """Return a settings dataclass's defaults overridden by a JSON file.

    Parameters
    ----------
    settings_type : type
        The settings dataclass of (warn, fail) pairs.
    path : str or pathlib.Path or None
        A JSON object of threshold names and two-item lists. None returns the defaults.

    Returns
    -------
    object
        An instance of ``settings_type``.

    Raises
    ------
    ValueError
        If a name is not a field of ``settings_type``, or a value is not a pair of numbers.
    """
    if path is None:
        return settings_type()
    return settings_from_dict(settings_type, json.loads(Path(path).read_text("utf-8")))


def settings_from_dict(settings_type: type, document: dict) -> Any:
    """Return a settings dataclass's defaults overridden by a mapping, such as a study file's ``checks`` block.

    Parameters
    ----------
    settings_type : type
        The settings dataclass of (warn, fail) pairs.
    document : dict
        Threshold names and two-item lists.

    Returns
    -------
    object
        An instance of ``settings_type``.

    Raises
    ------
    ValueError
        If the document is not a mapping, a name is not a field of ``settings_type``, or a value is not a pair of numbers.
    """
    if not isinstance(document, dict):
        raise ValueError(f"The check thresholds must be a JSON object; got {document!r}.")  # noqa: TRY004 - a study file's error is a ValueError
    unknown = set(document) - {f.name for f in fields(settings_type)}
    if unknown:
        raise ValueError(f"Unknown check thresholds: {sorted(unknown)}.")
    return settings_type(**{k: _pair(k, v) for k, v in document.items()})


def grade(value: float | None, limits: tuple[float, float], low_is_bad: bool) -> str:
    """Return a value's grade against its limits.

    Parameters
    ----------
    value : float or None
        The metric. None or a non-finite value grades ``NOT_AVAILABLE``.
    limits : tuple of float
        The (warn, fail) limits.
    low_is_bad : bool
        True when a value below the limits is the flagged side.

    Returns
    -------
    str
        ``PASS``, ``WARN``, ``FAIL`` or ``NOT_AVAILABLE``.
    """
    if value is None or not math.isfinite(value):
        return NOT_AVAILABLE
    warn, fail = limits
    if low_is_bad:
        return FAIL if value < fail else WARN if value < warn else PASS
    return FAIL if value > fail else WARN if value > warn else PASS


def _ordered(rule: Rule, limits: tuple[float, float]) -> tuple[float, float]:
    """Return a rule's limits, refusing a pair that puts the failing limit before the warning limit."""
    warn, fail = limits
    if (warn < fail) if rule.low_is_bad else (warn > fail):
        raise ValueError(f"Threshold {rule.metric} is inverted: warn {warn:g}, fail {fail:g}.")
    return limits


def evaluate(rules: Sequence[Rule], metrics: dict[str, float], recipe: Any, settings: Any, optional: Sequence[str] = ()) -> list[Check]:
    """Return every rule's check of a run, with the fix of each flag.

    Parameters
    ----------
    rules : sequence of Rule
        The template's rules.
    metrics : dict
        The run's metric values; a metric that is absent grades ``NOT_AVAILABLE``.
    recipe : object
        The run's recipe, which each rule's fix reads.
    settings : object
        A dataclass with a (warn, fail) field for each rule's metric.
    optional : sequence of str, optional
        Keys of rules left out when their metric is absent. Default none.

    Returns
    -------
    list of Check
        One check per rule that applies.

    Raises
    ------
    ValueError
        If a rule's limits are inverted.
    """
    results = []
    for rule in rules:
        if rule.key in optional and rule.metric not in metrics:
            continue
        limits = _ordered(rule, getattr(settings, rule.metric))
        value = metrics.get(rule.metric, math.nan)
        status = grade(value, limits, rule.low_is_bad)
        shown = rule.template.format(value) if status != NOT_AVAILABLE else "not available"
        side = "under" if rule.low_is_bad else "over"
        limit = f"warn {side} {limits[0]:g}" + (f", fail {side} {limits[1]:g}" if math.isfinite(limits[1]) else "")
        if rule.informational:
            status, limit = INFO, "information only, not graded"
        results.append(Check(rule.key, rule.section, rule.title, status, shown, limit,
                             rule.meaning.replace("{value}", shown), rule.fix(recipe) if status in (WARN, FAIL) else ""))
    return results


def _counted(count: int, noun: str) -> str:
    """Return a count with its noun in the right number."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def verdict(checks: Sequence[Check]) -> tuple[str, str, str]:
    """Return a run's banner.

    Red with any failed check. Otherwise amber when any check could not be made, or when no check was made at all, whatever passed. Otherwise amber with warnings. Green
    only when every check passed, none was unavailable, and at least one was made.

    Parameters
    ----------
    checks : sequence of Check
        The run's checks.

    Returns
    -------
    tuple of str
        The state (``red``, ``amber`` or ``green``), the headline and the detail. ``INFO`` checks do not count.
    """
    checks = [c for c in checks if c.status != INFO]
    counts = summary(checks)
    failed, warned, missing, passed = counts[FAIL], counts[WARN], counts[NOT_AVAILABLE], counts[PASS]
    if failed:
        first = next(c for c in sorted(checks, key=lambda c: ORDER[c.status]) if c.status == FAIL)
        return ("red", "Not ready for production", f"{_counted(failed, 'check')} failed, so do not use these results for design yet. "
                f"Start with “{first.title}”: the scorecard below gives its next step.")
    if missing or not passed and not warned:
        if not checks:
            return "amber", "Not fully assessed", "No check was made, so this run is not cleared."
        review = f" Review {_counted(warned, 'warning')} too." if warned else ""
        return ("amber", "Not fully assessed", f"{missing} of {len(checks)} checks could not be made, so this run is not cleared; "
                f"the scorecard says why each was not made.{review}")
    if warned:
        return "amber", "Ready with review", f"No check failed. A reviewer should judge {_counted(warned, 'warning')} before production; each names its next step."
    return "green", "Ready for production", f"All {passed} checks passed."


def summary(checks: Sequence[Check]) -> dict[str, int]:
    """Return the number of checks of each status.

    Parameters
    ----------
    checks : sequence of Check
        The run's checks.

    Returns
    -------
    dict
        Each of ``FAIL``, ``WARN``, ``PASS`` and ``NOT_AVAILABLE`` to its count.
    """
    return {status: sum(1 for c in checks if c.status == status) for status in (FAIL, WARN, PASS, NOT_AVAILABLE)}
