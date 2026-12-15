"""The opt-in gate of the experimental methods (RG-01).

The complete-year smaller-sample intervals, the circular year jackknife and the fixed-threshold fitted parent fail their
coverage checks, and the grown transposition domain (GROW) fails a line of its verification. They are refused by default
and allowed only when the caller opts in (``experimental=True``), which every product they make records as
``"experimental": true``. A method in neither ``EXPERIMENTAL_METHODS`` nor ``EXPERIMENTAL_DOMAIN_METHODS`` is not gated.
"""

from __future__ import annotations

__all__ = ["EXPERIMENTAL_DOMAIN_METHODS", "EXPERIMENTAL_METHODS", "require_experimental"]

EXPERIMENTAL_METHODS: tuple[str, ...] = ("smaller-sample", "jackknife", "fitted-parent")
"""The gated methods: the complete-year smaller sample, the circular year jackknife and the fixed-threshold parent."""

EXPERIMENTAL_DOMAIN_METHODS: tuple[str, ...] = ("grow",)
"""The gated domain methods: the grown domain (``domain.method: grow``), and with it the regional parent read on it."""

_OPT_IN_HINTS: dict[str, str] = {
    "jackknife": "opt in with the keyword experimental=True or, in a study file, with "
                 "uncertainty: {method: jackknife, experimental: true}",
    "fitted-parent": "opt in with the keyword experimental=True or, in a study file, with "
                     "parent: {kind: catalog-poisson-gpd, experimental: true}",
    "smaller-sample": "opt in with the keyword experimental=True (a study file has no smaller-sample form)",
    "grow": "opt in with the keyword experimental=True (DomainSettings) or, in a study file, with "
            "domain: {method: grow, experimental: true}",
}
"""Each gated method's opt-in: the Python keyword, and the study-file mapping where the method has one."""


def _qualification_status(method: str) -> str:
    """Return the ``QUALIFICATION_STATUS`` of a gated method's class (imported late: the classes import this module)."""
    if method == "grow":
        from stochastics.recipe.study import GROW_QUALIFICATION

        return GROW_QUALIFICATION
    if method == "smaller-sample":
        from stochastics.uncertainty.smaller_sample import CompleteYearRainfallSmallerSample as gated
    elif method == "jackknife":
        from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife as gated
    else:
        from stochastics.uncertainty.fitted_parent import FixedThresholdRainfallParent as gated
    return gated.QUALIFICATION_STATUS


def require_experimental(method: str, experimental: bool) -> None:
    """Refuse a gated method unless the caller opted in with ``experimental=True``.

    Parameters
    ----------
    method : str
        The method: ``smaller-sample``, ``jackknife``, ``fitted-parent`` and the domain method ``grow`` are gated; any
        other method passes.
    experimental : bool
        The caller's opt-in.

    Raises
    ------
    TypeError
        When ``method`` is not a string or ``experimental`` is not a bool.
    ValueError
        When ``method`` is gated and ``experimental`` is False; the message names the method, its
        ``QUALIFICATION_STATUS`` and the method's own opt-in: the keyword ``experimental=True`` and, in a study
        file, ``uncertainty: {method: jackknife, experimental: true}`` (jackknife) or
        ``parent: {kind: catalog-poisson-gpd, experimental: true}`` (fitted-parent) or
        ``domain: {method: grow, experimental: true}`` (grow); smaller-sample has the keyword only.
    """
    if not isinstance(method, str):
        raise TypeError(f"method must be a string; got {method!r}.")
    if not isinstance(experimental, bool):
        raise TypeError(f"experimental must be True or False; got {experimental!r}.")
    if experimental or method not in EXPERIMENTAL_METHODS + EXPERIMENTAL_DOMAIN_METHODS:
        return
    if method in EXPERIMENTAL_DOMAIN_METHODS:
        raise ValueError(f"The {method} domain method is experimental (qualification status "
                         f"{_qualification_status(method)!r}: it fails a line of its verification) and is refused by default; "
                         f"{_OPT_IN_HINTS[method]}; the products record the flag.")
    raise ValueError(f"The {method} uncertainty method is experimental (qualification status "
                     f"{_qualification_status(method)!r}: it fails its coverage checks) and is refused by default; "
                     f"{_OPT_IN_HINTS[method]}; the products record the flag.")
