"""Shared portable parent-law and prepared-support checks; no native imports."""

import numpy as np

__all__ = ["survivals", "validate_parent_support"]


def survivals(arrays, metadata):
    """Return event survivals implied by the declared event or annual probability scope.

    Under an annual scope (``annual-maximum`` or ``fixed-quota-annual``) an annual nonexceedance
    probability ``p`` converts to the event survival ``-log(p) / arrival_rate``, so a survival above
    one marks a year with no event; under an event scope the survival is read directly, or as one
    minus the parent probability.

    Parameters
    ----------
    arrays : Mapping[str, numpy.ndarray]
        The product's event arrays: ``annual_cdf_probability`` or ``parent_probability`` under an annual
        scope, ``parent_event_survival`` or ``parent_probability`` under an event scope.
    metadata : Mapping[str, object]
        The product metadata, with ``weight_scope`` and, under an annual scope, ``arrival_rate`` in events
        per year.

    Returns
    -------
    numpy.ndarray or None
        The event survival probabilities, one per event; None when an event-scope product carries neither array.
    """
    annual = metadata["weight_scope"] in ("annual-maximum", "fixed-quota-annual")
    if annual:
        p = arrays.get("annual_cdf_probability", arrays.get("parent_probability"))
        with np.errstate(divide="ignore"):
            return -np.log(p) / metadata["arrival_rate"]
    return arrays.get(
        "parent_event_survival", 1 - arrays["parent_probability"] if "parent_probability" in arrays else None
    )


def validate_parent_support(arrays, metadata, support=None):
    """Check magnitude law, alignment, source identity and both conditional probabilities.

    The checks cover the pattern identities against the prepared bands and catalog, the parent survivals
    against each band's parent interval (with a four-epsilon allowance at the bin boundaries, because the
    sampler forms survivals directly rather than as one minus a rounded CDF), the target depths against
    the declared parent quantile, the empty events of an annual draw, the catalog depths against each
    band's support and, with ``support``, every selected pair and its conditional probabilities against
    the prepared proposal support.

    Parameters
    ----------
    arrays : Mapping[str, numpy.ndarray]
        The product's event arrays (``pair_index``, ``storm_index``, ``placement_index``, ``band_index``,
        ``catalog_depth``, ``target_depth`` and the probability arrays); an empty annual event has index -1.
    metadata : Mapping[str, object]
        The product metadata: ``version``, ``weight_scope``, ``bands``, ``catalog``, ``pair_count``,
        ``parent``, ``below_threshold`` and, under an annual scope, ``arrival_rate``.
    support : Mapping[str, numpy.ndarray], optional
        The prepared support reference: ``rows`` (one row of eight columns per prepared pair, ascending
        in pair index), for a parent law other than GPD ``parent_depths`` and, under kNN pattern pairing
        (``metadata["pattern_pairing"] == "knn"``), ``conditional``: each active event's nominal and proposal
        conditional probabilities at its own magnitude. Required for a version 1.1 product; a version 1.0 product
        without it receives the identity-range and analytic-law checks only. Under kNN pairing a pattern is not
        confined to its alignment band, so the band-depth check does not apply.

    Raises
    ------
    ValueError
        If any identity, probability, depth or empty-event rule is violated, or the support reference
        is missing or malformed.
    """
    active = arrays["pair_index"] >= 0
    empty = ~active
    bands = metadata["bands"]
    ids = arrays["band_index"][active]
    if (
        np.any((ids < 0) | (ids >= len(bands)))
        or np.any(arrays["placement_index"][active] < 0)
        or np.any(
            (arrays["storm_index"][active] < 0) | (arrays["storm_index"][active] >= len(metadata["catalog"]["storms"]))
        )
    ):
        raise ValueError("Pattern identities are outside prepared support.")
    if np.any(arrays["pair_index"][active] >= metadata["pair_count"]):
        raise ValueError("Pair identities exceed prepared support.")
    parent = metadata["parent"]
    annual = metadata["weight_scope"] in ("annual-maximum", "fixed-quota-annual")
    if annual and metadata.get("below_threshold") not in ("zero-event", "scale"):
        raise ValueError("Unknown annual parent lower-tail policy.")
    if parent is not None:
        s = survivals(arrays, metadata)
        if np.any(np.isnan(s)) or np.any(s <= 0) or (not annual and np.any(s > 1)):
            raise ValueError("Invalid parent survival probabilities.")
        expected_active = (
            s <= 1 if annual and metadata["below_threshold"] == "zero-event" else np.ones(len(s), dtype=bool)
        )
        if not np.array_equal(active, expected_active):
            raise ValueError("Empty annual events disagree with parent probability.")
        aligned = np.minimum(s[active], 1)
        lower = np.array([b["parent_cdf_lower"] for b in bands])[ids]
        upper = np.array([b["parent_cdf_upper"] for b in bands])[ids]
        # Native draws form survival directly. Permit roundoff at bin boundaries,
        # but do not reconstruct rare survivals by subtracting a rounded CDF.
        if np.any(aligned < 1 - upper - 4 * np.finfo(float).eps) or np.any(
            aligned > 1 - lower + 4 * np.finfo(float).eps
        ):
            raise ValueError("Pattern alignment disagrees with the parent interval.")
        if parent["resolved_law"] == "gpd":
            threshold, scale, shape = parent["threshold"], parent["scale"], parent["hydrologic_shape"]
            if not np.isfinite([threshold, scale, shape]).all() or threshold < 0 or scale <= 0:
                raise ValueError("Invalid declared parent parameters.")
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                log = -np.log(s)
                expected = threshold + scale * (log if shape == 0 else np.expm1(shape * log) / shape)
            if not np.allclose(arrays["target_depth"][active], expected[active], rtol=2e-12, atol=1e-12):
                raise ValueError("Target depth does not match the declared parent quantile.")
            if "uncensored_gev_depth" in arrays and not np.allclose(
                arrays["uncensored_gev_depth"], expected, rtol=2e-12, atol=1e-12
            ):
                raise ValueError("Uncensored depth does not match the annual parent quantile.")
        elif support is not None:
            if (
                "parent_depths" not in support
                or support["parent_depths"].shape != (int(active.sum()),)
                or not np.allclose(arrays["target_depth"][active], support["parent_depths"], rtol=2e-12, atol=1e-12)
            ):
                raise ValueError("Generic parent quantile differs from the native replay reference.")
        if np.any(arrays["target_depth"][active] < 0) or (
            not annual and np.any(arrays["target_depth"][active] < parent["threshold"])
        ):
            raise ValueError("Target depth is outside physical parent support.")
    elif empty.any() or not np.array_equal(arrays["target_depth"], arrays["catalog_depth"]):
        raise ValueError("Plain SST cannot contain empty or parametric-scaled events.")
    if empty.any():
        if not annual:
            raise ValueError("Only annual draws may contain an empty event.")
        for key in ("pair_index", "storm_index", "placement_index", "band_index"):
            if np.any(arrays[key][empty] != -1):
                raise ValueError("Empty annual pattern identities must all be -1.")
        for key in ("catalog_depth", "target_depth", "multiplier", "peak_start_hours"):
            if key in arrays and np.any(arrays[key][empty] != 0):
                raise ValueError("Empty annual events must have zero rainfall and scaling.")
    minima = np.array(
        [b["minimum_catalog_depth"] if b["minimum_catalog_depth"] is not None else np.inf for b in bands]
    )[ids]
    maxima = np.array(
        [b["maximum_catalog_depth"] if b["maximum_catalog_depth"] is not None else -np.inf for b in bands]
    )[ids]
    paired = metadata.get("pattern_pairing") == "knn"
    # A band holds the pairs whose table depth lies in its support. The recorded depth is the pair's exact
    # (exact-order) peak, which on an FFT table differs from the table depth by round-off, so with a support
    # reference the band of each pair is checked through the reference's band index instead (below); without one
    # (a version 1.0 product) the recorded depths are checked against the bands.
    if not paired and support is None:
        depths = arrays["catalog_depth"][active]
        outside = np.flatnonzero((depths < minima) | (depths > maxima))
        if outside.size:
            first = int(outside[0])
            raise ValueError(f"Selected pattern depth is outside its alignment-band support: pair "
                             f"{int(arrays['pair_index'][active][first])} has depth {float(depths[first])!r}, outside "
                             f"band {int(ids[first])}'s [{float(minima[first])!r}, {float(maxima[first])!r}].")
    if metadata["version"] == "1.1" and support is None:
        raise ValueError("Prepared support reference is required.")
    if support is None:
        return  # v1.0 compatibility: identity-range and analytic-law checks only.
    rows = support.get("rows")
    if (
        rows is None
        or rows.ndim != 2
        or rows.shape[1] != 8
        or not np.isfinite(rows).all()
        or np.any(rows[:, :4] != np.floor(rows[:, :4]))
        or np.any(np.diff(rows[:, 0]) <= 0)
    ):
        raise ValueError("Invalid prepared support reference.")
    pair = arrays["pair_index"][active]
    positions = np.searchsorted(rows[:, 0], pair)
    if np.any(positions >= len(rows)) or not np.array_equal(rows[positions, 0], pair):
        raise ValueError("Pair is absent from prepared support.")
    matched = rows[positions]
    for column, key in enumerate(
        ("pair_index", "storm_index", "placement_index", "band_index", "catalog_depth", "peak_start_hours")
    ):
        if paired and key == "band_index":
            continue
        if key in arrays and not np.array_equal(arrays[key][active], matched[:, column]):
            raise ValueError("Pattern identity/depth disagrees with prepared support.")
    nominal = arrays.get("conditional_nominal_probability")
    proposal = arrays.get("conditional_proposal_probability")
    if nominal is None:
        nominal = proposal = arrays["conditional_storm_probability"] * arrays["conditional_placement_probability"]
    expected = matched[:, 6:]
    if paired:
        expected = support.get("conditional")
        if expected is None or expected.shape != (int(active.sum()), 2):
            raise ValueError("kNN pattern pairing needs each event's conditional probabilities in the support.")
    if (
        np.any(expected <= 0)
        or np.any(expected > 1)
        or not np.allclose(nominal[active], expected[:, 0], rtol=2e-13, atol=0)
        or not np.allclose(proposal[active], expected[:, 1], rtol=2e-13, atol=0)
    ):
        raise ValueError("Conditional probabilities disagree with prepared proposal support.")
