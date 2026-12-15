"""The helpers the frequency recipe generators share.

``_cumulative`` and ``_normalized`` are the declared-order pool normalization, ``_checked_magnitudes`` inverts
probabilities through one curve, ``_ensemble_sha256`` is the persisted-ensemble digest of an uncertain curve, and
``_knowledge_slots`` maps the knowledge-uncertainty slots onto their consumers and streams; ``_stream_uniforms``,
``_template_pools`` and ``_draw_templates`` are the stream tables and the weighted, month-eligible template
draw the rainfall-frequency and rainfall single-quantile generators share.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np

from stochastics._dotnet import DOTNET_NAN
from stochastics.frequency.curve import FrequencyCurve
from stochastics.knowledge.outer_loop import PercentileConsumer, RowSlot
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe.model import PatternSummaryTable
from pynumerics.multivariate import Multinomial


def _cumulative(weights: Sequence[float], field: str) -> tuple[np.ndarray, np.ndarray]:
    """Normalize in declared order, as the season and pattern pools are."""
    total = 0.0
    for weight in weights:
        total += float(weight)
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{field} must have a finite positive total weight.")
    normalized = np.array([float(w) / total for w in weights])
    running = 0.0
    cumulative = np.empty(len(normalized))
    for i, weight in enumerate(normalized):
        running += float(weight)
        cumulative[i] = running
    cumulative[-1] = 1.0
    return normalized, cumulative


def _normalized(pmf: np.ndarray) -> np.ndarray:
    """Return a monthly PMF divided by its declared-order sum, the recipe's ``seasonality`` row."""
    total = 0.0
    for value in pmf.tolist():
        total += value
    return np.array([value / total for value in pmf.tolist()], dtype=np.float64)


def _checked_magnitudes(distribution, probabilities: np.ndarray, skipped: np.ndarray | None = None) -> np.ndarray:
    """Invert probabilities through one curve, refusing a table that does not cover a routed one or a bad quantile.

    A skipped event is never routed: it needs no table coverage and holds the table's end node.
    """
    from stochastics.apply.frequency import _table_magnitudes
    return _table_magnitudes(distribution, probabilities, skipped)


def _ensemble_sha256(curve: FrequencyCurve) -> str:
    """Return the persisted-ensemble digest of an uncertain curve.

    An imported ensemble is identified by its own digest (``ensemble_digest``). A
    drawn ensemble is identified by its recorded rows: SHA-256 over ``stored-frequency-parameter-sets-v1`` and a NUL,
    the little-endian uint64 row count, then per row the uint64 value count, the values, the fitness and the weight
    as little-endian float64. Drawn rows are recorded with the fitness ``double.NaN`` and the weight 0.
    """
    if curve.imported_ensemble is not None:
        return curve.ensemble_digest
    rows = np.asarray(curve.results.parameter_sets, dtype=np.float64)
    digest = hashlib.sha256(b"stored-frequency-parameter-sets-v1\0")
    digest.update(np.asarray([rows.shape[0]], dtype="<u8").tobytes())
    for row in rows:
        digest.update(np.asarray([row.size], dtype="<u8").tobytes())
        digest.update(np.ascontiguousarray(row, dtype="<f8").tobytes())
        digest.update(np.asarray([DOTNET_NAN, 0.0], dtype="<f8").tobytes())
    return digest.hexdigest()


def _knowledge_slots(slot_entries: dict, mode: str) -> tuple[list[PercentileConsumer], list[RowSlot]]:
    """Return the epistemic consumers and row slots the model's realization-cadence slots name.

    A percentile slot's column sorts at its consumer, the slot name without a ``.Percentile`` suffix
    (``StartingPool:{token}.Percentile`` at ``StartingPool:{token}``; ``ReservoirSrf:{token}``,
    ``JunctionRating:{token}`` and ``JunctionLoss:{token}`` are their own consumers). A row slot named
    ``<prefix>.Row`` picks curve-ensemble variants from the stream ``<prefix>.Uncertainty``
    (``PoolCurveSource``); every other row slot walks its weights at ``<slot>.Uncertainty``
    (``ParameterEnsembleBinding.MapEnsembleRows``, the ``Parameters`` slot).
    """
    consumers, rows = [], []
    for name, entry in slot_entries.items():
        if entry["cadence"] != "realization":
            continue
        if mode == "PointEstimate":
            raise ValueError(f"Slot {name!r} is a realization-cadence {entry['kind']} slot; a PointEstimate recipe "
                             "carries none (run Predictive or FullUncertainty).")
        if entry["group"]:
            raise ValueError(f"Realization-cadence slot {name!r} cannot belong to a group.")
        if entry["kind"] == "percentile":
            consumers.append(PercentileConsumer(name.removesuffix(".Percentile"), name))
        elif entry["kind"] == "row":
            if name.endswith(".Row"):
                rows.append(RowSlot(name, name.removesuffix(".Row") + ".Uncertainty", entry["row_count"],
                                    method="pool"))
            else:
                rows.append(RowSlot(name, name + ".Uncertainty", entry["row_count"],
                                    tuple(float(w) for w in entry["row_weights"]), "weighted"))
        else:
            raise ValueError(f"Slot {name!r} is a realization-cadence {entry['kind']} slot; realization-cadence "
                             "slots are percentile or row slots.")
    return consumers, rows


FREQUENCY_CURVE_SLOT = "FrequencyCurve"
"""The percentile slot a tabular frequency curve is realized at in the knowledge modes (``pct__FrequencyCurve``).

The slot name is the curve's consumer name in the epistemic design, so its Latin-hypercube column is the one the
curve's consumer is assigned; a declared slot adds no consumer.
"""


def _check_frequency_curve_slot(tabular: bool, consumers: list[PercentileConsumer]) -> None:
    """Refuse a tabular curve without its declared ``FrequencyCurve`` slot, and the slot without a tabular curve.

    Called with the consumers ``_knowledge_slots`` returned (a PointEstimate recipe has none: its tabular curve is a
    ``StoredPointMedian`` and the realization-cadence slot is refused there).
    """
    declared = any(c.consumer == FREQUENCY_CURVE_SLOT for c in consumers)
    if tabular and not declared:
        raise ValueError("A tabular frequency curve is realized at the model's declared FrequencyCurve percentile "
                         "slot (pct__FrequencyCurve); the random-slots declaration carries none.")
    if declared and not tabular:
        raise ValueError("The FrequencyCurve percentile slot realizes a tabular frequency curve; this curve is not "
                         "tabular.")


_INT32_MAX = 2**31 - 1


def _stream_uniforms(master_seed: int, name: str, layout: str, realizations: int, per_realization: int) -> np.ndarray:
    """Return a stream's uniforms of every event, in event order, in a stream layout.

    ``stochastics-single-pass-v1``: one table of ``realizations * per_realization`` draws at ``derive_seed(master, name)``.
    ``stochastics-full-uncertainty-v1``: one generator per realization, seeded from the stream's seed vector
    (``Next(1, int.MaxValue)``), each drawing ``per_realization`` doubles.
    """
    if layout != "stochastics-full-uncertainty-v1":
        return MersenneTwister(derive_seed(master_seed, name)).next_doubles(realizations * per_realization)
    vector = MersenneTwister(derive_seed(master_seed, name)).next_integers(1, _INT32_MAX, realizations)
    return np.concatenate([MersenneTwister(int(seed)).next_doubles(per_realization) for seed in vector.tolist()])


def _template_pools(patterns: PatternSummaryTable, pmf: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return each month's eligible patterns and their declared-order weight CDF (empty for a month without one).

    With ``pmf`` (the configured month PMF), a positive-weight month without an eligible pattern is refused; with
    None (a seasonality source decides the months) the refusal waits for a month a realization actually draws.
    """
    pools = []
    for month in range(12):
        eligible = np.flatnonzero(patterns["eligible_months"][:, month])
        if pmf is not None and pmf[month] > 0 and not len(eligible):
            raise ValueError(f"patterns have no positive-weight entry eligible for month {month + 1}.")
        cdf = _cumulative(patterns["weight"][eligible], "pattern weights")[1] if len(eligible) else np.empty(0)
        pools.append((eligible, cdf))
    return pools


def _draw_templates(month_values: np.ndarray, pools: list[tuple[np.ndarray, np.ndarray]],
                    uniforms: np.ndarray) -> np.ndarray:
    """Draw each event's pattern by weight among the patterns eligible in its month, month by month.

    Event e reads its own ``Patterns`` uniform ``uniforms[e]``; the events of a month are inverted through that
    month's pool CDF in one call.
    """
    pattern_ids = np.empty(len(month_values), dtype=np.int32)
    for month in range(1, 13):
        rows = np.flatnonzero(month_values == month)
        if rows.size:
            eligible, cdf = pools[month - 1]
            if not len(eligible):
                raise ValueError(f"patterns have no positive-weight entry eligible for month {month}, which a "
                                 "seasonality realization draws.")
            pattern_ids[rows] = eligible[Multinomial.categorical_indices(cdf, uniforms[rows])]
    return pattern_ids
