"""Degenerate inputs of the frequency-curve post-processor are refused by name, never by a NumPy or index error."""

import warnings

import numpy as np
import pytest

from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable


def _annual_table(values, years, year_count, *, log_weight=None, scope="iid-event"):
    values = np.asarray(values, dtype=np.float64)
    return EventTable.from_arrays(values, np.ones(values.size), year_id=np.asarray(years, dtype=np.int64),
                                  log_weight=log_weight, weight_scope=scope, normalization="none",
                                  synthetic_years=year_count)


@pytest.mark.parametrize("measure", [measures.StratifiedAnnual(), measures.PoissonEvents(), measures.AnnualMaximum(),
                                     measures.EnumeratedPairs()], ids=lambda m: type(m).__name__)
def test_an_empty_event_table_is_refused_by_name(measure):
    scope = {"PoissonEvents": "iid-event", "AnnualMaximum": "annual-maximum"}.get(type(measure).__name__)
    table = (_annual_table([], [], 4, scope=scope) if scope else EventTable.from_arrays(np.empty(0), np.empty(0)))
    with pytest.raises(ValueError, match="holds no events"):
        assemble(table, measure, levels=[1.0], aeps=[0.5])


def test_poisson_events_with_every_year_dropped_names_the_missing_policy():
    """Every year holds a missing response, so renormalize_within_bin leaves no year to read."""
    table = _annual_table([np.nan, np.nan], [0, 1], 2)
    with pytest.raises(ValueError, match="no synthetic year.*renormalize_within_bin"):
        assemble(table, measures.PoissonEvents(), levels=[2.0], aeps=[0.5])


@pytest.mark.parametrize("measure,scope", [(measures.PoissonEvents(normalization="self-normalized"), "iid-event"),
                                           (measures.AnnualMaximum(normalization="self-normalized"),
                                            "annual-maximum")], ids=["PoissonEvents", "AnnualMaximum"])
def test_self_normalized_read_of_unrepresentable_weights_raises_no_numpy_warning(measure, scope):
    """exp(800) overflows: the ordinary alternative is 0 where no weighted year exceeds, without inf * 0."""
    table = _annual_table([1.0, 2.0, 3.0, 4.0], [0, 1, 2, 3], 4, log_weight=np.array([800.0, 0.0, 0.0, 0.0]),
                          scope=scope)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        curve = assemble(table, measure, levels=[2.0], aeps=[0.5])
    assert np.all(np.isfinite(curve.aep_at_level))
    assert float(curve.aep_at_level[0, 0]) == 0.0  # the one weighted year (maximum 1) does not exceed 2


@pytest.mark.parametrize("name", ["lambda_basin", "realization_lambda", "event_lambda"])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_an_infinite_rate_is_refused_at_construction(name, value):
    """NaN is the table's "no rate"; an infinite rate is an input error, not a table without a rate."""
    rate = {"lambda_basin": value, "realization_lambda": [value], "event_lambda": [value, 1.0, 1.0]}[name]
    with pytest.raises(ValueError, match=f"{name}.*finite"):
        EventTable.from_arrays(np.array([1.0, 2.0, 3.0]), np.full(3, 1.0 / 3.0), **{name: rate})


def test_a_table_without_a_rate_keeps_nan():
    table = EventTable.from_arrays(np.array([1.0, 2.0, 3.0]), np.full(3, 1.0 / 3.0), realization_lambda=[np.nan])
    assert np.isnan(table.lambda_basin) and np.isnan(table.realization_rate(0))
