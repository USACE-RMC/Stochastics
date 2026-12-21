"""The ``stochastics postprocess`` command: frequency curves from a recipe and its routed responses, and their comparison.

``stochastics postprocess assemble --recipe DIR --responses FILE [FILE ...] --out STEM`` reads a recipe directory
(``stochastics.recipe.parquet.read_recipe``) and the response Parquet chunks (``stochastics.responses.parquet``),
joins them on ``event_index``, assembles every target (or the ``--target`` ones) with the measure the recipe's
layout and weight scope select (or ``--measure``), and writes ``STEM.curves.parquet`` and its CSV twin in the
frequency-curve results contract 1.3. Uncertainty products need inputs the command line does not carry (an
equivalent record length, a catalog-year universe) and are written through the Python surface.

``stochastics postprocess compare --candidate FILE --reference FILE --out STEM`` compares two curves artifacts node by
node with their Monte Carlo standard errors (``stochastics.postprocess.compare.compare_curves``; usually an importance
run against its naive run), writes ``STEM.comparison.parquet`` and its CSV twin, and prints each target's summary. The
comparison is a report: it exits 0 whatever the differences are, and 2 when the inputs are refused or the output
cannot be written.
"""

from __future__ import annotations

import argparse
from pathlib import Path

__all__ = ["MEASURES", "add_commands", "run_parsed"]

MEASURES = ("auto", "stratified-annual", "annual-maximum", "poisson-events", "enumerated-pairs")
"""The ``--measure`` choices; ``auto`` follows the recipe's cell layout and weight scope."""

DESCRIPTION = "Assemble frequency curves from a recipe and the responses a model routed from it."
"""The description of ``stochastics postprocess``."""

COMPARE_DESCRIPTION = ("Compare a candidate run's curves (usually an importance run) against a reference run's (its naive "
                       "run) at the nodes the reference supports, with Monte Carlo standard errors.")
"""The description of ``stochastics postprocess compare``."""


def add_commands(parser: argparse.ArgumentParser) -> None:
    """Add the ``postprocess`` subcommands to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The ``postprocess`` parser.
    """
    commands = parser.add_subparsers(dest="postprocess_command", metavar="SUBCOMMAND")
    assemble = commands.add_parser("assemble", help="write the results 1.3 curves of a recipe and its responses",
                                   description=DESCRIPTION)
    assemble.add_argument("--recipe", required=True, type=Path, help="the recipe directory")
    assemble.add_argument("--responses", required=True, nargs="+", type=Path, help="the response Parquet chunks")
    assemble.add_argument("--out", required=True, type=Path, help="the output stem")
    assemble.add_argument("--target", action="append", default=None, help="a target to assemble (repeatable)")
    assemble.add_argument("--measure", choices=MEASURES, default="auto", help="the sampling measure")
    assemble.add_argument("--missing-event-policy", choices=("renormalize_within_bin", "treat_as_non_exceeding"),
                          default="renormalize_within_bin", help="how missing values are treated")
    assemble.add_argument("--log-levels", action="store_true", help="interpolate levels in log space")
    compare = commands.add_parser("compare", help="compare a run's curves against another's, with standard errors",
                                  description=COMPARE_DESCRIPTION)
    compare.add_argument("--candidate", required=True, type=Path, help="the candidate .curves.parquet (importance run)")
    compare.add_argument("--reference", required=True, type=Path, help="the reference .curves.parquet (naive run)")
    compare.add_argument("--out", required=True, type=Path, help="the output stem")
    compare.add_argument("--target", action="append", default=None, help="a target to compare (repeatable)")
    compare.add_argument("--max-reference-relative-se", type=float, default=0.5,
                         help="a node is supported when the reference's relative standard error is at most this")
    compare.add_argument("--z-limit", type=float, default=3.0, help="the |z| bound whose share is reported")


def _stratum_error_form(table) -> bool | str:
    """The ``weighted_errors`` of a table's stratified read.

    False (the binomial form) when every stratum of a realization holds rows of equal weight; otherwise
    ``"self-normalized"`` (the linearized ratio) for rows self-normalized to their stratum mass, the sample-variance
    form (True) for any other weighting. Only the rows the kernel bins count: routed, missing and skipped-draw
    rows in a stratum (``stratum_id >= 0``).
    """
    import numpy as np  # noqa: PLC0415

    from stochastics.postprocess import survival  # noqa: PLC0415

    channel = np.asarray(table.channel)
    channel = channel[:, 0] if channel.ndim == 2 else channel
    stratum = np.asarray(table.stratum_id, dtype=np.int64)
    binned = np.isin(channel, (survival.CHANNEL_ROUTED, survival.CHANNEL_MISSING, survival.CHANNEL_SKIPPED_DRAW))
    binned &= stratum >= 0
    if not bool(binned.any()):
        return False
    weights = np.asarray(table.weight, dtype=np.float64)[binned]
    keys = np.stack([np.asarray(table.realization_id, dtype=np.int64)[binned], stratum[binned]])
    _, group = np.unique(keys, axis=1, return_inverse=True)
    group = group.ravel()
    high = np.full(int(group.max()) + 1, -np.inf)
    low = np.full(high.size, np.inf)
    np.maximum.at(high, group, weights)
    np.minimum.at(low, group, weights)
    # A relative tolerance: weights a rounding apart are equal (no naive run flips on one ULP).
    if not bool(np.any(high - low > 1e-12 * high)):
        return False
    return "self-normalized" if table.normalization == "self-normalized-within-stratum" else True


def _measure(name: str, table, policy: str, log_levels: bool):
    """Return the measure of a ``--measure`` choice for an event table.

    The stratified measure reads the error of unequal row weights in a stratum (``weighted_errors``, chosen by
    ``_stratum_error_form``): a site-mixture recipe's self-normalized importance weights take the linearized ratio
    variance; the binomial form of equal weights would report such a run's standard errors as a naive run's. With
    equal weights in every stratum the binomial form is kept.
    """
    from stochastics.postprocess import measures  # noqa: PLC0415

    weight_scope = table.weight_scope
    if table.cell_pseudo_years is not None:
        if name != "auto":
            raise ValueError("A water-year layout requires --measure auto (WaterYearCells).")
        return measures.WaterYearCells(pseudo_years=table.cell_pseudo_years, count_law=measures._cell_law(table))
    stratified = name == "stratified-annual" or (name == "auto" and weight_scope in ("fixed-quota-event",
                                                                                      "fixed-quota-annual"))
    if stratified:
        return measures.StratifiedAnnual(missing_event_policy=policy, is_logarithmic=log_levels,
                                         weighted_errors=_stratum_error_form(table))
    if name == "auto":
        return measures.from_weight_scope(weight_scope)
    if name == "annual-maximum":
        return measures.AnnualMaximum()
    if name == "poisson-events":
        return measures.PoissonEvents(is_logarithmic=log_levels)
    return measures.EnumeratedPairs()


def run_parsed(parsed: argparse.Namespace) -> int:
    """Run a parsed ``postprocess`` command.

    Parameters
    ----------
    parsed : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 on success, 2 without a subcommand or when ``compare`` refuses its inputs.
    """
    command = getattr(parsed, "postprocess_command", None)
    if command == "compare":
        return _run_compare(parsed)
    if command != "assemble":
        print("stochastics postprocess: choose a subcommand (assemble, compare).")
        return 2
    from stochastics.postprocess.assemble import assemble  # noqa: PLC0415
    from stochastics.postprocess.results import curves_table, metadata_for, write_frequency_curves  # noqa: PLC0415
    from stochastics.postprocess.table import EventTable  # noqa: PLC0415
    from stochastics.recipe.parquet import read_recipe  # noqa: PLC0415
    from stochastics.responses.parquet import read_responses  # noqa: PLC0415
    from stochastics.results import files_sha256  # noqa: PLC0415

    recipe = read_recipe(parsed.recipe)
    responses = read_responses([str(p) for p in parsed.responses])
    table = EventTable.from_recipe(recipe, responses, targets=parsed.target)
    try:
        measure = _measure(parsed.measure, table, parsed.missing_event_policy, parsed.log_levels)
    except ValueError as error:
        import sys  # noqa: PLC0415

        print(f"stochastics postprocess assemble: {error}", file=sys.stderr)
        return 2
    curve = assemble(table, measure, missing_event_policy=parsed.missing_event_policy)
    metadata = metadata_for(curve, table, responses_sha256=files_sha256(parsed.responses))
    parquet, csv = write_frequency_curves(parsed.out, curves_table(curve), metadata)
    print(f"Wrote {parquet} and {csv}.")
    return 0


def _run_compare(parsed: argparse.Namespace) -> int:
    """Run ``stochastics postprocess compare``."""
    import sys  # noqa: PLC0415

    from pyarrow import ArrowException  # noqa: PLC0415

    from stochastics.postprocess.compare import compare_curves, write_curve_comparison  # noqa: PLC0415

    try:
        comparison = compare_curves(parsed.candidate, parsed.reference, targets=parsed.target,
                                    max_reference_relative_se=parsed.max_reference_relative_se,
                                    z_limit=parsed.z_limit)
        parquet, csv = write_curve_comparison(parsed.out, comparison)
    except (TypeError, ValueError, OSError, ArrowException) as error:
        print(f"stochastics postprocess compare: {error}", file=sys.stderr)
        return 2
    for target, row in comparison.summary().items():
        print(f"{target}: {row['supported_nodes']} supported nodes, AEP {row['supported_aep_max']:.3g} to "
              f"{row['supported_aep_min']:.3g}; max |z| {row['max_abs_z']:.3g}, rms z {row['rms_z']:.3g}, "
              f"{100.0 * row['share_within_z_limit']:.1f}% within |z| <= {parsed.z_limit:g}")
    print(f"Wrote {parquet} and {csv}.")
    return 0
