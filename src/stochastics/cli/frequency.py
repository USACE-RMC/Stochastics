"""The ``stochastics frequency`` command: precipitation-frequency curves for a watershed, written as files.

- ``stochastics frequency atlas14 --boundary FILE --duration H --out DIR`` builds an areal NOAA Atlas 14 curve
  (``stochastics.frequency.atlas14_curve``) with its uncertainty settings (``--record-length``, ``--anchor-aep``,
  ``--realizations``, ``--seed``, ``--confidence``, ``--huc2``) and its estimation (``--method``,
  ``--estimation-method``, ``--draw-design``).
- ``stochastics frequency dst --boundary FILE --duration H --out DIR`` builds the same curve at the dam screening
  tool's fixed profile (``stochastics.frequency.dst_atlas14_curve``); it takes no settings.
- ``stochastics frequency regional --boundary FILE --duration H --out DIR`` builds the screening regional curve from
  the nearest GHCN-Daily gauges (``stochastics.frequency.regional_curve``).
- ``stochastics frequency supplied --definition FILE --duration H --units us|si --basis point|areal --out DIR``
  builds and validates a user-supplied curve from a JSON definition (``build_supplied_frequency``) and writes its
  ``frequency-curve.json`` record.

Atlas 14 and GHCN-Daily reads go through ``--cache-dir``; ``--offline`` reads the cache only. Exit status: 0 when the
curve was written, 2 when an input is refused or a read fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["DESCRIPTION", "SUBCOMMANDS", "add_commands", "run_parsed"]

DESCRIPTION = "Build a watershed's precipitation-frequency curve (Atlas 14, the DST profile, regional or supplied)."
"""The description of ``stochastics frequency``."""

SUBCOMMANDS = ("atlas14", "dst", "regional", "supplied")
"""The ``frequency`` subcommands."""


def _watershed(parser: argparse.ArgumentParser) -> None:
    """Add the arguments every watershed curve takes."""
    parser.add_argument("--boundary", required=True, type=Path, help="the watershed boundary (GeoJSON)")
    parser.add_argument("--duration", required=True, type=float, help="the duration in hours")
    parser.add_argument("--units", choices=("us", "si"), default="us", help="inches (us) or millimetres (si)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="the download cache")
    parser.add_argument("--offline", action="store_true", help="read the cache only")
    parser.add_argument("--out", required=True, type=Path, help="the output directory")


def add_commands(parser: argparse.ArgumentParser) -> None:
    """Add the ``frequency`` subcommands to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The ``frequency`` parser.
    """
    commands = parser.add_subparsers(dest="frequency_command", metavar="SUBCOMMAND")
    atlas14 = commands.add_parser("atlas14", help="an areal NOAA Atlas 14 curve with its uncertainty",
                                  description="Build an areal NOAA Atlas 14 curve, its expected curve and interval.")
    _watershed(atlas14)
    atlas14.add_argument("--record-length", type=float, default=None,
                         help="the effective record length in years; default solved from the Atlas 14 interval")
    atlas14.add_argument("--anchor-aep", type=float, default=0.001, help="the AEP the record length is solved at")
    atlas14.add_argument("--realizations", type=int, default=10000, help="the parameter realizations")
    atlas14.add_argument("--seed", type=int, default=12345, help="the sampler's seed")
    atlas14.add_argument("--confidence", type=float, default=0.9, help="the confidence interval width")
    atlas14.add_argument("--huc2", default=None, help="the HUC-2 region; default detected")
    atlas14.add_argument("--method", default=None, choices=("LinkedAsymptoticNormal", "AsymptoticNormal", "Bootstrap"),
                         help="the uncertainty method; Bootstrap needs --record-length")
    atlas14.add_argument("--estimation-method", default=None,
                         choices=("MethodOfMoments", "MaximumLikelihood", "MethodOfLinearMoments"),
                         help="the bootstrap's refit")
    atlas14.add_argument("--draw-design", default=None, choices=("LatinHypercube", "SimpleRandom"),
                         help="the asymptotic methods' draws")
    dst = commands.add_parser("dst", help="an Atlas 14 curve at the dam screening tool's fixed profile",
                              description="Build an Atlas 14 curve at the DST profile; no setting is exposed.")
    _watershed(dst)
    regional = commands.add_parser("regional", help="a screening regional curve from nearby GHCN-Daily gauges",
                                   description="Build a screening regional curve from the nearest GHCN-Daily gauges.")
    _watershed(regional)
    regional.add_argument("--count", type=int, default=20, help="the gauges to use")
    regional.add_argument("--min-years", type=int, default=20, help="the complete years a gauge needs")
    regional.add_argument("--realizations", type=int, default=1000, help="the bootstrap realizations")
    regional.add_argument("--simulations", type=int, default=500, help="the homogeneity-test simulations")
    regional.add_argument("--seed", type=int, default=12345, help="the master seed")
    regional.add_argument("--year", choices=("water", "calendar"), default="water", help="the annual block")
    supplied = commands.add_parser("supplied", help="a user-supplied curve from a JSON definition",
                                   description="Build and validate a supplied curve without fitting its parent.")
    supplied.add_argument("--definition", required=True, type=Path, help="the JSON curve definition")
    supplied.add_argument("--duration", required=True, type=float, help="the duration in hours")
    supplied.add_argument("--units", choices=("us", "si"), required=True, help="inches (us) or millimetres (si)")
    supplied.add_argument("--basis", choices=("point", "areal"), required=True, help="point or basin-average depths")
    supplied.add_argument("--name", default="", help="the curve's display name")
    supplied.add_argument("--out", required=True, type=Path, help="the output directory")


def _build(parsed: argparse.Namespace) -> dict[str, Path]:
    """Build the chosen curve and write its files; return them by name."""
    command = parsed.frequency_command
    if command == "supplied":
        from stochastics.frequency.supplied import build_supplied_frequency  # noqa: PLC0415

        definition = json.loads(parsed.definition.read_text(encoding="utf-8"))
        curve = build_supplied_frequency(definition, duration_hours=parsed.duration, unit_system=parsed.units,
                                         basis=parsed.basis, name=parsed.name)
        parsed.out.mkdir(parents=True, exist_ok=True)
        path = parsed.out / "frequency-curve.json"
        curve.to_json(path)
        return {path.name: path}
    common = {"duration_hours": parsed.duration, "unit_system": parsed.units, "cache_dir": parsed.cache_dir,
              "offline": parsed.offline}
    if command == "dst":
        from stochastics.frequency.dst import dst_atlas14_curve  # noqa: PLC0415

        curve = dst_atlas14_curve(parsed.boundary, **common)
    elif command == "atlas14":
        from stochastics.frequency.extraction import atlas14_curve  # noqa: PLC0415

        curve = atlas14_curve(parsed.boundary, record_length=parsed.record_length, anchor_aep=parsed.anchor_aep,
                              realizations=parsed.realizations, seed=parsed.seed,
                              confidence_interval_width=parsed.confidence, huc2=parsed.huc2, method=parsed.method,
                              estimation_method=parsed.estimation_method, draw_design=parsed.draw_design, **common)
    else:
        from stochastics.frequency.ghcn_regional import regional_curve  # noqa: PLC0415

        curve = regional_curve(parsed.boundary, count=parsed.count, min_years=parsed.min_years,
                               realizations=parsed.realizations, simulations=parsed.simulations,
                               master_seed=parsed.seed, year=parsed.year, **common)
    return curve.to_files(parsed.out)


def run_parsed(parsed: argparse.Namespace) -> int:
    """Run a parsed ``frequency`` command.

    Parameters
    ----------
    parsed : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when the curve was written, 2 when an input is refused, a read fails or no subcommand was given.
    """
    if getattr(parsed, "frequency_command", None) not in SUBCOMMANDS:
        print(f"stochastics frequency: choose a subcommand ({', '.join(SUBCOMMANDS)}).", file=sys.stderr)
        return 2
    try:
        written = _build(parsed)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"stochastics frequency: {error}", file=sys.stderr)
        return 2
    print(f"Wrote {len(written)} files to {parsed.out}.")
    return 0
