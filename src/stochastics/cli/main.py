"""The ``stochastics`` command.

``stochastics gridded <subcommand>`` runs the gridded data plane: scan geometry, archive fetches,
scans, scan products, stormhub statistics and rankings, sampling maps, catalog blobs, and
fixed-basin scans (``stochastics.cli.gridded``, ``stochastics.cli.catalog``, and
``stochastics.cli.basin``; ``python -m stochastics.gridded`` is an alias). ``stochastics postprocess assemble`` writes frequency curves from
a recipe and its routed responses, and ``stochastics postprocess compare`` compares two runs' curves
(``stochastics.cli.postprocess``). ``stochastics study`` runs a storm-transposition study from its study file
(``stochastics.cli.study``), and ``stochastics frequency`` builds a watershed's precipitation-frequency curve
(``stochastics.cli.frequency``). ``--version`` imports nothing beyond the package itself,
so the Docker smoke test and the cloud-compute image have a stable probe, and the gridded
subcommands, which need the ``gridded`` extra, are loaded only when ``gridded`` is given.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from stochastics._version import __version__

__all__ = ["GRIDDED_HELP", "FREQUENCY_HELP", "POSTPROCESS_HELP", "STUDY_HELP", "build_parser", "main"]

GRIDDED_HELP = "run the gridded data plane: scans, products, stormhub statistics, catalog blobs, basin scans"
"""One-line help of the ``gridded`` subcommand in the ``stochastics`` help."""

POSTPROCESS_HELP = "assemble frequency curves from a recipe and its routed responses, and compare runs"
"""One-line help of the ``postprocess`` subcommand in the ``stochastics`` help."""

STUDY_HELP = "run a storm-transposition study's rainfall analyses from its study file"
"""One-line help of the ``study`` subcommand in the ``stochastics`` help."""

FREQUENCY_HELP = "build a watershed's precipitation-frequency curve: Atlas 14, the DST profile, regional or supplied"
"""One-line help of the ``frequency`` subcommand in the ``stochastics`` help."""


def build_parser(*, gridded_commands: bool = True, postprocess_commands: bool = True, study_commands: bool = True,
                 frequency_commands: bool = True) -> argparse.ArgumentParser:
    """Return the top-level argument parser.

    Parameters
    ----------
    gridded_commands : bool, default True
        Add the subcommands of ``stochastics gridded`` (which imports the gridded data plane and
        needs the ``gridded`` extra). With False the ``gridded`` subcommand is listed but has no
        subcommands of its own, which is enough for ``--version`` and the top-level help.
    postprocess_commands : bool, default True
        Add the subcommands of ``stochastics postprocess`` (loaded only when needed, like the gridded ones).
    study_commands : bool, default True
        Add the subcommands of ``stochastics study``.
    frequency_commands : bool, default True
        Add the subcommands of ``stochastics frequency``.

    Returns
    -------
    argparse.ArgumentParser
        A parser with ``--version`` and the ``gridded``, ``postprocess``, ``study`` and ``frequency`` subcommands.
    """
    parser = argparse.ArgumentParser(prog="stochastics", description="Stochastic rainfall forcing for flood simulation.")
    parser.add_argument("--version", action="version", version=f"stochastics {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    if gridded_commands:
        from stochastics.cli.gridded import DESCRIPTION, add_commands  # needs the gridded extra

        add_commands(commands.add_parser("gridded", help=GRIDDED_HELP, description=DESCRIPTION))
    else:
        commands.add_parser("gridded", help=GRIDDED_HELP)
    if postprocess_commands:
        from stochastics.cli.postprocess import DESCRIPTION as POSTPROCESS_DESCRIPTION  # noqa: PLC0415
        from stochastics.cli.postprocess import add_commands as add_postprocess  # noqa: PLC0415

        add_postprocess(commands.add_parser("postprocess", help=POSTPROCESS_HELP,
                                            description=POSTPROCESS_DESCRIPTION))
    else:
        commands.add_parser("postprocess", help=POSTPROCESS_HELP)
    if study_commands:
        from stochastics.cli.study import DESCRIPTION as STUDY_DESCRIPTION  # noqa: PLC0415
        from stochastics.cli.study import add_commands as add_study  # noqa: PLC0415

        add_study(commands.add_parser("study", help=STUDY_HELP, description=STUDY_DESCRIPTION))
    else:
        commands.add_parser("study", help=STUDY_HELP)
    if frequency_commands:
        from stochastics.cli.frequency import DESCRIPTION as FREQUENCY_DESCRIPTION  # noqa: PLC0415
        from stochastics.cli.frequency import add_commands as add_frequency  # noqa: PLC0415

        add_frequency(commands.add_parser("frequency", help=FREQUENCY_HELP, description=FREQUENCY_DESCRIPTION))
    else:
        commands.add_parser("frequency", help=FREQUENCY_HELP)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name. None reads ``sys.argv``.

    Returns
    -------
    int
        The process exit status: 2 when no subcommand was given; otherwise the status of the subcommand, as
        ``stochastics.cli.gridded.main`` describes it for ``gridded`` and the ``run_parsed`` of
        ``stochastics.cli.postprocess``, ``stochastics.cli.study`` and ``stochastics.cli.frequency`` for theirs.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser(gridded_commands="gridded" in arguments, postprocess_commands="postprocess" in arguments,
                          study_commands="study" in arguments, frequency_commands="frequency" in arguments)
    parsed = parser.parse_args(arguments)
    if parsed.command is None:
        parser.print_help(sys.stderr)
        return 2
    if parsed.command == "postprocess":
        from stochastics.cli.postprocess import run_parsed as run_postprocess  # noqa: PLC0415

        return run_postprocess(parsed)
    if parsed.command == "study":
        from stochastics.cli.study import run_parsed as run_study  # noqa: PLC0415

        return run_study(parsed)
    if parsed.command == "frequency":
        from stochastics.cli.frequency import run_parsed as run_frequency  # noqa: PLC0415

        return run_frequency(parsed)
    from stochastics.cli.gridded import run_parsed  # loaded with the gridded subcommands

    return run_parsed(parsed)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
