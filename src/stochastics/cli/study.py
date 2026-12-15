"""The ``stochastics study`` command: run a storm-transposition study's rainfall analyses from its study file.

``stochastics study run STUDY [--steps NAME ...] [--force] [--cancel-file FILE]`` runs the study's ordered steps
(``stochastics.study.sst_run.run_study``), each only when its inputs changed since its stamp, and prints each step's
state and time. ``stochastics study plan STUDY [--steps NAME ...] [--force]`` lists what a run would do and runs
nothing. ``stochastics study steps`` lists the steps in order with their stages. The study file is read by
``stochastics.study.sst_run.load_study``.

Exit status: 0 when the run finished or the plan was listed, 2 when the study file or the step choice is refused or a
step's settings or declared inputs cannot be read (found by planning, before anything runs), 3 when the run was
cancelled through its cancel file. A step that fails while running is not a refused input: its error propagates (a traceback, exit status
1) and the run's receipt records the failure.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

__all__ = ["DESCRIPTION", "add_commands", "run_parsed"]

DESCRIPTION = "Run a storm-transposition study's rainfall analyses from its study file, step by step."
"""The description of ``stochastics study``."""


def add_commands(parser: argparse.ArgumentParser) -> None:
    """Add the ``study`` subcommands to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The ``study`` parser.
    """
    commands = parser.add_subparsers(dest="study_command", metavar="SUBCOMMAND")
    run = commands.add_parser("run", help="run the study's steps that are not current",
                              description="Run the study's ordered steps, each only when its inputs changed.")
    run.add_argument("study", type=Path, help="the study file")
    run.add_argument("--steps", nargs="+", default=None, metavar="NAME", help="the steps to run; default all")
    run.add_argument("--force", action="store_true", help="rerun the chosen steps even if current")
    run.add_argument("--cancel-file", type=Path, default=None, help="a file whose existence stops the run")
    plan = commands.add_parser("plan", help="list what a run would do and stop",
                               description="List each step's state in a run, running nothing.")
    plan.add_argument("study", type=Path, help="the study file")
    plan.add_argument("--steps", nargs="+", default=None, metavar="NAME", help="the steps to run; default all")
    plan.add_argument("--force", action="store_true", help="plan the chosen steps as if not current")
    commands.add_parser("steps", help="list the study steps in order",
                        description="List the study steps in their run order, with their stages.")


def run_parsed(parsed: argparse.Namespace, *, steps: Sequence[Any] | None = None,
               load: Callable[[Path], Any] | None = None) -> int:
    """Run a parsed ``study`` command.

    Parameters
    ----------
    parsed : argparse.Namespace
        The parsed arguments.
    steps : sequence of stochastics.study.sst_run.Step, optional
        The steps. Default the package's (``stochastics.study.sst_steps.STEPS``).
    load : callable, optional
        Reads the study file. Default ``stochastics.study.sst_run.load_study``.

    Returns
    -------
    int
        0 when the run finished or the plan was listed, 2 when a study file or a step choice is refused (or no
        subcommand was given), 3 when the run was cancelled.

    Raises
    ------
    Exception
        Whatever a step raises while it runs: a failing step is not a refused input.
    """
    command = getattr(parsed, "study_command", None)
    if command not in ("run", "plan", "steps"):
        print("stochastics study: choose a subcommand (run, plan, steps).", file=sys.stderr)
        return 2
    from stochastics.study import sst_run  # noqa: PLC0415

    if steps is None:
        from stochastics.study.sst_steps import STEPS  # noqa: PLC0415

        steps = STEPS
    if command == "steps":
        for step in steps:
            print(f"{step.name:<14} {step.stage}")
        return 0
    known = [step.name for step in steps]
    unknown = [name for name in (parsed.steps or ()) if name not in known]
    if unknown:
        print(f"stochastics study: unknown steps {unknown}; the steps are {known}.", file=sys.stderr)
        return 2
    try:
        study = (load or sst_run.load_study)(parsed.study)
        # The plan reads every step's declared inputs and settings: a missing input or a refused setting is a refused
        # study (status 2), found before anything runs.
        outcomes = sst_run.plan(study, steps, parsed.steps, parsed.force)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"stochastics study: {error}", file=sys.stderr)
        return 2
    if command == "plan":
        for outcome in outcomes:
            print(f"{outcome.name:<14} {outcome.state} {outcome.reason}".rstrip())
        return 0
    try:
        outcomes = sst_run.run_study(study, steps, only=parsed.steps, force=parsed.force, cancel=parsed.cancel_file)
    except sst_run.Cancelled as error:
        print(f"stochastics study: {error}", file=sys.stderr)
        return 3
    for outcome in outcomes:
        print(f"{outcome.name:<14} {outcome.state} {sst_run.format_seconds(outcome.seconds)} {outcome.reason}".rstrip())
    return 0
