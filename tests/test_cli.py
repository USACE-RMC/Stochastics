"""The ``stochastics`` command: its version, its usage, and the ``gridded`` subcommand tree."""

import subprocess
import sys
from pathlib import Path

import pytest


from stochastics import __version__
from stochastics.cli.main import build_parser, main

ARCHIVE_SUBCOMMANDS = ("geometry", "fetch", "scan", "products", "stats", "rank", "sampling-map", "catalog", "quality",
                       "catalog-temperature", "basin-scan", "arf", "top-storms", "catalog-diagnostics")
"""The subcommands of the archive command line, in the order its help lists them."""


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_returns_usage_status(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    err = capsys.readouterr().err
    assert "usage" in err.lower() and "gridded" in err


def test_version_needs_neither_the_gridded_extra_nor_the_gridded_commands() -> None:
    """``stochastics --version`` and the top-level help import no archive module, even without zstandard."""
    program = (
        "import importlib.abc, sys\n"
        "class Refuse(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('zstandard', 'pyarrow', 'clr'):\n"
        "            raise ModuleNotFoundError(name, name=name)\n"
        "sys.meta_path.insert(0, Refuse())\n"
        "from stochastics.cli.main import main\n"
        "for argv in (['--version'], ['--help']):\n"
        "    try:\n"
        "        main(argv)\n"
        "    except SystemExit as exit:\n"
        "        assert exit.code == 0, exit.code\n"
        "print(sorted(name for name in sys.modules if name.startswith(('stochastics.gridded', 'stochastics.cli.'))))\n"
    )
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.strip().splitlines()
    assert lines[0] == f"stochastics {__version__}"
    assert lines[-1] == "['stochastics.cli.main']"


def test_archive_lists_exactly_the_documented_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    """``stochastics gridded`` carries every subcommand of the archive command line under its name, and no other."""
    parser = build_parser()
    archive = next(action for action in parser._subparsers._group_actions if action.dest == "command").choices["gridded"]
    commands = next(action for action in archive._subparsers._group_actions if action.dest == "gridded_command")
    assert tuple(commands.choices) == ARCHIVE_SUBCOMMANDS
    assert archive.prog == "stochastics gridded"
    with pytest.raises(SystemExit) as exit_info:
        main(["gridded", "--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: stochastics gridded ")
    assert all(command in out for command in ARCHIVE_SUBCOMMANDS)


@pytest.mark.parametrize("command", ARCHIVE_SUBCOMMANDS)
def test_every_archive_subcommand_names_stochastics_in_its_usage(command: str,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["gridded", command, "--help"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: stochastics gridded {command} ")


def test_archive_without_a_subcommand_is_an_argument_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["gridded"])
    assert exit_info.value.code == 2
    assert capsys.readouterr().err.startswith("usage: stochastics gridded ")


def test_a_failing_archive_command_reports_one_line_naming_stochastics(tmp_path: Path,
                                                                          capsys: pytest.CaptureFixture[str]) -> None:
    """A failure ends with exit status 1 and one line that begins with the program and subcommand."""
    pytest.importorskip("pyarrow")
    missing = tmp_path / "missing.csv"
    assert main(["gridded", "rank", "--stats", str(missing), "--out", str(tmp_path / "ranked.csv"),
                 "--duration", "72"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("stochastics gridded rank: FileNotFoundError: ") and err.count("\n") == 1


def test_the_module_alias_runs_the_same_command() -> None:
    """``python -m stochastics.gridded`` prints the usage of ``stochastics gridded`` and fails the same way."""
    pytest.importorskip("zstandard")
    completed = subprocess.run([sys.executable, "-m", "stochastics.gridded", "rank", "--help"], capture_output=True,
                               text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("usage: stochastics gridded rank ")
    completed = subprocess.run([sys.executable, "-m", "stochastics.gridded"], capture_output=True, text=True,
                               timeout=120)
    assert completed.returncode == 2
    assert completed.stderr.startswith("usage: stochastics gridded ")
