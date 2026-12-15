"""Check an installed hydrostochastics distribution outside the source tree.

Run with the interpreter of an environment the built wheel was installed into, from a directory that does
not contain the checkout's ``src`` folder, so the import resolves to the installed files::

    python scripts/check_installed_package.py --version-file src/stochastics/_version.py

The check imports the package, confirms that it resolves to the installed site-packages and not to a source
checkout, that the version matches the expected one, that the package data the wheel must carry is present,
that the console command runs, and that the first call into
RMC.Numerics starts the .NET runtime and returns a known value. It exits non-zero with a message on the
first failure.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE_DATA = (
    "py.typed",
    "frequency/data",
    "domain/LICENSES",
    "gridded/mirror/LICENSES",
)
"""Package-relative paths the wheel must carry (files or non-empty folders)."""


def _fail(message: str) -> None:
    """Print a failure message and exit with status 1.

    Parameters
    ----------
    message : str
        The reason the check failed.
    """
    print(f"check_installed_package: FAILED: {message}", file=sys.stderr)
    raise SystemExit(1)


def _check_installed_location(module_file: str, name: str) -> None:
    """Fail unless a module file lives under a site-packages folder.

    Parameters
    ----------
    module_file : str
        The ``__file__`` of the imported package.
    name : str
        The package name, for the message.
    """
    parts = {part.lower() for part in Path(module_file).resolve().parts}
    if "site-packages" not in parts and "dist-packages" not in parts:
        _fail(f"{name} was imported from {module_file}, not from an installed distribution")


def _run_command(command: str) -> str:
    """Run an installed console command with ``--version`` and return its output.

    Parameters
    ----------
    command : str
        The console script name.

    Returns
    -------
    str
        The command's standard output, stripped.
    """
    executable = shutil.which(command, path=str(Path(sys.executable).parent))
    if executable is None:
        _fail(f"the console command {command!r} is not installed beside {sys.executable}")
    result = subprocess.run([executable, "--version"], capture_output=True, text=True)
    if result.returncode != 0:
        _fail(f"{command} --version exited {result.returncode}: {result.stderr.strip()}")
    return result.stdout.strip()


def _version_from_file(path: Path) -> str:
    """Read ``__version__`` from a version module without importing it.

    Parameters
    ----------
    path : pathlib.Path
        The source checkout's ``src/stochastics/_version.py``.

    Returns
    -------
    str
        The literal assigned to ``__version__``.
    """
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__version__" for t in node.targets):
            return ast.literal_eval(node.value)
    _fail(f"{path} assigns no __version__")


def main() -> None:
    """Run the installed-distribution checks and print one line per passed check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    expected = parser.add_mutually_exclusive_group(required=True)
    expected.add_argument("--expect-version", help="the version the wheel was built at")
    expected.add_argument("--version-file", type=Path, help="the checkout's version module to read it from")
    args = parser.parse_args()
    if args.version_file is not None:
        args.expect_version = _version_from_file(args.version_file)

    stochastics = importlib.import_module("stochastics")
    _check_installed_location(stochastics.__file__, "stochastics")
    if stochastics.__version__ != args.expect_version:
        _fail(f"stochastics.__version__ is {stochastics.__version__}, expected {args.expect_version}")
    print(f"stochastics {stochastics.__version__} from {Path(stochastics.__file__).parent}")

    root = Path(stochastics.__file__).parent
    for relative in PACKAGE_DATA:
        path = root / relative
        if not path.exists() or (path.is_dir() and not any(path.iterdir())):
            _fail(f"package data {relative} is missing from the installed package")
    print("package data present: " + ", ".join(PACKAGE_DATA))

    print(f"stochastics --version: {_run_command('stochastics')}")

    # The first call into Numerics starts the .NET runtime; the standard normal median is exactly zero.
    from pynumerics import distributions

    median = distributions.Normal(0.0, 1.0).inverse_cdf(0.5)
    if median != 0.0:
        _fail(f"Normal(0, 1).inverse_cdf(0.5) returned {median!r}, expected 0.0")
    from pynumerics import NUMERICS_VERSION

    print(f"RMC.Numerics {NUMERICS_VERSION} answered through the .NET runtime")
    print("check_installed_package: OK")


if __name__ == "__main__":
    main()
