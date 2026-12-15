"""Write a pip constraints file that pins every declared lower bound of the distribution.

The floors a release declares in ``pyproject.toml`` are promises: the package must install and pass its tests with
each dependency at its lowest allowed version. This script reads the core dependencies and the named extras and
writes one ``name==floor`` line per package, so an environment built with ``pip install -c <file>`` runs at the
declared minimums::

    python scripts/release/min_constraints.py --output verification/python/requirements-floors.txt
    python scripts/release/min_constraints.py --extras gridded,test          # to standard output

Rules:

* the floor of ``>=1.2`` (alone or with an upper bound, as in ``>=1.2,<2``) is ``1.2``, and of ``==1.2`` is ``1.2``;
* a dependency with no lower bound (bare, ``<2``, ``~=``, ``!=`` alone) is an error: a release declares every floor;
* a package named by several requirements takes the highest floor among them;
* extras in a requirement (``mkdocstrings[python]``) are dropped, because pip refuses extras in a constraints file;
* an environment marker is carried onto the pin unchanged.

The script needs only the standard library (``tomllib``), so it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
"""The repository root."""

_REQUIREMENT = re.compile(r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(?P<spec>[^;]*?)\s*"
                          r"(?:;\s*(?P<marker>.+?))?\s*$")
_CLAUSE = re.compile(r"^\s*(?P<op>===|==|>=|<=|~=|!=|>|<)\s*(?P<version>[^\s,]+)\s*$")


def _key(name: str) -> str:
    """Return the normalized project name (PEP 503) used to merge requirements of one package."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _release(version: str) -> tuple[int, ...]:
    """Return the numeric release segments of a version, for ordering floors of one package."""
    return tuple(int(part) for part in re.findall(r"\d+", version.split("+")[0])[:6])


def floor_of(requirement: str) -> tuple[str, str, str | None]:
    """Return a requirement's name, its lower bound and its marker.

    Parameters
    ----------
    requirement : str
        One PEP 508 requirement string from ``pyproject.toml``.

    Returns
    -------
    tuple of (str, str, str or None)
        The project name as written, the floor version, and the environment marker (``None`` without one).

    Raises
    ------
    ValueError
        If the requirement cannot be read or declares no lower bound.
    """
    match = _REQUIREMENT.match(requirement)
    if match is None or "@" in match.group("spec"):
        raise ValueError(f"cannot read the requirement {requirement!r}")
    name, spec, marker = match.group("name"), match.group("spec"), match.group("marker")
    floor = None
    for clause in filter(None, (part.strip() for part in spec.split(","))):
        parsed = _CLAUSE.match(clause)
        if parsed is None:
            raise ValueError(f"{name}: cannot read the version clause {clause!r}")
        op, version = parsed.group("op"), parsed.group("version")
        if op in ("==", "===", ">="):
            if "*" in version:
                raise ValueError(f"{name}: a wildcard {clause!r} names no single floor")
            if floor is None or _release(version) > _release(floor):
                floor = version
    if floor is None:
        raise ValueError(f"{name}: no lower bound is declared ({requirement!r}); a release declares every floor")
    return name, floor, marker


def constraints(pyproject: Path, extras: list[str] | None = None) -> list[str]:
    """Return the constraint lines for the core dependencies and the chosen extras.

    Parameters
    ----------
    pyproject : pathlib.Path
        The ``pyproject.toml`` to read.
    extras : list of str, optional
        The extras to include; all of them when ``None``.

    Returns
    -------
    list of str
        One ``name==floor`` line per package (with ``; marker`` when the requirement has one), core packages first
        in declared order, then each new package of the extras in declared order.

    Raises
    ------
    ValueError
        If an extra is unknown or a requirement declares no lower bound.
    """
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    optional = project.get("optional-dependencies", {})
    chosen = list(optional) if extras is None else extras
    unknown = [extra for extra in chosen if extra not in optional]
    if unknown:
        raise ValueError(f"unknown extras {unknown}; pyproject.toml declares {sorted(optional)}")
    pins: dict[tuple[str, str | None], tuple[str, str]] = {}
    exact: dict[tuple[str, str | None], str] = {}
    for requirement in [*project.get("dependencies", []), *(r for extra in chosen for r in optional[extra])]:
        name, floor, marker = floor_of(requirement)
        key = (_key(name), marker)
        if re.search(r"(?<![<>=!~])===?\s*", requirement.split(";")[0]):
            exact[key] = floor
        if key not in pins or _release(floor) > _release(pins[key][1]):
            pins[key] = (pins[key][0] if key in pins else name, floor)
    for key, version in exact.items():
        if pins[key][1] != version:
            raise ValueError(f"{pins[key][0]}: a floor {pins[key][1]} above the exact pin =={version} cannot be met")
    return [f"{name}=={floor}" + (f"; {marker}" if marker else "") for (_, marker), (name, floor) in pins.items()]


def main(argv: list[str] | None = None) -> int:
    """Write the constraints and return the process exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml", help="the project file to read")
    parser.add_argument("--extras", help="comma-separated extras to include (default: every extra)")
    parser.add_argument("--output", type=Path, help="the constraints file to write (default: standard output)")
    args = parser.parse_args(argv)
    extras = None if args.extras is None else [extra.strip() for extra in args.extras.split(",") if extra.strip()]
    try:
        lines = constraints(args.pyproject, extras)
    except ValueError as error:
        print(f"min_constraints: {error}", file=sys.stderr)
        return 1
    text = "\n".join(lines) + "\n"
    if args.output is None:
        sys.stdout.buffer.write(text.encode("utf-8"))  # LF on every platform, as the --output file
    else:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
