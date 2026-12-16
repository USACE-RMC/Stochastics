"""Every package name a script outside the package imports must exist.

The benchmarks, examples, verification and release scripts are not run by the suite, so a module or a name dropped from
the package would break them unseen. The test reads the import statements of every Python file in those folders
and resolves the ones that name the package. A module whose optional third-party dependency is not installed here is
checked only for its existence.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

FOLDERS = ("benchmarks", "examples", "scripts", "verification")
"""The folders whose scripts are read."""


def _missing(module: str, names: tuple[str, ...]) -> list[str]:
    """Return the module or its names that the package does not provide."""
    try:
        if importlib.util.find_spec(module) is None:
            return [module]
    except ModuleNotFoundError:
        return [module]
    try:
        loaded = importlib.import_module(module)
    except ImportError as error:
        if (error.name or "").split(".")[0] == "stochastics":
            return [module]
        return []  # an optional dependency is not installed here
    return [f"{module}.{name}" for name in names
            if name != "*" and not hasattr(loaded, name) and importlib.util.find_spec(f"{module}.{name}") is None]


def _imports(source: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return the package imports of a source text as ``(module, names)``."""
    found: list[tuple[str, tuple[str, ...]]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "stochastics":
            found.append((node.module, tuple(alias.name for alias in node.names)))
        elif isinstance(node, ast.Import):
            found += [(alias.name, ()) for alias in node.names if alias.name.split(".")[0] == "stochastics"]
    return found


def test_every_script_imports_names_the_package_provides() -> None:
    # Arrange
    scripts = sorted(path for folder in FOLDERS for path in (ROOT / folder).rglob("*.py"))

    # Act
    broken = [f"{path.relative_to(ROOT).as_posix()}: {missing}" for path in scripts
              for module, names in _imports(path.read_text(encoding="utf-8"))
              for missing in _missing(module, names)]

    # Assert
    assert scripts
    assert broken == []


def test_a_dropped_module_or_name_is_reported() -> None:
    assert _missing("stochastics.no_such_module", ()) == ["stochastics.no_such_module"]
    assert _missing("stochastics.catalog", ("no_such_name", "make_catalog")) == ["stochastics.catalog.no_such_name"]
