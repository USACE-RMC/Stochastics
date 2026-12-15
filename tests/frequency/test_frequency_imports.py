"""The frequency package and every module in it import without starting .NET."""

from __future__ import annotations

import subprocess
import sys
import textwrap



FREQUENCY_MODULES: tuple[str, ...] = (
    "stochastics.frequency._common", "stochastics.frequency._equal_area", "stochastics.frequency._provenance",
    "stochastics.frequency.areal", "stochastics.frequency.arf", "stochastics.frequency.arf_table",
    "stochastics.frequency.atlas14", "stochastics.frequency.curve", "stochastics.frequency.curves",
    "stochastics.frequency.curves_model", "stochastics.frequency.design_storms", "stochastics.frequency.dst",
    "stochastics.frequency.duration", "stochastics.frequency.ensemble",
    "stochastics.frequency.enums", "stochastics.frequency.expected", "stochastics.frequency.extraction",
    "stochastics.frequency.facades",
    "stochastics.frequency.fit", "stochastics.frequency.ghcn_regional", "stochastics.frequency.huc2",
    "stochastics.frequency.record_length",
    "stochastics.frequency.regional",
    "stochastics.frequency.sampler", "stochastics.frequency.supplied", "stochastics.frequency.tabular",
    "stochastics.frequency.views")
"""Every module of the package: the data plane and the pure kernels."""

BLOCKER = textwrap.dedent("""
    import importlib.abc
    import sys

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "@BLOCKED@" or name.startswith("@BLOCKED@."):
                raise ImportError(f"blocked: {name}")
            return None

    sys.meta_path.insert(0, Blocker())
""")


def _run(code: str) -> subprocess.CompletedProcess[str]:
    """Run code in a fresh interpreter with the .NET bindings blocked."""
    return subprocess.run([sys.executable, "-c", (BLOCKER + textwrap.dedent(code)).replace("@BLOCKED@", "clr")], capture_output=True, text=True,
                          check=False)


def test_package_imports_without_dotnet_or_the_extras() -> None:
    result = _run("""
        import stochastics.frequency as frequency
        assert "@BLOCKED@" not in sys.modules
        assert set(frequency.__all__) <= set(dir(frequency))
        loaded = sorted(name for name in sys.modules if name.split(".")[0] in ("pyarrow", "pyproj", "shapely"))
        assert not loaded, loaded
        print("ok")
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_every_module_imports_without_dotnet() -> None:
    result = _run("""
        import importlib
        import pkgutil
        import stochastics.frequency as frequency
        names = sorted("stochastics.frequency." + info.name for info in pkgutil.iter_modules(frequency.__path__))
        for name in names:
            importlib.import_module(name)
        assert "@BLOCKED@" not in sys.modules
        print("\\n".join(names))
    """)
    assert result.returncode == 0, result.stderr
    assert tuple(result.stdout.split()) == FREQUENCY_MODULES


def test_supplied_catalog_does_not_initialize_the_runtime() -> None:
    result = _run("""
        from stochastics.frequency.supplied import supplied_frequency_catalog
        catalog = supplied_frequency_catalog()
        assert catalog["families"]
        assert "clr" not in sys.modules
        assert "@BLOCKED@" not in sys.modules
        print("ok")
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_star_import_gives_the_data_plane_and_the_kernels() -> None:
    result = _run("""
        from stochastics.frequency import *
        import stochastics.frequency as frequency
        assert "@BLOCKED@" not in sys.modules
        assert all(name in globals() for name in frequency.__all__)
        assert not hasattr(frequency, "_LAZY_EXPORTS")
        assert atlas14_curve.__module__ == "stochastics.frequency.extraction"
        assert solve_equivalent_record_length.__module__ == "stochastics.frequency.curves"
        assert expected_curve.__module__ == "stochastics.frequency.curves"
        assert validate_aep_range.__module__ == "stochastics.frequency.facades"
        assert estimate_areal_reduction.__module__ == "stochastics.frequency.arf_table"
        assert fit_gev_to_quantiles.__module__ == "stochastics.frequency.fit"
        print("ok")
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
