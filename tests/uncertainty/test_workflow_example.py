"""The SST rainfall UQ workflow example runs end to end and reloads in a fresh process."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sst_rainfall_uq_workflow.py"

pytestmark = pytest.mark.skipif(not EXAMPLE.exists(), reason="the example script is not in this tree (an installed "
                                                             "library without the repository)")


def _workflow():
    """Import the example as a module."""
    spec = importlib.util.spec_from_file_location("sst_rainfall_uq_workflow_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_synthetic_run_exports_and_reloads_on_the_pure_surface(tmp_path: Path) -> None:
    workflow = _workflow()
    result = workflow.run_synthetic(tmp_path / "run", n_replicates=8, seed=73)
    output = Path(result["output"])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    reload = json.loads((output / "standalone-reload.json").read_text(encoding="utf-8"))
    assert reload["summary"] == summary and reload["native_runtime_loaded"] is False
    assert summary["observation_year_count"] == 16 and summary["storm_count"] == 44
    assert summary["observed_empty_years"] == [2006]
    assert summary["ordinary_bootstrap_replicates"] == 8
    assert set(summary["fitted_parents"]) == {"coupled_year", "parametric"}
    assert summary["parent_source"]["status"] == "conditional-two-linear-moment-refit-available-unqualified"
    roots = summary["smaller_samples"]["with_replacement"]["fixed"][0]["roots"]
    assert roots["depth"]["is_available"] is False and "smooth-interior-limiting-law-unavailable" in roots["depth"]["status"]
    assert not (output / "workflow-failure.json").exists()
