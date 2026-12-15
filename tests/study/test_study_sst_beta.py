"""The study's order-statistics band and parent band read Stochastics' one annual-scale Beta."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def test_the_band_and_the_parent_read_the_shared_beta(monkeypatch):
    # Arrange: count the calls of Stochastics' Beta through the runner's band.
    from stochastics.postprocess.uncertainty import beta

    from stochastics.study.sst_steps import tables

    assert not hasattr(tables, "_beta_quantiles")
    calls = []

    def counted(*args):
        calls.append(args)
        return beta.annual_beta_limit_aeps(*args)

    monkeypatch.setattr(tables, "annual_beta_limit_aeps", counted)
    curve = np.linspace(1.0, 0.0, 100) ** 3

    # Act
    tables.band_limits(curve, 5.0, np.array([0.1, 0.01]), 45)

    # Assert
    assert [round(c[0], 12) for c in calls] == [0.95, 0.05] and all(c[2] == 45 for c in calls)  # each limit on the small side
    parent = (Path(tables.__file__).parent / "parent.py").read_text(encoding="utf-8")
    assert "annual_beta_limit_aeps" in parent and "_beta_quantiles(" not in parent
