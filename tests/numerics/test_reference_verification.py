"""The reference verification benchmarks that pin numerics primitives, replayed at the reference tolerances.

``data/stratified_bins_{normal,gumbel}.csv`` and ``data/copula_conditional.csv`` are byte-identical
copies of the published verification data (git blobs ``7d7f6f9f``, ``798210e6`` and ``681e9e6a``).

- The stratified bins come from the RMC 2022 stratified-sampling routine in R; the test rebuilds them with ``MagnitudeStratification``, which calls
  ``Stratify.Probabilities`` on the non-exceedance range ``[1 - 0.99, 1 - 1e-8]`` with 20 bins and
  exhaustive weights, at 1e-12 for the probabilities and weights and 1e-9 for the variate bounds
  (one CDF/inverse-CDF round trip in another language).
- The copula benchmark's Normal-family rows (``u2 = Phi(theta z1 + sqrt(1 - theta**2) z_v)``) pin
  ``standard_z`` and ``standard_cdf`` at the ``NormalTolerance`` of 1e-9, and every
  row pins the Gumbel(500, 90) marginal quantile at 1e-12 relative. The Clayton and Gumbel
  copulas themselves are not part of this package.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from pynumerics.distributions import Gumbel, standard_cdf, standard_z
from pynumerics.sampling import stratify_probabilities

DATA = Path(__file__).resolve().parent / "data"


def _columns(name: str) -> dict[str, np.ndarray]:
    """Read a commented CSV into float columns."""
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row and not row[0].startswith("#")]
    header, body = rows[0], rows[1:]
    return {key: np.array([float(row[i]) for row in body]) for i, key in enumerate(header)}


@pytest.mark.parametrize(("name", "distribution", "lower_key", "upper_key"), [
    ("stratified_bins_normal.csv", "normal", "ZLower", "ZUpper"),
    ("stratified_bins_gumbel.csv", "gumbel", "YLower", "YUpper"),
])
def test_stratified_bins_match_the_r_routine(name: str, distribution: str, lower_key: str, upper_key: str) -> None:
    data = _columns(name)
    bins = stratify_probabilities(1.0 - 0.99, 1.0 - 1e-8, 20, distribution, True).bins
    assert len(bins) == data["Bin"].size == 20
    np.testing.assert_allclose([b.lower_bound for b in bins], data["PLower"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose([b.upper_bound for b in bins], data["PUpper"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose([b.weight for b in bins], data["Weight"], rtol=0.0, atol=1e-12)
    variate = (lambda p: standard_z(p)) if distribution == "normal" else Gumbel(0.0, 1.0).inverse_cdf
    np.testing.assert_allclose(variate(np.array([b.lower_bound for b in bins])), data[lower_key], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(variate(np.array([b.upper_bound for b in bins])), data[upper_key], rtol=0.0, atol=1e-9)


def test_copula_normal_rows_and_gumbel_marginal() -> None:
    data = _columns("copula_conditional.csv")
    assert data["FamilyCode"].size == 810
    normal = data["FamilyCode"] == 0.0
    theta = data["Theta"][normal]
    u2 = standard_cdf(theta * standard_z(data["U1"][normal])
                      + np.sqrt(1.0 - theta * theta) * standard_z(data["V"][normal]))
    assert np.count_nonzero(normal) == 324
    np.testing.assert_allclose(u2, data["ExpectedU2"][normal], rtol=0.0, atol=1e-9)
    marginal = Gumbel(500.0, 90.0)
    np.testing.assert_allclose(marginal.inverse_cdf(data["ExpectedU2"]), data["ExpectedV2"], rtol=1e-12, atol=0.0)
    assert math.isfinite(float(np.max(data["ExpectedV2"])))
