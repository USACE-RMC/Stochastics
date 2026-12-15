"""Literal tied-rank and exposure-mass truth independent of the package ranker."""
import numpy as np

from catalog.test_stratification import make_catalog
from stochastics.catalog import truncate_to_top
from stochastics.catalog.stratification import StormCatalogStratification, depth_rank_order


def test_tied_depths_and_unequal_exposure_have_literal_partition():
    catalog = make_catalog([9., 1., 9., 4.], [10., 20., 40., 10.])
    # Ascending rank uses catalog index to break a tie; strata reserve remainder upward.
    assert depth_rank_order(catalog).tolist() == [1, 3, 0, 2]
    strata = StormCatalogStratification(catalog, 2)
    assert strata.storms_in_stratum(0).tolist() == [1, 3]
    assert strata.storms_in_stratum(1).tolist() == [0, 2]
    np.testing.assert_allclose(strata.stratum_masses, [6/11, 5/11], rtol=0, atol=2e-16)
    top = truncate_to_top(catalog, 2)
    assert [s.source_basin_average_depth for s in top.storms] == [9., 9.]
    assert [s.exposure_years for s in top.storms] == [10., 40.]
