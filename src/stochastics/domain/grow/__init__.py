"""Transposition domains grown outward from a basin, with their regional frequency analysis (GROW).

A domain is the largest region round the basin whose storms are like the basin's and whose annual maxima pass Hosking and
Wallis's heterogeneity measure. ``barrier`` reads the published units a study states as barriers; ``layout`` holds every
placement of the basin's mask with its footprint share across a barrier; ``exceedances`` builds each lattice placement's
storm tables. ``similarity`` sets each site's storms against the basin's (season, width, wettest-day share, level and
elevation) and orders the sites a region of influence takes them in, round hard barriers and late across soft ones.
``build`` tests the nested regions of that order with ``homogeneity`` (discordancy, ``H``, ``Z``, the regional L-moment
algorithm and its simulated bounds), keeps the largest acceptably homogeneous one and fits its regional parent.
``diagnostics`` scores any domain, grown or not, on the same measures. ``stochastics.domain.grow.synthetic_env``, imported on
request, builds a wholly synthetic layout and storm record with planted differences to verify the rule on. The SLAM port in ``stochastics.domain`` is left as it
is; ``similarity.join_order`` takes its best-first growth and none of its statistics.
"""

from stochastics.domain.grow import (
    barrier,
    build,
    diagnostics,
    exceedances,
    homogeneity,
    layout,
    similarity,
)

__all__ = ["barrier", "build", "diagnostics", "exceedances", "homogeneity", "layout", "similarity"]
