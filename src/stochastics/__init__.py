"""Stochastics: stochastic rainfall forcing for flood simulation.

The package owns storm catalogs, storm transposition sampling, exposure weights,
extrapolation limits, arrival-rate calibration, isopercentile normalization,
precipitation-frequency inputs, forcing uncertainty products, and the frequency-curve
post-processor. It never routes a basin. Its numerical primitives are RMC.Numerics itself, loaded
through ``pynumerics`` on the .NET 10 runtime (started at the first call, never at import), and its
kernels follow a documented operation order, so their results are reproducible bit for bit
(``docs/determinism.md``).
"""

from stochastics._version import __version__

__all__ = ["__version__"]
