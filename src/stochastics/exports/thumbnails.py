"""Draw the thumbnail of a storm catalog item, the picture a stormhub build attaches to each storm.

A stormhub 0.5.0 build (``AORCItem.aorc_thumbnail``) saves ``<item id>.thumbnail.png`` beside each
storm item: the storm's accumulation over the transposition domain in inches on matplotlib's
``Spectral_r`` colour map from 0 to a fixed upper limit (12 in by default), with a colour bar
labelled ``Accumulation (Inches)``, the valid transposition region and the home watershed outlined
in grey and the watershed moved to its best placement outlined in black, on a 5 by 5 inch white
figure without title or axis labels. ``write_storm_thumbnail`` draws the same picture from arrays
the caller supplies; ``stochastics.exports.stac`` lists the file as the item's ``thumbnail`` asset.

The picture is not byte-identical to stormhub's (PNG bytes depend on the matplotlib release and its
fonts); the layout, colour map, limits and outlines are the same. The module needs the ``plots``
extra (matplotlib) and imports it only when a thumbnail is drawn. It converts millimetres to inches
when asked and computes nothing else.
"""

from __future__ import annotations

import numbers
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

__all__ = ["THUMBNAIL_SCALE_MAXIMUM", "thumbnail_file_name", "write_storm_thumbnail"]

THUMBNAIL_SCALE_MAXIMUM = 12.0
"""Upper limit of the colour scale in inches, the ``scale_max`` that stormhub's storm search passes."""

_MM_TO_INCH = 0.03937007874015748


def thumbnail_file_name(item_id: str) -> str:
    """Return the file name of an item's thumbnail, ``<item id>.thumbnail.png`` as stormhub names it.

    Parameters
    ----------
    item_id : str
        The STAC item identifier, for a storm its rank as text.

    Returns
    -------
    str
        The file name.

    Raises
    ------
    ValueError
        If ``item_id`` is empty or holds a path separator.

    Examples
    --------
    >>> thumbnail_file_name("3")
    '3.thumbnail.png'
    """
    if not isinstance(item_id, str) or not item_id or "/" in item_id or "\\" in item_id:
        raise ValueError(f"item_id must be a non-empty name without path separators; got {item_id!r}.")
    return f"{item_id}.thumbnail.png"


def _ring(points: Sequence[Sequence[float]], name: str) -> np.ndarray:
    """Return a polygon ring as an ``(n, 2)`` float array, or raise ValueError naming it."""
    try:
        ring = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a sequence of (longitude, latitude) pairs.") from None
    if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3 or not np.all(np.isfinite(ring)):
        raise ValueError(f"{name} must hold at least three finite (longitude, latitude) pairs; got shape {ring.shape}.")
    return ring


def _axis(values: object, name: str) -> np.ndarray:
    """Return a strictly monotonic one-dimensional coordinate axis with at least two values."""
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2 or not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must be one-dimensional with at least two finite values.")
    steps = np.diff(axis)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError(f"{name} must be strictly monotonic.")
    return axis


def _edges(centres: np.ndarray) -> np.ndarray:
    """Return cell edges halfway between centres, extended by half a step at both ends."""
    middle = 0.5 * (centres[:-1] + centres[1:])
    return np.concatenate(([centres[0] - (middle[0] - centres[0])], middle, [centres[-1] + (centres[-1] - middle[-1])]))


def write_storm_thumbnail(path: str | os.PathLike[str], *, accumulation: np.ndarray, longitude: Sequence[float],
                          latitude: Sequence[float], valid_region: Sequence[Sequence[float]],
                          watershed: Sequence[Sequence[float]], transposed_watershed: Sequence[Sequence[float]],
                          units: str = "in", scale_maximum: float = THUMBNAIL_SCALE_MAXIMUM) -> Path:
    """Write the PNG thumbnail of one storm, drawn as a stormhub build draws it.

    Parameters
    ----------
    path : str or os.PathLike
        The PNG file to write, normally ``<item directory>/<item id>.thumbnail.png``
        (``thumbnail_file_name``); its directory is created when missing.
    accumulation : numpy.ndarray
        The storm's accumulation over the window, shape ``(latitude, longitude)``; NaN where a
        cell lies outside the domain or holds no data.
    longitude, latitude : sequence of float
        The cell-centre coordinates of the columns and the rows of ``accumulation``.
    valid_region, watershed, transposed_watershed : sequence of (float, float)
        Exterior rings, ``(longitude, latitude)`` pairs, of the valid transposition region, the
        home watershed and the watershed at its best placement.
    units : {"in", "mm"}, default "in"
        The unit of ``accumulation``; millimetres are converted with stormhub's factor
        ``0.03937007874015748``.
    scale_maximum : real number, default 12.0
        The upper limit of the colour scale in inches: any real number, NumPy scalars included.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        If the grid and its coordinates disagree, a ring is malformed, ``units`` is unknown or
        ``scale_maximum`` is not a positive finite number.
    ImportError
        If matplotlib (the ``plots`` extra) is not installed.
    """
    grid = np.asarray(accumulation, dtype=np.float64)
    x = _axis(longitude, "longitude")
    y = _axis(latitude, "latitude")
    if grid.shape != (y.size, x.size):
        raise ValueError(f"accumulation must have shape (latitude, longitude) = {(y.size, x.size)}; got {grid.shape}.")
    if units not in ("in", "mm"):
        raise ValueError(f"units must be 'in' or 'mm'; got {units!r}.")
    if isinstance(scale_maximum, (bool, np.bool_)) or not isinstance(scale_maximum, numbers.Real) or not (
            np.isfinite(scale_maximum) and scale_maximum > 0):
        raise ValueError(f"scale_maximum must be a positive finite number; got {scale_maximum!r}.")
    rings = [(_ring(valid_region, "valid_region"), 0.7, "gray"), (_ring(watershed, "watershed"), 0.7, "gray"),
             (_ring(transposed_watershed, "transposed_watershed"), 1.0, "black")]
    inches = grid * _MM_TO_INCH if units == "mm" else grid

    # The object interface with the Agg canvas: no pyplot state and no change of the caller's backend.
    from matplotlib import colormaps, patches
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(5, 5))
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    figure.set_facecolor("w")
    mesh = axes.pcolormesh(_edges(x), _edges(y), np.ma.masked_invalid(inches), cmap=colormaps["Spectral_r"],
                           vmin=0, vmax=float(scale_maximum))
    figure.colorbar(mesh, ax=axes, label="Accumulation (Inches)")
    for ring, width, colour in rings:
        axes.add_patch(patches.Polygon(ring, lw=width, facecolor="none", edgecolor=colour))
    axes.set(title=None, xlabel=None, ylabel=None)
    figure.savefig(output, bbox_inches="tight")
    return output
