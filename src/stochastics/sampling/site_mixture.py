"""Site-equalizing importance proposals: a defensive mixture of band-stratified severity axes.

A storm-transposition event law ``p`` over a finite set of items (the catalog's storm-placement pairs) estimates
rare depths well at the sites that many storms cover and poorly at the sites few storms cover: a small or edge
sub-basin sees few events in its own tail. A proposal that spends events on every site's tail equalizes the
precision. With one *severity axis* per site (the item's depth there) the proposal is

.. math::

    q_j = p_j h_j, \\qquad h_j = \\delta + (1 - \\delta) \\sum_k \\alpha_k g_k(j), \\qquad
    g_k(j) = \\frac{s_{b_k(j)}}{\\pi_{k, b_k(j)}},

a defensive share ``delta`` of the target law plus axis components of shares ``alpha_k`` (summing to one). Each
axis is cut into severity bands by the nominal mass strictly below an item (``severity_bands``); ``b_k(j)`` is the
band of item ``j``, ``pi_{k,b}`` the band's nominal mass and ``s_b`` its share of the component's draws, so each
component draws its bands in the shares ``s_b`` and, within a band, the items by their nominal law. Every ``g_k``
averages to one under ``p`` exactly, so ``sum_j q_j = 1``; the importance weight ``p_j / q_j = 1 / h_j`` never
exceeds ``1 / delta``. The weight is the balance-heuristic (deterministic-mixture) weight of the components
[Veach and Guibas 1995; Owen and Zhou 2000], and the defensive share bounds it [Hesterberg 1995].

A tie group (items of one value, such as every dry pair of a sub-basin) stays in the band of the nominal mass
strictly below it, so a band can be empty; an empty band's share passes to the axis's other bands in proportion to
their shares, which keeps the normalization exact.

``SiteMixture.build`` reads the axes a few at a time, in name order, so large per-site tables can be supplied by a
mapping that loads each axis on access; the axes of a batch are banded on worker threads. Everything is NumPy; no native runtime is loaded.

References
----------
.. [Hesterberg 1995] T. Hesterberg, "Weighted average importance sampling and defensive mixture distributions,"
   *Technometrics*, vol. 37, no. 2, pp. 185-194, 1995.
.. [Owen and Zhou 2000] A. Owen and Y. Zhou, "Safe and effective importance sampling," *Journal of the American
   Statistical Association*, vol. 95, no. 449, pp. 135-143, 2000.
.. [Veach and Guibas 1995] E. Veach and L. J. Guibas, "Optimally combining sampling techniques for Monte Carlo
   rendering," in *Proc. SIGGRAPH 95*, 1995, pp. 419-428.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    "DEFAULT_BAND_SHARES",
    "DEFAULT_BAND_TOPS",
    "DEFAULT_DEFENSIVE",
    "FINGERPRINT_VERSION",
    "SiteMixture",
    "severity_bands",
]

DEFAULT_BAND_TOPS: tuple[float, ...] = (1e-3, 1e-2, 1e-1)
"""The survival masses that cut every axis: bands of nominal mass 0.9, 0.09, 0.009 and 0.001."""

DEFAULT_BAND_SHARES: tuple[float, ...] = (0.1, 0.5, 0.3, 0.1)
"""Each axis component's draws over its bands, lowest band first."""

DEFAULT_DEFENSIVE: float = 0.1
"""The defensive share of the target law; the importance weight never exceeds its reciprocal."""

FINGERPRINT_VERSION: str = "stochastics.site-mixture.v1"
"""The version string that opens the mixture's identity stream."""

_TOLERANCE = 1e-12
"""The relative tolerance of a band edge and of the normalization checks."""
_MINIMUM_TOP = 1e-9
"""The smallest band top: a thousand times the edge tolerance, so a band never falls inside it."""
_AXIS_WORKERS = min(8, os.cpu_count() or 1)
"""Axes banded at once by ``SiteMixture.build`` (each worker holds one axis and its sort)."""


def _nominal(values: Any) -> np.ndarray:
    """Return the nominal law normalized to one, refusing negative, non-finite or all-zero masses."""
    nominal = np.array(values, dtype=np.float64).ravel()
    if nominal.size == 0 or not bool(np.all(np.isfinite(nominal) & (nominal >= 0.0))):
        raise ValueError("The nominal law must hold finite non-negative masses.")
    total = math.fsum(nominal.tolist())
    if not total > 0.0:
        raise ValueError("The nominal law has no positive mass.")
    return nominal / total


def _tops(tops: Sequence[float]) -> tuple[float, ...]:
    """Return the band tops, refusing anything but strictly increasing survival masses in (0, 1)."""
    values = tuple(float(t) for t in tops)
    if not values or not all(0.0 < t < 1.0 for t in values) or any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("tops must be strictly increasing survival masses in (0, 1), at least one.")
    if values[0] < _MINIMUM_TOP:
        raise ValueError(f"tops must be at least {_MINIMUM_TOP:g}: a band edge is compared within an absolute "
                         f"tolerance of {_TOLERANCE:g}.")
    return values


def severity_bands(values: ArrayLike, nominal: ArrayLike, tops: Sequence[float] = DEFAULT_BAND_TOPS
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return each item's severity band on one axis and the bands' nominal masses.

    Items are ordered by value; an item's position is the nominal mass strictly below its tie group, and the bands
    cut that position at ``1 - t`` for each top ``t`` (a position within a relative ``1e-12`` of an edge counts as
    reaching it). Band 0 is the lowest; there are ``len(tops) + 1`` bands.

    Parameters
    ----------
    values : array_like
        The finite severity of each item on the axis.
    nominal : array_like
        The items' nominal masses (normalized here).
    tops : sequence of float, default ``DEFAULT_BAND_TOPS``
        Strictly increasing survival masses in ``(0, 1)``.

    Returns
    -------
    tuple of numpy.ndarray
        The band of each item (int64) and each band's nominal mass (float64; a band may be empty).

    Raises
    ------
    ValueError
        If the values are not finite or not one per item, or the tops are malformed.

    Examples
    --------
    >>> band, masses = severity_bands([0.0, 0.0, 1.0, 2.0], [0.25] * 4, tops=(0.5,))
    >>> band.tolist(), masses.tolist()
    ([0, 0, 1, 1], [0.5, 0.5])
    """
    return _bands(values, _nominal(nominal), _tops(tops))


def _bands(values: Any, p: np.ndarray, cuts: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``severity_bands`` of one axis over an already normalized nominal law and checked tops."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size != p.size:
        raise ValueError(f"An axis must give one value per item: {v.size} values for {p.size} items.")
    if not bool(np.all(np.isfinite(v))):
        raise ValueError("Axis values must be finite.")
    order = np.argsort(v, kind="stable")
    sorted_values = v[order]
    cumulative = np.cumsum(p[order])
    below_sorted = cumulative - p[order]
    # Every member of a tie group takes the mass strictly below the group's first member.
    starts = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1]])
    group = np.cumsum(np.r_[True, sorted_values[1:] != sorted_values[:-1]]) - 1
    below_sorted = below_sorted[starts][group]
    edges = np.array([1.0 - t for t in reversed(cuts)])
    band_sorted = np.searchsorted(edges, below_sorted * (1.0 + _TOLERANCE) + _TOLERANCE, side="right")
    band = np.empty(v.size, dtype=np.int64)
    band[order] = band_sorted
    masses = np.bincount(band, weights=p, minlength=len(cuts) + 1)
    return band, masses


def _axis_factor(values: Any, nominal: np.ndarray, tops: tuple[float, ...], shares: np.ndarray) -> np.ndarray:
    """Return ``g`` of one axis: its band share over its band mass, with an empty band's share redistributed.

    ``nominal`` is the law ``severity_bands`` would normalize (``_nominal`` of the mixture's law), formed once by the
    caller for every axis.
    """
    band, masses = _bands(values, nominal, tops)
    used = np.where(masses > 0.0, shares, 0.0)
    total = math.fsum(used.tolist())
    if not total > 0.0:
        # Only bands of zero share hold mass: the component draws the target law on this axis.
        return np.ones(band.size)
    used = used / total
    density = np.divide(used, masses, out=np.zeros_like(used), where=masses > 0.0)
    return density[band]


def _digest_array(hasher: Any, values: np.ndarray) -> None:
    """Feed an array's little-endian float64 bytes and its length to the identity stream."""
    data = np.ascontiguousarray(values, dtype="<f8")
    hasher.update(int(data.size).to_bytes(8, "little"))
    hasher.update(data.tobytes())


@dataclass(frozen=True, eq=False)
class SiteMixture:
    """A defensive mixture proposal over a finite item set: ``q = p h`` with bounded importance weights.

    Build one with ``SiteMixture.build``; the instance is immutable and its arrays are read-only.

    Parameters
    ----------
    nominal : numpy.ndarray
        The target law ``p`` of the items, summing to one.
    ratio : numpy.ndarray
        ``h = q / p`` of each item, averaging to one under ``p``.
    axes : tuple of str
        The axis names, sorted.
    shares : dict
        Each axis's share ``alpha_k`` of the non-defensive draws.
    defensive : float
        The defensive share ``delta``.
    tops : tuple of float
        The band tops of every axis.
    band_shares : tuple of float
        Each axis component's draws over its bands, lowest band first.
    fingerprint : str
        The SHA-256 of the mixture's identity: the version, the nominal law, every axis's name, share and values,
        the defensive share, the tops and the band shares.
    _cumulative : numpy.ndarray
        The proposal's normalized cumulative table, which ``sample`` inverts; built by ``build``, not given by a
        caller.
    """

    nominal: np.ndarray = field(repr=False)
    ratio: np.ndarray = field(repr=False)
    axes: tuple[str, ...]
    shares: dict[str, float]
    defensive: float
    tops: tuple[float, ...]
    band_shares: tuple[float, ...]
    fingerprint: str
    _cumulative: np.ndarray = field(repr=False, compare=False)

    @classmethod
    def build(cls, nominal: ArrayLike, axes: Mapping[str, ArrayLike], *,
              shares: Mapping[str, float] | None = None,
              defensive: float = DEFAULT_DEFENSIVE, tops: Sequence[float] = DEFAULT_BAND_TOPS,
              band_shares: Sequence[float] = DEFAULT_BAND_SHARES) -> SiteMixture:
        """Build the mixture of the given severity axes over the items' nominal law.

        Parameters
        ----------
        nominal : array_like
            The items' nominal masses (normalized here; zero-mass items are never proposed).
        axes : collections.abc.Mapping
            Axis name to the items' severity values on it. The values are read once per axis, in sorted name
            order, a few axes at a time, so a mapping may load each axis on access.
        shares : collections.abc.Mapping, optional
            Axis name to its share of the non-defensive draws, non-negative and summing to one; equal by default.
        defensive : float, default ``DEFAULT_DEFENSIVE``
            The defensive share in ``[0, 1)``.
        tops : sequence of float, default ``DEFAULT_BAND_TOPS``
            The band tops (strictly increasing survival masses in ``(0, 1)``).
        band_shares : sequence of float, default ``DEFAULT_BAND_SHARES``
            One non-negative share per band (``len(tops) + 1``), summing to one.

        Returns
        -------
        SiteMixture
            The mixture.

        Raises
        ------
        ValueError
            If the nominal law, an axis, the shares, the defensive share, the tops or the band shares are malformed,
            or the proposal would never draw an item of positive nominal mass.

        Examples
        --------
        >>> m = SiteMixture.build([0.25] * 4, {"v": [0.0, 1.0, 2.0, 3.0]}, defensive=0.5, tops=(0.25,),
        ...                       band_shares=(0.5, 0.5))
        >>> [round(r, 6) for r in m.ratio.tolist()]
        [0.833333, 0.833333, 0.833333, 1.5]
        """
        p = _nominal(nominal)
        names = tuple(sorted(axes))
        if not names:
            raise ValueError("A mixture needs at least one axis.")
        delta = float(defensive)
        if not (math.isfinite(delta) and 0.0 <= delta < 1.0):
            raise ValueError(f"defensive must lie in [0, 1); got {defensive!r}.")
        cuts = _tops(tops)
        band = np.array([float(s) for s in band_shares], dtype=np.float64)
        if band.size != len(cuts) + 1 or not bool(np.all(np.isfinite(band) & (band >= 0.0))) \
                or abs(math.fsum(band.tolist()) - 1.0) > _TOLERANCE:
            raise ValueError(f"band_shares must give {len(cuts) + 1} non-negative shares summing to one.")
        if shares is None:
            alpha = {name: 1.0 / len(names) for name in names}
        else:
            if set(shares) != set(names):
                raise ValueError("shares must name the axes exactly.")
            alpha = {name: float(shares[name]) for name in names}
            if not all(math.isfinite(a) and a >= 0.0 for a in alpha.values()) \
                    or abs(math.fsum(alpha.values()) - 1.0) > _TOLERANCE:
                raise ValueError("Axis shares must be non-negative and sum to one.")
        hasher = hashlib.sha256(FINGERPRINT_VERSION.encode("utf-8"))
        _digest_array(hasher, p)
        mixed = np.zeros(p.size)
        # The law every axis bands over (``severity_bands`` normalizes the law it is given), formed once.
        banding = _nominal(p)
        # The axes are read in name order a batch at a time; each batch's band factors are evaluated on worker
        # threads (the sorts release the GIL) and added in name order, so the sum is the serial loop's.
        workers = max(1, min(_AXIS_WORKERS, len(names)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for first in range(0, len(names), workers):
                batch = names[first:first + workers]
                loaded = []
                for name in batch:
                    values = np.asarray(axes[name], dtype=np.float64).ravel()
                    if values.size != p.size:
                        raise ValueError(f"Axis {name!r} must give one value per item: {values.size} values for "
                                         f"{p.size} items.")
                    loaded.append(values)
                factors = list(pool.map(
                    lambda item: (_axis_factor(item[1], banding, cuts, band) if alpha[item[0]] > 0.0 else None),
                    zip(batch, loaded, strict=True)))
                for name, values, factor in zip(batch, loaded, factors, strict=True):
                    encoded = name.encode("utf-8")
                    hasher.update(len(encoded).to_bytes(4, "little") + encoded)
                    hasher.update(np.float64(alpha[name]).astype("<f8").tobytes())
                    _digest_array(hasher, values)
                    if factor is not None:
                        mixed += alpha[name] * factor
        ratio = delta + (1.0 - delta) * mixed
        # The ratio averages to one analytically; dividing by its computed mean makes the proposal sum to one.
        mean = math.fsum((p * ratio).tolist())
        if not (mean > 0.0 and abs(mean - 1.0) < 1e-9):
            raise ValueError(f"The mixture does not average to one under the nominal law ({mean!r}).")
        ratio = ratio / mean
        if bool(np.any((p > 0.0) & (ratio <= 0.0))):
            # A proposal that never draws an item of positive nominal mass loses that mass from every estimate.
            raise ValueError("The mixture never draws some items of positive nominal mass: give a positive "
                             "defensive share, or band shares that cover every band holding mass.")
        _digest_array(hasher, np.array([delta, *cuts, *band.tolist()]))
        proposal = p * ratio
        cumulative = np.cumsum(proposal)
        cumulative = cumulative / cumulative[-1]
        if np.any((p > 0.0) & (np.diff(cumulative, prepend=0.0) <= 0.0)):
            raise ValueError("Positive nominal mass lost at cumulative double precision. Increase the defensive "
                             "share or adjust the band shares.")
        for array in (p, ratio, cumulative):
            array.flags.writeable = False
        return cls(nominal=p, ratio=ratio, axes=names, shares=alpha, defensive=delta, tops=cuts,
                   band_shares=tuple(band.tolist()), fingerprint=hasher.hexdigest(), _cumulative=cumulative)

    @property
    def proposal(self) -> np.ndarray:
        """The proposal ``q = p h`` of each item, summing to one."""
        return self.nominal * self.ratio

    @property
    def max_weight(self) -> float:
        """The largest importance weight ``p / q`` over the items of positive mass (at most ``1 / delta``)."""
        positive = self.nominal > 0.0
        return float(1.0 / self.ratio[positive].min())

    def log_likelihood_ratio(self, items: ArrayLike) -> np.ndarray:
        """Return ``log(p_j / q_j)`` of the given items.

        Parameters
        ----------
        items : array_like
            Item indices.

        Returns
        -------
        numpy.ndarray
            The log importance weights, ``-log h_j``.

        Raises
        ------
        ValueError
            If an index is outside the item set or names an item of no nominal mass.
        """
        index = np.asarray(items, dtype=np.int64).ravel()
        if np.any((index < 0) | (index >= self.nominal.size)):
            raise ValueError("An item index is outside the mixture's item set.")
        if np.any(self.nominal[index] <= 0.0):
            raise ValueError("An item has no nominal mass, so the proposal never draws it.")
        return -np.log(self.ratio[index])

    def sample(self, uniforms: ArrayLike) -> np.ndarray:
        """Draw items from the proposal: each uniform's item is the first cumulative entry above it.

        Parameters
        ----------
        uniforms : array_like
            Uniforms in ``[0, 1)``.

        Returns
        -------
        numpy.ndarray
            The drawn item indices (int64).

        Raises
        ------
        ValueError
            If a uniform lies outside ``[0, 1)``.
        """
        u = np.asarray(uniforms, dtype=np.float64).ravel()
        if not bool(np.all(np.isfinite(u) & (u >= 0.0) & (u < 1.0))):
            raise ValueError("Mixture uniforms must lie in [0, 1).")
        index = np.searchsorted(self._cumulative, u, side="right")
        return np.minimum(index, self.nominal.size - 1).astype(np.int64)

    @classmethod
    def from_dict(cls, document: Mapping[str, Any], nominal: ArrayLike, axes: Mapping[str, ArrayLike]) -> SiteMixture:
        """Rebuild a mixture from its recorded document (``to_dict``) over the same nominal law and axes.

        The document holds no arrays, so the nominal law and the axis values are supplied again; the mixture is
        rebuilt with the recorded shares, defensive share, tops and band shares (``build``), and its identity must
        reproduce the recorded one bit for bit.

        Parameters
        ----------
        document : collections.abc.Mapping
            A ``to_dict`` document (``type`` ``SiteMixture``, ``version`` ``FINGERPRINT_VERSION``).
        nominal : array_like
            The items' nominal masses the mixture was built over.
        axes : collections.abc.Mapping
            Axis name to the items' severity values, naming exactly the document's axes (a mapping may load each
            axis on access, as ``build`` reads it).

        Returns
        -------
        SiteMixture
            The mixture, equal to the recorded one.

        Raises
        ------
        ValueError
            If the document is not a site-mixture document of this version, lacks a member, names other axes or
            another item count than the nominal law's, or the rebuilt mixture's fingerprint differs from the
            recorded one (other nominal law, axis values or parameters).

        Examples
        --------
        >>> m = SiteMixture.build([0.25] * 4, {"v": [0.0, 1.0, 2.0, 3.0]}, defensive=0.5, tops=(0.25,),
        ...                       band_shares=(0.5, 0.5))
        >>> SiteMixture.from_dict(m.to_dict(), [0.25] * 4, {"v": [0.0, 1.0, 2.0, 3.0]}).fingerprint == m.fingerprint
        True
        """
        if not isinstance(document, Mapping):
            raise ValueError(f"A site-mixture document is a mapping; got {type(document).__name__}.")
        if document.get("type") != "SiteMixture":
            raise ValueError(f"The document's type is {document.get('type')!r}, not 'SiteMixture'.")
        if document.get("version") != FINGERPRINT_VERSION:
            raise ValueError(f"The document's version is {document.get('version')!r}; this package reads "
                             f"{FINGERPRINT_VERSION!r}.")
        missing = [key for key in ("axes", "defensive", "tops", "band_shares", "items", "fingerprint")
                   if key not in document]
        if missing:
            raise ValueError(f"The site-mixture document lacks {missing}.")
        shares = document["axes"]
        if not isinstance(shares, Mapping) or set(shares) != set(axes):
            raise ValueError(f"The supplied axes {sorted(axes)} are not the document's axes "
                             f"{sorted(shares) if isinstance(shares, Mapping) else shares!r}.")
        size = _nominal(nominal).size
        if isinstance(document["items"], bool) or document["items"] != size:
            raise ValueError(f"The document records {document['items']!r} items; the nominal law holds {size}.")
        # The law goes to ``build`` as given, so its normalization is the original build's, bit for bit.
        mixture = cls.build(nominal, axes, shares={str(k): float(v) for k, v in shares.items()},
                            defensive=float(document["defensive"]), tops=tuple(document["tops"]),
                            band_shares=tuple(document["band_shares"]))
        if mixture.fingerprint != document["fingerprint"]:
            raise ValueError(f"The rebuilt mixture's fingerprint {mixture.fingerprint[:12]} is not the recorded "
                             f"{str(document['fingerprint'])[:12]}: the nominal law, an axis or a parameter differs.")
        return mixture

    def to_dict(self) -> dict[str, Any]:
        """Return the mixture's parameters and identity (no arrays) for a recipe configuration.

        Returns
        -------
        dict
            ``type``, ``axes`` (name to share), ``defensive``, ``tops``, ``band_shares``, ``items``,
            ``max_weight`` and ``fingerprint``.
        """
        return {"type": "SiteMixture", "version": FINGERPRINT_VERSION,
                "axes": {name: self.shares[name] for name in self.axes}, "defensive": self.defensive,
                "tops": list(self.tops), "band_shares": list(self.band_shares), "items": int(self.nominal.size),
                "max_weight": self.max_weight, "fingerprint": self.fingerprint}
