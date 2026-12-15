"""Parameter ensembles of a distribution family, interchangeable with RMC-BestFit.

A ``ParameterEnsemble`` is an immutable set of parameter rows of one Numerics family (in the
family's parameter order), optional non-negative row weights, a free-text source, and the
SHA-256 ``digest`` of an imported ensemble: each row's values in ``G17`` text joined by ``|``,
then ``;`` and the weight in ``G17``, then a newline, hashed as UTF-8. Rows without weights are
digested with weight zero, the ``ParameterSet`` default.

``equal_weight`` is the resampling of ``FrequencyCurve.Estimate(IList<ParameterSet>)``: when the
weights differ, the same number of rows is drawn with replacement by the cumulative-weight walk
of ``DrawWeightedRows`` with a Mersenne Twister seeded by the curve's ``PRNGSeed``, and the drawn
rows carry unit weight; when the weights are equal the rows are returned unchanged.

Readers: ``from_curve_xml`` (the ``ImportedEnsemble`` of a serialized ``FrequencyCurve``,
deflate-compressed base64 XML, checked against its ``EnsembleDigest``), ``from_bestfit`` (a CSV or
XLSX parameter-set table with a header row, mapped through a per-family column map), and
``from_json``. Writers: ``to_json``, ``to_csv`` and ``to_parquet``. The JSON product is the
``stochastics.numerics.parameter-ensemble`` contract, version 1.0.

The log families (``LOG_BASE_FAMILIES``) carry the logarithm base their parameters are in: rows are
evaluated in that base, and the records write it as ``base``. A record of a log family without ``base``
is in base 10 (the Numerics default), so records written before the field keep their meaning. The base
is not part of the reference digest.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np

from stochastics._dotnet import format_g17
from stochastics.identity import format_double
from pynumerics.multivariate import Multinomial
from pynumerics.distributions import create_distribution, FAMILIES, UnivariateDistribution
from stochastics.random import MersenneTwister

__all__ = [
    "BESTFIT_COLUMNS",
    "CONTRACT",
    "CONTRACT_VERSION",
    "DEFAULT_LOG_BASE",
    "LOG_BASE_FAMILIES",
    "ParameterEnsemble",
    "draw_weighted_rows",
    "format_g17",
]

CONTRACT = "stochastics.numerics.parameter-ensemble"
"""The contract identifier of the JSON product."""

CONTRACT_VERSION = "1.0"
"""The contract version of the JSON product."""

BESTFIT_COLUMNS: dict[str, tuple[tuple[str, ...], ...]] = {
    "GeneralizedExtremeValue": (("Xi", "Location"), ("Alpha", "Scale"), ("Kappa", "Shape")),
    "GeneralizedPareto": (("Xi", "Location"), ("Alpha", "Scale"), ("Kappa", "Shape")),
    "Gumbel": (("Xi", "Location"), ("Alpha", "Scale")),
    "Normal": (("Mu", "Mean", "Location"), ("Sigma", "StandardDeviation", "Scale")),
    "LogNormal": (("Mu", "Mean", "Location"), ("Sigma", "StandardDeviation", "Scale")),
    "LnNormal": (("Mean", "Mu"), ("StandardDeviation", "Sigma")),
    "PearsonTypeIII": (("Mu", "Mean", "Location"), ("Sigma", "StandardDeviation", "Scale"), ("Gamma", "Skew", "Shape")),
    "LogPearsonTypeIII": (("Mu", "Mean", "Location"), ("Sigma", "StandardDeviation", "Scale"),
                          ("Gamma", "Skew", "Shape")),
    "KappaFour": (("Xi", "Location"), ("Alpha", "Scale"), ("Kappa", "Shape"), ("Hondo", "Shape2", "H")),
}
"""Accepted header names for each family's parameters, in Numerics order (matched case-insensitively,
ignoring spaces and underscores); an optional ``Weight`` column carries the row weights."""

_WEIGHT_HEADERS = ("weight", "weights")

LOG_BASE_FAMILIES = ("LogNormal", "LogPearsonTypeIII")
"""The families whose parameters are moments of a logarithm in a settable base (the Numerics ``Base``)."""

DEFAULT_LOG_BASE = 10.0
"""The base of a log family's record that names none (the Numerics default)."""


def draw_weighted_rows(weights: Any, count: int, prng_seed: int, *, uniforms: Any = None) -> np.ndarray:
    """Return row indices drawn with replacement by normalized weight (``DrawWeightedRows``).

    The one cumulative-weight walk: drawing weighted rows and
    mapping ensemble rows (its non-identity branch) share it. Negative weights count as
    zero; the cumulative weights are accumulated in row order (uniform steps when no weight is positive) with
    the last set to one; each uniform of a Mersenne Twister seeded with ``prng_seed`` selects the first row
    whose cumulative weight exceeds it.

    Parameters
    ----------
    weights : array_like
        One weight per row (at least one row).
    count : int
        The number of draws.
    prng_seed : int
        The Mersenne Twister seed.
    uniforms : array_like, optional
        Explicit fixed-plan assignments in [0, 1); bypasses random generation.

    Returns
    -------
    numpy.ndarray
        Shape ``(count,)``, dtype ``int64``.

    Raises
    ------
    ValueError
        If there are no rows.
    """
    values = np.asarray(weights, dtype=np.float64).ravel()
    n = int(values.size)
    if n < 1:
        raise ValueError("At least one row is required.")
    total = 0.0
    for weight in values.tolist():
        total += max(0.0, weight)
    cumulative = np.empty(n, dtype=np.float64)
    running = 0.0
    for i, weight in enumerate(values.tolist()):
        running += max(0.0, weight) / total if total > 0.0 else 1.0 / n
        cumulative[i] = running
    cumulative[n - 1] = 1.0
    if uniforms is None:
        uniforms = MersenneTwister(int(prng_seed)).next_doubles(int(count))
    else:
        uniforms = np.asarray(uniforms, dtype=np.float64)
        if (uniforms.shape != (count,) or np.any(~np.isfinite(uniforms))
                or np.any(uniforms < 0) or np.any(uniforms >= 1)):
            raise ValueError("uniforms must contain count finite assignments in [0, 1).")
    return Multinomial.categorical_indices(cumulative, uniforms).astype(np.int64)


def _ensemble_digest(values: np.ndarray, weights: np.ndarray) -> str:
    """Return ``FrequencyCurve.ComputeEnsembleDigest`` of rows and weights."""
    lines = []
    for row, weight in zip(values.tolist(), weights.tolist(), strict=True):
        lines.append("|".join(format_g17(v) for v in row) + ";" + format_g17(weight) + "\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _family_names(family: str) -> tuple[str, ...]:
    """Return the Numerics parameter names of a family, or raise naming the family."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {sorted(FAMILIES)}; got {family!r}.")
    return FAMILIES[family].parameter_names


@dataclass(frozen=True, eq=False)
class ParameterEnsemble:
    """An immutable ensemble of parameter rows of one distribution family.

    Parameters
    ----------
    family : str
        The Numerics ``UnivariateDistributionType`` name (a key of ``FAMILIES``).
    values : array_like
        Shape ``(n, p)``: one row per parameter set, in the family's parameter order; at least
        one row, every value finite.
    weights : array_like, optional
        Shape ``(n,)``: finite, non-negative row weights, or None for unweighted rows.
    source : str, optional
        Free text naming where the ensemble came from.
    base : float, optional
        The logarithm base of a log family's parameters (``LOG_BASE_FAMILIES``), finite and greater
        than one; default ``DEFAULT_LOG_BASE``. None for the other families.

    Raises
    ------
    ValueError
        If the family is unknown, there are no rows, a row has the wrong count or a non-finite
        value, or a weight is negative or not finite (``CopyAndCheckRows``); or a base is given for a
        family without one, or a log family's base is not finite and greater than one.

    Examples
    --------
    >>> from stochastics.frequency.ensemble import ParameterEnsemble
    >>> ensemble = ParameterEnsemble("Gumbel", [[10.0, 2.0], [11.0, 2.5]])
    >>> ensemble.parameter_names, len(ensemble.digest)
    (('Xi', 'Alpha'), 64)
    """

    family: str
    values: np.ndarray
    weights: np.ndarray | None = None
    source: str = ""
    base: float | None = None
    parameter_names: tuple[str, ...] = field(init=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        names = _family_names(self.family)
        values = np.array(self.values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError("An ensemble needs at least one parameter set (a two-dimensional array of rows).")
        if values.shape[1] != len(names):
            raise ValueError(f"Each parameter set must carry {len(names)} values for the {self.family} family; "
                             f"got {values.shape[1]}.")
        bad = np.flatnonzero(~np.all(np.isfinite(values), axis=1))
        if bad.size:
            raise ValueError(f"Parameter set {int(bad[0]) + 1} has a non-finite value.")
        weights = None
        if self.weights is not None:
            weights = np.array(self.weights, dtype=np.float64)
            if weights.shape != (values.shape[0],):
                raise ValueError(f"weights must have one entry per parameter set; got shape {weights.shape}.")
            invalid = np.flatnonzero(~np.isfinite(weights) | (weights < 0.0))
            if invalid.size:
                raise ValueError(f"Parameter set {int(invalid[0]) + 1} has an invalid weight; weights must be finite "
                                 "and non-negative.")
            weights.setflags(write=False)
        values.setflags(write=False)
        if self.family in LOG_BASE_FAMILIES:
            base = DEFAULT_LOG_BASE if self.base is None else float(self.base)
            if not (np.isfinite(base) and base > 1.0):
                raise ValueError(f"The {self.family} base must be finite and greater than one; got {self.base!r}.")
            object.__setattr__(self, "base", base)
        elif self.base is not None:
            raise ValueError(f"The {self.family} family has no logarithm base; got base={self.base!r}.")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "source", str(self.source))
        object.__setattr__(self, "parameter_names", names)
        object.__setattr__(self, "digest", _ensemble_digest(values, self.row_weights))

    def __eq__(self, other: object) -> bool:
        """Return True for the same family, source, base, and bitwise-equal rows and weights."""
        if not isinstance(other, ParameterEnsemble):
            return NotImplemented
        same_weights = (self.weights is None and other.weights is None) or (
            self.weights is not None and other.weights is not None
            and self.weights.tobytes() == other.weights.tobytes())
        return (self.family == other.family and self.source == other.source and self.base == other.base
                and same_weights
                and self.values.shape == other.values.shape and self.values.tobytes() == other.values.tobytes())

    def __hash__(self) -> int:
        """Return a hash of the family, digest, source and base."""
        return hash((self.family, self.digest, self.source, self.base))

    @property
    def size(self) -> int:
        """The number of parameter sets."""
        return int(self.values.shape[0])

    @property
    def row_weights(self) -> np.ndarray:
        """The stored weights: the given weights, or zeros (the ``ParameterSet`` default)."""
        return self.weights if self.weights is not None else np.zeros(self.size)

    def has_unequal_weights(self) -> bool:
        """Return whether at least two row weights differ (``HasUnequalWeights``).

        Returns
        -------
        bool
            True when the weights are not all equal.
        """
        weights = self.row_weights
        return bool(np.any(weights[1:] != weights[0]))

    def draw_weighted_rows(self, count: int, prng_seed: int) -> np.ndarray:
        """Return row indices drawn with replacement by normalized weight (``DrawWeightedRows``).

        The cumulative weights are accumulated in row order (uniform steps when no weight is
        positive) with the last set to one; each uniform of a Mersenne Twister seeded with
        ``prng_seed`` selects the first row whose cumulative weight exceeds it.

        Parameters
        ----------
        count : int
            The number of draws.
        prng_seed : int
            The Mersenne Twister seed (the curve's ``PRNGSeed``).

        Returns
        -------
        numpy.ndarray
            Shape ``(count,)``, dtype ``int64``.
        """
        return draw_weighted_rows(self.row_weights, count, prng_seed)

    def equal_weight(self, prng_seed: int) -> ParameterEnsemble:
        """Return the equal-weight ensemble a curve summarizes (``EqualWeightRows``).

        Parameters
        ----------
        prng_seed : int
            The resampling seed (the curve's ``PRNGSeed``).

        Returns
        -------
        ParameterEnsemble
            This ensemble when the weights are equal; otherwise the same number of rows drawn
            by ``draw_weighted_rows``, each with unit weight.
        """
        if not self.has_unequal_weights():
            return self
        rows = self.draw_weighted_rows(self.size, prng_seed)
        return ParameterEnsemble(self.family, self.values[rows], np.ones(self.size), source=self.source,
                                 base=self.base)

    def valid_mask(self) -> np.ndarray:
        """Return which rows the family accepts (``ValidateParameters(values, false)``).

        Returns
        -------
        numpy.ndarray
            Shape ``(n,)``, dtype ``bool``.
        """
        return np.asarray(self._prototype().parameter_set_validity(self.values), dtype=bool)

    def distributions(self) -> list[UnivariateDistribution | None]:
        """Return one distribution per row, None for rows the family refuses (``MaterializeRows``).

        Returns
        -------
        list
            The distributions in row order.
        """
        mask = self.valid_mask()
        return [self._with_base(create_distribution(self.family, row)) if ok else None
                for row, ok in zip(self.values.tolist(), mask.tolist(), strict=True)]

    def quantiles(self, probabilities: Any) -> np.ndarray:
        """Return every row's quantiles of the given non-exceedance probabilities.

        Parameters
        ----------
        probabilities : array_like
            Probabilities in ``[0, 1]``.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, len(probabilities))``; rows the family refuses are NaN.
        """
        p = np.atleast_1d(np.asarray(probabilities, dtype=np.float64))
        table, _ = self._prototype().parameter_set_quantile_table(self.values, p)
        return np.asarray(table, dtype=np.float64).reshape(self.size, p.size)

    def _prototype(self) -> Any:
        """Return a default-parameter RMC.Numerics distribution of the family, the template of the row calls.

        A log family's prototype carries the ensemble's base, which the row calls keep.
        """
        return self._with_base(create_distribution(self.family))

    def _with_base(self, distribution: Any) -> Any:
        """Set the ensemble's base on a log family's distribution and return it."""
        if self.base is not None:
            distribution.base = self.base
        return distribution

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready ``stochastics.numerics.parameter-ensemble`` record.

        Returns
        -------
        dict
            The contract, version, family, parameter names, rows, weights, source and digest, and the
            ``base`` of a log family (the other families' records hold no ``base``).
        """
        record = {"contract": CONTRACT, "version": CONTRACT_VERSION, "family": self.family,
                  "parameter_names": list(self.parameter_names), "values": self.values.tolist(),
                  "weights": None if self.weights is None else self.weights.tolist(), "source": self.source,
                  "digest": self.digest}
        if self.base is not None:
            record["base"] = self.base
        return record

    def to_json(self, path: str | Path | None = None) -> str:
        """Return (and optionally write) the JSON product.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            A file to write as UTF-8 with LF line ends.

        Returns
        -------
        str
            The JSON text (doubles in shortest round-trip form).
        """
        text = json.dumps(self.to_dict(), indent=1) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8", newline="\n")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> ParameterEnsemble:
        """Read the JSON product from a path or a JSON string, checking contract and digest.

        Parameters
        ----------
        source : str or pathlib.Path
            A path to a ``.json`` file, or the JSON text itself.

        Returns
        -------
        ParameterEnsemble
            The ensemble.

        Raises
        ------
        ValueError
            If the contract or version differs, the recorded digest does not match the rows, or the
        ``base`` is invalid for the family (a log family's record without one is in base 10).
        """
        text = source.read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
        if not text.lstrip().startswith("{"):
            text = Path(text).read_text(encoding="utf-8")
        record = json.loads(text)
        if record.get("contract") != CONTRACT or record.get("version") != CONTRACT_VERSION:
            raise ValueError(f"Not a {CONTRACT} {CONTRACT_VERSION} record.")
        ensemble = cls(record["family"], record["values"], record.get("weights"), source=record.get("source", ""),
                       base=record.get("base"))
        if record.get("digest") not in (None, ensemble.digest):
            raise ValueError("The recorded digest does not match the parameter sets.")
        return ensemble

    def to_csv(self, path: str | Path) -> Path:
        """Write the rows as CSV: the parameter names (and ``Weight``) as header, shortest round-trip doubles.

        Parameters
        ----------
        path : str or pathlib.Path
            The file to write (UTF-8, LF line ends).

        Returns
        -------
        pathlib.Path
            The written file; ``from_bestfit(path, family)`` reads it back exactly.
        """
        header = list(self.parameter_names) + (["Weight"] if self.weights is not None else [])
        lines = [",".join(header)]
        for i, row in enumerate(self.values.tolist()):
            cells = [format_double(v) for v in row]
            if self.weights is not None:
                cells.append(format_double(float(self.weights[i])))
            lines.append(",".join(cells))
        target = Path(path)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return target

    def to_parquet(self, path: str | Path) -> Path:
        """Write the rows as Parquet (one float64 column per parameter, and ``Weight``), with the contract metadata.

        Parameters
        ----------
        path : str or pathlib.Path
            The file to write.

        Returns
        -------
        pathlib.Path
            The written file.

        Raises
        ------
        ImportError
            If ``pyarrow`` is not installed (``pip install "hydrostochastics[frequency]"``).
        """
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as error:  # pragma: no cover - exercised only without pyarrow
            raise ImportError('Writing Parquet needs pyarrow: pip install "hydrostochastics[frequency]".') from error
        columns = {name: self.values[:, j] for j, name in enumerate(self.parameter_names)}
        if self.weights is not None:
            columns["Weight"] = np.asarray(self.weights)
        metadata = {"contract": CONTRACT, "version": CONTRACT_VERSION, "family": self.family, "source": self.source,
                    "digest": self.digest}
        if self.base is not None:
            metadata["base"] = self.base
        table = pa.table(columns).replace_schema_metadata({k: str(v) for k, v in metadata.items()})
        target = Path(path)
        pq.write_table(table, target)
        return target

    @classmethod
    def from_bestfit(cls, path: str | Path, family: str, *, source: str | None = None,
                     base: float | None = None) -> ParameterEnsemble:
        """Read a parameter-set table (CSV, or XLSX with ``openpyxl``) through the family's column map.

        The first row is the header. Each family parameter is taken from the first column whose
        header matches one of its names in ``BESTFIT_COLUMNS`` (case-insensitively, ignoring
        spaces and underscores); an optional ``Weight`` column gives the row weights. Other
        columns (a set number, a log-likelihood) are ignored, and blank rows are skipped.

        Parameters
        ----------
        path : str or pathlib.Path
            A ``.csv`` or ``.xlsx`` file (the first worksheet is read).
        family : str
            The family the table parameterizes.
        source : str, optional
            The provenance text; defaults to the file name.
        base : float, optional
            The logarithm base of a log family's parameters (the table does not carry one); default 10.

        Returns
        -------
        ParameterEnsemble
            The ensemble.

        Raises
        ------
        ValueError
            If a family parameter has no matching column or a cell is not a number.
        ImportError
            If an XLSX file is read without ``openpyxl`` installed.
        """
        target = Path(path)
        rows = _read_table(target)
        if not rows:
            raise ValueError(f"{target.name} holds no header row.")
        header = [_normalize_header(cell) for cell in rows[0]]
        columns = []
        for names in BESTFIT_COLUMNS[family] if family in BESTFIT_COLUMNS else _family_columns(family):
            index = next((header.index(_normalize_header(name)) for name in names
                          if _normalize_header(name) in header), None)
            if index is None:
                raise ValueError(f"{target.name} has no column for the {family} parameter {names[0]} "
                                 f"(accepted headers: {', '.join(names)}).")
            columns.append(index)
        weight_index = next((header.index(name) for name in _WEIGHT_HEADERS if name in header), None)
        values, weights = [], []
        for number, row in enumerate(rows[1:], start=2):
            if not any(str(cell).strip() for cell in row if cell is not None):
                continue
            try:
                values.append([float(row[i]) for i in columns])
                if weight_index is not None:
                    weights.append(float(row[weight_index]))
            except (TypeError, ValueError, IndexError):
                raise ValueError(f"{target.name} row {number} holds a cell that is not a number.") from None
        return cls(family, values, weights if weight_index is not None else None,
                   source=target.name if source is None else source, base=base)

    @classmethod
    def from_curve_xml(cls, curve: str | Path | ElementTree.Element) -> ParameterEnsemble:
        """Read the imported ensemble of a serialized ``FrequencyCurve`` XML element.

        The parent family comes from ``ParentDistribution/Distribution[@Type]``; the rows from the
        ``ImportedEnsemble`` element (deflate-compressed, base64-encoded ``Rows`` of ``ParameterSet``
        elements with ``|``-separated ``G17`` values and a ``Weight``); the recomputed digest must
        equal the curve's ``EnsembleDigest``.

        Parameters
        ----------
        curve : str, pathlib.Path or xml.etree.ElementTree.Element
            A path to the curve's XML, the XML text, or the parsed ``FrequencyCurve`` element.

        Returns
        -------
        ParameterEnsemble
            The imported rows and weights, in stored order, with the curve's name as source.

        Raises
        ------
        ValueError
            If the element is not a frequency curve, it carries no imported ensemble, its parent
            family is not implemented, or the digest does not match.
        """
        element = _curve_element(curve)
        if element.tag != "FrequencyCurve":
            raise ValueError(f"Expected a FrequencyCurve element; got {element.tag!r}.")
        if element.get("EnsembleImported", "False").lower() != "true":
            raise ValueError("The curve carries no imported ensemble (its own realizations are stored only in the "
                             "binary results).")
        parent = element.find("ParentDistribution/Distribution")
        if parent is None or parent.get("Type") not in FAMILIES:
            family_name = None if parent is None else parent.get("Type")
            raise ValueError(f"The curve's parent family {family_name!r} is not implemented here.")
        family = str(parent.get("Type"))
        encoded = element.findtext("ImportedEnsemble") or ""
        xml = zlib.decompress(base64.b64decode(encoded), -15).decode("utf-8")
        values, weights = [], []
        for row in ElementTree.fromstring(xml):
            values.append([float(v) for v in row.get("Values", "").split("|")])
            weights.append(float(row.get("Weight", "0")))
        ensemble = cls(family, values, weights, source=element.get("Name", "") or "FrequencyCurve")
        recorded = element.get("EnsembleDigest")
        if recorded is not None and recorded != ensemble.digest:
            raise ValueError("The curve's EnsembleDigest does not match its imported parameter sets.")
        return ensemble


def _family_columns(family: str) -> tuple[tuple[str, ...], ...]:
    """Return single-name column groups for a family without a BestFit map."""
    return tuple((name,) for name in _family_names(family))


def _normalize_header(cell: Any) -> str:
    """Return a header cell lower-cased without spaces and underscores."""
    return "".join(ch for ch in str(cell).strip().lower() if ch not in " _")


def _read_table(path: Path) -> list[list[Any]]:
    """Return the rows of a CSV or the first worksheet of an XLSX file."""
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            from openpyxl import load_workbook
        except ImportError as error:  # pragma: no cover - exercised only without openpyxl
            raise ImportError('Reading XLSX needs openpyxl: pip install "hydrostochastics[frequency]".') from error
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            return [list(row) for row in workbook.worksheets[0].iter_rows(values_only=True)]
        finally:
            workbook.close()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.reader(handle)]


def _curve_element(curve: str | Path | ElementTree.Element) -> ElementTree.Element:
    """Return the ``FrequencyCurve`` element from a path, XML text or element."""
    if isinstance(curve, ElementTree.Element):
        return curve
    if isinstance(curve, Path):
        return ElementTree.fromstring(curve.read_text(encoding="utf-8-sig"))
    text = str(curve)
    if text.lstrip().startswith("<"):
        return ElementTree.fromstring(text)
    return ElementTree.fromstring(Path(text).read_text(encoding="utf-8-sig"))

