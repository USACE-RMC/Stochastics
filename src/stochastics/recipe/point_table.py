"""The exact co-monotonic median nodes of a holder-produced uncertain magnitude table."""
from dataclasses import dataclass
import hashlib
import json
import math
from stochastics.frequency.enums import DepthBasis, FrequencyVariable, UnitSystem
from stochastics.frequency.tabular import EmpiricalDistribution

__all__ = ["StoredPointMedian"]


@dataclass(frozen=True)
class StoredPointMedian:
    """Exact native median nodes; no expected-probability estimate is implied.

    Probabilities are original nonexceedance nodes. Source AEPs are not invented
    from them. The canonical source hash binds the uncertain distributions.

    Parameters
    ----------
    probabilities : sequence of float
        Strictly increasing nonexceedance probabilities in (0, 1), the table's original nodes.
    values : sequence of float
        Strictly increasing finite nonnegative depths at those probabilities, in inches
        (``USCustomary``) or millimetres (``Metric``); at least two nodes.
    unit_system : UnitSystem or str
        The unit system of ``values``.
    duration_hours : float
        The finite positive duration the depths accumulate over, in hours.
    depth_basis : DepthBasis or str
        Whether the depths are point or basin-average depths.
    source_content_hash : str
        The holder's canonical SHA-256 (64 lower-case hexadecimal characters) of the
        uncertain source distributions.

    Raises
    ------
    ValueError
        If a descriptor, the source hash or the nodes are invalid.
    """
    probabilities: tuple[float, ...]
    values: tuple[float, ...]
    unit_system: UnitSystem
    duration_hours: float
    depth_basis: DepthBasis
    source_content_hash: str

    def __post_init__(self):
        """Detach nodes and refuse invalid descriptors or source identity."""
        for field in ("probabilities", "values"):
            object.__setattr__(self, field, tuple(float(v) for v in getattr(self, field)))
        object.__setattr__(self, "unit_system", UnitSystem(self.unit_system))
        object.__setattr__(self, "depth_basis", DepthBasis(self.depth_basis))
        object.__setattr__(self, "duration_hours", float(self.duration_hours))
        if not math.isfinite(self.duration_hours) or self.duration_hours <= 0:
            raise ValueError("duration_hours must be finite and positive.")
        if (len(self.source_content_hash) != 64 or
                any(c not in "0123456789abcdef" for c in self.source_content_hash)):
            raise ValueError("source_content_hash must be a lower-case SHA-256.")
        if (len(self.values) < 2 or len(self.values) != len(self.probabilities) or
                any(not math.isfinite(v) or v < 0 for v in self.values) or
                any(not math.isfinite(p) or not 0 < p < 1 for p in self.probabilities) or
                any(b <= a for a,b in zip(self.probabilities, self.probabilities[1:])) or
                any(b <= a for a,b in zip(self.values, self.values[1:])) or
                not self.sample_function().parameters_valid):
            raise ValueError("Stored median table needs valid ordered finite depth/probability nodes.")

    @property
    def variable(self):
        """The source precipitation depth quantity."""
        return FrequencyVariable.PRECIPITATION_DEPTH

    def sample_function(self):
        """Return the exact shared Numerics table using native interpolation semantics.

        Returns
        -------
        EmpiricalDistribution
            The median nodes with no x transform, a Normal-Z probability transform and no
            extrapolation.
        """
        return EmpiricalDistribution(self.values, self.probabilities, x_transform="none",
                                     probability_transform="normal_z", extrapolation=0)

    def to_document(self):
        """Persist the median statistic, source identity and original probability nodes.

        Returns
        -------
        dict
            The ``stochastics.recipe.stored-point-table`` 1.0 document.
        """
        return {"contract": "stochastics.recipe.stored-point-table", "version": "1.0", "statistic": "co-monotonic-median",
                "probabilities": list(self.probabilities), "values": list(self.values),
                "unit_system": self.unit_system.value, "duration_hours": self.duration_hours,
                "depth_basis": self.depth_basis.value, "source_content_hash": self.source_content_hash,
                "x_transform": "None", "probability_transform": "NormalZ", "extrapolation": "None"}

    def content_hash(self):
        """Return a digest binding all source, statistic and table fields.

        Returns
        -------
        str
            The SHA-256 of the sorted-key compact JSON of ``to_document``.
        """
        return hashlib.sha256(json.dumps(self.to_document(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def from_document(cls, document):
        """Reopen a versioned median table, refusing other statistics and transforms.

        Parameters
        ----------
        document : Mapping
            A ``stochastics.recipe.stored-point-table`` 1.0 document as ``to_document`` writes it.

        Returns
        -------
        StoredPointMedian
            The table the document holds.

        Raises
        ------
        ValueError
            If the contract, version, statistic, transforms or field set differ, or a field is invalid.
        """
        keys = {"probabilities", "values", "unit_system", "duration_hours", "depth_basis", "source_content_hash"}
        constants = {"contract": "stochastics.recipe.stored-point-table", "version": "1.0",
                     "statistic": "co-monotonic-median", "x_transform": "None",
                     "probability_transform": "NormalZ", "extrapolation": "None"}
        if set(document) != keys | set(constants) or any(document[k] != v for k,v in constants.items()):
            raise ValueError("Unsupported stored median table contract, statistic or transforms.")
        return cls(**{k: document[k] for k in keys})
