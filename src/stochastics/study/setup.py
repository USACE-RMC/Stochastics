"""A basin's facts for the report templates, from a JSON file, so a template holds none of them."""

from __future__ import annotations

import json
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path

__all__ = ["BasinSetup"]


@dataclass(frozen=True)
class BasinSetup:
    """What a report needs to know about a basin.

    Parameters
    ----------
    basin : str
        The basin's full name.
    short_name : str
        The name a page title uses.
    record : str
        The reference record's name.
    record_period : str
        Its period, as a page shows it.
    record_years : int
        Its length in years.
    regions : dict, optional
        Named regions of the basin, a region name to the scale that defines it.
    cell_km : float, optional
        The width of one catalog cell, km. Without it the page says "cell" with no size.
    lattice_stride : int, optional
        The catalog cells between neighbouring sites of the domain lattice. Without it the
        stride is read from the lattice itself.
    """

    basin: str
    short_name: str
    record: str
    record_period: str
    record_years: int
    regions: dict = field(default_factory=dict)
    cell_km: float | None = None
    lattice_stride: int | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> BasinSetup:
        """Read a setup file.

        Parameters
        ----------
        path : str or pathlib.Path
            A JSON object of the fields.

        Returns
        -------
        BasinSetup
            The setup.

        Raises
        ------
        ValueError
            If a key is unknown or a required key is missing.
        """
        document = json.loads(Path(path).read_text("utf-8"))
        known = fields(cls)
        unknown = set(document) - {f.name for f in known}
        if unknown:
            raise ValueError(f"Unknown setup keys: {sorted(unknown)}.")
        required = {f.name for f in known if f.default is MISSING and f.default_factory is MISSING}
        missing = required - set(document)
        if missing:
            raise ValueError(f"Missing setup keys: {sorted(missing)}.")
        return cls(**document)
