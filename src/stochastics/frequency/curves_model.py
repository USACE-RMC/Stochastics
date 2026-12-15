"""The Atlas 14 curve: the curve model plus the wrapper's provenance and artifacts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stochastics.frequency.areal import ArealDdfTable
from stochastics.frequency.curve import FrequencyCurve

__all__ = ["Atlas14Curve", "RECORD_CONTRACT", "RECORD_VERSION"]

# Stable file-format identifier (contracts Section 0.1).
RECORD_CONTRACT = "stochastics.frequency.atlas14-curve"
RECORD_VERSION = "1.0"


def _dump(value: Any) -> str:
    """Serialize JSON deterministically (sorted keys, no NaN, LF)."""
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


@dataclass
class Atlas14Curve:
    """An Atlas 14 frequency curve and everything needed to show and rerun it.

    Parameters
    ----------
    curve : FrequencyCurve
        The estimated curve model (method-agnostic).
    record : dict
        The wrapper's provenance record (contract ``stochastics.frequency.atlas14-curve`` 1.0).
    table : ArealDdfTable
        The basin-average depth-duration-frequency table at all 19 durations.
    cells : list of dict, optional
        One entry per sampled cell: latitude, longitude, weight, coverage, the fitted
        duration's 1% depth, every duration's 1% depth, and whether it was downloaded,
        read from the cache or reused from another extraction.
    boundary : list of tuple of numpy.ndarray, optional
        The CRS84 boundary rings, for the map; None when unknown.
    """

    curve: FrequencyCurve
    record: dict
    table: ArealDdfTable
    cells: list[dict] = field(default_factory=list)
    boundary: list | None = None

    def to_files(self, directory: str | Path) -> dict[str, Path]:
        """Write the curve, the record, the table and the view documents.

        The curve model is written as its ``stochastics.frequency.curve`` 1.0 JSON record
        (``frequency-curve.json``, with the estimate and the stored parameter sets); the record,
        the table and the views as contracts Sections 15, 19 and 20 describe.

        Parameters
        ----------
        directory : str or Path
            Created if missing.

        Returns
        -------
        dict
            File name to path, for every file written.
        """
        from stochastics.frequency.curves import write_ddf_table
        from stochastics.frequency.views import (cells_geojson, ddf_view, plot_spec, tabular_results,
                                                   write_parameter_sets_csv)

        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        paths = {name: root / name for name in ("frequency-curve.json", "atlas14-curve.json", "ddf.json", "cells.geojson",
                                                "tabular-results.json", "parameter-sets.csv", "frequency-plot.json")}
        self.curve.to_json(paths["frequency-curve.json"])
        paths["atlas14-curve.json"].write_text(_dump(self.record), encoding="utf-8", newline="\n")
        parquet, csv = write_ddf_table(root / "atlas14", self.table, boundary_source=self.record["boundary"]["artifact"])
        paths["atlas14.ddf.parquet"], paths["atlas14.ddf.csv"] = parquet, csv
        paths["ddf.json"].write_text(_dump(ddf_view(self)), encoding="utf-8", newline="\n")
        paths["cells.geojson"].write_text(_dump(cells_geojson(self)), encoding="utf-8", newline="\n")
        paths["tabular-results.json"].write_text(_dump(tabular_results(self)), encoding="utf-8", newline="\n")
        write_parameter_sets_csv(self, paths["parameter-sets.csv"])
        paths["frequency-plot.json"].write_text(_dump(plot_spec(self)), encoding="utf-8", newline="\n")
        return paths

    @classmethod
    def from_files(cls, directory: str | Path) -> "Atlas14Curve":
        """Read a curve written by ``to_files``.

        Parameters
        ----------
        directory : str or Path
            The directory.

        Returns
        -------
        Atlas14Curve
            The curve, record, table and cells.

        Raises
        ------
        FileNotFoundError
            When the directory holds no ``frequency-curve.json``. A directory written by
            another tool may hold a ``frequency-curve.xml`` instead, which this package does not read:
            rebuild the curve from the record's inputs.
        ValueError
            When the table's weight fingerprint does not match the cells, or the curve file is not
            a ``stochastics.frequency.curve`` 1.0 record.
        """
        root = Path(directory)
        model = root / "frequency-curve.json"
        if not model.is_file():
            legacy = root / "frequency-curve.xml"
            detail = ("; frequency-curve.xml is an XML form stochastics does not read: rebuild the "
                      "curve from the record's inputs") if legacy.is_file() else ""
            raise FileNotFoundError(f"{model} does not exist{detail}")
        curve = FrequencyCurve.from_json(model)
        record = json.loads((root / "atlas14-curve.json").read_text(encoding="utf-8"))
        features = json.loads((root / "cells.geojson").read_text(encoding="utf-8"))["features"]
        cells = [{k: v for k, v in f["properties"].items() if k != "role"}
                 for f in features if f["properties"].get("role") == "cell"]
        outline = next((f["geometry"] for f in features if f["properties"].get("role") == "boundary"), None)
        table = _areal_table_from_files(root / "atlas14.ddf.parquet", cells)
        return cls(curve, record, table, cells, _rings(outline) if outline else None)


def _rings(geometry: dict) -> list:
    """Turn a GeoJSON Polygon or MultiPolygon into (x, y) ring arrays without the closing vertex.

    Parameters
    ----------
    geometry : dict
        A GeoJSON geometry mapping.

    Returns
    -------
    list of tuple of numpy.ndarray
        One (x, y) pair per ring, exteriors and holes in file order.
    """
    import numpy as np

    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return [(np.asarray(ring)[:-1, 0], np.asarray(ring)[:-1, 1]) for polygon in polygons for ring in polygon]


def _areal_table_from_files(parquet: Path, cells: list[dict]) -> ArealDdfTable:
    """Rebuild the basin-average table from its artifact and the cell list.

    Parameters
    ----------
    parquet : Path
        The ``.ddf.parquet`` artifact.
    cells : list of dict
        The cell properties from ``cells.geojson``, in the table's cell order.

    Returns
    -------
    ArealDdfTable
        The table, with the cell coordinates and weights restored.

    Raises
    ------
    ValueError
        The restored weights do not reproduce the artifact's weight fingerprint.
    """
    import hashlib

    import numpy as np

    from stochastics.frequency.curves import read_ddf_table

    columns, metadata = read_ddf_table(parquet)
    durations = tuple(dict.fromkeys(float(d) for d in columns["duration_hours"]))
    aeps = tuple(dict.fromkeys(float(a) for a in columns["aep"]))
    shape = (len(durations), len(aeps))
    weights = tuple(float(c["weight"]) for c in cells)
    fingerprint = hashlib.sha256(json.dumps([format(w, ".17g") for w in weights],
                                            separators=(",", ":")).encode("ascii")).hexdigest()
    if fingerprint != metadata["weight_fingerprint"]:
        raise ValueError(f"{parquet}: the cell weights do not reproduce the table's weight fingerprint")
    dataset = {key[len("dataset_"):]: value for key, value in metadata.items() if key.startswith("dataset_")}
    return ArealDdfTable(durations, aeps, np.asarray(columns["mean"]).reshape(shape),
                         np.asarray(columns["lower"]).reshape(shape), np.asarray(columns["upper"]).reshape(shape),
                         metadata["units"], metadata["series"], float(metadata["cell_size_degrees"]),
                         tuple(float(c["latitude"]) for c in cells), tuple(float(c["longitude"]) for c in cells),
                         weights, fingerprint, dataset)
