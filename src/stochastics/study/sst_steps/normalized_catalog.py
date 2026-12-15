"""The ``normalized_catalog`` step: the catalog the study measured, written as a normalized blob for programs that read its storms.

The study's steps never need a normalized blob: ``measure`` reads each storm's block with the QA/QC patch (``qaqc_patch.npz``)
written in and divides it by the recipe's normal grid ``A`` as it correlates, and every POT step ranks on the same grid. A program
that reads storms from the blob itself (a routing model, an HEC-HMS export, a plugin fit on the catalog's kernels) reads them as
the record found them. This step writes the storms that program needs as ``<stem>.normalized.catalog``:

- each storm's block with its patched cell-hours written first, then divided by ``A`` at its cells
  (``stochastics.normalization.normalize_blob``, ``applied_by="stochastics"``, so HEC-HMS must not apply a bias grid as well);
- ``A`` as the blob's climatology adjustment, so the kernels read ``A(c) / A(c + d)`` times the storm at every placement;
- the temperature blocks of a co-catalog filled by the ``hour-day-cell`` rule when they are not already (a cell the archive
  never covers takes its nearest covered cell each day), since a model binds only finite temperatures, and every other
  header field the source's;
- in the study's ``normalized_catalog`` payload: ``zstd-f32`` (lossless, smaller) or ``float32``.

Where it goes: beside the catalog when that volume keeps ``FLOOR_GB`` free after the blob's float32 size (``estimated_bytes``, an
upper bound for either payload); otherwise in the study's ``normalized_catalog_overflow`` folder when that one does. With room on
neither, or a co-catalog whose temperature only its hourly counts can fill (``UnfilledTemperatureError``), the step writes nothing
and returns a warning that retries, so the page still draws, the scorecard says what to do, and the next run tries again.

``normalized_catalog.json`` among the tables records the blob's folder, the grid, the payload, the patch's cell-hours, the
temperature's fill and the normalization record (``IsopercentileNormalization.to_dict``), which binds the source's fingerprints
to the written blob's; ``written_path`` reads the blob's place from it. The step is the last rainfall step, so no rainfall step's
digest reads it; only ``parametric``, which draws the parametric curves from the blob, and ``report`` follow it. It is skipped when the study names no payload or the recipe normalizes by no grid (the
catalog is then its own normalized blob), and a skipped step removes the blob its own record names and the record (``outputs``),
so no program reads storms divided by a grid the study no longer uses; a blob no record of this study names is left alone. The
blob is written under a temporary name and moved into place when complete.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from stochastics.study.sst_study import SstStudy

__all__ = ["CHECK", "FLOOR_GB", "OVERFLOW", "RECORD", "estimated_bytes", "floor_bytes", "free_bytes", "outputs", "record_path", "run", "skip",
           "written_path"]

RECORD = "normalized_catalog.json"
"""The step's record among the study's tables."""

CHECK = "normalized-catalog"
"""The catalog gate's check this step grades."""

FLOOR_GB = 10.0
"""The free space, in gigabytes, a volume must keep after the blob is written there."""


OVERFLOW = "overflow"
"""The record's ``folder`` of a blob written in the study's ``normalized_catalog_overflow`` folder (None: beside the catalog); the
record names no machine path, so it reads the same wherever the study sits."""

def record_path(study: SstStudy) -> Path:
    """Return the step's record, ``normalized_catalog.json`` among the study's tables.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    pathlib.Path
        The record's path.
    """
    return study.tables / RECORD


def written_path(study: SstStudy) -> Path | None:
    """Return the blob the step's record names, beside the catalog or in the overflow folder.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    pathlib.Path or None
        The blob's path; None when the study holds no record or names no catalog.
    """
    path = record_path(study)
    if not path.is_file() or study.catalog is None:
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("folder") == OVERFLOW:
        folder = study.normalized_catalog_overflow if study.normalized_catalog_overflow is not None else study.catalog.parent
    else:  # beside the catalog, or the absolute folder a record written before the marker holds
        folder = Path(document["folder"]) if document.get("folder") else study.catalog.parent
    return folder / document["catalog"]


def outputs(study: SstStudy) -> list[Path]:
    """Return what the step wrote, which a skipped step removes: its record and the blob that record names.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    list of pathlib.Path
        The record and its blob; empty when the study holds no record, so a blob another program or study wrote is never named.
    """
    blob = written_path(study)
    return [] if blob is None else [record_path(study), blob]


def skip(study: SstStudy) -> str | None:
    """Return why the step has nothing to do: no payload named, or no normal grid to divide by.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str or None
        The reason, or None when the step runs.
    """
    from stochastics.study.sst_steps import common

    if study.normalized_catalog is None:
        return "the study asks for no normalized catalog"
    if common.resolved_grid(study) == "none":
        return "the recipe normalizes by no grid, so the catalog is its own normalized blob"
    return None


def estimated_bytes(header) -> int:
    """Return the blob's float32 size, an upper bound on either payload: every storm's rainfall and temperature cells.

    Parameters
    ----------
    header : stochastics.catalog.blob.BlobHeader
        The source catalog's header.

    Returns
    -------
    int
        Bytes.
    """
    cells = sum(storm.steps * storm.rows * storm.columns for storm in header.storms)
    if header.temperature is not None:
        cells += sum(entry.days * storm.rows * storm.columns for entry, storm in zip(header.temperature.storms, header.storms, strict=True))
    return 4 * cells


def free_bytes(folder: Path) -> int:
    """Return the free bytes on a folder's volume, read at the nearest folder that exists.

    Parameters
    ----------
    folder : pathlib.Path
        The folder.

    Returns
    -------
    int
        Bytes.
    """
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free


def floor_bytes(study: SstStudy) -> int:
    """Return the free space a volume must keep after the blob, ``FLOOR_GB``.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    int
        Bytes.
    """
    return int(FLOOR_GB * 1e9)


def _verdict(grade: str, value: float | None, detail: str, fix: str = ""):
    """Return the catalog gate's *normalized catalog* verdict; a warning retries."""
    from stochastics.study.sst_run import GateVerdict

    return GateVerdict("catalog", CHECK, "The normalized catalog is written", grade, value,
                       f"warn and retry when no folder keeps {FLOOR_GB:g} GB free after the blob, or the temperature cannot be filled",
                       detail, fix, retry=grade != "pass")


def _folder(study: SstStudy, needed: int) -> Path | None:
    """Return the first folder, the catalog's then the overflow, whose volume keeps the floor after ``needed`` bytes."""
    floor = floor_bytes(study)
    for folder in (study.catalog.parent, study.normalized_catalog_overflow):
        if folder is not None and free_bytes(folder) - needed >= floor:
            return folder
    return None


def run(study: SstStudy, progress=None) -> list:
    """Write the study's normalized blob and its record, or defer with a warning.

    Parameters
    ----------
    study : SstStudy
        The study, after ``qaqc`` (whose patch the blob holds) and ``normal_grid``.
    progress : Progress, optional
        Unused: the blob is written in one pass.

    Returns
    -------
    list of GateVerdict
        One catalog-gate verdict: a pass naming where the blob went, or a warning that retries when no folder has room or the
        co-catalog's temperature cannot be filled from the blob.

    Raises
    ------
    ValueError
        As ``normalize_blob`` raises otherwise: a normal grid that does not cover the catalog, a calibrated arrival rate, a source
        that already carries a climatology adjustment, or a patch that does not fit its storms.
    """
    from stochastics import normalization
    from stochastics.catalog.blob import TEMPERATURE_GAP_FILL, read_blob_header
    from stochastics.normalization import NormalGrid
    from stochastics.study.sst import normal_aep, normal_statistic
    from stochastics.study.sst_steps import common
    from stochastics.study.sst_steps.measure import QAQC_PATCH, load_normal, qaqc_patches

    header = read_blob_header(study.catalog)
    needed = estimated_bytes(header)
    folder = _folder(study, needed)
    if folder is None:
        places = "the catalog's volume" + ("" if study.normalized_catalog_overflow is None else " or the overflow folder's")
        return [_verdict("warn", needed / 1e9, f"The normalized catalog needs up to {needed / 1e9:.1f} GB, and {places} would not keep "
                         f"{FLOOR_GB:g} GB free after it, so it was not written.",
                         "Free space beside the catalog, or set normalized_catalog_overflow to a folder on a volume with room; the next "
                         "run writes it.")]
    name = common.resolved_grid(study)
    grid = header.grid
    values = load_normal(study, name, (grid.rows, grid.columns))
    # The grid is named by its place in the study and its content, never by a path on this machine, so the blob is the same
    # wherever the study sits and carries no machine path.
    grid_file = study.normals / (name + ".npz")
    digest = hashlib.sha256(grid_file.read_bytes()).hexdigest()
    place = grid_file.relative_to(study.data_dir).as_posix() if grid_file.is_relative_to(study.data_dir) else grid_file.name
    normal = NormalGrid(grid, values, study.recipe.critical_duration_hours, normal_aep(name), "in",
                        source=f"{study.name} normal grid {name} ({place})", source_file_sha256=digest, statistic=normal_statistic(name))
    patch = qaqc_patches(study) if (study.work / QAQC_PATCH).exists() else {}
    earlier = written_path(study)
    target = folder / study.normalized_catalog_path.name
    partial = target.with_name(target.name + ".tmp")
    folder.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    try:
        record = normalization.normalize_blob(study.catalog, partial, normal, applied_by="stochastics", patch=patch,
                                              codec=study.normalized_catalog, temperature_gap_fill=TEMPERATURE_GAP_FILL)
    except normalization.UnfilledTemperatureError as error:
        partial.unlink(missing_ok=True)
        return [_verdict("warn", None, f"The normalized catalog was not written: {error}",
                         "Rebuild the co-catalog with its temperature filled by the hour-day-cell rule (rerun the catalog build, whose "
                         "temperature fill is on); the next run writes the normalized catalog.")]
    partial.replace(target)
    if earlier is not None and earlier != target:
        earlier.unlink(missing_ok=True)
    layout = read_blob_header(target).temperature
    document = {"catalog": target.name, "folder": None if folder == study.catalog.parent else OVERFLOW, "source": study.catalog.name,
                "normal_grid": name, "payload": study.normalized_catalog,
                "patched_cell_hours": int(sum(int(cells[0].size) for cells in patch.values())),
                "temperature_gap_fill": None if layout is None else layout.gap_fill, "normalization": record.to_dict()}
    study.tables.mkdir(parents=True, exist_ok=True)
    path = record_path(study)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes((json.dumps(document, indent=1) + "\n").encode("utf-8"))
    temporary.replace(path)
    return [_verdict("pass", needed / 1e9, f"Written to {target}.")]
