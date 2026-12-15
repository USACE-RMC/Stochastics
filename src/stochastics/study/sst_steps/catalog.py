"""The ``catalog`` step: the storm catalog blob of a study, read from its stormhub events folder."""

from __future__ import annotations

from stochastics.study.sst_study import SstStudy

__all__ = ["run", "skip"]

SELECTION = "every ranked storm of a stormhub build"
"""What the blob records of how the storms were chosen."""


def skip(study: SstStudy) -> str | None:
    """Return why the step has nothing to do: the study names no stormhub folder, or the blob already exists.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str or None
        The reason, or None when the catalog is to be built.
    """
    if study.stormhub is None:
        return "the study supplies its catalog"
    if study.catalog.exists() and not _partial(study):
        return "the catalog exists"
    return None


def _partial(study: SstStudy) -> bool:
    """Return True if an interrupted write left a partial blob beside the catalog."""
    return any(study.catalog.parent.glob(f"{study.catalog.name}.*.partial"))


def run(study: SstStudy, progress) -> None:
    """Read the storms, write the blob and check its fingerprint against the study's.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        Counts storms read.

    Raises
    ------
    ValueError
        If the catalog's fingerprint differs from the study's.
    """
    from stochastics.catalog.blob import (
        BlobProvenance,
        read_blob_header,
        write_catalog_blob,
    )
    from stochastics.catalog.readers import read_stormhub_catalog

    catalog, metadata, data_valid = read_stormhub_catalog(study.stormhub, study.catalog_years,
                                                          progress=lambda done, total, _: progress.count(done, total))
    provenance = BlobProvenance(selection=SELECTION, decode="legacy-float32", generator="stochastics.study.sst_steps.catalog")
    write_catalog_blob(catalog, study.catalog, provenance=provenance, source_ranks=[row["rank"] for row in metadata], data_valid=data_valid)
    found = read_blob_header(study.catalog).content_fingerprint
    if study.catalog_fingerprint is not None and found != study.catalog_fingerprint:
        study.catalog.unlink()
        raise ValueError(f"Study {study.name}: the catalog built has fingerprint {found}, not the study's {study.catalog_fingerprint}.")
