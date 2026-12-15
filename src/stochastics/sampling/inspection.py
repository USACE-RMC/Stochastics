"""Bounded diagnostic projections of the existing SST sampler's joint event law.

These helpers make no sampling decisions. Bands, tie groups, conditional tables,
and proposal validation remain owned by ``SstEventSampler``. Placement overviews
sum joint probabilities across storms; a marginal cell has no event weight.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stochastics.gridded.assemble import _integer
from stochastics.sampling.events import SstEventSampler, SstSamplingBand, create_event_sampler
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels

__all__ = ["SamplingProjection", "create_preview_sampler"]


def create_preview_sampler(kernels: ResponseKernels, *, depth_units: str,
                           band_probability_ends: Sequence[float] = (.8, .99, 1.0),
                           proposal_probabilities: Sequence[float] | None = None,
                           depth_table: TranspositionDepthTable | None = None) -> SstEventSampler:
    """Prepare a plain SST preview using the existing sampler and optional cached metrics.

    Parameters
    ----------
    kernels : ResponseKernels
        Prepared or preparable basin/domain/catalog geometry.
    depth_units : str
        Caller-declared stored depth units; required explicitly.
    band_probability_ends : sequence of float, default (0.8, 0.99, 1.0)
        Requested quantile ends; actual masses reflect indivisible ties.
    proposal_probabilities : sequence of float, optional
        Allocations for actual bands; None uses actual nominal masses. Values
        must sum to one, be positive on every nonempty band and zero on empty
        bands. Existing sampler validation rejects invalid values, without an
        automatic correction or normalization of an invalid allocation.
    depth_table : TranspositionDepthTable, optional
        Existing whole-block metrics. Allocation-only edits reuse this table
        and its prepared kernels; no rainfall-depth enumeration is repeated.

    Returns
    -------
    SstEventSampler
        Plain SST: no parent, whole-block duration, zero minimum pattern depth,
        and default storm multiplicities. Valid dry pairs retain their mass.
    """
    if not isinstance(depth_units, str) or not depth_units.strip():
        raise ValueError("depth_units must be an explicit nonempty string.")
    return create_event_sampler(kernels, depth_units=depth_units, critical_duration_hours=None,
                                band_probability_ends=band_probability_ends, parent=None,
                                proposal_probabilities=proposal_probabilities, depth_table=depth_table,
                                minimum_pattern_depth=0)


class SamplingProjection:
    """Inspect the joint law of a prepared SST sampler with bounded output pages.

    Parameters
    ----------
    sampler : SstEventSampler
        Existing sampler; no additional depth table or sampling law is built.
    max_page_size : int, default 1000
        Maximum pair or placement rows returned by a request.

    Notes
    -----
    Pair masses are the sampler's actual band probability times its conditional
    storm probability times its uniform conditional placement probability.
    Selected-storm views retain joint masses, without renormalizing by storm.
    The sampler's full preparation remains resident; output and extra working
    arrays are bounded. Placement aggregation scans existing prepared groups in
    chunks of at most 65536 pairs and never allocates a full-grid heatmap.
    """

    def __init__(self, sampler: SstEventSampler, *, max_page_size: int = 1000) -> None:
        if not isinstance(sampler, SstEventSampler):
            raise TypeError("sampler must be an SstEventSampler.")
        self._sampler = sampler
        self._max_page_size = _integer(max_page_size, "max_page_size", 1)

    @property
    def bands(self) -> tuple[SstSamplingBand, ...]:
        """The actual band masses, proposal allocations, tied-depth limits and counts."""
        return self._sampler.bands

    @property
    def context_fingerprint(self) -> str:
        """The sampler identity binding metrics, catalog, units, cuts and allocations."""
        return self._sampler.context_fingerprint

    def _page(self, offset, limit, storm_index):
        """Validate request bounds without silently adjusting invalid limits."""
        first = _integer(offset, "offset", 0)
        count = _integer(limit, "limit", 1, self._max_page_size)
        if storm_index is not None:
            storm_index = _integer(storm_index, "storm_index", 0,
                                   len(self._sampler.depth_table.catalog.storms) - 1)
        return first, count, storm_index

    def _groups(self, storm_index=None):
        """Yield existing conditional groups and their exact sampling probabilities."""
        table = self._sampler.depth_table
        for band in self.bands:
            for pairs, conditional in zip(self._sampler.band_groups(band.index),
                                           self._sampler.storm_probabilities(band.index), strict=True):
                if storm_index is None or int(table.storm_indices[pairs[0]]) == storm_index:
                    yield band, pairs, float(conditional), 1.0 / pairs.size

    def pair_page(self, offset: int = 0, limit: int = 100, *, storm_index: int | None = None) -> list[dict]:
        """Return exact pair diagnostics in catalog then placement order.

        Parameters
        ----------
        offset : int, default 0
            First pair within the selected storm or within the whole pair table.
        limit : int, default 100
            Positive row limit, at most ``max_page_size``.
        storm_index : int, optional
            Restrict to one catalog storm while preserving original pair indices.

        Returns
        -------
        list of dict
            Pair/storm/placement indices, native anchor ``row`` and ``column``,
            ``depth``, ``peak_start_hours``, ``band_index``, base and joint
            ``nominal_pair_probability``, ``proposal_pair_probability`` and
            ``event_likelihood_ratio``. Excluded conditional pairs have band -1,
            zero joint masses and NaN ratio; no invalid domain pairs are invented.
            Depths are in the sampler's explicit stored units.
        """
        offset, count, selected_storm = self._page(offset, limit, storm_index)
        table = self._sampler.depth_table
        storms = table.storm_indices
        first, stop = 0, storms.size
        if selected_storm is not None:
            first = int(np.searchsorted(storms, selected_storm, side="left"))
            stop = int(np.searchsorted(storms, selected_storm, side="right"))
        first = min(stop, first + offset)
        stop = min(stop, first + count)
        rows = []
        columns = table.catalog.grid.columns
        for pair in range(first, stop):
            placement = int(table.placement_indices[pair])
            row, column = divmod(placement, columns)
            rows.append({"pair_index": pair, "storm_index": int(storms[pair]), "placement_index": placement,
                         "row": row, "column": column, "depth": float(table.depths[pair]),
                         "peak_start_hours": float(table.peak_start_hours[pair]),
                         "base_nominal_probability": float(table.nominal_probabilities[pair]),
                         "band_index": -1, "nominal_pair_probability": 0.0, "proposal_pair_probability": 0.0,
                         "event_likelihood_ratio": float("nan")})
        if not rows:
            return rows
        for band, pairs, conditional_storm, conditional_placement in self._groups(selected_storm):
            low = int(np.searchsorted(pairs, first))
            high = int(np.searchsorted(pairs, stop))
            for pair in pairs[low:high]:
                rows[int(pair) - first].update(
                    band_index=band.index,
                    nominal_pair_probability=band.nominal_probability * conditional_storm * conditional_placement,
                    proposal_pair_probability=band.proposal_probability * conditional_storm * conditional_placement,
                    event_likelihood_ratio=band.nominal_probability / band.proposal_probability)
        return rows

    def placement_page(self, offset: int = 0, limit: int = 100, *, storm_index: int | None = None) -> list[dict]:
        """Aggregate joint masses over a bounded page of native grid placements.

        Parameters
        ----------
        offset : int, default 0
            First flat grid placement index, including excluded domain cells.
        limit : int, default 100
            Positive row limit, at most ``max_page_size``.
        storm_index : int, optional
            Restrict the sum to one storm; its mass remains joint, not conditional.

        Returns
        -------
        list of dict
            Placement indices/rows/columns, ``geometry_valid``, counts of valid,
            dry and conditional-excluded pairs, and ``nominal_joint_mass`` and
            ``proposal_joint_mass`` summed over the selected storms. Domain
            exclusions have false geometry support; footprint exclusions have
            zero valid pairs despite true geometry support. Valid dry pairs are
            counted separately. No marginal overview cell carries an event ratio.
        """
        first, count, selected_storm = self._page(offset, limit, storm_index)
        table = self._sampler.depth_table
        grid = table.catalog.grid
        stop = min(grid.rows * grid.columns, first + count)
        count = max(0, stop - first)
        if not count:
            return []
        valid = np.zeros(count, dtype=np.int64)
        dry = np.zeros(count, dtype=np.int64)
        eligible = np.zeros(count, dtype=np.int64)
        nominal, proposal = np.zeros(count), np.zeros(count)
        for start in range(0, table.storm_indices.size, 65536):
            end = start + 65536
            placements = table.placement_indices[start:end]
            selected = (placements >= first) & (placements < stop)
            if selected_storm is not None:
                selected &= table.storm_indices[start:end] == selected_storm
            positions = placements[selected] - first
            np.add.at(valid, positions, 1)
            np.add.at(dry, positions, (table.depths[start:end][selected] == 0).astype(np.int64))
        for band, pairs, conditional_storm, conditional_placement in self._groups(selected_storm):
            p = band.nominal_probability * conditional_storm * conditional_placement
            q = band.proposal_probability * conditional_storm * conditional_placement
            for start in range(0, pairs.size, 65536):
                placements = table.placement_indices[pairs[start:start + 65536]]
                positions = placements[(placements >= first) & (placements < stop)] - first
                np.add.at(nominal, positions, p)
                np.add.at(proposal, positions, q)
                np.add.at(eligible, positions, 1)
        geometric = table.kernels.placement_region.placement_indices
        indices = np.arange(first, stop)
        locations = np.searchsorted(geometric, indices)
        geometry_valid = locations < geometric.size
        geometry_valid[geometry_valid] = geometric[locations[geometry_valid]] == indices[geometry_valid]
        return [{"placement_index": i, "row": i // grid.columns, "column": i % grid.columns,
                 "geometry_valid": bool(geometry_valid[j]), "valid_pair_count": int(valid[j]),
                 "dry_pair_count": int(dry[j]), "excluded_pair_count": int(valid[j] - eligible[j]),
                 "nominal_joint_mass": float(nominal[j]), "proposal_joint_mass": float(proposal[j])}
                for j, i in enumerate(range(first, stop))]
