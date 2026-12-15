"""Dense adapters over existing application kernels; no random draws or resampling.

Each call materializes one event/variable, bounding allocation independently of
the recipe's event count. Source identities remain those of the existing holders.
"""

import numpy as np

from stochastics.apply import write_rainfall_event
from stochastics.apply.hydrograph import write_volume_event
from stochastics.contracts.materialized import _array_hash, _row, bind_forcing

__all__ = ["chain_group", "rainfall_event", "secondary_event", "sst_event", "temperature_event", "volume_event"]


def _budget(units, steps, max_bytes):
    """Bound payload allocation, including immutable copy and time bounds."""
    if type(max_bytes) is not int or max_bytes <= 0 or 2 * (units * steps * 8 + steps * 16) > max_bytes:
        raise ValueError("materialized payload exceeds memory budget.")


def _bounds(start, steps, step_hours, period_ending=False):
    """Declare existing interval support without changing timestamps.

    Value k covers [start + k dt, start + (k + 1) dt], or, in the period-ending frame of prepared storm
    grids, [start + (k - 1) dt, start + k dt] (value 0, the start instant, then labels the dry step before it).
    """
    ticks = step_hours * 36000000000
    if not np.isfinite(ticks) or ticks != int(ticks):
        raise ValueError("time step must have exact integer tick support.")
    first = -1 if period_ending else 0
    ends = int(start) + np.arange(first, steps + first + 1, dtype=np.int64) * int(ticks)
    return np.column_stack((ends[:-1], ends[1:]))


def sst_event(recipe, event_index, kernels, forcing_units, *, depth_units, max_bytes=268435456,
              timezone="unspecified"):
    """Materialize decided SST placement and multiplier using the existing rainfall kernel.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        A routed SST recipe of the original catalog.
    event_index : int
        Routed event ordinal.
    kernels : stochastics.transposition.kernels.ResponseKernels
        Original prepared kernels, including sub-basin order and climatology.
    forcing_units : stochastics.recipe.ForcingUnitTable
        Explicit sub-basin mapping in the kernels' order.
    depth_units : str
        Holder-declared catalog depth unit (in or mm), equal to the recipe grid's.
    max_bytes : int, default 268435456
        Dense payload allocation budget.
    timezone : str, default 'unspecified'
        Explicit recipe clock declaration without conversion.

    Returns
    -------
    stochastics.contracts.materialized.MaterializedForcing
        Incremental sub-basin rainfall on the existing recipe step/window: the storm's first step is value
        ``antecedent_offset_steps``, covering ``[start + offset dt, start + (offset + 1) dt]``, the interval the
        model routes at its index ``offset + 1``.

    Raises
    ------
    ValueError
        For mismatched catalog, time step, units, slots or memory budget.
    """
    from stochastics.transposition.prepared import binding_fingerprint
    chunk, row = _row(recipe, event_index)
    grid = recipe.manifest.grid
    if (not recipe.manifest.design.startswith("sst-") or recipe.slots.rows
            or recipe.manifest.inputs.get("catalog_fingerprint") != kernels.catalog.content_fingerprint):
        raise ValueError("SST materialization requires matching catalog and no unsupported slots.")
    if recipe.units.rows and recipe.units.content_sha256 != forcing_units.content_sha256:
        raise ValueError("forcing_units differs from recipe unit identity.")
    if depth_units != grid.depth_unit or forcing_units.rows != len(kernels.sub_basin_masks):
        raise ValueError("depth units or forcing_units do not match the recipe/kernel declaration.")
    storm, placement = int(chunk["storm_index"][row]), int(chunk["placement_index"][row])
    if kernels.catalog.storms[storm].step_hours != grid.time_step_hours:
        raise ValueError("SST time step differs; materialization never resamples.")
    _budget(forcing_units.rows, grid.window_steps, max_bytes)
    values = np.empty((forcing_units.rows, grid.window_steps))
    for unit in range(forcing_units.rows):
        kernels.write_transposed_hyetograph(storm, placement, unit, float(chunk["multiplier"][row]),
                                           values[unit], grid.antecedent_offset_steps)
    return bind_forcing(recipe, event_index, values,
                        _bounds(chunk["event_start"][row], grid.window_steps, grid.time_step_hours),
                        variable="precipitation", units=depth_units, unit_ids=forcing_units["unit_id"].tolist(),
                        forcing_units=forcing_units, timezone=timezone,
                        source_fingerprints={"catalog": kernels.catalog.content_fingerprint,
                                             "kernel_binding": binding_fingerprint(kernels)},
                        provenance={"adapter": "sst-event", "resampling": "none"})


def _event(recipe, event_index, patterns, max_bytes, variable, writer, timezone):
    """Apply one original prepared-pattern kernel and bind its unchanged identities."""
    chunk, row = _row(recipe, event_index)
    if recipe.slots.rows:
        raise ValueError("unsupported slots in materialized adapter.")
    steps = recipe.manifest.grid.window_steps
    count = patterns.units.rows if variable == "precipitation" else 1
    _budget(count, steps, max_bytes)
    values = np.empty((count, steps), dtype=np.float64)
    writer(recipe, event_index, patterns, values if variable == "precipitation" else values[0])
    metric = recipe.manifest.grid.unit_system == "Metric"
    units = ("mm" if metric else "in") if variable == "precipitation" else ("m3/s" if metric else "ft3/s")
    return bind_forcing(recipe, event_index, values,
                        _bounds(chunk["event_start"][row], steps, recipe.manifest.grid.time_step_hours,
                                period_ending=variable == "precipitation"),
                        variable=variable, units=units, unit_ids=patterns.units["unit_id"].tolist(),
                        source_fingerprints={"pattern_summary": patterns.summary.content_sha256},
                        timezone=timezone, provenance={"adapter": variable + "-event", "resampling": "none"})


def rainfall_event(recipe, event_index, patterns, *, max_bytes=268435456, timezone="unspecified"):
    """Materialize one Mode 2 rainfall event with the existing scaling kernel.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        A decided rainfall-frequency or rainfall-single-quantile recipe with no model-held slots.
    event_index : int
        Routed event ordinal.
    patterns : stochastics.patterns.PreparedStormPatterns
        The original immutable prepared patterns.
    max_bytes : int, default 268435456
        Dense payload allocation budget, including the immutable copy.
    timezone : str, default 'unspecified'
        The source clock; UTC only when explicitly known.

    Returns
    -------
    stochastics.contracts.materialized.MaterializedForcing
        Incremental depths, in original unit and time order, in the period-ending frame: value ``k`` is the
        depth over ``[start + (k - 1) dt, start + k dt]`` from the event start, and value 0 (the start instant, always
        dry in prepared grids) labels the step before the start.

    Raises
    ------
    ValueError
        If the identity, routed event, slot or memory contract fails.
    """
    return _event(recipe, event_index, patterns, max_bytes, "precipitation", write_rainfall_event, timezone)


def volume_event(recipe, event_index, patterns, *, max_bytes=268435456, timezone="unspecified"):
    """Materialize one volume-frequency event with the existing hydrograph kernel.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        A decided volume-frequency recipe with no model-held slots.
    event_index : int
        Routed event ordinal.
    patterns : stochastics.hydrograph_preparation.PreparedHydrographPatterns
        The original immutable prepared hydrographs.
    max_bytes : int, default 268435456
        Dense payload allocation budget, including the immutable copy.
    timezone : str, default 'unspecified'
        The source clock; UTC only when explicitly known.

    Returns
    -------
    stochastics.contracts.materialized.MaterializedForcing
        Flows in original declared units and time order.

    Raises
    ------
    ValueError
        If the identity, routed event, slot or memory contract fails.
    """
    return _event(recipe, event_index, patterns, max_bytes, "flow", write_volume_event, timezone)


def chain_group(recipe, event_index, record, name, forcing_units, *, variable, max_bytes=268435456):
    """Gather one decided chain group and preserve its original record indices.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        A decided chain recipe.
    event_index : int
        An event in the requested group.
    record : stochastics.records.RecordSeries
        The original record on the model step; no refinement or resampling.
    name : str
        The record variable to gather.
    forcing_units : stochastics.recipe.ForcingUnitTable
        Explicit units in the record's column order, with matching identifiers.
    variable : str
        Physical variable (precipitation, flow, temperature or pet).
    max_bytes : int, default 268435456
        Dense payload allocation budget.

    Returns
    -------
    stochastics.contracts.materialized.MaterializedForcing
        One group variable, retaining group membership and source-index identity.

    Raises
    ------
    ValueError
        If the record, column order, slots, model step or budget is incompatible.
    """
    from stochastics.apply.chains import gather_chain
    from stochastics.recipe.chain_drivers import source_indices
    _row(recipe, event_index)
    if recipe.slots.rows:
        raise ValueError("unsupported slots in materialized adapter.")
    ids = list(record.columns.get(name, (name,)))
    if forcing_units["unit_id"].tolist() != ids:
        raise ValueError("forcing_units must match record column identifiers and order.")
    _budget(len(ids), recipe.manifest.grid.window_steps, max_bytes)
    gathered = gather_chain(recipe, record, event_index, names=name)
    data = gathered.values[name]
    values = data[None, :] if data.ndim == 1 else data.T
    first = int(gathered.group.event_indices[0])
    return bind_forcing(recipe, first, values, _bounds(gathered.start_ticks, gathered.steps, gathered.step_hours),
                        variable=variable, units=record.units[name], unit_ids=ids, forcing_units=forcing_units,
                        source_fingerprints={"record": record.fingerprint()},
                        timezone="UTC" if record.time_basis == "utc" else "unspecified",
                        provenance={"adapter": "chain-group", "series": name, "resampling": "none",
                                    "group_events": gathered.group.event_indices.tolist(),
                                    "source_indices_sha256": _array_hash("source_indices", source_indices(recipe, first).astype("<i8"))})


def secondary_event(recipe, event_index, token, *, patterns=None, record=None, series=None,
                    forcing_units=None, scaling_mode="entire_pattern", max_bytes=268435456,
                    timezone="unspecified"):
    """Apply one declared secondary using the original scale or gather kernel.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        The decided primary recipe with a secondary declaration.
    event_index : int
        Routed event ordinal.
    token : str
        Original secondary content token.
    patterns : stochastics.hydrograph_preparation.PreparedHydrographPatterns, optional
        Required for a copula secondary.
    record : stochastics.chains.ChainRecord, optional
        Required original record for a seasonal secondary.
    series : numpy.ndarray, optional
        Original float64 flow series for a seasonal secondary.
    forcing_units : stochastics.recipe.ForcingUnitTable, optional
        Explicit single source table for a seasonal secondary; patterns own theirs.
    scaling_mode : str, default 'entire_pattern'
        Existing secondary scaling mode, recorded as application provenance.
    max_bytes : int, default 268435456
        Dense payload allocation budget.
    timezone : str, default 'unspecified'
        Explicit clock declaration, without conversion.

    Returns
    -------
    stochastics.contracts.materialized.MaterializedForcing
        Secondary flows with source and application identities.

    Raises
    ------
    ValueError
        For missing or incompatible holders, slots, units or memory budget.
    """
    from stochastics.apply.secondaries import secondary_sources, write_copula_secondary_event, write_seasonal_secondary_event
    chunk, row = _row(recipe, event_index)
    if recipe.slots.rows:
        raise ValueError("unsupported slots in materialized adapter.")
    kind = secondary_sources(recipe).get(token)
    steps = recipe.manifest.grid.window_steps
    _budget(1, steps, max_bytes)
    values = np.empty((1, steps))
    if kind == "copula-linked":
        if patterns is None or record is not None or series is not None or forcing_units is not None:
            raise ValueError("copula secondary requires only its original patterns holder.")
        write_copula_secondary_event(recipe, event_index, token, patterns, values[0], scaling_mode=scaling_mode)
        forcing_units = patterns.units
        sources = {"pattern_summary": patterns.summary.content_sha256}
    elif kind in {"seasonal-block", "seasonal-knn"}:
        if record is None or series is None or forcing_units is None or patterns is not None:
            raise ValueError("seasonal secondary requires record, series and forcing_units.")
        if scaling_mode != "entire_pattern":
            raise ValueError("seasonal secondary has no scaling_mode.")
        write_seasonal_secondary_event(recipe, event_index, token, series, values[0], record=record)
        sources = {"record": record.fingerprint, "series": _array_hash("series", np.asarray(series, dtype="<f8"))}
    else:
        raise ValueError("unsupported secondary token.")
    if forcing_units.rows != 1:
        raise ValueError("secondary forcing_units must declare exactly one source.")
    return bind_forcing(recipe, event_index, values,
                        _bounds(chunk["event_start"][row], steps, recipe.manifest.grid.time_step_hours),
                        variable="flow", units="m3/s" if recipe.manifest.grid.unit_system == "Metric" else "ft3/s",
                        unit_ids=forcing_units["unit_id"].tolist(), forcing_units=forcing_units,
                        source_fingerprints=sources, timezone=timezone,
                        provenance={"adapter": "secondary-event", "token": token, "scaling_mode": scaling_mode,
                                    "resampling": "none"})


def temperature_event(recipe, event_index, kernels, temperature, forcing_units, *,
                      max_bytes=268435456, timezone="unspecified", elevation=None, lapse_rate=None):
    """Co-transpose one event's original daily temperatures without temporal padding.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        SST recipe explicitly bound to the catalog and temperature fingerprint.
    event_index : int
        Routed event ordinal.
    kernels : stochastics.transposition.kernels.ResponseKernels
        Original prepared kernels, with sub-basins in forcing-unit order.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        Original immutable daily temperature blocks.
    forcing_units : stochastics.recipe.ForcingUnitTable
        Explicit mapping of the kernel sub-basins, in their declared order.
    max_bytes : int, default 268435456
        Dense payload allocation budget.
    timezone : str, default 'unspecified'
        Explicit clock declaration for the original daily block.
    elevation : stochastics.geometry.elevation.ElevationGrid, optional
        Terrain on the catalog grid, given together with ``lapse_rate``; required, and matching the recipe's
        ``inputs.elevation_fingerprint``, exactly when the recipe declares an elevation adjustment.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The declared lapse rate, given together with ``elevation``.

    Returns
    -------
    stochastics.contracts.materialized.MaterializedForcing
        Daily Kelvin values at original block dates; no event-clock shifting. An adjusted event adds the
        ``elevation`` source fingerprint and the ``elevation_adjustment`` provenance entry.

    Raises
    ------
    ValueError
        For absent/mismatched catalog, temperature, elevation, lapse-rate, unit or slot bindings.
    """
    from stochastics.apply.temperature import TemperatureTransposer, _check_declared_adjustment
    from stochastics.transposition.prepared import binding_fingerprint
    chunk, row = _row(recipe, event_index)
    inputs = recipe.manifest.inputs
    if (not recipe.manifest.design.startswith("sst-") or recipe.slots.rows
            or inputs.get("catalog_fingerprint") != kernels.catalog.content_fingerprint
            or inputs.get("temperature_fingerprint") != temperature.fingerprint):
        raise ValueError("temperature requires matching catalog/temperature bindings and no unsupported slots.")
    if recipe.units.rows and recipe.units.content_sha256 != forcing_units.content_sha256:
        raise ValueError("forcing_units differs from the recipe unit identity.")
    adjusted = _check_declared_adjustment(recipe, elevation, lapse_rate, required=True)
    transposer = TemperatureTransposer(kernels, temperature, elevation=elevation, lapse_rate=lapse_rate)
    if forcing_units.rows != transposer.sub_basin_count:
        raise ValueError("forcing_units must map every kernel sub-basin in order.")
    storm, placement = int(chunk["storm_index"][row]), int(chunk["placement_index"][row])
    steps = int(temperature.storm_days[storm])
    _budget(forcing_units.rows, steps, max_bytes)
    values = np.empty((steps, forcing_units.rows))
    transposer.write(storm, placement, values)
    sources = {"catalog": kernels.catalog.content_fingerprint, "temperature": temperature.fingerprint,
               "kernel_binding": binding_fingerprint(kernels)}
    provenance = {"adapter": "temperature-event", "resampling": "none", "clock": "original-source-block"}
    if adjusted:
        sources["elevation"] = elevation.fingerprint
        provenance["elevation_adjustment"] = {**lapse_rate.to_dict(), "calendar": "block-day-month"}
    return bind_forcing(recipe, event_index, values.T,
                        _bounds(temperature.block_start_ticks()[storm], steps, 24.0),
                        variable="temperature", units="K", unit_ids=forcing_units["unit_id"].tolist(),
                        forcing_units=forcing_units, timezone=timezone,
                        source_fingerprints=sources, provenance=provenance)
