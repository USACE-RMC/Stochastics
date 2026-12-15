# Fragility and system response

Structures that can fail (dams, levees and the breach sites of a levee segment) are described by response curves:
the probability of failure as a function of the load, read as the distribution of the structure's capacity. A
recipe draws each structure's capacity once per synthetic year, and the trigger kernel reads it back as a trigger
load for each routed event. The method follows the RMC report on system-response sampling (RMC-TR-2026-02).

| Step | Module | What it does |
|---|---|---|
| Curves | `stochastics.fragility.curves` | The response-curve record (contract `stochastics.fragility.response-curve` 1.0), its capacity inverse, and the combinations: failure modes at one location (`combine_modes`), a segment curve spread over its breach sites (`downscale`) and the SQRA step (`sqra_step`) |
| Readers | `stochastics.fragility.readers` | The cloud-compute fragility plugin's JSON and CSV (`read_plugin_curves`), System-Response output (`read_system_response`) and the system-response-function XML (`read_response_function_xml`) |
| Draws | `stochastics.recipe.fragility` | `add_fragility`: one capacity uniform per structure and synthetic year, in one of four designs (`FRAGILITY_DESIGNS`: `independent`, `competing-risks`, `segment-pick-one`, `segment-downscale`) |
| Triggers | `stochastics.apply.fragility` | `trigger_elevations` (each event's trigger load), `governing_modes`, `annual_failure_flags`, and `failure_elevations` for the cloud-compute runners |
| Files | `stochastics.exports.ffrd` | `write_failure_elevations`: the fragility plugin's table and per-event JSON ([Files other FFRD plugins read](ffrd-files.md)) |

One capacity per year, not per event: a year fails when any of its events reaches the year's capacity, which gives
the annual failure probability of the load-capacity integral. A capacity drawn per event would give every event of a
year its own chance to meet a weak capacity and overstate the annual failure probability. Each structure's draws
come from its own stream (`Fragility.Capacity:<token>`), so adding, removing or reordering structures never moves
another structure's draws.

## API

::: stochastics.fragility
    options:
      members: false

::: stochastics.fragility.curves

::: stochastics.fragility.readers

::: stochastics.recipe.fragility

::: stochastics.apply.fragility
