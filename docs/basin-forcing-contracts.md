# Fixed-basin forcing artifacts, version 1.0

These additive contracts do not alter the SST forcing contracts. All text follows
their UTF-8, canonical JSON, naive-UTC, and deterministic numeric encoding rules.

## Basin definition

A basin definition, embedded in the scan and template products, identifies a native `GeometryGrid`, a weighting
token (`physical-area` or `area-fraction`), overlap fractions, full-cell WGS84
areas in square metres, and declared-order named subbasin fraction masks. Positive
basin cells have flat row-major indices, row zero at the south. Sparse normalized
basin/subbasin vectors share that order. The fingerprint hashes the grid, revision,
policy, names/order, and little-endian float64 masks/areas. A display filename is
not a geometry identity.

## Basin scan and checkpoints

`stochastics.forcing.basin-scan` 1.0 records basin identity, first/last window
start, integer durations, decode convention, whether cell annual maxima were
requested, hourly quality policy, numeric environment, and relevant source
availability. A directory holds canonical JSON descriptors and NumPy array
archives; each descriptor records the archive SHA-256. A JSON completion marker
is replaced atomically only after its arrays are complete. Readers reject unknown
major versions, wrong identities, corrupt arrays, changed source manifests, or
changed availability among the stores actually used by the year. Coordinate
objects (latitude, longitude, time and consolidated metadata) are pinned alongside
precipitation objects. Scan algorithm revision 2 includes those provenance pins.

Hourly basin calculations use float64 means and explicit validity; only all-valid
windows enter selection or annual maxima. Products retain duration-keyed hourly
window totals in mm, with NaN for invalid windows in the NPZ array.
Each complete-year product carries basin maxima per duration and optional cell
maxima on the basin sparse order, common-year eligibility, coverage and quality
counts, and all source `(year, key, sha256-or-absent)` entries. Incomplete calendar
years remain usable for event selection but are excluded from ARF. Changes to T,
event count, and event separation do not change the expensive scan identity.

## ARF assessment

`stochastics.forcing.arf-assessment` 1.0 records durations, requested return
periods, basin and area-weighted cell quantiles, ratios, support/status, common
years, excluded years/reasons, expected exceedance counts and source scan identity.
Non-finite/unavailable JSON values are null, never NaN. Quantiles are annual-maximum
Weibull estimates, not fitted tails. The model export explicitly selects one return
period from the assessment; unsupported or unavailable factors cannot be exported.
The returned factor has a model's scalar/duration-only format;
retain the assessment alongside it to preserve frequency provenance.

## Reconciled sub-basin partition

`stochastics.gridded.basin-partition` 1.0 is the `partition.json` report `write_partition_geojson` writes beside
the GeoJSON files of a reconciled partition (one `<name>.geojson` per sub-basin and the watershed, the union of
the pieces). It records the rule (`overlap`: the smallest covering source area, then name; `gap`: the longest
boundary shared with already assigned faces, then the smaller source area, then name, nearest by distance when no
boundary is shared), the watershed and moved areas, one row per sub-basin (`name`, `source_area`,
`overlap_released`, `gap_received`, `final_area`, `moved_area`, in the planar units of the reconciliation), every
moved face (`kind`, `area`, `owner`, `candidates`, `shared_length`), the SHA-256 of every file written and free
provenance under `metadata`. Coordinates are written with shortest round-trip doubles; shared vertices are mapped
by one transform per geometry, so the files partition exactly.

## Hourly basin series

`stochastics.gridded.basin-series` 1.1 (written; 1.0 and 1.1 read) holds the hourly area-weighted AORC series of a basin and its
named sub-basins: a canonical JSON descriptor (the completion marker, written last and atomically)
beside a NumPy archive whose SHA-256 it records. The descriptor records the basin identity and the
grid, weighting and sub-basin names that rebuild the geometry, the first and last UTC interval-end
stamps, the variables (`precipitation`, `temperature`) with their units (`mm` per hour, `K`), the
precipitation decode convention, every source `(year, key, sha256-or-absent)` entry with their inputs
fingerprint, the series fingerprint, and the descriptor's own canonical-JSON digest. The archive holds
`end_stamps` (int64 seconds since 1970-01-01), the basin fractions, cell areas and sub-basin masks,
and per variable `<variable>_basin` (hours), `<variable>_subbasins` (hours by sub-basins, declared
order), `<variable>_valid` (hours, boolean) and, from version 1.1, `<variable>_subbasin_valid`
(hours by sub-basins, boolean).

Precipitation is the weighted mean of the cells' exact accumulation units under the decode convention,
converted once to millimetres; temperature is the weighted mean of the cells' counts scaled once by
the store's `scale_factor` (0.10000000149011612 kelvin per count, no offset, as every store declares
`TMP_2maboveground`). Each weighted sum adds products in sparse cell order from zero. An hour is valid
for a variable's basin series when the stamp is seen and every positive-support cell is observed;
invalid hours hold NaN. Each sub-basin has its own validity (version 1.1): an hour is valid for a
sub-basin when the stamp is seen and every cell of that sub-basin's positive support is observed, and
its value is NaN exactly where it is invalid, so a gap in one sub-basin leaves the others' values in
place. The basin series and `<variable>_valid` are unchanged from version 1.0; the 1.0 sub-basin view
(sub-basin values NaN wherever the basin is invalid) is the 1.1 sub-basin array masked by
`<variable>_valid`. The series fingerprint is the SHA-256 of the canonical-JSON settings and inputs
fingerprint followed, per variable, by the little-endian basin and sub-basin arrays and one validity
byte per hour; the formula is that of version 1.0 and covers the sub-basin validity through the NaN
pattern of the sub-basin arrays, so a series with no partial sub-basin gap keeps its 1.0 fingerprint.
A 1.0 document reads with each sub-basin's validity equal to the basin validity; a 1.1 document's
`<variable>_subbasin_valid` must be present, equal the finiteness of `<variable>_subbasins` and be true
wherever `<variable>_valid` is. A 1.0 reader, which checks the major version only, still reads a 1.1
document. Readers reject another contract or major version, a changed descriptor or archive, a geometry
whose fingerprint differs from the recorded basin identity, and arrays whose recomputed series
fingerprint differs. Precipitation scan, ARF and template products are unchanged.

## Storm templates and descriptive diagnostics

`stochastics.forcing.storm-templates` 1.0 records source scan identity, ranking
duration, separation and count, ordered core starts, source dates, implicit depth ranks,
core depths, optional padding, basin/subbasin names and areas, source entries,
quality and units. Numeric arrays contain incremental hourly depths with separate
end stamps; the conversion for a model shifts labels to interval starts without shifting
rainfall values. Equal pattern weights and all-month eligibility are defaults.

`stochastics.forcing.storm-selection` 1.0 records ordered starts, depths, duration,
separation, the selection status and source scan fingerprint without extraction.

`stochastics.forcing.catalog-diagnostics` 1.0 records catalog or table
identity, basin and weighting identity, duration, placements, basin/maximum-cell
depth ratios, source rounding, insufficient coverage and unknown completeness.
It is never interchangeable with the empirical ARF contract. Blob reads retain
full fingerprint verification. Known invalid support in an optional data-valid
grid prevents a ratio; that grid has a separate digest because it is outside the
catalog fingerprint. Complete hourly coverage remains unknown where only
aggregate observation support is available.
