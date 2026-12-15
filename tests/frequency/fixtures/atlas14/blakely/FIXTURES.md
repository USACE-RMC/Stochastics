# Blakely Atlas 14 fixture set

Recorded 2026-09-24 from the NOAA precipitation frequency data server
(NOAA Atlas 14 Volume 9 Version 2),
one `atlas14-cache` 1.0 point directory per covered cell center of the
0.05-degree sampling grid over the staged Blakely boundary
(153 cells; annual-maximum series, depths in inches).
The cache layout doubles as the offline replay format:
`fetch_point_table(..., cache_dir=<this directory>, offline=True)`.
