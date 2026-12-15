# Original bounded NOAA AORC input

These eight objects are unchanged HTTPS response bodies from the public NOAA AORC
v1.1 1-km 2015 Zarr store. `provenance.json` retains source URLs, UTC retrieval times,
response headers, sizes and SHA-256 digests. Total new scientific input: 99,433 bytes.
`metadata.json` is the original consolidated metadata, not a reconstructed summary.

The precipitation chunk is `APCP_surface/28.12.12`: 144 hourly stamps, 128 latitude
rows and 256 longitude columns. Matching coordinate chunks are `time/28`,
`latitude/12`, and `longitude/12`; the initially retrieved zero-index coordinate
chunks are also preserved but are not used to infer the chunk's coordinates.

Tests use the fixed local rows 60:64 and columns 120:125. June 18 is dry there;
June 19 and June 20 supply observed wet-day arithmetic. No missing values are
filled, no intensities are shifted, and no artificial jitter resolves ties. A dry
two-stratum design is explicitly refused. Original bytes are checked before decode.

This is transport and conditional computation evidence, not a complete-year
catalog, a representative watershed sample, an estimated occurrence rate or an
independent validation of rainfall-frequency predictions. Supplied one-year
exposure in the tests is a test parameter. Geometry in the preparation example is
index space and does not claim physical geographic cell area.
