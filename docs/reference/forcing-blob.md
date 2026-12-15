# stochastics.catalog.blob

The catalog blob (contract `stochastics.forcing.catalog-blob` 1.2, [contracts section
9](../contracts.md)) stores a [`StormCatalog`](catalog.md) in one file. Every function is pure
Python: `load_blob` rebuilds the catalog, or the catalog of its deepest storms, and checks the
content fingerprint; `write_catalog_blob` writes a catalog back to the same bytes;
`data_validity_fingerprint` is the identity of the data-validity mask, which lies outside the
content fingerprint. The loader refuses a malformed blob (a mask
value other than 0 or 1, a dense grid without one value per cell, storms out of catalog order or
repeating a source rank), except that it does not validate the catalog and accepts payload
extents that do not tile the payload: call `StormCatalog.validate` after loading.

Version 3.0 ([contracts section 9.9](../contracts.md)) compresses the storm blocks losslessly: the
writers take `codec="zstd-u16"` (uint16 counts times a float32 scale per storm, refused for any
block it cannot reproduce bit for bit) or `codec="zstd-f32"` (the raw float32 bytes), and
`recode_blob` rewrites an existing blob in another codec. Every reader decodes one block at a
time, and the content and temperature fingerprints are those of the float32 blob of the same
storms. The default, `codec="float32"`, writes 1.2 and 2.0 blobs byte for byte as before. The
reader decodes major versions 1, 2 and 3, 3.0 blocks on demand; the compressed codecs need `zstandard` (the `gridded` extra).

`zstd-f32` is the codec for AORC catalogs. Their depths are 0.1-mm values stored in inches, and
those are not uint16 counts times one float32 scale, so `recode_blob(..., codec="zstd-u16")` and
the writers refuse them, naming the first storm whose block no scale reproduces. Recoded with
`zstd-f32`, with their content and precipitation fingerprints unchanged, three published catalogs
shrink as follows:

| Catalog | float32 | zstd-f32 |
|---|---|---|
| Duwamish | 8.3 GiB | 0.29 GiB |
| Kanawha | 25.1 GiB | 0.52 GiB |
| Trinity | 44.6 GiB | 0.98 GiB |

`stochastics gridded catalog --codec zstd-f32` writes the compressed blob of a new catalog directly,
without a float32 blob first.

::: stochastics.catalog.blob
