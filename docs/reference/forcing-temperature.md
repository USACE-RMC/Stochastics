# stochastics.gridded.temperature

Daily-mean AORC 2-m air temperature blocks of catalog storms, the content of a version 2.0 catalog blob
([Data contracts](../contracts.md) Section 9.8). Each storm's block covers its own real calendar days from the
calendar day holding its event window start, sampled through the storm's 4-km sampling map so the field transposes
with the storm. The command-line form is `stochastics gridded catalog-temperature` (guide:
[Adding temperature to a catalog](../guides/forcing-scans.md#adding-temperature-to-a-catalog)); the blob writer is
`stochastics.catalog.blob.add_blob_temperature`.

::: stochastics.gridded.temperature
