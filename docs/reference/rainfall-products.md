# Portable rainfall products

Save the uncertainty functions' results as arrays plus their existing status and provenance.
Reload requires NumPy, without the .NET runtime. Failed rows, NaNs, raw limits,
candidate diagnostics, observation declarations and fingerprints remain present.
Runtime handles under `native` are omitted; the receipt lists their paths.

<!-- snippet: skip needs an enumeration or uncertainty result from a study's catalog -->
```python
from stochastics.uncertainty.products import save_rainfall_product, load_rainfall_product

# result is an existing enumeration or uncertainty facade result.
receipt = save_rainfall_product(result, "rainfall-result.zip")
reloaded = load_rainfall_product("rainfall-result.zip", expected_sha256=receipt["sha256"])
```

The destination must be new. The bundle is published atomically without replacing
another result. An unchanged result tree produces identical bytes with the same
runtime/library versions. Every array and the metadata tree have SHA-256 integrity
checks; the optional external digest also binds the entire archive. Arrays reload
read-only, with their original dtype and shape. Object arrays and unknown objects
are refused; no pickle is written or read. Tuples reload as lists.

This is a result archive, not an executable native model checkpoint. Reload does
not recalculate rainfall, certify input completeness, establish coverage or change
any qualification status. Keep source inputs and their preparation receipts for
recomputation. An unavailable interval remains unavailable after export.

::: stochastics.uncertainty.products