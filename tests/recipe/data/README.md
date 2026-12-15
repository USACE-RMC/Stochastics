# Recipe identity pins

Two JSON files pin recipe outputs so that a change to the generators is a deliberate, reviewed change:

| File | Read by | What it holds |
|---|---|---|
| `parametric-generator-identities.json` | `tests/recipe/test_parametric_generator_identity.py` | per case of the parametric storm-transposition generators: the manifest fingerprint and the SHA-256 of the event and strata tables, measured on Windows |
| `recipe-identities-without-secondary-patterns.json` | `tests/recipe/secondary_pattern_cases.py` | per platform, the fingerprints and file digests of recipes that carry no secondary pattern summaries, recorded by `record_identities` |

Regenerate a file only when a change to the recipe contract is intended, and review the diff before committing it.
