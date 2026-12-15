# Parent support and survival checks

Use `stochastics.validation.survivals(arrays, metadata)` to interpret a product's declared
probability scope. Annual scopes invert the Poisson annual CDF as `-log(p) / arrival_rate`.
Event scopes prefer the stored survival, preserving rare tails that would disappear when
subtracting a rounded CDF from one. This helper assumes the product schema has already
been checked; it is not a general probability-input sanitizer.

Call `validate_parent_support(arrays, metadata, support)` before using prepared products.
It verifies selected identities, parent-band alignment, catalog/target depths and conditional
nominal/proposal probabilities. Version 1.1 requires the prepared eight-column support rows;
version 1.0 without rows checks identity ranges and the analytic parent law only. Generic
parents require their replay depths; that comparison is consistency evidence, not an
independent scientific validation of the parent distribution. Empty annual events use `-1`
identities and zero rainfall/scaling. Inputs remain unchanged.

<!-- snippet: skip needs a prepared SST product -->
```python
from stochastics.validation import survivals, validate_parent_support

# arrays, metadata and support come from the same prepared product.
validate_parent_support(arrays, metadata, support)
event_survival = survivals(arrays, metadata)
```

## Assertion map

`tests/test_validation.py` supplies direct, hand-constructed inputs with no native sampler.
`tests/sampling/test_products.py` also checks the exported-product integration path.

| Contract | Direct check |
|---|---|
| Annual inverse and array precedence | `test_survivals_annual_poisson_inverse_and_array_precedence` |
| Event rare-tail preservation, CDF fallback and absent values | `test_survivals_event_preserves_rare_tail_and_fallback` |
| Read-only behavior; plain and parametric legacy/current products | `test_valid_support_is_read_only_and_legacy_without_reference` |
| Identity ranges, selected depth and conditional probabilities | `test_selected_support_refuses_corrupt_identity_depth_and_probability` |
| Missing/malformed/nonfinite/fractional/out-of-order support | `test_malformed_support_reference_is_refused`, `test_reference_required_missing_pair_and_selected_probability_bounds` |
| Generic parent replay reference | `test_generic_parent_requires_matching_replay_depths` |
| Empty annual atom, lower-tail policy and zero rainfall fields | `test_annual_empty_atom_and_zero_event_policy` |
| Parent intervals, invalid parameters, uncensored depth and plain-law scaling | `test_parent_interval_parameters_uncensored_depth_and_plain_law` |
| Legacy storm-times-placement factorization | `test_legacy_conditional_factorization` |

The existing four-epsilon band allowance, depth tolerances and conditional-probability
tolerances are unchanged. These checks establish portable product consistency; they do not
establish basin representativeness, uncertainty coverage or hydrologic applicability.

::: stochastics.validation
