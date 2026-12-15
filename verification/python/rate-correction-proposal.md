# Rate-edge scientific correction awaiting approval

No production correction or dependency change is included in this delivery.

The predeclared rate-edge diagnostic produces 28 passes and four failures on
each of Windows and native Linux. The four failures are the default inverse
GEV-to-Poisson-GPD conversion at shapes -2e-10 and +2e-10, rates .2 and 20,
location 10 mm and scale 3 mm. SciPy GEV quantiles and GPD survival produce a
maximum absolute survival discrepancy of 2.7408511e-7, above the declared
relative 2e-10 / absolute 2e-12 criterion. These are failures, not accepted
tolerances. The preserve_shape=True inverse passes the same targets. The
documented shape-collapse cases, maximum-AEP targets and delta-SE arithmetic
also pass. This does not establish calibration validity or UQ coverage.

## Proposed bounded change

Subject to explicit scientific approval, reuse the inverse function's existing
compensated expm1 arithmetic after the existing default shape-collapse guard.
Keep the threshold, comparison, returned shape policy, parameter conventions,
public signatures and dependency versions unchanged. In poisson_gpd_from_gev,
replace the remaining pow(rate, shape)-1 subtraction with the existing
exponent=-shape*log(rate), location + scale*expm1(exponent)/shape and
scale*exp(exponent) calculations already used by preserve_shape=True.

The evidence identifies cancellation in the default subtraction just outside
the 1e-10 threshold. This is a proposed scientific numerical correction and can
change floating-point results for default nonzero shapes. shift_gev_rate calls
the inverse and therefore needs explicit regression coverage too. Approval of
this proposal does not approve a separate forward-conversion change, threshold
change, tolerance relaxation, real-catalog calibration, dependencies or #128
closure. The forward tiny-shape path has not been independently qualified by
these inverse diagnostics.

## Acceptance after approval

Promote the exact four failing cases into the regular targeted test suite;
retain all original actual/expected arrays and failed receipts. Run the unchanged
32-case diagnostic, the existing 51 inverse/rate-shift targets and the existing
rate conversion contracts separately on Windows and native Linux. Add a frozen
external tiny-shape shift target before execution because that caller composes
the inverse with the forward conversion. If that exposes a distinct forward
failure, retain it and request a separate decision instead of extending the fix.
Require the predeclared criteria, review the numerical delta, and obtain the
same final review before publication. Keep #128 open for any remaining original
calibration and scientific obligations.

Evidence: rate-edge-protocol.md and test_rate_edges.py;
the separate host XML, logs,
preexecution hashes and execution receipts. No failed case is skipped or xfailed.
