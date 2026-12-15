# Supplied-weight and fixed-cell climatology benchmark

Declared before execution for the remaining #122/#125 processing contracts.
This tests supplied mask weights; it does not invent geographic area generation
inside ResponseKernels or accept the provenance/applicability of upstream weights.

Grid: 4 rows by 5 columns, unit spacing, planar identity. The 2-by-2 basin mask
at the origin has literal weights [[.5,1],[.25,.75]], sum2.5. Two subbasins split
its rows, preserving those weights. All twelve valid placements are tested.
The domain contains all twenty cells. Three interval rainfall-rate fields are
consecutive values1..60, row-major, mm/hour; step lengths .5,1,2 hours. Production
inputs receive incremental depths (rates times step length), as documented.

Run with climatology absent and with fixed watershed-cell factors
[[1,2],[.5,1.5]]. Fill all other climatology cells with7 to detect erroneous
movement of the climatology factors with placement. The reference 2-by-2 kernel
is the literal supplied weight times its fixed factor divided by the plain
weight sum. SciPy signal.correlate with method direct supplies spatial/time
targets independently of production gather/collapse/rolling-window kernels.

Compare per-placement whole-block depths, vector/indexed queries, basin
hyetographs and both subbasin hyetographs (multiplier1.25, including padded
write buffers), with external correlation targets. Check depth-table create
and from_enumeration against the same external whole-block values. For 2-step
peak depths use SciPy 3D correlation; for1.5-step peaks use SciPy previous-value
interpolation and QUADPACK over all breakpoints [0,.5,1,1.5] steps. This follows
the retained independently justified duration-integration protocol.

All depth/series tolerances remain relative2e-12/absolute2e-12 mm. No tolerance
is adjusted after execution. Record inputs, versions, actual/expected arrays,
source hashes and separate Windows/Linux results. Wrong weight normalization,
moving climate factors, repeated climate adjustment, unit conversion or window
integration must fail. Scientific corrections require explicit approval.

Reference: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html
and the SciPy interpolate/integrate references in external-package-benchmarks.md.
