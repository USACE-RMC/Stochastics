# Rate-edge diagnostic protocol

## Current shape-preserving API

The inverse now preserves every supplied shape. Run one case per shape and rate in item 1 below,
using the supplied shape for the SciPy reference throughout. The ten inverse cases keep the original
tolerances and exact shape check. Items 2 and 3 are unchanged. The earlier switch and the collapse
comparison below describe the historical protocol.

## Historical protocol

Declared before executing this explicit verification-only selection. The
default product suite does not discover files under verification/python.
Failures remain failures and require approval before scientific corrections.

This completes the concrete numerical inventory of #128 without accepting
real-catalog calibration or UQ coverage. The source and dependencies are unchanged.

1. GEV inverse near the documented 1e-10 shape threshold: hydrologic shapes
   [-2e-10,-5e-11,0,5e-11,2e-10], rates [.2,20], preserve_shape false/true,
   location10 mm and scale3 mm. Use independently generated SciPy GEV quantiles
   at Poisson zero-count CDFs for event survivals [.05,.25,.5,.9,.99]. When the
   documented default collapses |shape|<1e-10, generate the external input law
   with shape0. Otherwise use the declared shape, including preserve_shape true.
   Require returned shape exactly the declared supported policy and recovered
   SciPy GPD survival within relative2e-10/absolute2e-12, the already declared
   conversion criteria. A failure is not permission to switch algorithms.
2. Maximum estimable AEP: rates [.01,1,20], compare directly with SciPy
   poisson.sf(0, rate), relative2e-10/absolute2e-14.
3. Delta standard-error mapping: rates [.1,1,10], event probabilities [.2,.5,.8],
   event SE .001. Independently differentiate SciPy poisson.sf(0,rate*p) using
   scipy.differentiate.derivative, initial_step .05, tolerances rtol1e-10/atol1e-12.
   Require success and derivative error <=1e-9; compare mapped SE to external
   derivative times .001 with relative1e-8/absolute1e-11. This tests the declared
   delta-method arithmetic, not validity or coverage of estimated errors.

References: SciPy genextreme/genpareto/poisson parameter conventions are those
in remaining-numerical-contracts.md; numerical differentiation API:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.differentiate.derivative.html

Store actual/expected arrays, versions, input settings and separate Windows/Linux
receipts. Freeze this protocol and test hashes before either execution. Do not
relax criteria after inspecting results.
