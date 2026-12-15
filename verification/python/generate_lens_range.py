"""Pinned mpmath 1.3.0 reference: high precision closed form and vertical integration."""

import hashlib
import json
import math
import pathlib
import mpmath as mp

assert mp.__version__ == "1.3.0"
cases = []
for scale in (1e-160, 1e-150, 1e-100, 1.0, 1e80, 1e150, 1e160):
    for r, R, d in ((1, 1, 1), (1, 2, 2), (1, 2, 3 - 1e-12), (1, 2, 1 + 1e-12), (1, 1, 2 - 1e-12)):
        cases.append((r * scale, R * scale, d * scale))
cases += [
    (0.3, 5.0, 5.3),
    (2.5, 2.6, 5.1),
    (1, 1e8, 1e8),
    (1, 1e15, 1e15),
    (1, 1e16, 1e16),
    (1e-100, 1e100, 1e100),
    (1e100, 1e300, 1e300),
    (1e154, 1e154, math.nextafter(2e154, 0)),
    (1, 1, math.nextafter(2.0, 0)),
    (1, 2, math.nextafter(3.0, 0)),
    (1, 2, math.nextafter(1.0, 2)),
    (1, 1, 1e-300),
    (0, 1e308, 1e308),
    (1, 2, 3),
    (1, 2, 1),
    (1e-160, 2e-160, 0),
]
rows = []
for i, (a, b, d) in enumerate(cases):
    r, R = sorted((a, b))
    digits = max(100, int(4 * (math.log10(R) - math.log10(r))) + 100) if r else 100
    with mp.workdps(digits):
        r, R, d = map(mp.mpf, (r, R, d))
        if not r or d >= r + R:
            exact = integral = mp.mpf(0)
        elif d <= R - r:
            exact = integral = mp.pi * r * r
        else:
            x = (d * d + r * r - R * R) / (2 * d)
            h = mp.sqrt((r - x) * (r + x))
            exact = r * r * mp.acos(x / r) + R * R * mp.acos((d - x) / R) - d * h
            # Integrate vertical slices separately at their crossing, in small-radius units.
            lo = max(-r, d - R) / r
            hi = min(r, d + R) / r
            cross = x / r
            def small(t):
                return mp.sqrt(max(mp.mpf(0), 1 - t * t))

            def big(t):
                return mp.sqrt(max(mp.mpf(0), (R / r - (t - d / r)) * (R / r + (t - d / r))))
            integral = 2 * r * r * (mp.quad(big, [lo, cross]) + mp.quad(small, [cross, hi]))
            assert abs(integral - exact) <= abs(exact) * mp.mpf("1e-50"), (i, exact, integral)
        if not math.isfinite(float(exact)):
            continue
        rows.append(dict(inputs=[a, b, float(d)], expected=float(exact), integral=float(integral), precision=digits))
out = pathlib.Path(__file__).resolve().parents[2] / "tests/geometry/lens_oracle.json"
out.write_text(
    json.dumps(
        dict(
            reference="mpmath==1.3.0",
            methods=["arbitrary precision circle closed form", "independent vertical-slice quadrature"],
            cases=rows,
        ),
        indent=2,
        allow_nan=False,
    )
    + "\n"
)
print(len(rows), hashlib.sha256(out.read_bytes()).hexdigest())
