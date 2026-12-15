"""Qualify a bounded original DSS flow window without modifying the source file.

The caller selects the pathname and time window explicitly. The report preserves source/output hashes,
native-library identity, clocks, units, type and bitwise value checks. This is format qualification,
not hydrologic validation. Original input remains private when it belongs to a private study.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import shutil
import tempfile
import time
from pathlib import Path

import hecdss
import numpy as np
from hecdss import HecDss

from stochastics.exports.dss import write_gage_series


def digest(path: Path) -> str:
    """Hash a file in bounded blocks."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Read the explicit window, write it through Stochastics and verify native readback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pathname", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    original = digest(args.source)
    start, end = dt.datetime.fromisoformat(args.start), dt.datetime.fromisoformat(args.end)
    if not dt.timedelta(0) < end - start <= dt.timedelta(days=31):
        raise ValueError("Select a positive window of at most 31 days.")
    HecDss.set_global_debug_level(1)
    with tempfile.TemporaryDirectory(prefix="dss-flow-qualification-") as temporary:
        root = Path(temporary)
        source = root / "original.dss"
        shutil.copyfile(args.source, source)
        if digest(source) != original:
            raise ValueError("Source copy differs from original bytes.")
        dss = HecDss(str(source))
        try:
            record = dss.get(args.pathname, startdatetime=start, enddatetime=end, trim=False)
        finally:
            dss.close()
        values = np.asarray(record.values, dtype=np.float64)
        stamps = list(record.times)
        if record.data_type != "INST-VAL" or record.units.upper() != "CFS":
            raise ValueError("Qualification requires original INST-VAL CFS flow; no type/unit substitution.")
        if len(stamps) < 2 or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Selected observed window contains missing or invalid flow; no filling is permitted.")
        interval = stamps[1] - stamps[0]
        if stamps[0] != start or stamps[-1] != end or any(b - a != interval for a, b in zip(stamps, stamps[1:])):
            raise ValueError("Original window must have the exact requested endpoints and regular support.")
        output = root / "roundtrip.dss"
        pathname, = write_gage_series(output, variable="flow", window_start=stamps[0], values=values[np.newaxis, :],
                                     locations=["Observed"], value_unit="cfs", version="CHECK",
                                     interval_hours=interval.total_seconds() / 3600)
        dss = HecDss(str(output))
        try:
            readback = dss.get(pathname, startdatetime=start, enddatetime=end, trim=False)
        finally:
            dss.close()
        assert (readback.units, readback.data_type, readback.interval) == (
            record.units, record.data_type, record.interval)
        assert list(readback.times) == stamps
        assert np.array_equal(np.asarray(readback.values, dtype=np.float64).view(np.uint64), values.view(np.uint64))
        native = [{"name": p.name, "sha256": digest(p)} for p in Path(hecdss.__file__).parent.rglob("*")
                  if p.suffix in {".dll", ".so"}]
        report = {"result": "pass", "platform": platform.platform(), "python": platform.python_version(),
                  "hecdss": importlib.metadata.version("hecdss"), "native_libraries": native,
                  "source_name": args.source.name, "source_sha256": original, "source_bytes": args.source.stat().st_size,
                  "pathname": args.pathname, "start": args.start, "end": args.end, "count": len(stamps),
                  "units": record.units, "type": record.data_type, "interval": record.interval,
                  "values_sha256": hashlib.sha256(values.astype("<f8").tobytes()).hexdigest(),
                  "output_sha256": digest(output), "bitwise_values": True, "exact_times": True,
                  "seconds": time.monotonic() - started,
                  "limits": "Same native DSS backend for read/write; no independent hydrologic validation."}
    assert digest(args.source) == original
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
