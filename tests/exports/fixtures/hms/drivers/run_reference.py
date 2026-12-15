"""Run the reference .grid writers on the committed fixture inputs.

Usage (inside python:3.12-slim with pyproj installed):
    python /driver/run_reference.py /fixtures/source /out
The storm-cloud checkout is mounted read-only at /ref/storm-cloud-plugin.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pyproj
from pyproj import Transformer

source = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

# storm-cloud-plugin: build_grid_file with its own transformer and WKT.
sys.path.insert(0, "/ref/storm-cloud-plugin/src")
from actions.create_grid_file import _ALBERS_CRS_WKT, build_grid_file  # noqa: E402

spec = json.loads((source / "grid-entries.json").read_text())
transformer = Transformer.from_crs("EPSG:4326", _ALBERS_CRS_WKT, always_xy=True)
text = build_grid_file(spec["entries"], manager_name=spec["manager_name"], modified_date=spec["modified_date"],
                       modified_time=spec["modified_time"], transformer=transformer)
(out / "storm-cloud-catalog.grid").write_text(text, encoding="utf-8", newline="\n")

centres = []
for entry in spec["entries"]:
    lonlat = entry["storm_center_lonlat"]
    if lonlat is None:
        centres.append(None)
        continue
    x, y = transformer.transform(lonlat[0], lonlat[1])
    centres.append({"x": repr(x), "y": repr(y), "x_hex": float(x).hex(), "y_hex": float(y).hex()})

# stormhub: build_lines from create_grid_file.py, with its logger module stubbed (it only configures logging).
stub = types.ModuleType("stormhub")
stub.__path__ = []
logger = types.ModuleType("stormhub.logger")
logger.initialize_logger = lambda *args, **kwargs: None
sys.modules["stormhub"] = stub
sys.modules["stormhub.logger"] = logger
path = Path("/ref/storm-cloud-plugin/lib/stormhub/stormhub/met/dss_utils/create_grid_file.py")
module_spec = importlib.util.spec_from_file_location("stormhub_create_grid_file", path)
module = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(module)
defaults = {"modified_date": "23 May 2025", "modified_time": "16:30:15", "ref_units": "Meters", "ref_height": 10.0,
            "variant": "Variant-1", "use_lookup": "No"}
metadata = json.loads((source / "stormhub-dss-metadata.json").read_text())
lines = module.build_lines(metadata, transformer, defaults)
with open(out / "stormhub-T_Transpose.grid", "w", newline="\n") as handle:
    handle.writelines(lines)

stormhub_centres = []
for dss_file, meta in sorted(metadata.items(), key=lambda item: int(item[1].get("rank", "r0").lstrip("r"))):
    x, y = transformer.transform(meta["storm_center_lon"], meta["storm_center_lat"])
    stormhub_centres.append({"file": dss_file, "x": repr(x), "y": repr(y)})

(out / "reference-run.json").write_text(json.dumps({
    "python": sys.version.split()[0], "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str,
    "storm_cloud_centres": centres, "stormhub_centres": stormhub_centres}, indent=2) + "\n", encoding="utf-8")
print("ok")
