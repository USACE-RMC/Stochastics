"""Refuse ambiguous source identities before aggregation can hide them."""

import json
from pathlib import Path

import pytest

from stochastics.records import read_nwis_daily, read_nwis_instantaneous

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/records"


@pytest.mark.parametrize(("name", "reader"), [
    ("nwis_dv_06752000.rdb", read_nwis_daily),
    ("nwis_iv_06752000.rdb", read_nwis_instantaneous),
])
def test_rdb_refuses_mixed_sites_before_grid_or_aggregation(tmp_path, name, reader):
    text = (FIXTURES / name).read_text()
    # A different site on a different timestamp would otherwise be silently relabelled.
    text = text.replace("USGS\t06752000", "USGS\t08057000", 1)
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ValueError, match="site|location"):
        reader(path)


@pytest.mark.parametrize("name", ["nwis_iv_06752000.rdb", "nwis_iv_06752000.json"])
def test_instantaneous_duplicates_cannot_change_means_or_meet_minimum(tmp_path, name):
    text = (FIXTURES / name).read_text()
    if name.endswith("json"):
        doc = json.loads(text)
        values = doc["value"]["timeSeries"][0]["values"][0]["value"]
        values.append(dict(values[0]))
        text = json.dumps(doc)
    else:
        text += "\n" + next(line for line in text.splitlines() if line.startswith("USGS\t")) + "\n"
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ValueError, match="repeat|duplicate"):
        read_nwis_instantaneous(path, min_readings=2)


@pytest.mark.parametrize("step", [float("nan"), float("inf"), 1e-20])
def test_invalid_steps_raise_documented_value_error(step):
    with pytest.raises(ValueError, match="step_hours"):
        read_nwis_instantaneous(FIXTURES / "nwis_iv_06752000.rdb", step_hours=step)
