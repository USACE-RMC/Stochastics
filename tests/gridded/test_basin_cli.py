"""Additive basin CLI commands, safe budget defaults and summary-only products."""

import pytest
from stochastics.cli.gridded import build_parser


@pytest.mark.parametrize("command", ["basin-scan", "arf", "top-storms", "catalog-diagnostics"])
def test_new_commands_are_registered(command):
    parser = build_parser()
    with pytest.raises(SystemExit) as error:
        parser.parse_args([command, "--help"])
    assert error.value.code == 0


def test_basin_scan_defaults_do_not_authorize_acquisition():
    args = build_parser().parse_args(
        ["basin-scan", "--watershed", "a.json", "--first-start", "2000-01-01T00", "--last-start", "2001-12-31T23"]
    )
    assert not args.yes and not args.fetch
    assert args.durations == [24, 48, 72]


def test_cached_cli_scan_and_summary_products(tmp_path, synthetic_store, synthetic_cache, monkeypatch):
    import json
    import numpy as np
    from stochastics.gridded.cache import ChunkCache
    from stochastics.cli.gridded import main
    import stochastics.cli.basin as cli
    from stochastics.gridded.storms import read_storm_templates

    cache = ChunkCache(tmp_path / "cache")
    entry = synthetic_cache(
        cache,
        1980,
        synthetic_store(
            1980,
            "1980-01-01T00",
            np.ones((10, 2, 2), dtype=np.int16),
            np.array([0.5, 1.5]),
            np.array([0.5, 1.5]),
            chunks=(12, 2, 2),
        ),
    )
    cache.write_snapshot({1980: entry})
    polygon = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
    watershed = tmp_path / "watershed.geojson"
    watershed.write_text(json.dumps(polygon))
    subs = tmp_path / "subs"
    subs.mkdir()
    (subs / "A.geojson").write_text(json.dumps(polygon))

    def no_network(*args, **kwargs):
        raise AssertionError("cached command tried to acquire inputs")

    monkeypatch.setattr(cli, "fetcher_for", no_network)
    report = tmp_path / "report.json"
    assert (
        main(
            [
                "basin-scan",
                "--watershed",
                str(watershed),
                "--subbasins-dir",
                str(subs),
                "--first-start",
                "1980-01-01T00",
                "--last-start",
                "1980-01-01T06",
                "--durations",
                "3",
                "--cache-dir",
                str(cache.root),
                "--work-dir",
                str(tmp_path / "work"),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    scan = json.loads(report.read_text())["summary"]
    assert main(["arf", "--scan", scan, "--out", str(tmp_path / "arf")]) == 0
    document = json.loads((tmp_path / "arf.json").read_text())
    assert all(r["status"] == "insufficient_years" for r in document["rows"])
    assert main(["top-storms", "--scan", scan, "--duration", "3", "--out", str(tmp_path / "top")]) == 0
    assert (
        main(
            [
                "top-storms",
                "--scan",
                scan,
                "--duration",
                "3",
                "--extract",
                "--cache-dir",
                str(cache.root),
                "--out",
                str(tmp_path / "templates"),
            ]
        )
        == 0
    )
    assert read_storm_templates(tmp_path / "templates").basin_mm.shape == (3, 3)


def test_acquisition_without_yes_stops_before_precipitation(tmp_path, synthetic_store, synthetic_cache, monkeypatch):
    import io
    import numpy as np
    from stochastics.cli import basin as _basin_cli
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.scan_geometry import GeometryGrid
    from stochastics.gridded.cache import ChunkCache

    cache = ChunkCache(tmp_path / "cache")
    entry = synthetic_cache(
        cache,
        1980,
        synthetic_store(
            1980,
            "1980-01-01T00",
            np.ones((10, 2, 2), dtype=np.int16),
            np.array([0.5, 1.5]),
            np.array([0.5, 1.5]),
            chunks=(12, 2, 2),
        ),
    )
    cache.write_snapshot({1980: entry})

    class Budget:
        def format(self):
            return "fixture budget"

    class Fetcher:
        def probe_stores(self, years):
            pass

        def ensure_metadata(self, year):
            pass

        def budget(self, keys):
            return Budget()

        def fetch(self, *args, **kwargs):
            raise AssertionError("unapproved precipitation fetch")

    monkeypatch.setattr(_basin_cli, "fetcher_for", lambda _: (cache, Fetcher()))
    basin = BasinDefinition(GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1, 1), np.ones((2, 2)), np.ones((2, 2)))
    monkeypatch.setattr(_basin_cli, "prepare_basin", lambda *a, **k: basin)
    args = build_parser().parse_args(
        [
            "basin-scan",
            "--watershed",
            "fixture",
            "--cache-dir",
            str(cache.root),
            "--first-start",
            "1980-01-01T00",
            "--last-start",
            "1980-01-01T06",
            "--durations",
            "3",
            "--fetch",
        ]
    )
    assert args.handler(args, io.StringIO()) == 2
