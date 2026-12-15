"""The AORC fetchers keep their connections alive, and a fetch's cache does not depend on the order downloads finish."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from types import SimpleNamespace

from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.fetch import KeptAliveObjectSource, SourceObject, StoreFetcher

KEYS = sorted(f"TMP_2maboveground/{t}.0.0" for t in range(12))
"""Sorted, the order a fetch requests them in."""


class _OrderedSource:
    """A source whose answers finish in a chosen order: each ``get`` waits until every key before it in ``finish`` is done."""

    def __init__(self, finish: list[str]) -> None:
        self._finish = finish
        self._done: set[str] = set()
        self._changed = threading.Condition()
        self.completed: list[str] = []

    def get(self, year: int, key: str) -> SourceObject:
        with self._changed:
            index = self._finish.index(key)
            self._changed.wait_for(lambda: all(other in self._done for other in self._finish[:index]), timeout=10)
            self._done.add(key)
            self.completed.append(key)
            self._changed.notify_all()
        data = hashlib.sha256(f"{year}/{key}".encode()).digest() * 64
        return SourceObject(key, data, f'"{key}"', "2026-01-01T00:00:00Z")


def _fetch(root: Path, finish: list[str], workers: int) -> tuple[list[str], dict[str, bytes]]:
    source = _OrderedSource(finish)
    cache = ChunkCache(root)
    StoreFetcher(cache, source, max_workers=workers, flush_every=5).fetch({1980: KEYS})
    files = {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*"))
             if path.is_file() and not path.name.endswith(".lock")}
    return source.completed, files


def test_the_cache_is_the_same_whatever_order_the_downloads_finish(tmp_path):
    forward, forward_files = _fetch(tmp_path / "forward", list(KEYS), workers=1)
    backward, backward_files = _fetch(tmp_path / "backward", list(reversed(KEYS)), workers=len(KEYS))
    assert forward == KEYS and backward == list(reversed(KEYS))  # the two runs really finished in opposite orders
    assert forward_files.keys() == backward_files.keys()
    assert forward_files == backward_files  # objects and manifests, byte for byte


def test_the_default_source_keeps_its_connections_alive(tmp_path):
    fetcher = StoreFetcher(ChunkCache(tmp_path))
    assert isinstance(fetcher._source, KeptAliveObjectSource)


def test_the_catalog_builds_fetcher_keeps_its_connections_alive(tmp_path):
    from stochastics.study.sst_steps import catalog_build

    study = SimpleNamespace(catalog_build=SimpleNamespace(fetch_workers=8))
    fetcher = catalog_build._fetcher(study, ChunkCache(tmp_path))
    assert isinstance(fetcher._source, KeptAliveObjectSource)
    assert fetcher._max_workers == 8


def test_a_fetcher_closes_the_source_it_made_when_its_fetch_ends(tmp_path, monkeypatch):
    closed = []
    monkeypatch.setattr(KeptAliveObjectSource, "close", lambda self: closed.append(self))
    monkeypatch.setattr(KeptAliveObjectSource, "get", lambda self, year, key: SourceObject(key, b"x" * 8, "", ""))
    fetcher = StoreFetcher(ChunkCache(tmp_path), max_workers=2)
    fetcher.fetch({1980: KEYS[:3]})
    assert closed == [fetcher._source]


def test_a_fetcher_leaves_a_source_it_was_given_open(tmp_path, monkeypatch):
    closed = []
    monkeypatch.setattr(KeptAliveObjectSource, "close", lambda self: closed.append(self))
    source = KeptAliveObjectSource()
    monkeypatch.setattr(source, "get", lambda year, key: SourceObject(key, b"x" * 8, "", ""))
    StoreFetcher(ChunkCache(tmp_path), source, max_workers=2).fetch({1980: KEYS[:3]})
    assert closed == []


def test_the_temperature_records_fetcher_keeps_its_connections_alive(tmp_path):
    from stochastics.study.sst_steps import temperature_record

    study = SimpleNamespace(catalog_build=SimpleNamespace(fetch_workers=6))
    fetcher = temperature_record._fetcher(study, ChunkCache(tmp_path))
    assert isinstance(fetcher._source, KeptAliveObjectSource)
    assert fetcher._max_workers == 6


def test_the_staged_temperature_fetch_of_a_catalog_keeps_its_connections_alive(tmp_path, monkeypatch):
    import stochastics.gridded.fetch as fetch_module
    from stochastics.study.sst_steps import pot_build

    made = []

    class _Stop(Exception):
        pass

    class _Recorder(StoreFetcher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)
            raise _Stop

    monkeypatch.setattr(fetch_module, "StoreFetcher", _Recorder)
    study = SimpleNamespace(name="t", pot_dir=tmp_path, geometry=tmp_path / "geometry.npz", sampling_map=tmp_path / "map")
    monkeypatch.setattr(pot_build, "HourlyRecord", lambda folder: None)
    monkeypatch.setattr(pot_build, "chosen_storms", lambda *a, **k: (__import__("numpy").array([0]), None, 24))
    monkeypatch.setattr("stochastics.study.sst_steps.measure.catalog_grid", lambda study: (SimpleNamespace(rows=1, columns=1), None))
    monkeypatch.setattr(pot_build, "storm_sources", lambda *a, **k: [(0, 0, 1.0)])
    monkeypatch.setattr("stochastics.gridded.mirror.extract.read_sampling_map",
                        lambda path: SimpleNamespace(source_index=__import__("numpy").zeros(1, dtype=int)))
    import numpy as np

    np.savez(study.geometry, watershed_cells=np.array([0]), watershed_weights=np.array([1.0]))
    source = pot_build.TemperatureSource(tmp_path / "cache", staging=tmp_path / "staging", fetch_workers=5)
    try:
        pot_build.build(study, "groups", None, tmp_path / "x.catalog", temperature=source, threshold_in=1.0)
    except _Stop:
        pass
    assert len(made) == 1
    assert isinstance(made[0]._source, KeptAliveObjectSource)
    assert made[0]._max_workers == 5


def _counting_close(monkeypatch):
    closed = []
    monkeypatch.setattr(KeptAliveObjectSource, "close", lambda self: closed.append(self))
    return closed


def test_a_fetcher_closes_its_own_source_after_probing_and_metadata_and_budget(tmp_path, monkeypatch):
    closed = _counting_close(monkeypatch)

    def offline(self, *args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(KeptAliveObjectSource, "get", offline)
    monkeypatch.setattr(KeptAliveObjectSource, "list_objects", offline)
    fetcher = StoreFetcher(ChunkCache(tmp_path))
    for method, args in (("probe_stores", ([1980],)), ("ensure_metadata", (1980,)), ("budget", ({1980: KEYS[:1]},))):
        before = len(closed)
        try:
            getattr(fetcher, method)(*args)
        except Exception:  # noqa: BLE001 - the offline source answers nothing; the close is what is tested
            pass
        assert len(closed) == before + 1, method


def test_a_fetcher_closes_its_own_source_when_a_flush_fails(tmp_path, monkeypatch):
    closed = _counting_close(monkeypatch)
    monkeypatch.setattr(KeptAliveObjectSource, "get", lambda self, year, key: SourceObject(key, b"x" * 8, "", ""))
    cache = ChunkCache(tmp_path)

    def failing_flush(year):
        raise OSError("disk full")

    monkeypatch.setattr(cache, "flush", failing_flush)
    fetcher = StoreFetcher(cache, max_workers=2)
    try:
        fetcher.fetch({1980: KEYS[:2]})
    except OSError:
        pass
    assert closed == [fetcher._source]
