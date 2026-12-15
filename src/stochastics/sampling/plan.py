"""Persisted, fixed sampling assignments owned by Stochastics.

Assignments are generated once, before execution. Consumers select rows by
identity; they never extend a design or draw randomness while scheduling jobs.
LHS is supplied by RMC.Numerics. New Monte Carlo streams use the existing PCG64
factory; bootstrap draws remain ordinary Monte Carlo, and jackknife deletions
are deterministic. This contract does not claim uncertainty coverage.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Mapping

import numpy as np

from stochastics.random import generator

__all__ = ["CONTRACT", "LAYOUT", "METHODS", "VERSION", "SamplingPlan", "build_sampling_plan"]

CONTRACT = "stochastics.sampling.plan"
"""The contract identifier of a sampling-plan document."""

VERSION = "1.0"
"""The contract version of a sampling-plan document."""

METHODS = ("MonteCarlo", "LatinHypercube")
"""The draw methods of the natural-variability design, and the ordinary methods of the knowledge-uncertainty design
(which also takes ``Bootstrap`` and ``Jackknife``)."""

LAYOUT = "stochastics-plan-v1"
"""The layout name of the plan's assignments."""
_MAX_SEED = 2**31 - 1


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _integer(value, name, minimum=1, maximum=_MAX_SEED):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}].")
    return value


def _names(values):
    names = tuple(values)
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Stream names must be unique nonempty strings.")
    return tuple(sorted(names))


def _matrix(values, shape, name, *, seeds=False):
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"Invalid {name} assignment shape or type.")
    if seeds:
        valid = array.dtype.kind in ("i", "u") and np.all((array >= 1) & (array < _MAX_SEED))
    else:
        valid = np.all(np.isfinite(array) & (array >= 0) & (array < 1))
    if not valid:
        raise ValueError(f"Invalid {name} assignment values.")


def _lhs(values):
    count = len(values)
    if not np.array_equal(np.sort((np.asarray(values)*count).astype(np.int64)), np.arange(count)):
        raise ValueError("LHS assignments must occupy each marginal probability cell once.")


def _derived_seed(design_id, revision, master_seed, key, counter):
    digest = hashlib.sha256(_canonical([CONTRACT, VERSION, design_id, revision, master_seed, key, counter])).digest()
    return int.from_bytes(digest[:8], "big") % _MAX_SEED + 1


@dataclass(frozen=True, init=False)
class SamplingPlan:
    """A persisted, immutable sampling plan: every uniform and seed of a run, fixed before it executes.

    The plan holds the knowledge-uncertainty (KU) design, one row per realization, and inside every realization
    and stratum the natural-variability (NV) design. Its content identity is the SHA-256 of the canonical
    document. Build one with ``build_sampling_plan`` or read one with ``from_document`` or ``read``; the
    constructor is not public.
    """

    _bytes: bytes
    _identity: str
    _sample_count: int

    @classmethod
    def from_document(cls, document: Mapping) -> SamplingPlan:
        """Return the plan a document holds, after validating every field and assignment.

        Parameters
        ----------
        document : Mapping
            A sampling-plan document (contract ``stochastics.sampling.plan`` 1.0), as ``to_document`` returns.

        Returns
        -------
        SamplingPlan
            The validated plan, detached from ``document``.

        Raises
        ------
        ValueError
            If the contract, version, fields, identity, methods, dimensions, stream derivations or any
            assignment are invalid.
        """
        doc = json.loads(_canonical(document))
        fields = {"contract", "version", "design_id", "revision", "master_seed", "ku", "nv",
                  "binding", "streams", "software", "identity"}
        if set(doc) != fields or doc["contract"] != CONTRACT or doc["version"] != VERSION:
            raise ValueError("Unsupported sampling-plan contract, version or fields.")
        identity = doc.pop("identity")
        if identity != hashlib.sha256(_canonical(doc)).hexdigest():
            raise ValueError("Sampling-plan identity does not match its assignments.")
        doc["identity"] = identity
        if not isinstance(doc["design_id"], str) or not doc["design_id"].strip():
            raise ValueError("design_id must be a nonempty string.")
        _integer(doc["revision"], "revision")
        _integer(doc["master_seed"], "master_seed", 0)
        ku, nv = doc["ku"], doc["nv"]
        if set(ku) != {"count", "method", "uniforms", "seeds", "population_size", "resampling_indices"}:
            raise ValueError("Invalid KU fields.")
        if set(nv) != {"counts", "stratum_masses", "method", "uniforms", "seeds", "weight_semantics"}:
            raise ValueError("Invalid NV fields.")
        k = _integer(ku["count"], "ku_count")
        if ku["method"] not in (*METHODS, "Bootstrap", "Jackknife") or nv["method"] not in METHODS:
            raise ValueError("Unsupported sampling method; KU stratified/importance designs are deferred.")
        if not nv["counts"]:
            raise ValueError("At least one NV stratum is required.")
        counts = [_integer(n, "nv_count") for n in nv["counts"]]
        masses = np.asarray(nv["stratum_masses"], dtype=float)
        if (masses.shape != (len(counts),) or np.any(~np.isfinite(masses)) or np.any(masses <= 0)
                or abs(math.fsum(masses)-1) > 1e-12):
            raise ValueError("stratum_masses must be positive and sum to one.")
        if nv["weight_semantics"] != "consumer-design-weights;stratum-masses-not-likelihood-ratios":
            raise ValueError("Unsupported weight semantics.")
        if not isinstance(doc["binding"], dict) or not doc["binding"]:
            raise ValueError("A nonempty consumer design binding is required.")
        for name in _names(ku["uniforms"]):
            _matrix(ku["uniforms"][name], (k,), "KU uniform")
            if ku["method"] == "LatinHypercube":
                _lhs(ku["uniforms"][name])
        for name in _names(ku["seeds"]):
            _integer(ku["seeds"][name], "KU source seed")
        for name in _names(nv["uniforms"]):
            _matrix(nv["uniforms"][name], (k*sum(counts),), "NV uniform")
            if nv["method"] == "LatinHypercube":
                offset = 0
                for _ in range(k):
                    for count in counts:
                        _lhs(nv["uniforms"][name][offset:offset+count])
                        offset += count
        for name in _names(nv["seeds"]):
            _matrix(nv["seeds"][name], (k*sum(counts),), "NV seed", seeds=True)
        if set(nv["uniforms"]) & set(nv["seeds"]):
            raise ValueError("A stream cannot be both a uniform and a seed stream.")
        population = ku["population_size"]
        if ku["method"] in METHODS:
            if population is not None or ku["resampling_indices"] is not None:
                raise ValueError("Ordinary KU methods cannot carry resampling indices.")
        else:
            size = _integer(population, "population_size", 2)
            if ku["uniforms"]:
                raise ValueError("Bootstrap/jackknife cannot carry LHS or percentile consumers.")
            indices = np.asarray(ku["resampling_indices"])
            if ku["method"] == "Jackknife":
                expected = [[j for j in range(size) if j != i] for i in range(size)]
                if k != size or ku["resampling_indices"] != expected:
                    raise ValueError("Jackknife must delete each population member once.")
            elif (indices.shape != (k, size) or indices.dtype.kind not in ("i", "u")
                  or np.any(indices < 0) or np.any(indices >= size)):
                raise ValueError("Invalid bootstrap indices.")
        if not isinstance(doc["streams"], dict) or not isinstance(doc["software"], dict):
            raise ValueError("Stream derivation and software provenance are required.")
        expected = {"KU:" + name for name in ku["uniforms"]} | {"KU-source:" + name for name in ku["seeds"]}
        expected |= {_canonical(["NV", r, s, name]).decode() for name in nv["uniforms"]
                     for r in range(k) for s in range(len(counts))}
        expected |= {_canonical(["NV-seed", r, name]).decode() for name in nv["seeds"] for r in range(k)}
        if ku["method"] == "Bootstrap":
            expected.add("KU:Bootstrap")
        if set(doc["streams"]) != expected:
            raise ValueError("Missing or extraneous stream derivation records.")
        seeds = []
        for key, record in doc["streams"].items():
            if not key or set(record) != {"seed", "collision_counter", "generator"}:
                raise ValueError("Invalid stream assignment.")
            seeds.append(_integer(record["seed"], "stream seed"))
            _integer(record["collision_counter"], "collision_counter", 0)
            if record["generator"] not in ("PCG64", "RMC.Numerics.LatinHypercube", "assigned-source-seed"):
                raise ValueError("Unsupported generator.")
            if record["seed"] != _derived_seed(doc["design_id"], doc["revision"], doc["master_seed"],
                                                key, record["collision_counter"]):
                raise ValueError("Stream seed differs from the recorded derivation.")
        for name, value in ku["seeds"].items():
            if value != doc["streams"]["KU-source:"+name]["seed"]:
                raise ValueError("KU source seed differs from its stream assignment.")
        if len(seeds) != len(set(seeds)):
            raise ValueError("Duplicate stream seed assignments.")
        value = object.__new__(cls)
        object.__setattr__(value, "_bytes", _canonical(doc))
        object.__setattr__(value, "_identity", identity)
        object.__setattr__(value, "_sample_count", k*sum(counts))
        return value

    @property
    def identity(self) -> str:
        """The SHA-256 of the complete design, assignments and provenance."""
        return self._identity

    def to_document(self):
        """Return the plan as a detached JSON-compatible document.

        Returns
        -------
        dict
            A copy of the document; changing it leaves the plan unchanged.
        """
        return json.loads(self._bytes)

    def ku_uniforms(self, name):
        """Return one knowledge-uncertainty uniform stream, in realization order.

        Parameters
        ----------
        name : str
            The stream name.

        Returns
        -------
        numpy.ndarray
            One uniform per realization.
        """
        return np.array(self.to_document()["ku"]["uniforms"][name], dtype=float)

    def nv_uniforms(self, name):
        """Return one natural-variability uniform stream, in realization, stratum and sample order.

        Parameters
        ----------
        name : str
            The stream name.

        Returns
        -------
        numpy.ndarray
            One uniform per sample.
        """
        return np.array(self.to_document()["nv"]["uniforms"][name], dtype=float)

    def ku_seed(self, name):
        """Return the run-level seed assigned to a knowledge-uncertainty source.

        Parameters
        ----------
        name : str
            The source name.

        Returns
        -------
        int
            The seed.
        """
        return self.to_document()["ku"]["seeds"][name]

    def nv_seeds(self, name):
        """Return one natural-variability seed stream for downstream models, in sample order.

        Parameters
        ----------
        name : str
            The stream name.

        Returns
        -------
        numpy.ndarray
            One positive 32-bit seed per sample.
        """
        return np.array(self.to_document()["nv"]["seeds"][name], dtype=np.int64)

    def sample_id(self, index):
        """Return the stable identity of one allocated sample.

        Parameters
        ----------
        index : int
            The sample's position, from 0.

        Returns
        -------
        str
            ``"<plan identity>:<index>"``.

        Raises
        ------
        ValueError
            If ``index`` is not a sample of the plan.
        """
        _integer(index, "sample index", 0, self._sample_count-1)
        return f"{self._identity}:{index}"

    @classmethod
    def read(cls, path):
        """Read and validate a plan file, without drawing any random number.

        Parameters
        ----------
        path : str or os.PathLike
            The plan's JSON file.

        Returns
        -------
        SamplingPlan
            The validated plan.
        """
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8")))

    def write(self, path):
        """Write the plan to a file, never overwriting a different plan.

        The file is written whole to a temporary name and linked into place, so a reader never sees a partial
        plan. Writing the same plan to a path that already holds it does nothing.

        Parameters
        ----------
        path : str or os.PathLike
            The destination file.

        Raises
        ------
        FileExistsError
            If ``path`` holds a different plan.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(self._bytes + b"\n")
            output.flush()
            os.fsync(output.fileno())
        try:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if self.read(path).identity != self.identity:
                    raise FileExistsError("A different plan already occupies this path; use a new revision/path.") from None
        finally:
            temporary.unlink()


def build_sampling_plan(*, design_id, revision, master_seed, ku_count, nv_counts, stratum_masses,
                        ku_method="MonteCarlo", nv_method="MonteCarlo", ku_streams=(), nv_streams=(),
                        seed_streams=(), ku_seed_streams=(), binding, population_size=None):
    """Draw a complete, fixed sampling plan: independent NV designs inside every KU realization and stratum.

    Stratified and importance samplers keep their own probability transforms and likelihood ratios; the plan
    supplies their uniforms and records the stratum masses. Resampling methods record indices, never Latin
    hypercube percentiles. Every stream's seed is derived from ``design_id``, ``revision``, ``master_seed`` and
    the stream's key.

    Parameters
    ----------
    design_id : str
        The consuming design's name.
    revision : int
        The plan's revision, from 1.
    master_seed : int
        The run's master seed, 0 to 2**31 - 1.
    ku_count : int
        The number of knowledge-uncertainty realizations.
    nv_counts : sequence of int
        The samples of each stratum, inside every realization.
    stratum_masses : sequence of float
        Each stratum's probability mass; positive, summing to one.
    ku_method : str, optional
        ``MonteCarlo``, ``LatinHypercube``, ``Bootstrap`` or ``Jackknife``. Default ``MonteCarlo``.
    nv_method : str, optional
        ``MonteCarlo`` or ``LatinHypercube``. Default ``MonteCarlo``.
    ku_streams : sequence of str, optional
        The knowledge-uncertainty uniform streams. Default none.
    nv_streams : sequence of str, optional
        The natural-variability uniform streams. Default none.
    seed_streams : sequence of str, optional
        The natural-variability seed streams handed to downstream models. Default none.
    ku_seed_streams : sequence of str, optional
        The knowledge-uncertainty sources that take one run-level seed each. Default none.
    binding : dict
        The consuming design and its conventions; not empty.
    population_size : int, optional
        The resampled population's size, required by ``Bootstrap`` and ``Jackknife``. Default None.

    Returns
    -------
    SamplingPlan
        The validated plan.

    Raises
    ------
    ValueError
        If a count, seed, method or stream set is invalid, or the allocation is empty or too large.
    """
    k = _integer(ku_count, "ku_count")
    _integer(master_seed, "master_seed", 0)
    _integer(revision, "revision")
    counts = [_integer(n, "nv_count") for n in nv_counts]
    ku_names, nv_names, seed_names = map(_names, (ku_streams, nv_streams, seed_streams))
    if ku_method not in (*METHODS, "Bootstrap", "Jackknife") or nv_method not in METHODS:
        raise ValueError("Unsupported method; new KU stratified/importance sampling is deferred.")
    if set(nv_names) & set(seed_names):
        raise ValueError("Uniform and seed streams must be distinct.")
    if ku_method in ("Bootstrap", "Jackknife") and ku_names:
        raise ValueError("Bootstrap and jackknife do not use percentile/LHS consumers.")
    if not counts or k*sum(counts) > _MAX_SEED:
        raise ValueError("A nonempty bounded sample allocation is required.")
    streams, used = {}, set()

    def seed(key, method):
        counter = 0
        while True:
            value = _derived_seed(design_id, revision, master_seed, key, counter)
            if value not in used:
                break
            counter += 1
        used.add(value)
        streams[key] = {"seed": value, "collision_counter": counter,
                        "generator": ("RMC.Numerics.LatinHypercube" if method == "LatinHypercube" else
                                      "assigned-source-seed" if method == "SourceSeed" else "PCG64")}
        return value

    def uniforms(key, count, method):
        assigned = seed(key, method)
        if method == "LatinHypercube":
            from pynumerics.sampling import latin_hypercube
            return np.asarray(latin_hypercube(count, 1, seed=assigned))[:, 0].tolist()
        return generator(assigned, key).random(count).tolist()

    ku = {"count": k, "method": ku_method, "uniforms": {}, "seeds": {},
          "population_size": population_size, "resampling_indices": None}
    for name in ku_names:
        ku["uniforms"][name] = uniforms("KU:" + name, k, ku_method)
    for name in _names(ku_seed_streams):
        ku["seeds"][name] = seed("KU-source:" + name, "SourceSeed")
    if ku_method in ("Bootstrap", "Jackknife"):
        size = _integer(population_size, "population_size", 2)
        if ku_method == "Jackknife":
            if k != size:
                raise ValueError("Jackknife count must equal population_size.")
            ku["resampling_indices"] = [[j for j in range(size) if j != i] for i in range(size)]
        else:
            key = "KU:Bootstrap"
            ku["resampling_indices"] = generator(seed(key, "MonteCarlo"), key).integers(0, size, (k, size)).tolist()
    nv = {"counts": counts, "stratum_masses": list(stratum_masses), "method": nv_method,
          "uniforms": {}, "seeds": {},
          "weight_semantics": "consumer-design-weights;stratum-masses-not-likelihood-ratios"}
    for name in nv_names:
        nv["uniforms"][name] = [v for r in range(k) for s, count in enumerate(counts)
                                for v in uniforms(_canonical(["NV", r, s, name]).decode(), count, nv_method)]
    for name in seed_names:
        values = []
        for r in range(k):
            key = _canonical(["NV-seed", r, name]).decode()
            values.extend(generator(seed(key, "MonteCarlo"), key).integers(1, _MAX_SEED, sum(counts)).tolist())
        nv["seeds"][name] = values
    doc = {"contract": CONTRACT, "version": VERSION, "design_id": design_id, "revision": revision,
           "master_seed": master_seed, "ku": ku, "nv": nv, "binding": binding, "streams": streams,
           "software": {"numpy": np.__version__, "pynumerics": version("pynumerics"),
                        "derivation": "sha256-namespaced-positive-int32-v1"}}
    doc["identity"] = hashlib.sha256(_canonical(doc)).hexdigest()
    return SamplingPlan.from_document(doc)
