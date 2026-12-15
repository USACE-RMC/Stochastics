"""Versioned seeds.json assignments for jobs of an already decided fixed plan.

Stochastics owns every value. Cloud-compute event numbers select samples; they
never seed a generator. This adapter does not accept the seed generator's
``event_seed``/``realization_seed`` documents and draws no per-event random numbers.
One job consumes one recipe row, including its original weight and model slots.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

from stochastics.sampling.plan import SamplingPlan

__all__ = ["CONTRACT", "VERSION", "JobAssignments"]

CONTRACT = "stochastics.sampling.job-assignments"
"""The contract identifier of a job-assignment document."""

VERSION = "1.0"
"""The contract version of a job-assignment document."""


def _bytes(value):
    """Canonical UTF-8 bytes, rejecting non-finite assignment values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _positive(value, name):
    """Require a positive Python integer; booleans are not event numbers."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _assignments(plan, first):
    """Map persisted assignments to one-based jobs without drawing randomness."""
    doc = plan.to_document()
    ku, nv = doc["ku"], doc["nv"]
    events = sum(nv["counts"])
    result = []
    for r in range(ku["count"]):
        for s, count in enumerate(nv["counts"]):
            for _ in range(count):
                i = len(result)
                result.append({"event_number": first + i, "event_index": i,
                               "realization_id": r, "stratum_id": s,
                               "sample_id": plan.sample_id(i),
                               "uniforms": {n: v[i] for n, v in nv["uniforms"].items()},
                               "seeds": {n: v[i] for n, v in nv["seeds"].items()},
                               "ku_uniforms": {n: v[r] for n, v in ku["uniforms"].items()},
                               "ku_source_seeds": ku["seeds"].copy()})
    assert len(result) == ku["count"] * events
    return result


def _check_slots(recipe, plan):
    """Reject event slot values that differ from the plan's declared stream."""
    doc = plan.to_document()
    events = recipe.events()
    indices = events["event_index"].tolist()
    for slot, kind, cadence, group in zip(recipe.slots["slot"], recipe.slots["kind"],
                                          recipe.slots["cadence"], recipe.slots["group"], strict=True):
        if cadence != "event" or kind not in ("uniform", "seed"):
            continue
        stream = group or slot
        values = doc["nv"]["uniforms" if kind == "uniform" else "seeds"].get(stream)
        column = ("u__" if kind == "uniform" else "seed__") + slot
        if values is None or events[column].tolist() != [values[i] for i in indices]:
            raise ValueError(f"Recipe slot {slot} differs from its persisted sampling-plan assignment.")


@dataclass(frozen=True, init=False)
class JobAssignments:
    """Immutable plan-to-job document bound to exact recipe and slice identities.

    Construct with ``from_recipe`` after writing slices. Persist with ``write``;
    workers ``read`` and call ``read_job`` using the recipe's side tables and
    slice index. Any positive first job number is supported, including numbers
    not divisible by the realization size. No scheduling value affects draws.
    """

    _data: bytes

    @classmethod
    def from_recipe(cls, recipe, index):
        """Return the job assignments of a recipe generated on a fixed sampling plan, and its slices.

        Parameters
        ----------
        recipe : stochastics.recipe.model.Recipe
            A complete recipe whose manifest inputs hold its ``sampling_plan``.
        index : stochastics.recipe.slices.SliceIndex
            The recipe's slice index, one row per job.

        Returns
        -------
        JobAssignments
            The validated assignments.

        Raises
        ------
        ValueError
            If the recipe has no sampling plan or is a row view, the index has several rows per job or belongs
            to another recipe, or the recipe's order or slot values differ from the plan.
        """
        from stochastics.recipe.model import RecipeRows
        if isinstance(recipe, RecipeRows) or "sampling_plan" not in recipe.manifest.inputs:
            raise ValueError("Job assignments require a complete fixed sampling plan recipe.")
        plan = SamplingPlan.from_document(recipe.manifest.inputs["sampling_plan"])
        index.check()
        _positive(index.first_job_number, "first_job_number")
        if index.rows_per_job != 1 or index.recipe_fingerprint != recipe.fingerprint:
            raise ValueError("Job assignments require one row per job and matching recipe identity.")
        assignments = _assignments(plan, index.first_job_number)
        if index.events != len(assignments) or recipe.events().rows != len(assignments):
            raise ValueError("Job assignments must cover every planned recipe sample.")
        for name in ("event_index", "realization_id", "stratum_id"):
            if recipe.events()[name].tolist() != [a[name] for a in assignments]:
                raise ValueError(f"Recipe {name} differs from sampling-plan order.")
        _check_slots(recipe, plan)
        document = {"contract": CONTRACT, "version": VERSION, "plan": plan.to_document(),
                    "recipe_fingerprint": recipe.fingerprint, "slice_index_fingerprint": index.fingerprint,
                    "first_event_number": index.first_job_number, "run_seed": plan.to_document()["master_seed"],
                    "assignments": assignments}
        document["identity"] = hashlib.sha256(_bytes(document)).hexdigest()
        return cls.from_document(document)

    @classmethod
    def from_document(cls, document):
        """Return the assignments a document holds, after validating it against its stored plan.

        The hashes detect corruption and identity mismatches, not deliberate tampering; ``assignment`` also
        binds the document to the consumer's recipe and slice index.

        Parameters
        ----------
        document : Mapping
            A job-assignment document (contract ``stochastics.sampling.job-assignments`` 1.0).

        Returns
        -------
        JobAssignments
            The validated assignments.

        Raises
        ------
        ValueError
            If the contract, fields, identity, plan or any assignment is invalid.
        """
        doc = json.loads(_bytes(document))
        fields = {"contract", "version", "plan", "recipe_fingerprint", "slice_index_fingerprint",
                  "first_event_number", "run_seed", "assignments", "identity"}
        if not isinstance(doc, dict) or set(doc) != fields or doc["contract"] != CONTRACT or doc["version"] != VERSION:
            raise ValueError("Unsupported job-assignment contract, version or fields.")
        identity = doc.pop("identity")
        if identity != hashlib.sha256(_bytes(doc)).hexdigest():
            raise ValueError("Job-assignment identity does not match the document.")
        doc["identity"] = identity
        plan = SamplingPlan.from_document(doc["plan"])
        _positive(doc["first_event_number"], "first_event_number")
        for name in ("recipe_fingerprint", "slice_index_fingerprint"):
            value = doc[name]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Invalid {name} identity.")
        if (_bytes(doc["assignments"]) != _bytes(_assignments(plan, doc["first_event_number"]))
                or type(doc["run_seed"]) is not int or doc["run_seed"] != doc["plan"]["master_seed"]):
            raise ValueError("Job assignments differ from their persisted sampling plan.")
        result = object.__new__(cls)
        object.__setattr__(result, "_data", _bytes(doc))
        return result

    @property
    def identity(self) -> str:
        """The SHA-256 of the assignment document, its identity member excluded."""
        return self.to_document()["identity"]

    def to_document(self):
        """Return the assignments as a detached JSON-compatible document.

        Returns
        -------
        dict
            A copy of the document.
        """
        return json.loads(self._data)

    def assignment(self, event_number, *, recipe, index):
        """Return one job's stored values, after checking the recipe, slice index and plan are this document's.

        Parameters
        ----------
        event_number : int
            The job's event number, from the run's first event number.
        recipe : stochastics.recipe.model.Recipe
            The recipe, or only its side tables.
        index : stochastics.recipe.slices.SliceIndex
            The recipe's slice index.

        Returns
        -------
        dict
            The job's event index, realization, stratum, sample identity, uniforms and seeds.

        Raises
        ------
        ValueError
            If the recipe, index or plan is not this document's, or ``event_number`` is outside the run.
        """
        _positive(event_number, "event_number")
        doc = self.to_document()
        index.check()
        if (recipe.manifest.fingerprint != doc["recipe_fingerprint"]
                or index.recipe_fingerprint != doc["recipe_fingerprint"]
                or index.fingerprint != doc["slice_index_fingerprint"]
                or _bytes(recipe.manifest.inputs.get("sampling_plan")) != _bytes(doc["plan"])
                or index.rows_per_job != 1 or index.first_job_number != doc["first_event_number"]
                or index.events != len(doc["assignments"])):
            raise ValueError("Job assignment recipe, slice or sampling-plan identity mismatch.")
        position = event_number - doc["first_event_number"]
        if not 0 <= position < len(doc["assignments"]):
            raise ValueError("event_number is outside the assigned run.")
        return doc["assignments"][position]

    def read_job(self, directory, event_number, *, recipe, index):
        """Read one job's recipe row from the slices, with every recipe value and model slot.

        Parameters
        ----------
        directory : str or os.PathLike
            The folder of the recipe's slices.
        event_number : int
            The job's event number.
        recipe : stochastics.recipe.model.Recipe
            The recipe, or only its side tables.
        index : stochastics.recipe.slices.SliceIndex
            The recipe's slice index.

        Returns
        -------
        stochastics.recipe.model.RecipeRows
            The job's row.

        Raises
        ------
        ValueError
            If the binding fails or the row's slot values differ from the plan.
        """
        from stochastics.recipe.slices import read_job
        assigned = self.assignment(event_number, recipe=recipe, index=index)
        rows = read_job(directory, assigned["event_index"], recipe=recipe, index=index)
        _check_slots(rows, SamplingPlan.from_document(self.to_document()["plan"]))
        return rows

    @classmethod
    def read(cls, path):
        """Read and validate a job-assignment file.

        Parameters
        ----------
        path : str or os.PathLike
            The JSON file.

        Returns
        -------
        JobAssignments
            The validated assignments.
        """
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8")))

    def write(self, path):
        """Write the assignments to a file, never overwriting different assignments.

        Parameters
        ----------
        path : str or os.PathLike
            The destination file.

        Raises
        ------
        FileExistsError
            If ``path`` holds different assignments.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(self._data + b"\n")
            output.flush()
            os.fsync(output.fileno())
        try:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if self.read(path).identity != self.identity:
                    raise FileExistsError("Different job assignments occupy this path; use a new path.") from None
        finally:
            temporary.unlink()
