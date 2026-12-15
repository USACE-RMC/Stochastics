"""Run a storm-transposition study's steps in order, reporting progress, from its study file to its page.

Usage::

    python -m stochastics.study.sst_run STUDY.json [--steps NAME [NAME ...]] [--dry-run] [--force]

``run_study`` is what a host calls. The steps default to the study's steps (``sst_steps.STEPS``): the rainfall steps, then the
``report`` step that draws the page. A host may pass its own steps to ``run_study`` and to ``main``. ``load_study`` reads a study file
and its ``checks`` block, the report's thresholds, so an unknown threshold is refused when the study loads. ``emit`` takes the arguments of the host worker's ``emit``: a stage, the steps done of
all the steps, and the running step with its own count. Every step is counted, a skipped one too, so the totals never change and the
counts never go backwards. A step is skipped when it does not apply to the study, and then removes the tables an earlier run of it
wrote (its ``outputs``), so the page never draws them; a step is current when what it reads is unchanged since it last finished. Each
finished step stamps a digest of its inputs and of the steps before it, so changing an input reruns that step and the steps after it.
A stopped run resumes where it stopped, and the run's receipt is written however it ends. A cancel file, once it exists, stops the run
at the next count.

**Gates.** A step may return a list of ``GateVerdict``: its checks of whether the run can go on, each graded ``pass``, ``warn``, ``fail``
or ``not available``. The verdicts are kept in the step's stamp, so a current step gives them again without rerunning. A ``fail`` stops
the run there: the steps after it are not run, and keep their stamps, except those marked ``after_stop``, which run after the stop (a
reporting program's page step, which then draws an early-exit page). Every verdict of the run is written to ``gates.json`` in the
output folder before an ``after_stop`` step runs and when the run ends, and into the receipt, so expensive work that cannot succeed is
never started and the page says why.

**Stamps that move.** A stamp is in form ``STAMP_FORM`` 2: each input by its file name, size and SHA-256 (hashed once per path, size
and modified time, the cache in ``HASHES_FILE``), every path in a step's settings by its file name, the step's version and the digest
before it. A study copied to another folder or volume, its study file's paths rewritten (``stochastics.study.relocate``), finds its
steps current whatever the copy did to the files' times. A form-1 stamp, which held modified times and full paths, is read too: a run
or ``restamp`` (``--restamp``) that finds it current rewrites it in form 2 without running the step. Restamp a study before moving it;
after a move a form-1 stamp no longer matches and its step reruns.

**Timing.** Every step that runs appends one row to ``timings.csv`` in the output folder (``stochastics._timings.TimingLog``) with its
wall time and the peak resident memory of the process and its children while it ran (``peak_rss_gb``, sampled; blank without psutil).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from stochastics.study.sst_study import SstStudy

__all__ = ["GATES_FILE", "GRADES", "TIMINGS_FILE", "Cancelled", "GateVerdict", "Progress", "STAMP_FORM", "Step", "StepOutcome", "format_seconds", "legacy_digest",
           "load_study", "main", "plan", "print_progress", "restamp", "run_study"]

STAGES = ("preparing", "materializing", "validating", "running", "writing_results")
"""The stages a worker may report."""

GRADES = ("pass", "warn", "fail", "not available")
"""The grades of a gate's verdict; ``fail`` stops the run."""

GATES_FILE = "gates.json"
"""The run's gate verdicts in the output folder: ``stopped_at`` (the step whose gate failed, or None) and ``gates``."""

TIMINGS_FILE = "timings.csv"
"""The per-step timing log in the output folder."""

STAMP_FORM = 2
"""The form of the stamps a run writes: inputs by name, size and SHA-256, and every path in the settings by file name, so a copy of
the study to another folder or volume keeps them current. Form 1, a stamp without ``form``, held the inputs' modified times and full
paths."""

HASHES_FILE = "_input_hashes.json"
"""The stamps folder's cache of each input's SHA-256, by path, size and modified time."""

MEMORY_SAMPLE_SECONDS = 0.25
"""How often the resident memory of a running step is sampled."""


class Cancelled(RuntimeError):
    """The run was stopped by its cancel file."""


@dataclass(frozen=True)
class GateVerdict:
    """One check of whether a run can go on, as a step grades it.

    Parameters
    ----------
    gate : str
        The gate: ``inputs``, ``threshold`` or ``catalog``.
    check : str
        The check's identifier, kebab case.
    label : str
        The check as a sentence label.
    grade : str
        One of ``GRADES``; ``fail`` stops the run.
    value : float or None
        The graded number, None when it has none.
    line : str
        The warn and fail lines, in words.
    detail : str
        One sentence on what was found.
    fix : str
        What to do about a warning or a failure.
    step : str, optional
        The step that graded it; the runner fills it in. Default empty.
    retry : bool, optional
        True for a warning that deferred the step's work for a cause outside the study file (too little free disk for a
        fetch): the step runs again on the next run, as after a failed gate. Default False; kept in the gates only when True.

    Raises
    ------
    ValueError
        If ``grade`` is not one of ``GRADES``.
    """

    gate: str
    check: str
    label: str
    grade: str
    value: float | None
    line: str
    detail: str
    fix: str
    step: str = ""
    retry: bool = False

    def __post_init__(self) -> None:
        """Refuse an unknown grade."""
        if self.grade not in GRADES:
            raise ValueError(f"Gate {self.gate} {self.check}: grade {self.grade!r} is not one of {GRADES}.")

    def to_dict(self) -> dict:
        """Return the verdict as a JSON-ready mapping.

        Returns
        -------
        dict
            The fields by name, ``retry`` only when it is True.
        """
        fields = asdict(self)
        if not self.retry:
            del fields["retry"]
        return fields


def _verdicts(step: Step, result) -> list[dict]:
    """Return a step's verdicts as mappings with the step named, refusing anything else a step returns."""
    if result is None:
        return []
    if not isinstance(result, (list, tuple)) or not all(isinstance(v, GateVerdict) for v in result):
        raise TypeError(f"Step {step.name} returned {type(result).__name__}; a step returns None or a list of GateVerdict.")
    return [v.to_dict() | {"step": step.name} for v in result]


def _failed(verdicts: Sequence[dict]) -> str | None:
    """Return the gate of the first failed verdict, or None."""
    return next((v["gate"] for v in verdicts if v["grade"] == "fail"), None)


def _reruns(verdicts: Sequence[dict]) -> bool:
    """Return True when a stamp's verdicts send its step to run again: a failed gate, or a warning that deferred the work."""
    return _failed(verdicts) is not None or any(v.get("retry", False) for v in verdicts)


class _PeakMemory:
    """Sample the resident memory of this process and its children in a thread; ``peak_gb`` is the largest seen, or None without psutil."""

    def __init__(self) -> None:
        try:
            import psutil
        except ImportError:  # psutil is in the gridded extra; without it the column is blank
            self._process = None
        else:
            self._process = psutil.Process()
        self._peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self) -> None:
        total = self._process.memory_info().rss
        for child in self._process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except Exception:  # a child that ended between the listing and the read
                continue
        self._peak = max(self._peak, total)

    def _loop(self) -> None:
        while not self._stop.wait(MEMORY_SAMPLE_SECONDS):
            self._sample()

    def __enter__(self) -> _PeakMemory:
        if self._process is not None:
            self._sample()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._sample()

    @property
    def peak_gb(self) -> float | None:
        """The largest resident memory seen, GB, or None without psutil."""
        return None if self._process is None else self._peak / 1e9


@dataclass(frozen=True)
class Step:
    """One step of the recipe.

    Parameters
    ----------
    name : str
        The step's name, its detail stage.
    stage : str
        One of ``STAGES``.
    run : callable
        Takes the study and a ``Progress``.
    version : int, optional
        Raised when a step's method changes, which reruns it.
    reads : callable, optional
        Takes the study and returns the input files or folders outside the run; their names, sizes and contents enter the digest.
        Default None, none.
    settings : callable, optional
        Takes the study and returns the JSON-ready choices the step depends on. Default None, none.
    skip : callable, optional
        Takes the study and returns why the step does not apply, or None. Default None, the step always applies.
    outputs : callable, optional
        Takes the study and returns the files the step writes that a skipped step removes, so an earlier run's copy does not stand in
        for them. Default None, none.
    after_stop : bool, optional
        True runs the step even after a gate stopped the run, unstamped (a page step that draws an early-exit page). Default False.
    """

    name: str
    stage: str
    run: Callable
    version: int = 1
    reads: Callable | None = None
    settings: Callable | None = None
    skip: Callable | None = None
    outputs: Callable | None = None
    after_stop: bool = False


def _reads(step: Step, study: SstStudy) -> Sequence:
    """Return a step's input files."""
    return () if step.reads is None else step.reads(study)


def _settings(step: Step, study: SstStudy):
    """Return a step's choices."""
    return None if step.settings is None else step.settings(study)


def _skip(step: Step, study: SstStudy) -> str | None:
    """Return why a step does not apply, or None."""
    return None if step.skip is None else step.skip(study)


def _outputs(step: Step, study: SstStudy) -> Sequence:
    """Return the files a skipped step removes."""
    return () if step.outputs is None else step.outputs(study)


@dataclass
class StepOutcome:
    """What became of one step.

    Parameters
    ----------
    name : str
        The step.
    state : str
        ``ran``, ``current``, ``skipped`` or ``not run``; a plan also gives ``to run`` and ``not chosen``.
    seconds : float, optional
        The step's run time. Default 0.
    reason : str, optional
        Why a step was skipped. Default empty.
    """

    name: str
    state: str
    seconds: float = 0.0
    reason: str = ""


@dataclass
class Progress:
    """The running step's counts, passed to ``emit``, with the cancel check.

    Parameters
    ----------
    emit : callable
        ``emit(stage, progress=None, *, detail_stage=None, detail_progress=None)``.
    total : int
        The steps of the run.
    cancel : pathlib.Path, optional
        A file whose existence stops the run.
    done : int, optional
        The steps finished. Default 0.
    stage : str, optional
        The running step's stage. Default the first of ``STAGES``.
    step : str, optional
        The running step. Default empty.
    """

    emit: Callable
    total: int
    cancel: Path | None = None
    done: int = 0
    stage: str = STAGES[0]
    step: str = ""
    _last: float = field(default=0.0, repr=False, init=False)

    def check(self) -> None:
        """Stop the run if its cancel file exists.

        Raises
        ------
        Cancelled
            If the cancel file exists.
        """
        if self.cancel is not None and self.cancel.exists():
            raise Cancelled("The run was cancelled.")

    def begin(self, step: Step) -> None:
        """Report the start of a step.

        Parameters
        ----------
        step : Step
            The step.
        """
        self.check()
        self.stage, self.step = step.stage, step.name
        self.emit(self.stage, {"completed": self.done, "total": self.total}, detail_stage=self.step)

    def finish(self) -> None:
        """Report the end of a step."""
        self.done += 1
        self.emit(self.stage, {"completed": self.done, "total": self.total}, detail_stage=self.step)

    def count(self, completed: int, total: int) -> None:
        """Report work inside a step, at most about once a second, and check for cancellation.

        Parameters
        ----------
        completed : int
            The step's work done.
        total : int
            The step's work.
        """
        self.check()
        now = time.monotonic()
        if completed < total and now - self._last < 1.0:
            return
        self._last = now
        self.emit(self.stage, None, detail_stage=self.step, detail_progress={"completed": int(completed), "total": int(total)})


def print_progress(stage: str, progress: dict | None = None, *, detail_stage: str | None = None, detail_progress: dict | None = None) -> None:
    """Write one progress line for a person.

    Parameters
    ----------
    stage : str
        One of ``STAGES``.
    progress : dict, optional
        The steps done, ``completed`` of ``total``.
    detail_stage : str, optional
        The running step.
    detail_progress : dict, optional
        The running step's own count.
    """
    steps = f"[{progress['completed']}/{progress['total']}] " if progress else ""
    count = f" {detail_progress['completed']}/{detail_progress['total']}" if detail_progress else ""
    print(f"{steps}{detail_stage or stage}{count}", flush=True)


def _legacy_marks(paths: Sequence[Path]) -> list:
    """Return each input's name, size and modified time: the marks of a form-1 digest."""
    marks = []
    for path in paths:
        info = Path(path).stat()
        marks.append([Path(path).name, info.st_size, info.st_mtime_ns])
    return marks


def legacy_digest(step: Step, study: SstStudy, before: str) -> str:
    """Return a step's digest in form 1, the form of stamps written before ``STAMP_FORM`` 2.

    Form 1 marked each input by its name, size and modified time and wrote every setting as ``str`` writes it, full paths
    included, so a copy to another folder or volume changed it. The runner keeps it only to carry a form-1 stamp that is
    still current into form 2 (``restamp``, and every run on its way); it never writes one.

    Parameters
    ----------
    step : Step
        The step.
    study : SstStudy
        The study.
    before : str
        The form-1 digest of the step before, empty for the first.

    Returns
    -------
    str
        The SHA-256 hex digest.
    """
    text = json.dumps({"step": step.name, "version": step.version, "before": before, "reads": _legacy_marks(_reads(step, study)),
                       "settings": _settings(step, study)}, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Hashes:
    """The SHA-256 of each input file, kept in ``HASHES_FILE`` in the stamps folder by path, size and modified time.

    An unchanged file is read once; a moved or touched file is read again, and the digest it gives is unchanged when its content is.
    """

    def __init__(self, study: SstStudy) -> None:
        self._path = study.stamps / HASHES_FILE
        try:
            self._known = json.loads(self._path.read_text("utf-8")) if self._path.exists() else {}
        except ValueError:  # a cache cut short is only a cache
            self._known = {}
        self._changed = False

    def file(self, path: Path) -> tuple[int, str]:
        """Return a file's size and SHA-256."""
        info = path.stat()
        key = str(path.resolve())
        known = self._known.get(key)
        if known is not None and known[0] == info.st_size and known[1] == info.st_mtime_ns:
            return info.st_size, known[2]
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
        self._known[key] = [info.st_size, info.st_mtime_ns, digest.hexdigest()]
        self._changed = True
        return info.st_size, digest.hexdigest()

    def mark(self, path: Path) -> list:
        """Return an input's mark: its name, size and SHA-256; a folder's are over its files, by their names within it."""
        path = Path(path)
        if not path.is_dir():
            size, digest = self.file(path)
            return [path.name, size, digest]
        total, folder = 0, hashlib.sha256()
        for member in sorted((m for m in path.rglob("*") if m.is_file()), key=lambda m: m.relative_to(path).as_posix()):
            size, digest = self.file(member)
            total += size
            folder.update(f"{member.relative_to(path).as_posix()}\0{size}\0{digest}\n".encode())
        return [path.name, total, folder.hexdigest()]

    def save(self) -> None:
        """Write the cache when it learned a file."""
        if self._changed and self._path.parent.is_dir():
            self._path.write_text(json.dumps(self._known, sort_keys=True) + "\n", "utf-8")
            self._changed = False


def _is_path_text(text: str) -> bool:
    """Return True for text that is an absolute path, Windows or POSIX."""
    return PureWindowsPath(text).is_absolute() or (text.startswith("/") and len(text) > 1 and "\n" not in text)


def _named(value: Any) -> Any:
    """Return settings with every path, a ``Path`` or the text of an absolute path, reduced to its file name."""
    if isinstance(value, PurePath):
        return value.name
    if isinstance(value, str):
        return PureWindowsPath(value).name if _is_path_text(value) else value
    if isinstance(value, dict):
        return {key: _named(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_named(item) for item in value]
    return value


def _digest(step: Step, study: SstStudy, before: str, hashes: _Hashes) -> str:
    """Return the digest of what a step depends on, in form ``STAMP_FORM``: its inputs by name, size and content, its settings with
    every path by file name, its version and the digest before it."""
    text = json.dumps({"form": STAMP_FORM, "step": step.name, "version": step.version, "before": before,
                       "reads": [hashes.mark(path) for path in _reads(step, study)], "settings": _named(_settings(step, study))},
                      sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stamp(study: SstStudy, step: Step) -> Path:
    """Return the file that records a step's last finished digest."""
    return study.stamps / f"{step.name}.json"


def _stamp_record(study: SstStudy, step: Step) -> dict | None:
    """Return a step's stamp, ``digest``, ``form`` (absent in form 1) and ``gates``, or None."""
    path = _stamp(study, step)
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def _stamped(study: SstStudy, step: Step) -> str | None:
    """Return a step's last finished digest, or None."""
    record = _stamp_record(study, step)
    return None if record is None else record["digest"]


def _stamped_gates(study: SstStudy, step: Step) -> list[dict]:
    """Return the verdicts a step's stamp keeps, none for a stamp written before gates existed."""
    record = _stamp_record(study, step)
    return [] if record is None else list(record.get("gates", []))


def _write_stamp(study: SstStudy, step: Step, digest: str, verdicts: Sequence[dict], legacy: str | None = None) -> None:
    """Record a step's digest in form ``STAMP_FORM``, with its verdicts when it graded any, and, while the study's form-1 chain holds, the
    form-1 digest it held (``legacy``), which the steps after it still compare their form-1 stamps with."""
    record = ({"digest": digest, "form": STAMP_FORM} | ({"legacy": legacy} if legacy is not None else {})
              | ({"gates": list(verdicts)} if verdicts else {}))
    _stamp(study, step).write_text(json.dumps(record) + "\n", "utf-8")


@dataclass
class _Check:
    """A step's digests in both forms, and whether its stamp holds them; ``upgrade`` for a current form-1 stamp."""

    digest: str
    legacy: str | None
    current: bool
    upgrade: bool


def _check(study: SstStudy, step: Step, before: str, legacy_before: str | None, hashes: _Hashes) -> _Check:
    """Return a step's digests and whether its stamp is current: a form-2 stamp against the form-2 digest, a form-1 stamp against the
    form-1 digest of the form-1 chain (None once that chain is broken)."""
    digest = _digest(step, study, before, hashes)
    record = _stamp_record(study, step)
    legacy = None
    if legacy_before is not None and (record is None or record.get("form") != STAMP_FORM):
        legacy = legacy_digest(step, study, legacy_before)
    if record is None:
        return _Check(digest, legacy, False, False)
    if record.get("form") == STAMP_FORM:
        current = record["digest"] == digest
        return _Check(digest, record.get("legacy") if current else None, current, False)
    held = legacy is not None and record["digest"] == legacy
    return _Check(digest, legacy, held, held)


def _handed_on(study: SstStudy, step: Step, before: str, legacy_before: str | None, hashes: _Hashes) -> tuple[str, str | None]:
    """Return the digests a step that is not chosen hands to the next, in both forms: its stamp's, and for a current form-1 stamp
    the form-2 digest it would be upgraded to."""
    record = _stamp_record(study, step)
    if record is None:
        return before, legacy_before
    if record.get("form") == STAMP_FORM:
        return record["digest"], record.get("legacy")
    check = _check(study, step, before, legacy_before, hashes)
    return (check.digest if check.upgrade else record["digest"]), record["digest"]


def _write_gates(study: SstStudy, stopped_at: str | None, gates: Sequence[dict]) -> None:
    """Write the run's verdicts to ``GATES_FILE`` in the output folder."""
    study.out_dir.mkdir(parents=True, exist_ok=True)
    (study.out_dir / GATES_FILE).write_bytes((json.dumps({"stopped_at": stopped_at, "gates": list(gates)}, indent=1) + "\n").encode("utf-8"))


def plan(study: SstStudy, steps: Sequence[Step], only: Sequence[str] | None = None, force: bool = False) -> list[StepOutcome]:
    """Return what a run would do, changing nothing.

    Parameters
    ----------
    study : SstStudy
        The study.
    steps : sequence of Step
        The recipe's steps, in order.
    only : sequence of str, optional
        The steps to run; the others are left as they are.
    force : bool, optional
        True reruns every chosen step.

    Returns
    -------
    list of StepOutcome
        Each step's state: ``to run``, ``current``, ``skipped`` or ``not chosen``, and ``not run (<gate> gate)`` after a current step whose
        stamped gate failed.
    """
    outcomes, before, legacy, stale, stopped = [], "", "", force, None
    hashes = _Hashes(study)
    for step in steps:
        if stopped is not None:
            outcomes.append(StepOutcome(step.name, "to run" if step.after_stop else f"not run ({stopped} gate)"))
            continue
        reason = _skip(step, study)
        if reason:
            outcomes.append(StepOutcome(step.name, "skipped", reason=reason))
            continue
        if only is not None and step.name not in only:
            outcomes.append(StepOutcome(step.name, "not chosen"))
            before, legacy = _handed_on(study, step, before, legacy, hashes)
            continue
        check = _check(study, step, before, legacy, hashes)
        stale = stale or not check.current or _reruns(_stamped_gates(study, step))  # a failed or deferring gate reruns: its cause may be fixed outside the study file
        outcomes.append(StepOutcome(step.name, "to run" if stale else "current"))
        if not stale:
            stopped = _failed(_stamped_gates(study, step))
        before, legacy = check.digest, check.legacy
    return outcomes


def restamp(study: SstStudy, steps: Sequence[Step] | None = None) -> list[str]:
    """Carry each step whose form-1 stamp is still current into form ``STAMP_FORM``, running nothing.

    A form-1 digest holds its inputs' modified times and full paths, so a study copied to another folder or volume finds every step
    stale. Restamped where it stands, before the copy, its stamps hold its inputs by content and its paths by name, and the copy finds
    them current. The walk is the run's: it stops at the first step that is not current (that step and the ones after it rerun on the
    next run, as they would have), and at a current step whose stamped gate failed. A skipped step is passed over, as a run passes it.

    Parameters
    ----------
    study : SstStudy
        The study, at its files' present place.
    steps : sequence of Step, optional
        The steps. Default the study's (``stochastics.study.sst_steps.STEPS``).

    Returns
    -------
    list of str
        The steps whose stamps were rewritten, in order; a step already in form 2 is not among them.
    """
    if steps is None:
        from stochastics.study.sst_steps import STEPS as steps
    upgraded, before, legacy = [], "", ""
    hashes = _Hashes(study)
    try:
        for step in steps:
            if _skip(step, study):
                continue
            check = _check(study, step, before, legacy, hashes)
            if not check.current or _reruns(_stamped_gates(study, step)):
                break
            if check.upgrade:
                _write_stamp(study, step, check.digest, _stamped_gates(study, step), legacy=check.legacy)
                upgraded.append(step.name)
            if _failed(_stamped_gates(study, step)) is not None:
                break
            before, legacy = check.digest, check.legacy
    finally:
        hashes.save()
    return upgraded


def run_study(study: SstStudy, steps: Sequence[Step] | None = None, *, emit: Callable = print_progress, cancel: Path | None = None,
              only: Sequence[str] | None = None, force: bool = False) -> list[StepOutcome]:
    """Run the steps of a study in order.

    Parameters
    ----------
    study : SstStudy
        The study.
    steps : sequence of Step, optional
        The steps. Default the study's (``stochastics.study.sst_steps.STEPS``).
    emit : callable, optional
        Takes the arguments of the worker's ``emit``. Default one printed line each.
    cancel : pathlib.Path, optional
        A file whose existence stops the run.
    only : sequence of str, optional
        The steps to run. An unknown name is refused.
    force : bool, optional
        True reruns every chosen step.

    Returns
    -------
    list of StepOutcome
        What became of each step: ``ran``, ``current``, ``skipped``, ``not run``, or ``not run (<gate> gate)`` after a failed gate.

    Raises
    ------
    Cancelled
        If the cancel file appeared. Finished steps stay stamped, so the next run resumes.
    ValueError
        If ``only`` names an unknown step.
    TypeError
        If a step returns something other than None or a list of ``GateVerdict``.
    """
    from stochastics._timings import TimingLog

    if steps is None:
        from stochastics.study.sst_steps import STEPS as steps
    names = [s.name for s in steps]
    if only is not None and set(only) - set(names):
        raise ValueError(f"Unknown steps: {sorted(set(only) - set(names))}. The steps are {names}.")
    progress = Progress(emit, len(steps), cancel)
    outcomes: list[StepOutcome] = []
    gates: list[dict] = []
    before, legacy, stale, stopped_at, stopped_gate = "", "", force, None, None
    study.stamps.mkdir(parents=True, exist_ok=True)
    hashes = _Hashes(study)
    timings = TimingLog(study.out_dir / TIMINGS_FILE, extra_columns=("peak_rss_gb",))
    ended = "finished"

    def timed(step: Step):
        wall, started = time.time(), time.perf_counter()
        with _PeakMemory() as memory:
            result = step.run(study, progress)
        peak = memory.peak_gb
        timings.record(step.name, wall, time.time(), extra={"peak_rss_gb": "" if peak is None else f"{peak:.3f}"})
        return result, time.perf_counter() - started

    try:
        for step in steps:
            progress.begin(step)
            if stopped_at is not None:
                if step.after_stop:
                    _write_gates(study, stopped_at, gates)
                    _, seconds = timed(step)
                    outcomes.append(StepOutcome(step.name, "ran", seconds))
                else:
                    outcomes.append(StepOutcome(step.name, f"not run ({stopped_gate} gate)"))
                progress.finish()
                continue
            reason = _skip(step, study)
            if reason:
                for path in _outputs(step, study):
                    Path(path).unlink(missing_ok=True)
                _stamp(study, step).unlink(missing_ok=True)
                outcomes.append(StepOutcome(step.name, "skipped", reason=reason))
            elif only is not None and step.name not in only:
                outcomes.append(StepOutcome(step.name, "not run"))
                before, legacy = _handed_on(study, step, before, legacy, hashes)
                gates += _stamped_gates(study, step)
            else:
                check = _check(study, step, before, legacy, hashes)
                digest = check.digest
                stale = stale or not check.current or _reruns(_stamped_gates(study, step))  # a failed or deferring gate reruns: its cause may be fixed outside the study file
                if not stale and check.upgrade:
                    _write_stamp(study, step, digest, _stamped_gates(study, step), legacy=check.legacy)
                if stale:
                    _stamp(study, step).unlink(missing_ok=True)
                    if step.after_stop:
                        _write_gates(study, None, gates)
                    result, seconds = timed(step)
                    verdicts = _verdicts(step, result)
                    _write_stamp(study, step, digest, verdicts, legacy=check.legacy)
                    outcomes.append(StepOutcome(step.name, "ran", seconds))
                else:
                    verdicts = _stamped_gates(study, step)
                    outcomes.append(StepOutcome(step.name, "current"))
                gates += verdicts
                stopped_gate = _failed(verdicts)
                if stopped_gate is not None:
                    stopped_at = step.name
                before, legacy = digest, check.legacy
            progress.finish()
    except Cancelled:
        ended = "cancelled"
        raise
    except BaseException:
        ended = "failed"
        raise
    finally:
        if stopped_at is not None and ended == "finished":
            ended = f"stopped at the {stopped_gate} gate"
        hashes.save()
        _write_gates(study, stopped_at, gates)
        receipt = {"study": study.name, "ended": ended, "stopped_at": stopped_at, "gates": gates, "steps": [asdict(o) for o in outcomes]}
        (study.out_dir / "run_receipt.json").write_bytes((json.dumps(receipt, indent=1) + "\n").encode("utf-8"))
    return outcomes


def format_seconds(seconds: float) -> str:
    """Return a duration in common units, as ``1 h 28 min``, ``4 min 18 s`` or ``12 s``.

    Parameters
    ----------
    seconds : float
        The duration, seconds.

    Returns
    -------
    str
        The duration as text.
    """
    whole = round(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, rest = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min"
    if minutes:
        return f"{minutes} min {rest} s"
    return f"{rest} s"


def load_study(path: str | Path) -> SstStudy:
    """Read a study file, with its report thresholds read and checked.

    Parameters
    ----------
    path : str or pathlib.Path
        The study file (``SstStudy.from_file``).

    Returns
    -------
    SstStudy
        The study; its ``checks`` is a ``report.nonparametric_sst_rules.CheckSettings`` or None.

    Raises
    ------
    ValueError
        If the study file or its ``checks`` block is refused.
    """
    import dataclasses

    from stochastics.study.sst_steps.report import report_checks

    study = SstStudy.from_file(path)
    return dataclasses.replace(study, checks=report_checks(study)) if isinstance(study.checks, dict) else study


def main(argv: list[str] | None = None, *, steps: Sequence[Step] | None = None, load: Callable[[Path], SstStudy] | None = None,
         description: str | None = None) -> int:
    """Run a study from the command line.

    Parameters
    ----------
    argv : list of str, optional
        The arguments. Default the process's.
    steps : sequence of Step, optional
        The steps. Default the study's steps (``sst_steps.STEPS``).
    load : callable, optional
        Reads the study file. Default ``load_study``.
    description : str, optional
        The command's description. Default this module's first line.

    Returns
    -------
    int
        0 when the run finished or the dry run listed its plan, 3 when it was cancelled.
    """
    parser = argparse.ArgumentParser(description=description or __doc__.splitlines()[0])
    parser.add_argument("study")
    parser.add_argument("--steps", nargs="+", default=None, help="the steps to run; default all")
    parser.add_argument("--dry-run", action="store_true", help="list what would run and stop")
    parser.add_argument("--force", action="store_true", help="rerun the chosen steps even if current")
    parser.add_argument("--cancel-file", default=None, help="a file whose existence stops the run")
    parser.add_argument("--restamp", action="store_true",
                        help="carry every current form-1 stamp into form 2, run nothing and stop (do this before moving a study)")
    args = parser.parse_args(argv)
    study = (load or load_study)(Path(args.study))
    if steps is None:
        from stochastics.study.sst_steps import STEPS as steps
    if args.restamp:
        upgraded = restamp(study, steps)
        print(f"restamped {len(upgraded)} steps: {' '.join(upgraded)}".rstrip())
        for outcome in plan(study, steps):
            print(f"{outcome.name:<14} {outcome.state} {outcome.reason}".rstrip())
        return 0
    if args.dry_run:
        for outcome in plan(study, steps, args.steps, args.force):
            print(f"{outcome.name:<14} {outcome.state} {outcome.reason}".rstrip())
        return 0
    try:
        outcomes = run_study(study, steps, only=args.steps, force=args.force, cancel=Path(args.cancel_file) if args.cancel_file else None)
    except Cancelled as error:
        print(error, file=sys.stderr)
        return 3
    for outcome in outcomes:
        print(f"{outcome.name:<14} {outcome.state} {format_seconds(outcome.seconds)} {outcome.reason}".rstrip())
    return 0


if __name__ == "__main__":
    # Under ``python -m`` this file runs as ``__main__``, a second copy of the module beside the one the steps import; run the
    # imported module's ``main``, so the steps' GateVerdict is the class its checks know.
    from stochastics.study.sst_run import main as _main

    raise SystemExit(_main())
