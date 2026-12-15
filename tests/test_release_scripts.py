"""The release scripts and workflows: declared floors, the history-free export, the clean-install inputs, publishing.

``scripts/release`` holds the release mechanics (``min_constraints.py``, ``squash_export.py``, ``clean_install.py``;
the grep gate ``public_tree_gate.py`` is tested in ``tests/test_public_tree.py``). They are scripts, not package
modules, so they are loaded by path. The workflow checks read the YAML as text: the triggers, the publishing
identity and the pinned actions are what a release depends on.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

RELEASE = ROOT / "scripts" / "release"
"""The release scripts."""

WORKFLOWS = ROOT / ".github" / "workflows"
"""The GitHub Actions workflows."""


def _load(name: str):
    """Import a release script by path."""
    spec = importlib.util.spec_from_file_location(f"release_{name}", RELEASE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


min_constraints = _load("min_constraints")
squash_export = _load("squash_export")
clean_install = _load("clean_install")


# --- declared floors -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("requirement", "expected"), [
    ("numpy>=1.26", ("numpy", "1.26", None)),
    ("scipy >= 1.11.2", ("scipy", "1.11.2", None)),
    ("pynumerics==2.3.0", ("pynumerics", "2.3.0", None)),
    ("xarray>=2024.1,<2025.2", ("xarray", "2024.1", None)),
    ("mkdocstrings[python]>=0.29", ("mkdocstrings", "0.29", None)),
    ("tomli>=2.0; python_version < '3.11'", ("tomli", "2.0", "python_version < '3.11'")),
    ("pkg<3,>=1.4,!=1.5", ("pkg", "1.4", None)),
])
def test_the_floor_of_a_requirement_is_its_lower_bound(requirement, expected):
    assert min_constraints.floor_of(requirement) == expected


@pytest.mark.parametrize("requirement", ["numpy", "numpy<2", "numpy~=1.26", "numpy!=1.0", "numpy==1.*",
                                         "pkg @ https://example.org/pkg.whl"])
def test_a_requirement_without_a_single_lower_bound_is_refused(requirement):
    with pytest.raises(ValueError):
        min_constraints.floor_of(requirement)


def test_constraints_merge_the_core_and_the_chosen_extras(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\nversion = "1"\ndependencies = ["numpy>=1.26", "scipy>=1.11.2"]\n'
        '[project.optional-dependencies]\n'
        'a = ["pyproj>=3.6", "Numpy>=1.27", "zarr>=2.18,<3"]\n'
        'b = ["pyproj>=3.7", "tomli>=2; python_version < \'3.11\'"]\n'
        'c = ["mkdocstrings[python]>=0.29"]\n', encoding="utf-8")
    assert min_constraints.constraints(pyproject, ["a"]) == [
        "numpy==1.27", "scipy==1.11.2", "pyproj==3.6", "zarr==2.18"]
    assert min_constraints.constraints(pyproject) == [
        "numpy==1.27", "scipy==1.11.2", "pyproj==3.7", "zarr==2.18", "tomli==2; python_version < '3.11'",
        "mkdocstrings==0.29"]
    with pytest.raises(ValueError, match="unknown extras"):
        min_constraints.constraints(pyproject, ["d"])


def test_the_committed_floors_file_is_the_declared_floors():
    committed = (ROOT / "verification" / "python" / "requirements-floors.txt").read_text(encoding="utf-8")
    assert committed.splitlines() == min_constraints.constraints(ROOT / "pyproject.toml"), (
        "regenerate: python scripts/release/min_constraints.py --output verification/python/requirements-floors.txt")


def test_every_extra_has_a_row_in_the_dependency_matrix_and_every_row_an_extra():
    extras = set(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
                 ["optional-dependencies"])
    matrix = (ROOT / "docs" / "development" / "dependency-matrix.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| `([a-z]+)` \|", matrix, flags=re.MULTILINE))
    assert rows == extras


# --- the history-free export -----------------------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=repo, check=True, capture_output=True,
                          text=True, stdin=subprocess.DEVNULL).stdout


@pytest.fixture
def identity(monkeypatch):
    """A git identity for the throwaway repositories, whatever the machine's configuration."""
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Release Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "release-test@example.org")


@pytest.fixture
def source(tmp_path, identity):
    """A repository with two commits, an ignored file, a CRLF text file and a tag ``v1.0.0``."""
    repo = tmp_path / "source"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / ".gitignore").write_text("notes.md\n", encoding="utf-8")
    (repo / "a.txt").write_text("first\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    (repo / "a.txt").write_text("second\n", encoding="utf-8")
    (repo / "dos.txt").write_bytes(b"one\r\ntwo\r\n")
    (repo / "sub").mkdir()
    (repo / "sub" / "b.bin").write_bytes(bytes(range(256)))
    (repo / "notes.md").write_text("a working record\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "second")
    _git(repo, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
    return repo


def test_the_export_holds_one_commit_with_the_tags_exact_tree(source, tmp_path):
    destination = tmp_path / "public"
    assert squash_export.export(source, "v1.0.0", destination) == []
    assert _git(destination, "rev-list", "--count", "HEAD").strip() == "1"
    assert _git(destination, "log", "-1", "--format=%s").strip() == "Stochastics 1.0.0"
    assert _git(destination, "cat-file", "-t", "v1.0.0").strip() == "tag"
    assert squash_export.tree_listing(destination, "HEAD") == squash_export.tree_listing(source, "v1.0.0")
    assert not (destination / "notes.md").exists()
    assert (destination / "dos.txt").read_bytes() == b"one\r\ntwo\r\n"


def test_the_export_refuses_a_destination_that_is_not_empty(source, tmp_path):
    destination = tmp_path / "public"
    destination.mkdir()
    (destination / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        squash_export.export(source, "v1.0.0", destination)
    assert squash_export.main(["v1.0.0", str(destination), "--repo", str(source)]) == 1


def test_the_export_leaves_the_service_packages_out(source, tmp_path):
    _git(source, "checkout", "-q", "v1.0.0")
    (source / "packages" / "service").mkdir(parents=True)
    (source / "packages" / "service" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (source / "packagesx.txt").write_text("a file whose name only starts like the folder\n", encoding="utf-8")
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "services")
    _git(source, "tag", "-a", "v1.1.0", "-m", "v1.1.0")
    destination = tmp_path / "public"
    assert squash_export.export(source, "v1.1.0", destination) == []
    listing = squash_export.tree_listing(destination, "HEAD")
    assert not (destination / "packages").exists() and not any(" packages/" in line for line in listing)
    assert any(line.endswith(" packagesx.txt") for line in listing)
    assert listing == squash_export.public_listing(squash_export.tree_listing(source, "v1.1.0"))


def test_the_export_fails_when_the_gate_finds_a_hit_in_the_exported_tree(source, tmp_path, capsys):
    _git(source, "checkout", "-q", "v1.0.0")
    (source / "notes.txt").write_text("tracked in " + "HYDRO" + "-1234\n", encoding="utf-8")
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "notes")
    _git(source, "tag", "-a", "v1.2.0", "-m", "v1.2.0")
    assert squash_export.main(["v1.2.0", str(tmp_path / "public"), "--repo", str(source)]) == 1
    assert "issue identifier" in capsys.readouterr().err
    assert squash_export.main(["v1.0.0", str(tmp_path / "clean"), "--repo", str(source)]) == 0


def test_this_checkout_exports_without_the_service_packages():
    # The Linux image indexes what it copied without a commit, so there the index's tree stands in for HEAD.
    head = subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    revision = "HEAD" if head.returncode == 0 else subprocess.run(
        ["git", "write-tree"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    listing = squash_export.public_listing(squash_export.tree_listing(ROOT, revision))
    assert listing and not any(line.split(" ", 2)[2].startswith("packages/") for line in listing)


def test_a_differing_blob_is_reported():
    old = ["100644 aaaa a.txt", "100644 bbbb b.txt"]
    new = ["100644 aaaa a.txt", "100644 cccc b.txt"]
    assert squash_export.differences(old, new) == ["- 100644 bbbb b.txt", "+ 100644 cccc b.txt"]
    assert squash_export.differences(old, list(reversed(old))) == []


def test_an_unknown_tag_fails(source, tmp_path):
    with pytest.raises(RuntimeError):
        squash_export.export(source, "v9.9.9", tmp_path / "public")


# --- clean installs --------------------------------------------------------------------------------------------------

def test_the_clean_install_takes_one_wheel_and_one_sdist(tmp_path):
    (tmp_path / "hydrostochastics-1.0-py3-none-any.whl").write_bytes(b"")
    (tmp_path / "hydrostochastics-1.0.tar.gz").write_bytes(b"")
    found = clean_install.artifacts(tmp_path)
    assert {kind: path.name for kind, path in found.items()} == {
        "wheel": "hydrostochastics-1.0-py3-none-any.whl", "sdist": "hydrostochastics-1.0.tar.gz"}
    (tmp_path / "hydrostochastics-0.9-py3-none-any.whl").write_bytes(b"")
    with pytest.raises(ValueError, match="exactly one wheel"):
        clean_install.artifacts(tmp_path)


def test_the_clean_install_paths_exist():
    for path in (clean_install.CHECK, clean_install.VERSION, clean_install.DOCKERFILE):
        assert path.is_file(), path


# --- workflows -------------------------------------------------------------------------------------------------------

def _triggers(text: str) -> set[str]:
    """Return the event names under a workflow's top-level ``on:`` key."""
    block = re.search(r"^on:\s*\n((?:[ \t]+.*\n|\s*\n)+)", text, flags=re.MULTILINE)
    assert block is not None, "the workflow has no block-style on: key"
    return set(re.findall(r"^  ([a-z_]+):", block.group(1), flags=re.MULTILINE))


def _jobs(text: str) -> dict[str, str]:
    """Return each job's text by name."""
    body = text[text.index("\njobs:\n") + len("\njobs:\n"):]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\s*\n", body, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2]))


@pytest.mark.parametrize("name", sorted(p.name for p in WORKFLOWS.glob("*.yml") if p.name != "ci.yml"))
def test_the_release_workflows_run_on_a_release_or_a_dispatch_only(name):
    triggers = _triggers((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert triggers and triggers <= {"workflow_dispatch", "release"}, f"{name}: {sorted(triggers)}"


def test_ci_runs_on_pull_requests_into_main_and_manual_dispatch():
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert _triggers(text) == {"pull_request", "workflow_dispatch"}
    assert re.search(r"^  pull_request:\s*\n    branches: \[main\]\n", text, flags=re.MULTILINE)
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in text
    assert re.search(r"^permissions:\s*\n  contents: read\n", text, flags=re.MULTILINE)
    assert "secrets." not in text


def test_the_ci_passed_job_needs_every_required_job():
    jobs = _jobs((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    passed = jobs["passed"]
    assert "name: ci passed" in passed and "if: always()" in passed
    needs = re.search(r"needs: \[([^\]]+)\]", passed)
    assert needs is not None
    assert set(needs.group(1).replace(" ", "").split(",")) == set(jobs) - {"passed", "benchmarks"}
    assert '[ "$result" = success ] || exit 1' in passed


def test_the_publish_workflow_uploads_through_trusted_publishing_only():
    text = (WORKFLOWS / "publish.yml").read_text(encoding="utf-8")
    assert _triggers(text) == {"release", "workflow_dispatch"}
    assert re.search(r"release:\s*\n\s+types: \[published\]", text)
    jobs = _jobs(text)
    assert set(jobs) == {"build", "publish"}
    assert "id-token: write" in jobs["publish"] and "id-token" not in jobs["build"]
    assert re.search(r"environment:\s*\n\s+name: pypi\b", jobs["publish"])
    assert "if: github.event_name == 'release'" in jobs["publish"]
    assert "pypa/gh-action-pypi-publish@" in jobs["publish"]
    assert not re.search(r"(?i)password:|api[_-]?token|secrets\.", text)
    assert 'if [ "$TAG" != "v$version" ]' in jobs["build"] and "twine check --strict" in jobs["build"]


def test_the_docs_workflow_deploys_the_strict_build_to_pages():
    text = (WORKFLOWS / "docs.yml").read_text(encoding="utf-8")
    jobs = _jobs(text)
    assert "mkdocs build --strict" in jobs["build"] and "upload-pages-artifact@" in jobs["build"]
    assert "pages: write" in jobs["deploy"] and "id-token: write" in jobs["deploy"]
    assert re.search(r"environment:\s*\n\s+name: github-pages\b", jobs["deploy"])
    assert "deploy-pages@" in jobs["deploy"]


@pytest.mark.parametrize("name", ["publish.yml", "docs.yml", "ci.yml"])
def test_every_workflow_pins_every_action_to_a_commit(name):
    uses = re.findall(r"uses: (\S+)", (WORKFLOWS / name).read_text(encoding="utf-8"))
    assert uses
    for action in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", action), f"{name}: {action} is not pinned to a commit"


def test_the_ci_install_matrix_covers_both_platforms_every_python_and_both_artifacts():
    jobs = _jobs((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    install = jobs["install"]
    assert "os: [ubuntu-24.04, windows-2025]" in install
    assert 'python: ["3.11", "3.12", "3.13", "3.14"]' in install
    assert "artifact: [wheel, sdist]" in install
    assert "check_installed_package.py" in install
    assert "min_constraints.py" in jobs["minimums"] and "public_tree_gate.py" in jobs["public-text"]


def test_the_ci_suites_run_in_parallel_workers():
    jobs = _jobs((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    for name in ("test", "minimums"):
        assert "-n auto" in jobs[name], name


def test_a_floor_above_an_exact_pin_is_refused(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "x"\nversion = "1"\ndependencies = ["duckdb==1.4.4"]\n'
                         '[project.optional-dependencies]\na = ["duckdb>=1.5"]\nb = ["duckdb>=1.0"]\n', encoding="utf-8")
    assert min_constraints.constraints(pyproject, ["b"]) == ["duckdb==1.4.4"]
    with pytest.raises(ValueError, match="above the exact pin"):
        min_constraints.constraints(pyproject, ["a"])
