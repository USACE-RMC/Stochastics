# Releasing

This page describes how a release of `hydrostochastics` is checked, built and published. The scripts live in
`scripts/release/` and the workflows in `.github/workflows/`; each script's module docstring gives its full usage.

## Before the tag

A release candidate passes the whole local gate, recorded with its counts and exit codes:

- `pytest -q` on Windows, and in the Linux image (`docker build ... -f docker/Dockerfile .`, then `docker run`);
- `ruff check src tests benchmarks`;
- `mkdocs build --strict`.

Then the release checks:

- **Clean installs.** `python -m build --outdir dist .` builds the wheel and the source distribution, and
  `scripts/release/clean_install.py` installs each artifact into a fresh virtual environment outside the checkout,
  on every supported CPython (`--python` for local interpreters, `--docker` for the Linux image of
  `docker/clean-install.Dockerfile`). In each environment `scripts/check_installed_package.py` imports the package,
  checks its version, package data and console command, and makes a first call into RMC.Numerics on the .NET 10
  runtime.
- **Declared minimums.** `scripts/release/min_constraints.py` writes a pip constraints file that pins every lower
  bound `pyproject.toml` declares (`verification/python/requirements-floors.txt`; a test fails if the two drift).
  The suite runs at those floors in the Linux image built with
  `--build-arg CONSTRAINTS=verification/python/requirements-floors.txt`.
- **The public-tree gate.** `scripts/release/public_tree_gate.py` reads every tracked file (or every file of an
  exported tree) and refuses working records, local paths, internal vocabulary and profiler output. Each accepted
  hit is listed, with its reason, in `scripts/release/public_tree_allow.txt`; `tests/test_public_tree.py` runs the
  gate and fails on an allowance that no longer covers a hit.
- **Version metadata.** The version in `src/stochastics/_version.py`, `CITATION.cff` and `codemeta.json` agree, and
  `CHANGELOG.md` opens with the release's section (`tests/test_release_metadata.py`).

The `ci` workflow runs the same checks on GitHub-hosted Linux and Windows runners (the suite on CPython 3.11 to
3.14, the lint, the documentation build, the Docker run, the clean installs, the minimums and the grep gate), the suites in
parallel workers (`-n auto`). It runs on every pull request into `main` and on manual dispatch; its `ci passed` job
succeeds only when every required job did, and is the check branch protection of `main` requires.

## The public tree

`scripts/release/squash_export.py <tag> <destination>` exports the tag's tree as a new repository with one commit
and no history, tags it, and checks that every path's mode and blob equal the tag's. It never pushes: the
maintainer inspects the export, runs the public-tree gate on it, and pushes it.

## Publishing

- **PyPI.** Publishing a GitHub release runs the `publish` workflow: it checks that the release tag is
  `v<version>`, builds both artifacts, runs `twine check --strict`, and uploads them through PyPI trusted
  publishing from the `pypi` environment. No token is stored. A manual dispatch builds and checks only.
- **Documentation.** The same release runs the `docs` workflow: the strict MkDocs build, deployed to GitHub Pages.

Every action in the two workflows is pinned to a commit SHA, and they run only on a published release or a manual
dispatch (`tests/test_release_scripts.py`).

See also [Stability and deprecation](stability.md) for what a version number promises.
