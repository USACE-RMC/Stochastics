# Stochastics development requirements

Follow the common [contribution policy](https://github.com/USACE-RMC/Stochastics/blob/main/CONTRIBUTING.md). These project-specific requirements remain in force.

1. **Set up a development environment** with the .NET 10 runtime (which runs RMC.Numerics; see the README),
   `pynumerics` and the extras the test suite uses:

   Follow the [dependency matrix](dependency-matrix.md) and
   [README installation instructions](https://github.com/USACE-RMC/Stochastics/blob/main/README.md#installation).
   The pinned `pynumerics` installs from PyPI with the package. On Linux use `.venv/bin/python`; on Windows use
   `.venv\Scripts\python.exe` after creating the environment.

   ```sh
   python -m venv .venv
   .venv/bin/python -m pip install -e ".[gridded,catalogs,domain,frequency,geo,netcdf,plots,test,docs]"
   ```

2. **Follow the coding standards**:
   - Survey `pynumerics` and RMC.Numerics behind it before writing any numerical helper; a missing
     primitive is added to RMC.Numerics (or a missing wrapper to `pynumerics`), never reproduced in Python.
   - NumPy-style docstrings on every public function, class, and method; a new public module is listed in `PUBLIC_MODULES` in `tests/test_docstrings.py` and declares an explicit `__all__`.
   - Validate inputs at function entry and raise `ValueError` or `TypeError` naming the offending argument.
   - Use `pathlib` for file paths and forward slashes in data contracts; never depend on the locale.
   - Keep kernels bitwise reproducible: gathers and sequential reductions in the documented order (see `docs/determinism.md`), stable sorts, and no BLAS matrix products in result paths.
   - Keep published data contracts (`docs/contracts.md`) byte-compatible; a format change needs a new contract version.
   - New sampling methods belong here: every new sampling design, within-bin rule, sampling option and random
     stream lands in this package and reaches a model as a recipe. A method is verified against closed forms,
     independent benchmarks or plain Monte Carlo with a known truth.
3. **Include tests** in `tests/`, mirroring the package layout (`tests/<package>/test_<module>.py`). Numerical changes should be validated against known results (analytical solutions, independent implementations, published tables). Pinned identities are never re-recorded to make a test pass: re-record one only for an intended change, and say why in the commit.
4. **Ensure every gate passes** on your platform, in the test environment of [Testing](testing.md) (every extra),
   where a run skips only the opt-ins and platform-only tests that page lists:

   ```
   pytest -q                     # the test suite, including the documentation gates
   ruff check src tests          # lint
   mkdocs build --strict         # documentation site
   ```

   The Linux gate runs the suite in a container:

   ```
   docker build -t stochastics -f docker/Dockerfile .
   docker run --rm stochastics
   ```

   Continuous integration runs the configured Linux and Windows gates on every pull request into `main` and on
   manual dispatch. A pull request merges when its `ci passed` check is green; run the whole suite locally on
   Windows and in the Docker image, with ruff and the strict documentation build, before opening it.

Short commit identifiers cited in tests, fixture notes and benchmark receipts (for example "at commit `75bf848`")
name the development history before the first public release. That history is not published; the citation records
where a fixture or a pinned value came from, and the committed files are the evidence.

## API Stability

What counts as the public API, how versions are numbered and how a public name is deprecated are stated in
[Stability, versioning and deprecation](stability.md). A change that removes or alters a public name,
or that moves computed values, needs a changelog entry ([CHANGELOG.md](https://github.com/USACE-RMC/Stochastics/blob/main/CHANGELOG.md)).

Record the source commit, dependency versions, commands, counts, skips and failures for Windows and Linux separately. A skipped CI job is not execution evidence.
