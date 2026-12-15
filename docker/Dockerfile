# The Linux gate: install the package with its data-plane extras, then run the test suite.
# RMC.Numerics needs the .NET 10 runtime (the runtime only, no SDK); pynumerics installs from PyPI as a
# package dependency:
#   docker build -t stochastics -f docker/Dockerfile .
FROM python:3.11-slim

# The .NET runtime RMC.Numerics runs on (10.0.11); the install script verifies the download's hash.
ARG DOTNET_RUNTIME_VERSION=10.0.11
ENV DOTNET_ROOT=/usr/share/dotnet \
    DOTNET_NOLOGO=1 \
    DOTNET_CLI_TELEMETRY_OPTOUT=1

# git lets tests/test_public_labels.py list the files it scans, as it does in a checkout; curl fetches the
# .NET install script; libicu (the version the base image's Debian release carries) is the runtime's
# globalization library; libexpat1 is the XML parser the GDAL in the rasterio wheels links (the domain extra).
RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates libexpat1 \
      "$(apt-cache search --names-only '^libicu[0-9]+$' | cut -d ' ' -f 1 | head -n 1)" \
 && curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh \
 && bash /tmp/dotnet-install.sh --runtime dotnet --version "$DOTNET_RUNTIME_VERSION" --install-dir "$DOTNET_ROOT" \
 && ln -s "$DOTNET_ROOT/dotnet" /usr/local/bin/dotnet \
 && rm /tmp/dotnet-install.sh \
 && apt-get purge -y curl && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY pyproject.toml README.md CHANGELOG.md LICENSE CONTRIBUTING.md CODE_OF_CONDUCT.md CITATION.cff codemeta.json mkdocs.yml .gitattributes ./
COPY src ./src
COPY tests ./tests
# tests/gridded/test_verify_source_cache.py loads the audit script by path
COPY scripts ./scripts
# The text the public-label gate scans beside the code, and the examples the workflow-example, product-pin and
# staged-geometry tests run or read, so those tests run on Linux too.
COPY docs ./docs
COPY examples ./examples
COPY benchmarks ./benchmarks
COPY docker ./docker
COPY verification ./verification
COPY .github ./.github
# The service packages the maintainers keep beside the library (packages/README.md), when the tree holds them;
# packages/tests checks them against the library. A tree without them builds the same image without them.
RUN --mount=type=bind,target=/context if [ -d /context/packages ]; then cp -r /context/packages ./packages; fi

# The image has no repository metadata, so the copied tree becomes one before anything is
# generated in it; git ls-files then lists exactly what was copied.
RUN git init -q && git add -A

# CONSTRAINTS, when given, is a pip constraints file in the tree: the declared minimums run is
#   docker build --build-arg CONSTRAINTS=verification/python/requirements-floors.txt -t stochastics-floors -f docker/Dockerfile .
ARG CONSTRAINTS=""
RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir ${CONSTRAINTS:+-c "$CONSTRAINTS"} \
      -e ".[gridded,catalogs,domain,frequency,geo,netcdf,plots,test]"

# The service packages, when present (packages/README.md): rmc-model-jobs with its dependencies, then
# stochastics-model-api without its own (its pin names the library's previous release; the library above is this
# tree). opentelemetry-api stays below 1.46, whose logger signature the current FastAPI does not call correctly.
RUN if [ -d packages ]; then \
      python -m pip install --no-cache-dir -e "packages/model-jobs[test]" "opentelemetry-api<1.46" \
      && python -m pip install --no-cache-dir --no-deps -e packages/stochastics-model-api; \
    fi

CMD ["sh", "-c", "stochastics --version && pytest -q -rs"]
