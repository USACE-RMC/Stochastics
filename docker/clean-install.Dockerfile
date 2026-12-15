# The Linux clean install: one CPython, the .NET 10 runtime, and a built wheel and source distribution.
# scripts/release/clean_install.py builds it from a context that holds only dist/ and the check script, then
# runs the container once per artifact (ARTIFACT=wheel or sdist); the artifact installs into a fresh virtual
# environment and scripts/check_installed_package.py checks it there, away from any checkout.
ARG PYTHON=3.12
FROM python:${PYTHON}-slim

ARG DOTNET_RUNTIME_VERSION=10.0.11
ENV DOTNET_ROOT=/usr/share/dotnet \
    DOTNET_NOLOGO=1 \
    DOTNET_CLI_TELEMETRY_OPTOUT=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
      "$(apt-cache search --names-only '^libicu[0-9]+$' | cut -d ' ' -f 1 | head -n 1)" \
 && curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh \
 && bash /tmp/dotnet-install.sh --runtime dotnet --version "$DOTNET_RUNTIME_VERSION" --install-dir "$DOTNET_ROOT" \
 && ln -s "$DOTNET_ROOT/dotnet" /usr/local/bin/dotnet \
 && rm /tmp/dotnet-install.sh \
 && apt-get purge -y curl && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /check
COPY . ./

ENV ARTIFACT=wheel
CMD ["sh", "-c", "set -e; case \"$ARTIFACT\" in wheel) a=$(ls dist/*.whl);; sdist) a=$(ls dist/*.tar.gz);; *) echo \"ARTIFACT must be wheel or sdist\"; exit 2;; esac; python -m venv /tmp/clean; /tmp/clean/bin/python -m pip install --quiet --upgrade pip; /tmp/clean/bin/python -m pip install --quiet \"$a\"; cd /tmp && /tmp/clean/bin/python /check/check_installed_package.py --version-file /check/_version.py"]
