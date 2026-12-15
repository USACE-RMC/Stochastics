# The storm-cloud-plugin d754419 run environment for benchmark T9, derived from the local stormhub reference
# image (tests/exports/fixtures/stac/reference.Dockerfile: stormhub 6819c65 with storm-cloud's pinned
# dependencies). It adds only the packages storm-cloud's requirements name that the reference image lacks:
# the cloud-compute SDK wheel storm-cloud pins (its hash checked; installed without its dependency tiledb,
# which the plugin's code path never imports), boto3 at the version matching the image's botocore 1.41.5
# (storm-cloud pins 1.35.86, which needs a botocore that conflicts with the image's aiobotocore 2.26.0), and
# dataclasses-json 0.5.14 (storm-cloud's pin). No storm-cloud code is copied in: the run mounts its src/.
FROM stormhub-stac-reference
RUN python -m pip install --no-cache-dir --no-deps \
      "cc_py_sdk @ https://github.com/USACE-Cloud-Compute/cc-py-sdk/releases/download/v1.1.0/cc_py_sdk-1.1.0-py3-none-any.whl#sha256=cea82a3b3b3e572d4fbaf884f073a3152f56654496c737eef599dcbdbf0da6b1" \
 && python -m pip install --no-cache-dir boto3==1.41.5 dataclasses-json==0.5.14 \
 && python -m pip freeze > /opt/t9-freeze.txt
WORKDIR /work
