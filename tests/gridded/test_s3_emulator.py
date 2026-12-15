"""Credentialed mirror reads against a local object-storage emulator (moto's server) in Docker.

Opt in with ``STOCHASTICS_S3_EMULATOR=1`` on a machine where ``docker`` runs Linux containers
and the image ``motoserver/moto:5.0.28`` (or ``STOCHASTICS_S3_EMULATOR_IMAGE``) is available.
When the tests run in a container using the host's Docker socket, set ``STOCHASTICS_S3_EMULATOR_HOST``
to the reachable host name, for example ``host.docker.internal``. The run's TLS certificate includes
that name; verification stays enabled. The default is the local loopback address.
The emulator serves TLS with a certificate made for the run and checks request signatures
against the user and the assumed role it creates, so the tests exercise real signed reads.

The emulator recomputes a signature from the decoded query string, so it refuses every
correctly signed listing whose prefix holds a slash (its own client library's listings
included). The listing test therefore reads with signature checks paused, and
``test_signatures_agree_with_the_emulators_signer`` shows that the source signs such a
listing exactly as that client library does.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import importlib.util
import json
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
import traceback
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from stochastics.gridded.aorc import chunk_keys, parse_consolidated_metadata
from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.gridded.fetch import HttpObjectSource, StoreFetcher
from stochastics.gridded.s3 import S3Credentials, S3ObjectSource, S3RequestError, _signed_headers

IMAGE = os.environ.get("STOCHASTICS_S3_EMULATOR_IMAGE", "motoserver/moto:5.0.28")
EMULATOR_HOST = os.environ.get("STOCHASTICS_S3_EMULATOR_HOST", "127.0.0.1")
BUCKET = "aorc-mirror"
PREFIX = "mirror/aorc"

pytestmark = pytest.mark.skipif(
    os.environ.get("STOCHASTICS_S3_EMULATOR") != "1" or shutil.which("docker") is None,
    reason="set STOCHASTICS_S3_EMULATOR=1 with Docker and the moto server image to run the emulator tests")

_CERTIFICATE_SCRIPT = """
import datetime, ipaddress, os
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
key = ec.generate_private_key(ec.SECP256R1())
name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
now = datetime.datetime.now(datetime.timezone.utc)
names = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
host = os.environ.get("EMULATOR_HOST", "127.0.0.1")
try:
    names.append(x509.IPAddress(ipaddress.ip_address(host)))
except ValueError:
    names.append(x509.DNSName(host))
certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
               .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
               .not_valid_after(now + datetime.timedelta(days=1))
               .add_extension(x509.SubjectAlternativeName(names), False)
               .add_extension(x509.BasicConstraints(ca=True, path_length=None), True).sign(key, hashes.SHA256()))
open("/tmp/cert.pem", "wb").write(certificate.public_bytes(serialization.Encoding.PEM))
open("/tmp/key.pem", "wb").write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                   serialization.NoEncryption()))
"""

_SETUP_SCRIPT = """
import base64, json, boto3
from botocore.config import Config
objects = json.loads(base64.b64decode("%s"))
common = dict(endpoint_url="https://localhost:5000", region_name="us-east-1", verify="/tmp/cert.pem",
              aws_access_key_id="setup", aws_secret_access_key="setup")
everything = json.dumps({"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}]})
iam = boto3.client("iam", **common)
iam.create_user(UserName="mirror-reader")
key = iam.create_access_key(UserName="mirror-reader")["AccessKey"]
iam.put_user_policy(UserName="mirror-reader", PolicyName="read", PolicyDocument=everything)
trust = json.dumps({"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"AWS": "*"},
                                                            "Action": "sts:AssumeRole"}]})
role = iam.create_role(RoleName="mirror-role", AssumeRolePolicyDocument=trust)["Role"]
iam.put_role_policy(RoleName="mirror-role", PolicyName="read", PolicyDocument=everything)
user = dict(common, aws_access_key_id=key["AccessKeyId"], aws_secret_access_key=key["SecretAccessKey"])
temporary = boto3.client("sts", **user).assume_role(RoleArn=role["Arn"], RoleSessionName="mirror-session")
temporary = temporary["Credentials"]
client = boto3.client("s3", config=Config(s3={"addressing_style": "path"}), **common)
client.create_bucket(Bucket="%s")
for name, data in objects.items():
    client.put_object(Bucket="%s", Key=name, Body=base64.b64decode(data))
print(json.dumps({"key": key["AccessKeyId"], "secret": key["SecretAccessKey"],
                  "temporary_key": temporary["AccessKeyId"], "temporary_secret": temporary["SecretAccessKey"],
                  "token": temporary["SessionToken"]}))
"""

_BOTOCORE_SIGNER = """
import datetime, json, sys
from unittest import mock
from botocore.auth import S3SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
case = json.loads(sys.stdin.read())
request = AWSRequest(method="GET", url=case["url"], headers={"X-Amz-Content-SHA256": case["payload"]})
stamp = datetime.datetime(2024, 3, 1, 12, 30, 5)
with mock.patch("botocore.auth.datetime") as clock:
    clock.datetime.utcnow.return_value = stamp
    clock.datetime.now.return_value = stamp
    S3SigV4Auth(Credentials(case["key"], case["secret"], case["token"] or None), "s3", "us-east-1").add_auth(request)
print(request.headers["Authorization"])
"""


def _docker(*arguments: str, stdin: str | None = None, timeout: float = 120.0) -> str:
    """Run one docker command and return its standard output."""
    completed = subprocess.run(["docker", *arguments], input=stdin, capture_output=True, text=True, timeout=timeout,
                               check=False)
    if completed.returncode:
        raise RuntimeError(f"docker {arguments[0]} failed: {completed.stderr.strip()[-2000:]}")
    return completed.stdout


@dataclass
class Emulator:
    """A running emulator: its endpoint, TLS context, container, credentials, and stored objects."""

    endpoint: str
    context: ssl.SSLContext
    container: str
    credentials: dict[str, str]
    objects: dict[str, bytes]
    chunk_keys: list[str]

    def secrets(self) -> list[str]:
        """Return every credential value the tests must never see in text."""
        return list(self.credentials.values())

    def set_signature_checks(self, enabled: bool) -> None:
        """Turn the emulator's signature and policy checks on or off."""
        host, port = urllib.parse.urlsplit(self.endpoint).netloc.split(":")
        connection = http.client.HTTPSConnection(host, int(port), context=self.context, timeout=30)
        try:
            connection.request("POST", "/moto-api/reset-auth", body=b"0" if enabled else b"inf")
            response = connection.getresponse()
            response.read()
            assert response.status == 200
        finally:
            connection.close()


def _synthetic_objects() -> tuple[dict[str, bytes], list[str]]:
    """Return the small synthetic store's objects (two chunks absent) and its chunk keys."""
    # Load this directory's conftest by path: the bare name "conftest" may already be another directory's.
    spec = importlib.util.spec_from_file_location("archive_test_stores", Path(__file__).with_name("conftest.py"))
    assert spec is not None and spec.loader is not None
    stores = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stores)
    metadata = stores.store_metadata_objects(**stores.SMALL_STORE_SHAPE)
    parsed = parse_consolidated_metadata(metadata[".zmetadata"])
    objects = dict(metadata)
    for name in ("time", "latitude", "longitude"):
        spec = parsed.array(name)
        for key in chunk_keys(spec, [(0, spec.shape[0])]):
            objects[key] = f"coordinate {key}".encode("ascii")
    spec = parsed.array("APCP_surface")
    keys = chunk_keys(spec, [(0, size) for size in spec.shape])
    for key in keys:
        if key not in ("APCP_surface/0.0.2", "APCP_surface/2.1.1"):
            indices = [int(part) for part in key.split("/")[1].split(".")]
            objects[key] = (key.encode("ascii") * 40)[: 100 + 7 * sum(indices)]
    return objects, keys


@pytest.fixture(scope="module")
def emulator(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Emulator]:
    """Start the emulator with TLS, create a reader, a role, a bucket and a store, then turn signature checks on."""
    encoded = base64.b64encode(_CERTIFICATE_SCRIPT.encode()).decode()
    container = _docker("run", "-d", "--rm", "-p", "127.0.0.1::5000", "-e", f"CERTIFICATE_SCRIPT={encoded}",
                        "-e", f"EMULATOR_HOST={EMULATOR_HOST}",
                        "--entrypoint", "sh", IMAGE, "-c",
                        'echo "$CERTIFICATE_SCRIPT" | base64 -d > /tmp/certificate.py && python /tmp/certificate.py '
                        "&& exec moto_server -H 0.0.0.0 -p 5000 -c /tmp/cert.pem -k /tmp/key.pem").strip()
    try:
        port = _docker("port", container, "5000").splitlines()[0].rsplit(":", 1)[1]
        deadline = time.monotonic() + 60
        certificate = ""
        while time.monotonic() < deadline:
            try:
                certificate = _docker("exec", container, "cat", "/tmp/cert.pem")
                with socket.create_connection((EMULATOR_HOST, int(port)), timeout=2):
                    pass
                context = ssl.create_default_context(cadata=certificate)
                connection = http.client.HTTPSConnection(EMULATOR_HOST, int(port), context=context, timeout=5)
                connection.request("GET", "/moto-api/data.json")
                connection.getresponse().read()
                connection.close()
                break
            except (OSError, RuntimeError, http.client.HTTPException):
                time.sleep(0.5)
        else:
            raise RuntimeError("The emulator did not start within 60 seconds.")
        objects, keys = _synthetic_objects()
        payload = base64.b64encode(json.dumps(
            {f"{PREFIX}/1980.zarr/{key}": base64.b64encode(data).decode() for key, data in objects.items()}
        ).encode()).decode()
        output = _docker("exec", "-i", container, "python", "-", stdin=_SETUP_SCRIPT % (payload, BUCKET, BUCKET))
        credentials = json.loads(output.strip().splitlines()[-1])
        state = Emulator(f"https://{EMULATOR_HOST}:{port}", ssl.create_default_context(cadata=certificate), container,
                         credentials, objects, keys)
        state.set_signature_checks(True)
        yield state
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False, timeout=60)


def _source(emulator: Emulator, credentials: S3Credentials | None = None, **settings: Any) -> S3ObjectSource:
    """Return a source for the emulator's bucket and prefix."""
    settings.setdefault("backoff_seconds", 0.0)
    credentials = credentials or S3Credentials(emulator.credentials["key"], emulator.credentials["secret"])
    return S3ObjectSource(BUCKET, credentials, prefix=PREFIX, endpoint_url=emulator.endpoint,
                          ssl_context=emulator.context, **settings)


def _temporary(emulator: Emulator) -> S3Credentials:
    """Return the assumed role's temporary credentials."""
    values = emulator.credentials
    return S3Credentials(values["temporary_key"], values["temporary_secret"], values["token"])


def _assert_no_secret(emulator: Emulator, *texts: str) -> None:
    """Fail when any text holds a credential."""
    for text in texts:
        for secret in emulator.secrets():
            assert secret not in text


def test_signed_get_reads_objects_under_a_prefix(emulator: Emulator) -> None:
    """A user's long-term credentials read verbatim bytes over TLS; a missing chunk is absent."""
    source = _source(emulator)
    result = source.get(1980, "APCP_surface/1.1.1")
    expected = emulator.objects["APCP_surface/1.1.1"]
    assert result.data == expected
    assert result.etag == '"' + hashlib.md5(expected).hexdigest() + '"'
    assert len(result.last_modified) == 20 and result.last_modified.endswith("Z")
    assert source.get(1980, "APCP_surface/0.0.2").data is None


def test_session_token_credentials_read(emulator: Emulator) -> None:
    """An assumed role's temporary credentials, session token included, read the same bytes."""
    assert _source(emulator, _temporary(emulator)).get(1980, ".zmetadata").data == emulator.objects[".zmetadata"]


@pytest.mark.parametrize(("case", "status", "code", "phrase"), [
    ("wrong secret", 403, "SignatureDoesNotMatch", "check the secret access key"),
    ("unknown key", 403, "InvalidAccessKeyId", "does not know the access key id"),
    ("wrong token", 400, "InvalidToken", "session token"),
])
def test_bad_credentials_are_clear_errors_without_credentials(emulator: Emulator, case: str, status: int, code: str,
                                                              phrase: str) -> None:
    """Each credential fault raises at once with a plain explanation and no credential anywhere."""
    values = emulator.credentials
    credentials = {
        "wrong secret": S3Credentials(values["key"], "wrong-secret-value"),
        "unknown key": S3Credentials("AKIAUNKNOWNKEY000000", values["secret"]),
        "wrong token": S3Credentials(values["temporary_key"], values["temporary_secret"], "not-the-token"),
    }[case]
    with pytest.raises(S3RequestError) as caught:
        _source(emulator, credentials, retries=3).get(1980, ".zmetadata")
    error = caught.value
    assert (error.code, error.error_code) == (status, code)
    assert phrase in str(error)
    _assert_no_secret(emulator, str(error), repr(error), "".join(traceback.format_exception(error)),
                      str(error.headers))
    for value in (credentials.access_key_id, credentials.secret_access_key, credentials.session_token):
        if value:
            assert value not in str(error) and value not in "".join(traceback.format_exception(error))


def test_signatures_agree_with_the_emulators_signer(emulator: Emulator) -> None:
    """For a listing with slashes, a continuation token and a session token, the source signs as botocore does."""
    from datetime import datetime, timezone

    source = _source(emulator, _temporary(emulator))
    url = source._listing_location({"list-type": "2", "prefix": f"{PREFIX}/1980.zarr/APCP_surface/1.",
                                    "continuation-token": "1/abc+def=="})
    temporary = _temporary(emulator)
    ours = _signed_headers("GET", url, temporary.access_key_id, temporary.secret_access_key, temporary.session_token,
                           "us-east-1", datetime(2024, 3, 1, 12, 30, 5, tzinfo=timezone.utc))["Authorization"]
    case = {"url": url, "key": temporary.access_key_id, "secret": temporary.secret_access_key,
            "token": temporary.session_token, "payload": hashlib.sha256(b"").hexdigest()}
    theirs = _docker("exec", "-i", emulator.container, "python", "-c", _BOTOCORE_SIGNER, stdin=json.dumps(case))
    assert ours == theirs.strip()


def test_listing_under_a_prefix_reads_sizes_and_entity_tags(emulator: Emulator) -> None:
    """The listing of one time chunk under the prefix gives each chunk's size and entity tag."""
    emulator.set_signature_checks(False)
    try:
        listing = _source(emulator).list_objects(1980, "APCP_surface/1.")
    finally:
        emulator.set_signature_checks(True)
    expected = {key: data for key, data in emulator.objects.items() if key.startswith("APCP_surface/1.")}
    assert {key: size for key, (size, _, _) in listing.items()} == {key: len(data) for key, data in expected.items()}
    assert {key: etag for key, (_, etag, _) in listing.items()} == {
        key: '"' + hashlib.md5(data).hexdigest() + '"' for key, data in expected.items()}


class _FaultProxy(ThreadingHTTPServer):
    """Answer the first requests with injected failures, then forward each request unchanged to the emulator."""

    daemon_threads = True

    def __init__(self, emulator: Emulator, failures: list[tuple[int, str, dict[str, str]]]) -> None:
        super().__init__(("127.0.0.1", 0), _FaultHandler)
        self.emulator = emulator
        self.failures = failures
        self.forwarded = 0
        self.lock = threading.Lock()


class _FaultHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        """Silence per-request logging."""

    def do_GET(self) -> None:
        """Inject the next failure or forward the request with its signed headers."""
        server: _FaultProxy = self.server  # type: ignore[assignment]
        with server.lock:
            failure = server.failures.pop(0) if server.failures else None
        if failure is not None:
            status, code, headers = failure
            body = f"<Error><Code>{code}</Code></Error>".encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            return
        host, port = urllib.parse.urlsplit(server.emulator.endpoint).netloc.split(":")
        connection = http.client.HTTPSConnection(host, int(port), context=server.emulator.context, timeout=30)
        try:
            connection.request("GET", self.path, headers=dict(self.headers.items()))
            response = connection.getresponse()
            body = response.read()
        finally:
            connection.close()
        with server.lock:
            server.forwarded += 1
        self.send_response(response.status)
        for name, value in response.getheaders():
            if name.lower() not in ("content-length", "transfer-encoding", "connection", "server", "date"):
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_throttling_and_server_errors_are_retried_then_signed_afresh(emulator: Emulator) -> None:
    """SlowDown with Retry-After and an internal error are waited out; the retried request is signed and accepted."""
    proxy = _FaultProxy(emulator, [(503, "SlowDown", {"Retry-After": "2"}), (500, "InternalError", {})])
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    waits: list[float] = []
    try:
        source = S3ObjectSource(BUCKET, _temporary(emulator), prefix=PREFIX,
                                endpoint_url=f"http://127.0.0.1:{proxy.server_address[1]}", allow_http=True,
                                retries=2, backoff_seconds=0.25, sleep=waits.append, random_fraction=lambda: 0.5)
        assert source.get(1980, "APCP_surface/2.2.2").data == emulator.objects["APCP_surface/2.2.2"]
    finally:
        proxy.shutdown()
        proxy.server_close()
        thread.join(timeout=10)
    assert waits == [2.5, 0.5]
    assert proxy.forwarded == 1


def test_mirror_chunks_match_the_anonymous_source(tmp_path: Path, emulator: Emulator,
                                                  bucket_server: tuple[Any, str]) -> None:
    """The emulator mirror fills a cache with the same bytes, digests, source and inputs fingerprint."""
    bucket, base_url = bucket_server
    bucket.put_store(1980, emulator.objects)
    caches = {}
    for name, source in (("anonymous", HttpObjectSource(base_url, backoff_seconds=0.0)),
                         ("mirrored", _source(emulator, _temporary(emulator)))):
        cache = ChunkCache(tmp_path / name)
        fetcher = StoreFetcher(cache, source, max_workers=4)
        fetcher.probe_stores([1980])
        fetcher.ensure_metadata(1980)
        result = fetcher.fetch({1980: emulator.chunk_keys})
        assert (result.fetched, result.absent) == (len(emulator.chunk_keys) - 2, 2)
        caches[name] = ChunkCache(tmp_path / name)
    anonymous, mirrored = caches["anonymous"], caches["mirrored"]
    entries = {}
    for name, cache in caches.items():
        entries[name] = [(1980, key, cache.object_record(1980, key).sha256 if cache.is_cached(1980, key) else "absent")
                         for key in emulator.chunk_keys]
    assert inputs_fingerprint(entries["mirrored"]) == inputs_fingerprint(entries["anonymous"])
    for key in emulator.objects:
        assert mirrored.read_object(1980, key, verify=True) == anonymous.read_object(1980, key, verify=True)
        assert mirrored.object_record(1980, key).sha256 == anonymous.object_record(1980, key).sha256
    manifests = [json.loads((cache.store_dir(1980) / ".stochastics-manifest.json").read_text(encoding="utf-8"))
                 for cache in (anonymous, mirrored)]
    assert manifests[0]["source"] == manifests[1]["source"]
    for path in (tmp_path / "mirrored").rglob("*"):
        if path.is_file():
            _assert_no_secret(emulator, path.read_bytes().decode("utf-8", "replace"))


def test_original_noaa_objects_resume_with_content_identity(tmp_path: Path, emulator: Emulator) -> None:
    """Signed mirror reads retain original NOAA bytes and resume from verified cache records."""
    fixture = Path(__file__).parents[1] / "fixtures" / "aorc" / "bounded-2015"
    provenance = json.loads((fixture / "provenance.json").read_text(encoding="utf-8"))
    objects = {}
    for item in provenance["objects"]:
        data = (fixture / item["file"]).read_bytes()
        assert len(data) == item["bytes"]
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        objects[item["key"]] = data
    encoded = json.dumps({f"{PREFIX}/2015.zarr/{key}": base64.b64encode(data).decode()
                          for key, data in objects.items()})
    # Only fixture provisioning bypasses authorization. All source reads below
    # use temporary credentials with signature validation and verified TLS.
    script = ("import base64,json,sys,boto3\n"
              "client=boto3.client('s3',endpoint_url='https://localhost:5000',"
              "verify='/tmp/cert.pem',region_name='us-east-1',"
              "aws_access_key_id='setup',aws_secret_access_key='setup')\n"
              f"for key,data in json.loads({encoded!r}).items():\n"
              f"    client.put_object(Bucket={BUCKET!r},Key=key,Body=base64.b64decode(data))\n")
    emulator.set_signature_checks(False)
    try:
        _docker("exec", "-i", emulator.container, "python", "-", stdin=script)
    finally:
        emulator.set_signature_checks(True)
    cache = ChunkCache(tmp_path / "original-mirror")
    fetcher = StoreFetcher(cache, _source(emulator, _temporary(emulator)), max_workers=4)
    keys = sorted(objects)
    first = fetcher.fetch({2015: keys[:2]})
    assert (first.fetched, first.absent) == (2, 0)
    # Reopen from persisted state to exercise restart, not an in-memory shortcut.
    cache = ChunkCache(cache.root)
    resumed = StoreFetcher(cache, _source(emulator, _temporary(emulator)), max_workers=4)
    remaining = resumed.fetch({2015: keys})
    assert (remaining.fetched, remaining.skipped, remaining.absent) == (len(keys) - 2, 2, 0)
    repeat = resumed.fetch({2015: keys})
    assert (repeat.fetched, repeat.skipped, repeat.absent) == (0, len(keys), 0)
    for item in provenance["objects"]:
        assert cache.read_object(2015, item["key"], verify=True) == objects[item["key"]]
        assert cache.object_record(2015, item["key"]).sha256 == item["sha256"]
    for path in cache.root.rglob("*"):
        if path.is_file():
            _assert_no_secret(emulator, path.read_bytes().decode("utf-8", "replace"))
