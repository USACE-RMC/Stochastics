# stochastics.gridded.fetch

## Sources

`StoreFetcher` reads the yearly AORC stores through an object source. The sources share one
interface (`get`, `list_objects`, `base_url`) and one behaviour: the same retries after connection
failures, timeouts, short bodies and HTTP 429 or 5xx responses, the same doubling back-off with
`Retry-After` and jitter after throttling, the same error classes, the same budget report and the
same resumable fetch.

For every source an HTTP 404 means an absent object only when its error document carries the code
`NoSuchKey`, which is how the public bucket and its mirrors answer for a chunk the archive lacks. Any
other 404 (`NoSuchBucket`, a 404 without an error document, a root URL that does not serve the stores)
raises at once without a retry, so a misconfigured source never records stores or chunks as absent.

| Source | Reads | Credentials | Extra |
|---|---|---|---|
| `HttpObjectSource` | the anonymous NOAA bucket, or any root URL answering anonymous GETs and ListObjectsV2 (`--base-url`) | none | none |
| `KeptAliveObjectSource` | the same as `HttpObjectSource`, over one kept-alive connection per thread (one TLS handshake a thread, not one a request; about 3 times the throughput on the public bucket); redirects are not followed | none | none |
| `S3ObjectSource` | a private or regional mirror on Amazon object storage or a compatible service (MinIO, Ceph), optionally under a key prefix that holds the `<year>.zarr` stores | access key id, secret access key, optional session token, signed with AWS Signature Version 4 | none |

### Credentialed mirrors

`S3ObjectSource` signs every request attempt afresh with AWS Signature Version 4 using only `hmac`
and `hashlib` from the standard library, so it runs identically on Windows and Linux and adds no
dependency. It refuses redirects (a signature is valid for one host and path only) and refuses a
plain `http` endpoint unless `allow_http=True` (for a local emulator or an in-cluster service: the
secret never crosses the network, but the access key id and a session token would, in plain text).
A private certificate authority is trusted by passing `ssl_context`.

`S3ObjectSource.from_environment()` reads the names stormhub reads, each falling back to the name a
cloud-compute credential profile called `AORC` arrives under:

| Setting | Variable | Fallback |
|---|---|---|
| access key id | `AORC_S3_KEY` | `AORC_AWS_ACCESS_KEY_ID` |
| secret access key | `AORC_S3_SECRET` | `AORC_AWS_SECRET_ACCESS_KEY` |
| session token (optional) | `AORC_S3_SESSION_TOKEN` | `AORC_AWS_SESSION_TOKEN` |
| region (default `us-east-1`) | `AORC_S3_REGION` | `AORC_AWS_DEFAULT_REGION` |
| endpoint URL (default: the regional Amazon endpoint) | `AORC_S3_ENDPOINT` | `AORC_AWS_ENDPOINT` |
| bucket and prefix | `AORC_S3_BASE_URL` as `s3://<bucket>[/<prefix>]` | `AORC_AWS_S3_BUCKET` with `AORC_S3_PREFIX` |
| path-style addressing (optional) | `AORC_S3_PATH_STYLE` (`true` or `false`) | default: path-style with an endpoint URL |
| plain `http` endpoint (optional) | `AORC_S3_ALLOW_HTTP` (`true` or `false`) | default `false` |

On the command line, every downloading command (`stochastics gridded geometry`, `fetch` and
`basin-scan`) takes `--source s3` to read the mirror these variables name (`--base-url` then stays unset).

An instance or task role is used by passing `credentials` a callable that returns the current
`S3Credentials`; it is consulted on every attempt, so renewed temporary credentials take effect at
the next retry. The callable may wrap a cloud credential provider when the caller has one.

The credentials need `s3:GetObject` and `s3:ListBucket` on the mirror. Without `s3:ListBucket` a
missing object answers 403 instead of 404, so a chunk the archive lacks would stop the fetch instead
of being recorded absent.

### Provenance and cache identity

Both sources return each object's bytes with its entity tag and modification time, and the chunk
cache records them with the SHA-256 of the bytes in the store manifest, whose `source` is always the
canonical AORC store. Inputs fingerprints hash the SHA-256 values only. A chunk read through a
mirror therefore has the same cache identity and fingerprint as the same chunk read from the
anonymous bucket; only the recorded entity tag may differ, since a mirror that copied the objects
can report its own.

Credentials never enter a URL, a manifest, a run report, an exception or a `repr`. Error responses
are reported as `S3RequestError`, a `urllib.error.HTTPError` whose message holds the HTTP status, the
endpoint's error code, a plain explanation and the bucket; the response body, which can echo the
signed request, is discarded.

::: stochastics.gridded.fetch

::: stochastics.gridded.s3

### Signed-mirror qualification

The signed-mirror transport was exercised on Windows 11 and a dedicated Ubuntu
24.04 WSL2 host with its own Docker Engine. In addition to synthetic fault and
signer tests, `tests/gridded/test_s3_emulator.py::test_original_noaa_objects_resume_with_content_identity`
mirrors the unchanged NOAA AORC objects recorded in
`tests/fixtures/aorc/bounded-2015/provenance.json`. It verifies original byte lengths
and SHA-256 digests, a persisted-cache restart, and a no-download repeat. Fixture
setup alone bypasses emulator authorization; every tested object read uses
assumed-role credentials, signature checks and verified TLS. No new scientific
data are downloaded by the test.

Run with `STOCHASTICS_S3_EMULATOR=1` and the documented Moto image. The existing
slash-prefix listing limitation and independent signer comparison remain in
force. Original-byte transport equivalence does not establish basin coverage,
scientific representativeness, paid AWS acceptance or cloud-scale performance.
The bounded installed-wheel selection passed 70 existing cases plus this new
case independently on each host; the maintainers keep the raw platform receipts
and exact dependency identities.
