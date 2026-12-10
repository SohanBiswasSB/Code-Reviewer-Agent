"""The real S3 read behind the log_review source (adapters/source_s3logs.py).

Offline: a real boto3 S3 client with botocore's own `Stubber` in front of it,
so every request is checked against the S3 service model and none leaves the
process (an unexpected call fails the test instead of reaching AWS). moto is
not used on purpose -- the Stubber is part of botocore, already pinned.

What these pin: pagination is followed, gzip and plain objects both stream,
markers and folders are skipped, `service` comes from the key, each botocore
failure becomes the domain error G9 routes on, an empty day is an
EvidenceError (never a quiet day), and the read stays BOUNDED -- one large
object and one endless line cost a window's worth of memory, not their size.
"""
from __future__ import annotations

import gzip
import io
import json
import tracemalloc
from types import SimpleNamespace

import boto3
import pytest
from botocore.exceptions import EndpointConnectionError
from botocore.response import StreamingBody
from botocore.stub import Stubber

from adapters import source_s3logs as s3
from adapters.detectors import SignalDetector
from adapters.source_s3logs import LogLocation, S3LogSource, log_location, service_of
from errors import ConfigError, EvidenceError, ProviderError
from surfaces.log_review import LogReviewSurface

BUCKET = "acme-cw-exports"
DAY = "2026-09-10"
PREFIX = f"daily/{DAY}/"
TASK = "0f1e2d3c-4b5a-6978-8a9b-0c1d2e3f4a5b"
BACKEND_KEY = f"{PREFIX}{TASK}/ecs/backend/9f8e7d6c5b4a39281706f5e4d3c2b1a0/000000.gz"
WORKER_KEY = f"{PREFIX}{TASK}/ecs/celery-worker/1234567890abcdef1234/000000"
CODEBASE = {"logs": {"bucket": BUCKET, "prefix": "daily"}}


@pytest.fixture(name="aws_offline", autouse=True)
def fixture_aws_offline(monkeypatch, tmp_path):
    """No AWS config from this machine can leak in, and no env bucket is set."""
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    for name in ("CRA_LOG_BUCKET", "CRA_LOG_PREFIX", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)


def _client():
    """A real S3 client with dummy credentials; only ever used behind a Stubber."""
    return boto3.client("s3", region_name="us-east-1", aws_access_key_id="testing",
                        aws_secret_access_key="testing")


def _body(data: bytes) -> StreamingBody:
    """What get_object returns: a streaming body over `data`."""
    return StreamingBody(io.BytesIO(data), len(data))


def _listing(stub: Stubber, pages: list[list[tuple[str, int]]],
             between=lambda i: None) -> None:
    """Queue list_objects_v2 pages, chained by continuation tokens like S3's.

    `between(i)` queues what is requested after page i and before page i + 1:
    the listing is a generator, so a page's objects are read before the next
    page is asked for -- and the Stubber checks that order.
    """
    for i, page in enumerate(pages):
        last = i == len(pages) - 1
        response = {"Contents": [{"Key": k, "Size": size} for k, size in page],
                    "IsTruncated": not last, "KeyCount": len(page)}
        if not last:
            response["NextContinuationToken"] = f"tok-{i + 1}"
        params = {"Bucket": BUCKET, "Prefix": PREFIX}
        if i:
            params["ContinuationToken"] = f"tok-{i}"
        stub.add_response("list_objects_v2", response, params)
        between(i)


def _get(stub: Stubber, key: str, data: bytes) -> None:
    """Queue one get_object answer for `key`."""
    stub.add_response("get_object", {"Body": _body(data)}, {"Bucket": BUCKET, "Key": key})


def _gather(client, **opts) -> dict:
    """The source's port, over the stubbed client, with the real detector."""
    return S3LogSource(detector=SignalDetector(), client=client).gather(
        DAY, codebase=opts.pop("codebase", CODEBASE), **opts)


def _lines(client) -> list[tuple[str, str, str]]:
    """Every (service, ref, line) the S3 read produced, in order, as the detector saw it.

    Through the public port: a detector that records its windows sees exactly
    what the read yielded -- fine for a handful of lines.
    """
    seen: list[tuple[str, str, str]] = []

    def detect(window):
        """Record each line of the window with its stream."""
        seen.extend((window["service"], window["ref"], line) for line in window["lines"])
        return []

    S3LogSource(detector=SimpleNamespace(detect=detect), client=client).gather(
        DAY, codebase=CODEBASE)
    return seen


# ── listing, gzip and plain objects ──────────────────────────────────────────
def test_every_page_is_listed_and_both_gzip_and_plain_objects_stream():
    """Two pages, a gzip object and a plain one; the marker and a folder are skipped."""
    client = _client()
    gz = gzip.compress(b"2026-09-10T01:00:00Z ERROR Traceback (most recent call last)\n"
                       b"2026-09-10T01:00:01Z INFO ok\n")
    plain = b"2026-09-10T02:00:00Z TimeoutError: read timed out\r\n\r\nlast line, no newline"
    with Stubber(client) as stub:
        objects = [(BACKEND_KEY, gz), (WORKER_KEY, plain)]
        _listing(stub, [[(f"{PREFIX}aws-logs-write-test", 27), (f"{PREFIX}{TASK}/", 0),
                         (BACKEND_KEY, len(gz))],
                        [(WORKER_KEY, len(plain))]],
                 between=lambda i: _get(stub, *objects[i]))
        got = _lines(client)
        stub.assert_no_pending_responses()

    assert [line for _, _, line in got] == [
        "2026-09-10T01:00:00Z ERROR Traceback (most recent call last)",
        "2026-09-10T01:00:01Z INFO ok",
        "2026-09-10T02:00:00Z TimeoutError: read timed out",
        "",                                   # kept: line numbers must match the object
        "last line, no newline"]
    assert {svc for svc, _, _ in got} == {"backend", "celery-worker"}
    assert got[0][1] == f"s3://{BUCKET}/{BACKEND_KEY}"


def test_gather_over_s3_cites_the_day_and_every_object():
    """The LogWindow's `ref` is the day's prefix; each sample cites its own object."""
    client = _client()
    data = gzip.compress(b"ERROR OperationalError: could not connect to server\n" * 3)
    with Stubber(client) as stub:
        _listing(stub, [[(BACKEND_KEY, len(data))]])
        _get(stub, BACKEND_KEY, data)
        raw = _gather(client)
    assert raw["ref"] == f"s3://{BUCKET}/{PREFIX}"
    assert raw["line_count"] == 3 and raw["counts"] == {"db_error": 3}
    sample = raw["candidates"][0]["samples"][0]
    assert sample["ref"] == f"s3://{BUCKET}/{BACKEND_KEY}" and sample["line_no"] == 0
    assert LogReviewSurface().normalize(raw).services == ["backend"]


# ── errors, by family (G9 routes on these) ───────────────────────────────────
@pytest.mark.parametrize("code,status", [("AccessDenied", 403), ("NoSuchBucket", 404)])
def test_a_refused_or_missing_bucket_is_a_config_error(code, status):
    """Retrying cannot fix the bucket name or the IAM role: ConfigError, naming the fix."""
    client = _client()
    with Stubber(client) as stub:
        stub.add_client_error("list_objects_v2", service_error_code=code,
                              http_status_code=status)
        with pytest.raises(ConfigError, match="s3:ListBucket"):
            _lines(client)


def test_throttling_is_a_provider_error():
    """SlowDown (503) after botocore's retries: ProviderError, so G9 escalates and a
    rerun of the job tries again."""
    client = _client()
    with Stubber(client) as stub:
        _listing(stub, [[(BACKEND_KEY, 10)]])
        stub.add_client_error("get_object", service_error_code="SlowDown",
                              http_status_code=503)
        with pytest.raises(ProviderError, match="SlowDown"):
            _lines(client)


def test_a_dropped_connection_is_a_provider_error():
    """A network failure before any answer is the provider's, not the config's."""
    def paginate(**_):
        raise EndpointConnectionError(endpoint_url="https://s3.amazonaws.com")

    client = SimpleNamespace(get_paginator=lambda _: SimpleNamespace(paginate=paginate))
    with pytest.raises(ProviderError, match="EndpointConnectionError"):
        _lines(client)


def test_a_day_with_no_export_objects_is_evidence_error_not_a_quiet_day():
    """Only the write-test marker: the export did not run. Saying "quiet day" would
    be the fake success this repo refuses."""
    client = _client()
    with Stubber(client) as stub:
        _listing(stub, [[(f"{PREFIX}aws-logs-write-test", 27)]])
        with pytest.raises(EvidenceError, match="NOT a quiet day"):
            _gather(client)


def test_a_corrupt_gzip_object_is_evidence_error():
    """A truncated export object fails the read by name, not as a stray OSError."""
    client = _client()
    broken = gzip.compress(b"ERROR boom\n" * 1000)[:40]
    with Stubber(client) as stub:
        _listing(stub, [[(BACKEND_KEY, len(broken))]])
        _get(stub, BACKEND_KEY, broken)
        with pytest.raises(EvidenceError, match="corrupt"):
            _lines(client)


# ── where the day lives ──────────────────────────────────────────────────────
def test_no_bucket_anywhere_is_a_config_error_before_any_request():
    """Resolved before the first call, so the error names the setting, not bucket ''."""
    with pytest.raises(ConfigError, match="CRA_LOG_BUCKET"):
        S3LogSource(client=SimpleNamespace()).gather(DAY, codebase={})


def test_the_tenant_policy_wins_over_the_environment(monkeypatch):
    """The bucket is a fact about the tenant; the env var is the deployment's fallback."""
    monkeypatch.setenv("CRA_LOG_BUCKET", "shared-bucket")
    monkeypatch.setenv("CRA_LOG_PREFIX", "exports")
    assert log_location(DAY, {}) == LogLocation("shared-bucket", f"exports/{DAY}/")
    assert log_location(DAY, CODEBASE) == LogLocation(BUCKET, PREFIX)
    assert log_location(DAY, {"logs": {"bucket": "b", "prefix": "x/{date}/backend"}}) \
        == LogLocation("b", f"x/{DAY}/backend/")


@pytest.mark.parametrize("codebase", [{"logs": "acme-cw-exports"},
                                      {"logs": {"bucket": ["a"]}},
                                      {"logs": {"bucket": "b", "prefix": 7}}])
def test_a_malformed_logs_block_stops_the_run(monkeypatch, codebase):
    """Never silently fall through to CRA_LOG_BUCKET and read some other bucket."""
    monkeypatch.setenv("CRA_LOG_BUCKET", "shared-bucket")
    with pytest.raises(ConfigError, match="codebase.logs"):
        log_location(DAY, codebase)


@pytest.mark.parametrize("target", ["2026-9-10", "20260910", "2026-09-10/../x", "", None])
def test_the_target_must_be_a_plain_date(target):
    """It is spliced into an S3 key, so anything but YYYY-MM-DD is refused."""
    with pytest.raises(EvidenceError, match="YYYY-MM-DD"):
        log_location(target, CODEBASE)


@pytest.mark.parametrize("relative,service", [
    (f"{TASK}/ecs/backend/9f8e7d6c5b4a39281706f5e4d3c2b1a0/000000.gz", "backend"),
    (f"{TASK}/milesone-backend-task/000000.gz", "milesone-backend-task"),
    ("backend.log.gz", "backend"),
    (f"{TASK}/000000.gz", "unknown"),
])
def test_the_service_comes_from_the_key_never_from_an_id(relative, service):
    """Task ids would make every task of one service look like another service."""
    assert service_of(relative) == service


# ── bounded memory: the Layer 0 guarantee holds over a real object ───────────
def test_a_large_gzip_object_streams_in_bounded_memory():
    """~16 MB of log text in one object: peak memory stays a fraction of it, every
    line is counted, and the evidence is still a few kilobytes."""
    n = 150_000
    text = "".join(f"2026-09-10T00:00:{i % 60:02d}Z INFO request {i} handled in 12ms "
                   f"user=u{i % 977} path=/api/v1/items/{i}\n"
                   if i % 50 else
                   f"2026-09-10T00:00:00Z ERROR OperationalError: could not connect {i}\n"
                   for i in range(n)).encode()
    data = gzip.compress(text, compresslevel=1)
    client = _client()
    with Stubber(client) as stub:
        _listing(stub, [[(BACKEND_KEY, len(data))]])
        _get(stub, BACKEND_KEY, data)
        tracemalloc.start()
        try:
            raw = _gather(client)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    assert raw["line_count"] == n and raw["counts"]["db_error"] == n // 50
    assert raw["truncated"] is True
    assert peak < len(text) / 3, f"peak {peak} bytes for {len(text)} bytes of logs"
    size = len(json.dumps(LogReviewSurface().normalize(raw).model_dump()))
    assert size < 20_000, f"a day of logs must not reach the checkpoint (got {size} bytes)"


def test_an_endless_line_is_cut_while_it_is_read():
    """8 MB with no newline: one line of MAX_READ_LINE_CHARS, the next line intact,
    and never the whole line in memory."""
    blob = b"ERROR " + b"x" * 8_000_000 + b"\nINFO after\n"
    tracemalloc.start()
    try:
        got = list(s3.object_lines(_body(blob)))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert [len(got[0]), got[1]] == [s3.MAX_READ_LINE_CHARS, "INFO after"]
    assert peak < 1_000_000, peak
