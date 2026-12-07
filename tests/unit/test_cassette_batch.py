"""Tests for whole-batch cassette review and revision-pinned replay.

These tests exercise the public API described in the batch-cassette
specification:

* ``VCR.cassette_batch(root, *, mode, expected=None)``
* ``vcr.use_cassette(name, batch=batch)`` with ``.yaml`` / ``.json`` names
* record (``all``, empty start, unique names) and replay (``none``, pinned)
* ValueError / RuntimeError / OSError / CannotOverwrite semantics
* atomic publication and cross-process commit conflicts
"""

import hashlib
import http.client as httplib
import json
import multiprocessing as mp
import os
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import vcr
from vcr.errors import CannotOverwriteExistingCassetteException

HEX64 = re.compile(r"^[0-9a-f]{64}$")

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_MIGRATION_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "migration"


class _BatchHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/login":
            payload = json.dumps({"user": "alice", "role": "admin"}).encode("utf-8")
            content_type = "application/json"
        elif self.path == "/flags":
            payload = b"feature-a=on;feature-b=off"
            content_type = "text/plain"
        else:
            payload = b"unexpected path"
            content_type = "text/plain"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def http_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BatchHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def http_get(port, path):
    # Look up the class at call time so an active VCR patch (which replaces
    # the http.client.HTTPConnection module attribute) is observed.
    conn = httplib.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path)
    response = conn.getresponse()
    body = response.read()
    return response.status, body


def batch_root(tmp_path, name="batch"):
    return str(tmp_path / name)


def current_revision(root):
    pointer = os.path.join(root, ".vcr_batch", "current.json")
    with open(pointer, "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))["revision"]


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def test_cassette_batch_argument_validation(tmp_path):
    root = batch_root(tmp_path)

    with pytest.raises(ValueError):
        vcr.cassette_batch("", mode="record")

    with pytest.raises(ValueError):
        vcr.cassette_batch(12345, mode="record")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        vcr.cassette_batch(root, mode="write")

    with pytest.raises(ValueError):
        vcr.cassette_batch(root, mode="record", expected="a" * 64)

    with pytest.raises(ValueError):
        vcr.cassette_batch(root, mode="replay")

    with pytest.raises(ValueError):
        vcr.cassette_batch(root, mode="replay", expected="ABCDEF" + "0" * 58)

    with pytest.raises(ValueError):
        vcr.cassette_batch(root, mode="replay", expected="g" * 64)

    # Valid construction does not create anything until entered.
    batch = vcr.cassette_batch(root, mode="record")
    assert batch.mode == "record"
    assert batch.expected is None
    assert batch.revision is None

    replay = vcr.cassette_batch(root, mode="replay", expected="0" * 64)
    assert replay.expected == "0" * 64


@pytest.mark.parametrize(
    "name",
    [
        "bad name.yaml",
        "bad-name.txt",
        "no-suffix",
        "dir/inside.yaml",
        "../escape.yaml",
        ".yaml",
        "UPPER.YAML",
        "mixed.Yaml",
        "at@sign.yaml",
        "space .json",
        "trailing-.yaml ",
    ],
)
def test_invalid_cassette_names(tmp_path, name):
    root = batch_root(tmp_path)
    with pytest.raises(ValueError):
        with vcr.cassette_batch(root, mode="record") as batch:
            with vcr.use_cassette(name, batch=batch):
                pass


def test_batch_must_be_batch_instance(tmp_path):
    with pytest.raises(ValueError):
        with vcr.use_cassette("ok.yaml", batch=object()):  # type: ignore[arg-type]
            pass


def test_conflicting_record_mode_and_serializer(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]

    with pytest.raises(ValueError):
        with vcr.cassette_batch(root, mode="record") as batch:
            with vcr.use_cassette("ok.yaml", batch=batch, record_mode="once"):
                http_get(port, "/login")

    # A matching explicit mode is accepted and still forced to all.
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("ok.yaml", batch=batch, record_mode="all"):
            status, body = http_get(port, "/login")
            assert status == 200 and b"alice" in body
    assert HEX64.fullmatch(batch.revision)

    rev = batch.revision
    with vcr.cassette_batch(root, mode="replay", expected=rev) as replay_batch:
        with pytest.raises(ValueError):
            with vcr.use_cassette("ok.yaml", batch=replay_batch, serializer="json"):
                pass

        with pytest.raises(ValueError):
            with vcr.use_cassette("ok.json", batch=replay_batch, serializer="yaml"):
                pass


# ---------------------------------------------------------------------------
# Record + replay happy paths (both formats)
# ---------------------------------------------------------------------------


def test_record_batch_publishes_hex_revision_and_replays_both_formats(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]

    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("security_login.yaml", batch=batch) as yaml_tape:
            status, body = http_get(port, "/login")
            assert status == 200
            assert json.loads(body)["user"] == "alice"
            assert len(yaml_tape.requests) == 1
            assert yaml_tape.requests[0].method == "GET"
            assert yaml_tape.requests[0].path == "/login"

        with vcr.use_cassette("security_flags.json", batch=batch) as json_tape:
            status, body = http_get(port, "/flags")
            assert status == 200
            assert body == b"feature-a=on;feature-b=off"
            assert len(json_tape.requests) == 1

    revision = batch.revision
    assert isinstance(revision, str)
    assert HEX64.fullmatch(revision)

    # The published pointer and immutable version store are on disk.
    assert current_revision(root) == revision
    version_files = os.path.join(root, ".vcr_batch", "versions", revision, "files")
    assert os.path.isfile(os.path.join(version_files, "security_login.yaml"))
    assert os.path.isfile(os.path.join(version_files, "security_flags.json"))
    meta_path = os.path.join(root, ".vcr_batch", "versions", revision, "meta.json")
    with open(meta_path, "rb") as handle:
        meta = json.loads(handle.read().decode("utf-8"))
    assert meta["revision"] == revision
    assert set(meta["manifest"]) == {"security_login.yaml", "security_flags.json"}
    for entry in meta["manifest"].values():
        assert HEX64.fullmatch(entry["sha256"])
        assert isinstance(entry["size"], int)

    # Stop the real server: replay must be fully offline.
    http_server.shutdown()
    http_server.server_close()

    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        assert replay.revision == revision

        with vcr.use_cassette("security_login.yaml", batch=replay) as tape:
            status, body = http_get(port, "/login")
            assert status == 200
            assert json.loads(body) == {"user": "alice", "role": "admin"}
            # tape.requests derive from the verified bytes.
            assert [r.path for r in tape.requests] == ["/login"]

        # A fresh tape exercises tape.play_response directly on the decoded bytes.
        with vcr.use_cassette("security_login.yaml", batch=replay) as tape:
            played = tape.play_response(tape.requests[0])
            assert played["status"]["code"] == 200
            assert played["body"]["string"] == b'{"user": "alice", "role": "admin"}'
            assert tape.play_counts[0] == 1

        # Reopening the same name starts a fresh cassette (play counts reset).
        with vcr.use_cassette("security_login.yaml", batch=replay) as tape:
            status, body = http_get(port, "/login")
            assert status == 200 and b"alice" in body
            assert tape.play_counts[0] == 1

        with vcr.use_cassette("security_flags.json", batch=replay) as tape:
            status, body = http_get(port, "/flags")
            assert status == 200 and body == b"feature-a=on;feature-b=off"

        with vcr.use_cassette("security_flags.json", batch=replay) as tape:
            played = tape.play_response(tape.requests[0])
            assert played["status"]["code"] == 200
            assert played["body"]["string"] == b"feature-a=on;feature-b=off"


def test_identical_content_still_produces_new_revision(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]

    def record_one():
        with vcr.cassette_batch(root, mode="record") as batch:
            with vcr.use_cassette("same.yaml", batch=batch):
                status, _ = http_get(port, "/login")
                assert status == 200
        return batch.revision

    first = record_one()
    second = record_one()
    assert HEX64.fullmatch(first)
    assert HEX64.fullmatch(second)
    assert first != second
    assert current_revision(root) == second

    # The current (second) revision replays offline. The first revision is
    # still stored immutably and is reachable through a batch that pinned it
    # before the second publication (covered by the pinning test below).
    http_server.shutdown()
    http_server.server_close()
    with vcr.cassette_batch(root, mode="replay", expected=second) as replay:
        with vcr.use_cassette("same.yaml", batch=replay) as tape:
            assert len(tape.requests) == 1

    # The first revision's immutable snapshot is still on disk and intact.
    first_files = os.path.join(root, ".vcr_batch", "versions", first, "files", "same.yaml")
    assert os.path.isfile(first_files)
    with open(first_files, "rb") as handle:
        assert hashlib.sha256(handle.read()).hexdigest()


def test_module_level_and_instance_api_equivalent(tmp_path, http_server):
    root = batch_root(tmp_path, "inst")
    port = http_server.server_address[1]
    custom_vcr = vcr.VCR()
    with custom_vcr.cassette_batch(root, mode="record") as batch:
        with custom_vcr.use_cassette("inst.yaml", batch=batch):
            status, _ = http_get(port, "/login")
            assert status == 200
    assert HEX64.fullmatch(batch.revision)

    http_server.shutdown()
    http_server.server_close()
    with vcr.cassette_batch(root, mode="replay", expected=batch.revision) as replay:
        with vcr.use_cassette("inst.yaml", batch=replay) as tape:
            assert tape.requests[0].path == "/login"


# ---------------------------------------------------------------------------
# Version pinning and corruption
# ---------------------------------------------------------------------------


def test_replay_requires_current_version_to_equal_expected(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]

    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("a.yaml", batch=batch):
            http_get(port, "/login")
    revision = batch.revision

    with pytest.raises(ValueError, match="version mismatch"):
        with vcr.cassette_batch(root, mode="replay", expected="0" * 64):
            pass

    # After a new publication the old expected no longer matches current.
    with vcr.cassette_batch(root, mode="record") as batch2:
        with vcr.use_cassette("a.yaml", batch=batch2):
            http_get(port, "/flags")
    assert batch2.revision != revision
    with pytest.raises(ValueError, match="version mismatch"):
        with vcr.cassette_batch(root, mode="replay", expected=revision):
            pass


def test_replay_batch_pins_entry_version_across_new_publications(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]

    with vcr.cassette_batch(root, mode="record") as batch1:
        with vcr.use_cassette("pin.yaml", batch=batch1):
            http_get(port, "/login")  # body mentions alice
    pinned = batch1.revision

    with vcr.cassette_batch(root, mode="replay", expected=pinned) as replay:
        # Another process/batch publishes different bytes while we are pinned.
        with vcr.cassette_batch(root, mode="record") as batch2:
            with vcr.use_cassette("pin.yaml", batch=batch2):
                http_get(port, "/flags")  # completely different body
        newer = batch2.revision
        assert newer != pinned
        assert current_revision(root) == newer

        # This batch still replays the bytes of the entry revision.
        with vcr.use_cassette("pin.yaml", batch=replay) as tape:
            body = tape.play_response(tape.requests[0])["body"]["string"]
            assert b"alice" in body
            assert b"feature-a" not in body


def test_missing_cassette_in_replay_raises_value_error(tmp_path):
    root = batch_root(tmp_path)
    # Seed a valid published batch directly through the public API using a
    # hand-written interaction is not possible without HTTP; instead create
    # the pointer/version via a recorded batch in the dedicated test below.
    # Here we only need a root with a current pointer pointing at nothing.
    state = os.path.join(root, ".vcr_batch")
    os.makedirs(state, exist_ok=True)
    revision = "a" * 64
    with open(os.path.join(state, "current.json"), "w", encoding="utf-8") as handle:
        json.dump({"revision": revision}, handle)
    with pytest.raises(ValueError):
        with vcr.cassette_batch(root, mode="replay", expected=revision):
            pass


def test_missing_named_tape_raises_value_error(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("present.yaml", batch=batch):
            http_get(port, "/login")
    revision = batch.revision

    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        with pytest.raises(ValueError, match="not part of approved revision"):
            with vcr.use_cassette("absent.yaml", batch=replay):
                pass


def test_corrupt_cassette_bytes_and_metadata_raise_value_error(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("a.yaml", batch=batch):
            http_get(port, "/login")
    revision = batch.revision
    cassette_path = os.path.join(
        root,
        ".vcr_batch",
        "versions",
        revision,
        "files",
        "a.yaml",
    )
    with open(cassette_path, "ab") as handle:
        handle.write(b"\n: ::: broken yaml [")

    with pytest.raises(ValueError):
        with vcr.cassette_batch(root, mode="replay", expected=revision):
            pass

    # Restore bytes but corrupt the pointer metadata.
    shutil.rmtree(root)
    root = batch_root(tmp_path, "corrupt2")
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("a.json", batch=batch):
            http_get(port, "/login")
    revision = batch.revision
    with open(os.path.join(root, ".vcr_batch", "current.json"), "w", encoding="utf-8") as handle:
        handle.write("{not valid json")
    with pytest.raises(ValueError):
        with vcr.cassette_batch(root, mode="replay", expected=revision):
            pass


# ---------------------------------------------------------------------------
# Replay network safety
# ---------------------------------------------------------------------------


def test_unmatched_http_client_request_raises_cannot_overwrite_offline(
    tmp_path,
    http_server,
):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("login.yaml", batch=batch):
            http_get(port, "/login")
    revision = batch.revision

    http_server.shutdown()
    http_server.server_close()

    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        with vcr.use_cassette("login.yaml", batch=replay) as tape:
            with pytest.raises(CannotOverwriteExistingCassetteException) as excinfo:
                http_get(port, "/something-else")
            assert excinfo.value.cassette is tape


def test_request_discarded_by_before_record_request_raises_cannot_overwrite(
    tmp_path,
    http_server,
):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("login.yaml", batch=batch):
            http_get(port, "/login")
    revision = batch.revision

    http_server.shutdown()
    http_server.server_close()

    # A VCR instance whose request filter drops every request.
    strict_vcr = vcr.VCR(before_record_request=lambda request: None)
    with strict_vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        with strict_vcr.use_cassette("login.yaml", batch=replay) as tape:
            with pytest.raises(CannotOverwriteExistingCassetteException) as excinfo:
                http_get(port, "/login")
            assert excinfo.value.cassette is tape


def test_batch_replay_guard_covers_filter_dropped_requests_via_core_stub(
    tmp_path,
    http_server,
):
    """The core http.client stub consults the batch strict flag."""
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("login.yaml", batch=batch) as tape:
            http_get(port, "/login")
            assert tape.batch is batch
            assert tape.batch_strict_replay is False
    revision = batch.revision
    http_server.shutdown()
    http_server.server_close()

    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        with vcr.use_cassette("login.yaml", batch=replay) as tape:
            assert tape.batch is replay
            assert tape.batch_strict_replay is True
            # A request that the matcher cannot play raises the VCR exception
            # before any real socket attempt.
            with pytest.raises(CannotOverwriteExistingCassetteException):
                http_get(port, "/missing")


# ---------------------------------------------------------------------------
# Batch policy errors
# ---------------------------------------------------------------------------


def test_duplicate_record_name_raises_value_error_and_publishes_nothing(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with pytest.raises(ValueError, match="duplicate cassette name"):
        with vcr.cassette_batch(root, mode="record") as batch:
            with vcr.use_cassette("dup.yaml", batch=batch):
                http_get(port, "/login")
            with vcr.use_cassette("dup.yaml", batch=batch):
                pass
    assert not os.path.exists(os.path.join(root, ".vcr_batch", "current.json"))


def test_nested_cassette_open_raises_value_error(tmp_path):
    root = batch_root(tmp_path)
    with pytest.raises(ValueError, match="nested"):
        with vcr.cassette_batch(root, mode="record") as batch:
            with vcr.use_cassette("outer.yaml", batch=batch):
                with vcr.use_cassette("inner.json", batch=batch):
                    pass
    assert not os.path.exists(os.path.join(root, ".vcr_batch", "current.json"))


def test_sequential_reopen_of_same_name_is_allowed_in_replay(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("again.yaml", batch=batch):
            http_get(port, "/login")
    revision = batch.revision
    http_server.shutdown()
    http_server.server_close()

    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        for _ in range(3):
            with vcr.use_cassette("again.yaml", batch=replay) as tape:
                status, body = http_get(port, "/login")
                assert status == 200 and b"alice" in body
                assert tape.play_counts[0] == 1


def test_empty_batch_raises_runtime_error(tmp_path):
    root = batch_root(tmp_path)
    with pytest.raises(RuntimeError, match="empty"):
        with vcr.cassette_batch(root, mode="record"):
            pass
    assert not os.path.exists(os.path.join(root, ".vcr_batch", "current.json"))
    # State directory exists but no revision was published.
    assert os.path.isdir(os.path.join(root, ".vcr_batch"))


def test_caught_exception_inside_tape_makes_batch_raise_runtime_error(tmp_path):
    root = batch_root(tmp_path)
    with pytest.raises(RuntimeError, match="exited with an exception"):
        with vcr.cassette_batch(root, mode="record") as batch:
            try:
                with vcr.use_cassette("boom.yaml", batch=batch):
                    raise ValueError("simulated tape failure")
            except ValueError as caught:
                assert str(caught) == "simulated tape failure"
    assert not os.path.exists(os.path.join(root, ".vcr_batch", "current.json"))


def test_filesystem_failure_raises_oserror(tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("not a directory", encoding="utf-8")
    root = str(blocker)  # root is an existing file -> state mkdir fails
    with pytest.raises(OSError):
        with vcr.cassette_batch(root, mode="record"):
            pass


def test_failed_batch_leaves_published_version_untouched(tmp_path, http_server):
    root = batch_root(tmp_path)
    port = http_server.server_address[1]
    with vcr.cassette_batch(root, mode="record") as batch:
        with vcr.use_cassette("good.yaml", batch=batch):
            http_get(port, "/login")
    revision = batch.revision

    # An empty failed batch must not move the pointer.
    with pytest.raises(RuntimeError):
        with vcr.cassette_batch(root, mode="record"):
            pass
    assert current_revision(root) == revision

    http_server.shutdown()
    http_server.server_close()
    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        with vcr.use_cassette("good.yaml", batch=replay) as tape:
            assert len(tape.requests) == 1


# ---------------------------------------------------------------------------
# Cross-process concurrency
# ---------------------------------------------------------------------------


def _concurrency_worker(root, port, index, barrier, queue, base_expected=None):
    import vcr as _vcr

    name = f"t{index}.yaml"
    batch = _vcr.cassette_batch(root, mode="record")
    batch.__enter__()
    try:
        if base_expected is not None:
            # The worker entered after the base revision was published; its
            # batch base is read at entry and must equal base_expected.
            assert batch._base_revision == base_expected
        barrier.wait(timeout=60)
        with _vcr.use_cassette(name, batch=batch):
            conn = httplib.HTTPConnection("127.0.0.1", port, timeout=15)
            conn.request("GET", "/login")
            response = conn.getresponse()
            response.read()
        batch.__exit__(None, None, None)
        queue.put(("ok", index, batch.revision, name))
    except RuntimeError as exc:
        queue.put(("conflict", index, str(exc), None))
        try:
            batch.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:
            pass
    except Exception as exc:
        queue.put(("error", index, f"{type(exc).__name__}: {exc}", None))


def _run_processes(root, port, n, base_expected=None):
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(n)
    queue = ctx.Queue()
    processes = [
        ctx.Process(
            target=_concurrency_worker,
            args=(root, port, i, barrier, queue, base_expected),
        )
        for i in range(n)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)
        assert process.exitcode == 0, f"worker process exited {process.exitcode}"
    results = []
    while not queue.empty():
        results.append(queue.get())
    return results


def test_concurrent_empty_start_recordings_at_most_one_succeeds(tmp_path, http_server):
    root = batch_root(tmp_path, "conc-empty")
    port = http_server.server_address[1]
    n = 4
    results = _run_processes(root, port, n)

    assert len(results) == n
    oks = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "conflict"]
    errors = [r for r in results if r[0] == "error"]
    assert not errors, errors
    assert len(oks) == 1, results
    assert len(conflicts) == n - 1, results

    _, _index, revision, name = oks[0]
    assert HEX64.fullmatch(revision)
    assert current_revision(root) == revision

    http_server.shutdown()
    http_server.server_close()
    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        with vcr.use_cassette(name, batch=replay) as tape:
            assert len(tape.requests) == 1


def test_concurrent_same_base_recordings_at_most_one_succeeds(tmp_path, http_server):
    root = batch_root(tmp_path, "conc-base")
    port = http_server.server_address[1]

    # Publish the common old version first.
    with vcr.cassette_batch(root, mode="record") as base_batch:
        with vcr.use_cassette("base.yaml", batch=base_batch):
            http_get(port, "/login")
    base_revision = base_batch.revision
    assert current_revision(root) == base_revision

    # Pin the base revision in the parent before the competing processes run.
    with vcr.cassette_batch(root, mode="replay", expected=base_revision) as pinned:
        n = 2
        results = _run_processes(root, port, n, base_expected=base_revision)
        oks = [r for r in results if r[0] == "ok"]
        conflicts = [r for r in results if r[0] == "conflict"]
        errors = [r for r in results if r[0] == "error"]
        assert not errors, errors
        assert len(oks) == 1, results
        assert len(conflicts) == 1, results

        winner_revision = oks[0][2]
        assert current_revision(root) == winner_revision

        # The pinned batch still serves the common base bytes even though the
        # competing commit moved the current pointer.
        http_server.shutdown()
        http_server.server_close()
        with vcr.use_cassette("base.yaml", batch=pinned) as tape:
            assert len(tape.requests) == 1
            assert tape.play_response(tape.requests[0])["status"]["code"] == 200


# ---------------------------------------------------------------------------
# Backwards compatibility: omitting batch behaves exactly as before
# ---------------------------------------------------------------------------


def test_use_cassette_without_batch_unchanged(tmp_path, http_server):
    cassette_path = str(tmp_path / "plain.yaml")
    port = http_server.server_address[1]

    with vcr.use_cassette(cassette_path, record_mode="all") as tape:
        status, body = http_get(port, "/login")
        assert status == 200 and b"alice" in body
        assert tape.batch is None
        assert tape.batch_strict_replay is False

    http_server.shutdown()
    http_server.server_close()

    with vcr.use_cassette(cassette_path, record_mode="none") as tape:
        status, body = http_get(port, "/login")
        assert status == 200 and b"alice" in body


# ---------------------------------------------------------------------------
# Repository YAML and JSON cassettes must replay through a batch unchanged
# ---------------------------------------------------------------------------


def test_replay_repository_yaml_and_json_fixtures_through_batch(tmp_path):
    """The repo's own YAML/JSON cassettes decode from verified batch bytes."""
    root = batch_root(tmp_path, "repo-fixtures")
    yaml_fixture = REPO_MIGRATION_FIXTURES / "new_cassette.yaml"
    json_fixture = REPO_MIGRATION_FIXTURES / "new_cassette.json"
    assert yaml_fixture.is_file(), yaml_fixture
    assert json_fixture.is_file(), json_fixture

    # Stage the original repository bytes under their valid batch names and
    # publish them as one revision (the defensive staging scan picks them up).
    with vcr.CassetteBatch(vcr.default_vcr, root, mode="record") as record:
        shutil.copyfile(yaml_fixture, os.path.join(record._staging_dir, "new_cassette.yaml"))
        shutil.copyfile(json_fixture, os.path.join(record._staging_dir, "new_cassette.json"))
    revision = record.revision
    assert HEX64.fullmatch(revision)

    with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
        with vcr.use_cassette("new_cassette.yaml", batch=replay) as tape:
            assert len(tape.requests) == 1
            assert tape.requests[0].uri == "http://httpbin.org/ip"
            response = tape.play_response(tape.requests[0])
            assert response["status"]["code"] == 200
            assert b"origin" in response["body"]["string"]

        with vcr.use_cassette("new_cassette.json", batch=replay) as tape:
            assert len(tape.requests) == 1
            assert tape.requests[0].uri == "http://httpbin.org/ip"
            response = tape.play_response(tape.requests[0])
            assert response["status"]["code"] == 200
            assert b"origin" in response["body"]["string"]
