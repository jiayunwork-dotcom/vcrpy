#!/usr/bin/env python3
"""Whole-batch VCR.py recording and version-pinned replay example.

This self-contained example demonstrates the ``vcr.cassette_batch`` API:

1. Record one YAML tape (``security_login.yaml``) and one JSON tape
   (``security_flags.json``) in a single batch against a local HTTP server.
2. Publish the batch; ``batch.revision`` is a 64-char lowercase hex SHA-256
   digest binding every file name and byte.
3. Stop the real server and replay the exact published revision offline,
   through both ``http.client`` and ``tape.play_response``.
4. Show the security guards: an unmatched request (or one dropped by
   ``before_record_request``) raises
   ``vcr.errors.CannotOverwriteExistingCassetteException`` and never touches
   the network.
5. Show the version gate: replaying with a wrong ``expected`` revision raises
   ``ValueError``.
6. Show revision pinning: a replay batch that entered at revision R keeps
   serving R's bytes even after another process publishes R+1.

Run from a checkout (dependencies installed)::

    python examples/batch_cassette_workflow.py

Or choose a persistent batch root::

    python examples/batch_cassette_workflow.py --root /tmp/my-batch-root

The script only talks to 127.0.0.1 and never contacts the public internet.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Allow running straight from a source checkout without ``pip install -e .``.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "vcr" / "__init__.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import vcr  # noqa: E402
from vcr.errors import CannotOverwriteExistingCassetteException  # noqa: E402

# The build marker is used to make the second publication's bytes differ.
BUILD = "v1"


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/secure/login":
            payload = json.dumps(
                {"user": "alice", "role": "security-admin", "build": BUILD},
            ).encode("utf-8")
            content_type = "application/json"
        elif self.path == "/secure/flags":
            payload = b"mfa=on;audit=full;export=denied"
            content_type = "text/plain"
        else:
            payload = b"not part of the reviewed batch"
            content_type = "text/plain"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence the access log
        pass


def start_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def http_get(port, path):
    # Attribute lookup happens at call time so VCR's http.client patch is seen.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path)
    response = conn.getresponse()
    body = response.read()
    return response.status, body


def print_tree(root):
    print(f"  batch root: {root}")
    for dirpath, dirnames, filenames in os.walk(os.path.join(root, ".vcr_batch")):
        dirnames.sort()
        depth = os.path.relpath(dirpath, root).count(os.sep)
        indent = "  " * (depth + 1)
        print(f"{indent}{os.path.basename(dirpath) or '.vcr_batch'}/")
        for name in sorted(filenames):
            print(f"{indent}  {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=None,
        help="directory used as the batch root (default: a fresh temp directory)",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="keep the default temporary root instead of removing it on exit",
    )
    args = parser.parse_args(argv)

    owns_root = args.root is None
    root = args.root or tempfile.mkdtemp(prefix="vcr-batch-demo-")
    root = str(Path(root).resolve())
    if owns_root:
        shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    server, port = start_server()
    try:
        # ------------------------------------------------------------------
        # 1) RECORD: one batch, two tapes, one YAML and one JSON.
        # ------------------------------------------------------------------
        print("== 1. Record a batch (yaml + json) ==")
        with vcr.cassette_batch(root, mode="record") as batch:
            with vcr.use_cassette("security_login.yaml", batch=batch) as yaml_tape:
                status, body = http_get(port, "/secure/login")
                assert status == 200
                login = json.loads(body)
                assert login["user"] == "alice" and login["build"] == "v1"
                print(f"  yaml tape recorded: {yaml_tape.requests[0].uri}")

            with vcr.use_cassette("security_flags.json", batch=batch) as json_tape:
                status, body = http_get(port, "/secure/flags")
                assert status == 200 and body == b"mfa=on;audit=full;export=denied"
                print(f"  json tape recorded: {json_tape.requests[0].uri}")

        revision = batch.revision
        print(f"  published revision: {revision}")
        assert len(revision) == 64 and revision == revision.lower()
        print_tree(root)

        # ------------------------------------------------------------------
        # 2) Stop the real server: every later successful call is replayed.
        # ------------------------------------------------------------------
        server.shutdown()
        server.server_close()
        print("\n== 2. Replay the pinned revision offline ==")
        with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
            with vcr.use_cassette("security_login.yaml", batch=replay) as tape:
                status, body = http_get(port, "/secure/login")
                assert status == 200
                assert json.loads(body)["build"] == "v1"
                print(f"  http.client replay of yaml tape: {status} {body.decode()}")

            # tape.requests / tape.play_response expose the decoded reviewed bytes.
            with vcr.use_cassette("security_login.yaml", batch=replay) as tape:
                played = tape.play_response(tape.requests[0])
                assert played["status"]["code"] == 200
                assert (
                    played["body"]["string"]
                    == json.dumps(
                        {"user": "alice", "role": "security-admin", "build": "v1"},
                    ).encode()
                )
                print(f"  tape.play_response(yaml) -> {played['status']['code']}")

            # Reopening the same name starts playback from the first interaction.
            with vcr.use_cassette("security_flags.json", batch=replay) as tape:
                status, body = http_get(port, "/secure/flags")
                assert status == 200
                print(f"  http.client replay of json tape: {status} {body.decode()}")

        # ------------------------------------------------------------------
        # 3) Security guards: no playable response / filtered request.
        # ------------------------------------------------------------------
        print("\n== 3. Batch replay refuses unplayable requests (no real network) ==")
        with vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
            with vcr.use_cassette("security_login.yaml", batch=replay) as tape:
                try:
                    http_get(port, "/secure/unknown")
                except CannotOverwriteExistingCassetteException as exc:
                    assert exc.cassette is tape
                    print("  unmatched request -> CannotOverwriteExistingCassetteException")
                else:  # pragma: no cover - the assertion above must hold
                    raise AssertionError("expected CannotOverwriteExistingCassetteException")

        # A custom VCR whose before_record_request drops every request.
        strict_vcr = vcr.VCR(before_record_request=lambda request: None)
        with strict_vcr.cassette_batch(root, mode="replay", expected=revision) as replay:
            with strict_vcr.use_cassette("security_login.yaml", batch=replay) as tape:
                try:
                    http_get(port, "/secure/login")
                except CannotOverwriteExistingCassetteException:
                    print(
                        "  before_record_request dropped the request -> "
                        "CannotOverwriteExistingCassetteException",
                    )
                else:  # pragma: no cover
                    raise AssertionError("expected CannotOverwriteExistingCassetteException")

        # ------------------------------------------------------------------
        # 4) Version gate.
        # ------------------------------------------------------------------
        print("\n== 4. Wrong expected revision is rejected ==")
        try:
            with vcr.cassette_batch(root, mode="replay", expected="0" * 64):
                pass
        except ValueError as exc:
            print(f"  ValueError: {exc}")
        else:  # pragma: no cover
            raise AssertionError("expected ValueError for mismatched revision")

        # ------------------------------------------------------------------
        # 5) Pinning across a new publication from another batch/process.
        # ------------------------------------------------------------------
        print("\n== 5. A replay batch keeps its entry revision after a new publish ==")
        global BUILD
        BUILD = "v2"
        server2, port2 = start_server()
        try:
            with vcr.cassette_batch(root, mode="replay", expected=revision) as pinned:
                # Publish an identical-named tape with different bytes (v2).
                with vcr.cassette_batch(root, mode="record") as newer:
                    with vcr.use_cassette("security_login.yaml", batch=newer):
                        status, body = http_get(port2, "/secure/login")
                        assert status == 200 and json.loads(body)["build"] == "v2"
                newer_revision = newer.revision
                assert newer_revision != revision
                print(f"  published newer revision: {newer_revision}")

                # The already-entered replay batch still serves revision R (v1).
                with vcr.use_cassette("security_login.yaml", batch=pinned) as tape:
                    body = tape.play_response(tape.requests[0])["body"]["string"]
                    assert b'"build": "v1"' in body, body
                    assert b'"build": "v2"' not in body
                    print(f"  pinned replay still serves entry revision bytes: {body.decode()}")
        finally:
            server2.shutdown()
            server2.server_close()

        print("\nAll batch workflow checks completed successfully.")
        if owns_root and not args.keep:
            print(f"Root: {root} (temporary directory removed)")
        else:
            print(f"Root: {root} (kept on disk)")
    finally:
        server.shutdown()
        server.server_close()
        if owns_root and not args.keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
