.. _batch-cassettes:

Whole-batch cassette review and pinned replay
==============================================

Security-regression suites often keep a *batch* of cassettes that must be
reviewed together and replayed later against exactly the bytes that were
approved. ``VCR.cassette_batch`` adds that workflow on top of the normal
``use_cassette`` API:

* a record batch writes every tape from an empty cassette (record mode
  ``all``), with no duplicate tape names in the same batch;
* on clean batch exit with at least one recorded tape, the whole batch is
  published as one immutable **revision** -- a 64-character lowercase
  hexadecimal SHA-256 digest that commits to every file name and every file
  byte (a fresh publication nonce means identical content still produces a
  new revision);
* a replay batch is pinned to an approved ``expected`` revision. Entering
  replay requires the current published revision to equal ``expected``; once
  entered, the batch keeps replaying that exact revision even if another
  process publishes a newer one;
* every replay byte is SHA-256 verified against the revision manifest before
  it is decoded, so ``tape.requests`` and ``tape.play_response`` only ever
  see results produced from the reviewed original bytes;
* batch replay is fail-closed: an ``http.client`` request with no playable
  response -- including one dropped by a ``before_record_request`` filter --
  raises ``vcr.errors.CannotOverwriteExistingCassetteException`` and never
  falls through to a real connection.

Omitting ``batch=`` keeps the historical ``use_cassette`` behavior exactly.

Recording a batch (YAML and JSON)
--------------------------------

A cassette name is one non-empty run of ASCII letters, digits, ``_`` or
``-`` followed by exactly ``.yaml`` or ``.json``; the suffix selects the
serializer. Open exactly one tape at a time inside a batch; tapes may be
opened sequentially (and, in replay, the same name may be reopened to play
from the start again).

.. code-block:: python

    import vcr
    import http.client

    root = "reviewed-cassette-batch"  # non-empty directory path string

    with vcr.cassette_batch(root, mode="record") as batch:
        # Suffix .yaml -> the YAML serializer; record mode is forced to "all"
        # and the tape starts empty regardless of files already published.
        with vcr.use_cassette("security_login.yaml", batch=batch) as tape:
            conn = http.client.HTTPConnection("127.0.0.1", 8080)
            conn.request("GET", "/login")
            response = conn.getresponse()
            assert response.status == 200
            response.read()

        # The .json suffix selects the JSON serializer.
        with vcr.use_cassette("security_flags.json", batch=batch) as tape:
            conn = http.client.HTTPConnection("127.0.0.1", 8080)
            conn.request("GET", "/flags")
            conn.getresponse().read()

    # Available only after the batch (and every tape) exited normally and at
    # least one tape was recorded.
    revision = batch.revision  # e.g. "6988a166...d1a309b8a5"
    assert len(revision) == 64 and revision == revision.lower()

The batch root gets a private ``.vcr_batch`` state directory::

    <root>/.vcr_batch/
        current.json                  # atomic pointer to the current revision
        commit.lock                   # cross-process commit serialization
        versions/<revision>/
            meta.json                 # revision + per-file sha256/size manifest
            files/<name>.yaml|.json   # immutable reviewed cassette bytes
        staging/<token>/<name>        # per-record-batch working area

Publication is atomic: cassette bytes and metadata are written into a fresh
revision directory and ``current.json`` is swapped with an atomic rename as
the last step. A recording process that exits unexpectedly therefore leaves
either the complete previous revision or the complete new one; a failed
batch never moves the pointer.

Replaying an approved revision
------------------------------

Pass the revision returned by the recording batch (the *approved version
number*) as ``expected`` with ``mode="replay"``. Replay forces record mode
``none`` and loads the verified bytes of that revision:

.. code-block:: python

    with vcr.cassette_batch(root, mode="replay", expected=revision) as batch:
        with vcr.use_cassette("security_login.yaml", batch=batch) as tape:
            conn = http.client.HTTPConnection("127.0.0.1", 8080)
            conn.request("GET", "/login")
            response = conn.getresponse()  # served entirely from the tape
            assert response.status == 200
            response.read()

        # Reopening the same name creates a fresh cassette and plays again
        # from the first interaction.
        with vcr.use_cassette("security_login.yaml", batch=batch) as tape:
            request = tape.requests[0]
            recorded_response = tape.play_response(request)
            assert recorded_response["status"]["code"] == 200

If another process publishes a new revision while this replay batch is open,
the open batch continues to read its pinned ``versions/<revision>/`` snapshot:

.. code-block:: python

    with vcr.cassette_batch(root, mode="replay", expected=approved) as pinned:
        # ...another process runs a record batch on the same root and
        # publishes ``newer``; current.json now points at ``newer``...

        with vcr.use_cassette("security_login.yaml", batch=pinned) as tape:
            # Still the bytes of ``approved``.
            ...

Error semantics
---------------

``ValueError`` is raised for all parameter, name, topology and integrity
problems, before a tape is handed to the caller:

* ``root`` is not a non-empty string, ``mode`` is not ``"record"``/
  ``"replay"``, ``expected`` is supplied in record mode or is not a
  64-character lowercase hex string in replay mode;
* a cassette name does not match
  ``^[A-Za-z0-9_-]+\.(yaml|json)$``, or an explicit ``record_mode`` /
  ``serializer`` conflicts with the batch mode / suffix;
* a record batch opens the same name twice in the same batch;
* two batch tapes are open at the same time (nested ``use_cassette``);
* a replay name is absent from the pinned revision;
* the current revision at replay entry differs from ``expected``;
* batch metadata or cassette bytes are missing, malformed or fail the
  SHA-256 manifest check.

``RuntimeError`` is raised when a record batch exits normally but cannot be
published:

* the batch recorded no cassette (empty batch);
* one of the tape blocks exited with an exception -- even if that exception
  was caught by user code inside the batch;
* the optimistic concurrency check lost the commit race: another record
  batch moved ``current.json`` since this batch entered (including two
  batches starting from the same old revision or from an empty directory;
  at most one concurrent recorder succeeds).

Filesystem write failures propagate as ``OSError``. None of these failures
modify the already published revision.

During batch replay, a live ``http.client`` request that cannot be played
from the verified tape -- or that a configured ``before_record_request``
filter drops (returns ``None``) -- raises
``vcr.errors.CannotOverwriteExistingCassetteException`` instead of sending the
request to a real server.

Runnable example
----------------

``examples/batch_cassette_workflow.py`` is a self-contained, offline-safe
demonstration that records both a YAML and a JSON tape against a local
server, replays the published revision with the server stopped, exercises
the refuse-to-network guards and the version gate, and shows pinning across
a new publication:

.. code-block:: bash

    python examples/batch_cassette_workflow.py
    # or keep a persistent root:
    python examples/batch_cassette_workflow.py --root /tmp/my-batch-root

API reference
-------------

See :mod:`vcr.batch` for ``CassetteBatch`` and the validation/storage
helpers. The entry points are
:meth:`vcr.VCR.cassette_batch` and the ``batch`` keyword of
:meth:`vcr.VCR.use_cassette` (also exposed as ``vcr.cassette_batch`` and
``vcr.use_cassette`` on the module-level default VCR instance).
