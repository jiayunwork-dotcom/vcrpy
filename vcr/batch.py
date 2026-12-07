"""Whole-batch cassette review with revision-pinned replay.

A :class:`CassetteBatch` coordinates a set of named cassettes that are
recorded together, published as one immutable revision and later replayed
from the exact bytes that were reviewed for that revision.

Storage layout (all private state lives inside ``<root>/.vcr_batch``)::

    <root>/
      .vcr_batch/
        current.json                 # atomic pointer to the current revision
        commit.lock                  # cross-process commit serialization
        versions/<revision>/
          meta.json                  # revision + per-file sha256/size manifest
          files/<name>.yaml|.json   # immutable reviewed cassette bytes
        staging/<token>/<name>      # per-record-batch working area

The public API is reached through :meth:`vcr.config.VCR.cassette_batch`
and the ``batch=`` keyword of :meth:`vcr.config.VCR.use_cassette`.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time

from .persisters.filesystem import CassetteNotFoundError
from .record_mode import RecordMode
from .serialize import deserialize as deserialize_cassette
from .serialize import serialize as serialize_cassette
from .serializers import jsonserializer, yamlserializer

#: Name of the private state directory inside the batch root.
BATCH_DIRNAME = ".vcr_batch"
#: Atomic pointer file naming the currently published revision.
POINTER_FILENAME = "current.json"
#: Directory holding immutable per-revision snapshots.
VERSIONS_DIRNAME = "versions"
#: Directory holding per-record-batch staging directories.
STAGING_DIRNAME = "staging"
#: Cross-process commit lock file.
LOCK_FILENAME = "commit.lock"
#: Per-revision metadata file.
META_FILENAME = "meta.json"
#: Directory inside a revision holding the cassette files themselves.
FILES_DIRNAME = "files"

MODE_RECORD = "record"
MODE_REPLAY = "replay"
VALID_MODES = (MODE_RECORD, MODE_REPLAY)

BATCH_SCHEMA = "vcr-cassette-batch/1"

#: A cassette name is one non-empty run of ASCII word/hyphen characters
#: followed by exactly a ``.yaml`` or ``.json`` suffix.
CASSETTE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+\.(?:yaml|json)$")
#: A revision is a 64 character lowercase hexadecimal SHA-256 digest.
REVISION_RE = re.compile(r"^[0-9a-f]{64}$")

#: Suffix -> low-level serializer module (the same modules registered on VCR).
SERIALIZER_BY_SUFFIX = {
    ".yaml": yamlserializer,
    ".json": jsonserializer,
}
#: Suffix -> registered serializer name accepted by ``VCR(serializer=...)``.
SERIALIZER_NAME_BY_SUFFIX = {
    ".yaml": "yaml",
    ".json": "json",
}


def validate_root(root):
    """Validate the batch root argument."""
    if not isinstance(root, str) or root == "":
        raise ValueError("cassette_batch root must be a non-empty directory path string")
    return root


def validate_mode(mode):
    """Validate the batch mode argument."""
    if mode not in VALID_MODES:
        raise ValueError("cassette_batch mode must be 'record' or 'replay'")
    return mode


def validate_expected(mode, expected):
    """Validate the ``expected`` revision against the mode."""
    if mode == MODE_RECORD:
        if expected is not None:
            raise ValueError("cassette_batch in record mode requires expected=None")
        return None
    if not isinstance(expected, str) or REVISION_RE.fullmatch(expected) is None:
        raise ValueError(
            "cassette_batch in replay mode requires expected to be a 64-character "
            "lowercase hexadecimal revision",
        )
    return expected


def validate_cassette_name(name):
    """Validate a cassette name and return its lowercase suffix."""
    if not isinstance(name, str) or CASSETTE_NAME_RE.fullmatch(name) is None:
        raise ValueError(
            f"invalid cassette name {name!r}: expected a non-empty sequence of ASCII "
            "letters, digits, '_' or '-' followed by '.yaml' or '.json'",
        )
    return os.path.splitext(name)[1]


def sha256_bytes(data):
    """Return the lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


class BatchPersister:
    """Persister that routes Cassette I/O through a :class:`CassetteBatch`.

    Cassette instances always address their tape by the logical batch
    name (for example ``security_login.yaml``). In record mode bytes are
    written into the batch's private staging area; in replay mode bytes
    are read from the immutable, hash-verified pinned revision.
    """

    def __init__(self, batch):
        self._batch = batch

    def save_cassette(self, cassette_path, cassette_dict, serializer):
        self._batch.persist_recorded(cassette_path, cassette_dict, serializer)

    def load_cassette(self, cassette_path, serializer):
        return self._batch.load_cassette(cassette_path, serializer)


class CassetteBatch:
    """A whole-batch recording/replay coordinator.

    Instances are created by :meth:`vcr.VCR.cassette_batch` and used as
    context managers::

        with vcr.cassette_batch(root, mode="record") as batch:
            with vcr.use_cassette("login.yaml", batch=batch) as tape:
                ...
        revision = batch.revision

    The same object is passed as ``batch=`` to
    :meth:`vcr.VCR.use_cassette`.
    """

    def __init__(self, vcr, root, *, mode, expected=None):
        validate_root(root)
        validate_mode(mode)
        expected = validate_expected(mode, expected)

        self._vcr = vcr
        #: The batch root directory path string.
        self.root = root
        #: ``"record"`` or ``"replay"``.
        self.mode = mode
        #: The approved revision pinned for replay (``None`` in record mode).
        self.expected = expected
        #: Published revision after a successful record batch; the pinned
        #: revision for a replay batch.
        self.revision = None

        self._state_dir = os.path.join(root, BATCH_DIRNAME)
        self._pointer_path = os.path.join(self._state_dir, POINTER_FILENAME)
        self._versions_dir = os.path.join(self._state_dir, VERSIONS_DIRNAME)
        self._lock_path = os.path.join(self._state_dir, LOCK_FILENAME)
        token = secrets.token_hex(16)
        self._token = token
        self._staging_dir = os.path.join(self._state_dir, STAGING_DIRNAME, token)

        # Serializes in-process open/close accounting and commit bookkeeping.
        self._state_lock = threading.RLock()
        # Separate lock so two commits of the same batch never interleave;
        # cross-process mutual exclusion is provided by the flock below.
        self._commit_lock = threading.Lock()

        self._entered = False
        self._active_tapes = 0
        self._tapes_opened = 0
        self._names = []
        self._name_set = set()
        self._saved_names = set()
        self._tape_raised = False

        # Record-mode optimistic-concurrency base revision read at entry.
        self._base_revision = None
        # Replay-mode pinned, verified version state.
        self._pinned_revision = None
        self._pinned_files_dir = None
        self._manifest = None

        #: Persister instance handed to every batch cassette.
        self.persister = BatchPersister(self)

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    def __enter__(self):
        self._ensure_entered()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if not self._entered:
            return False
        if self.mode == MODE_RECORD:
            if exc_type is None:
                # Normal batch exit: validate and publish (may raise
                # RuntimeError for empty/conflict/failed-tape conditions or
                # OSError for write failures).
                self._commit()
            else:
                # The batch body itself raised: never publish.
                self._discard_staging()
        # Replay batches hold no mutable state to commit; the pinned
        # revision remains valid for the lifetime of this object.
        return False

    def _ensure_entered(self):
        """Perform one-time entry setup and replay pinning.

        Also called lazily by tape opening so a batch object used without
        an explicit ``with batch:`` still validates its replay pin.
        """
        if self._entered:
            return
        with self._state_lock:
            if self._entered:
                return
            os.makedirs(self._state_dir, exist_ok=True)
            if self.mode == MODE_RECORD:
                self._base_revision = self._read_current_revision()
                os.makedirs(self._staging_dir, exist_ok=True)
            else:
                self._enter_replay()
            self._entered = True

    # ------------------------------------------------------------------
    # Validation hooks used by VCR.get_merged_config
    # ------------------------------------------------------------------

    def validate_use_kwargs(self, kwargs):
        """Validate ``use_cassette`` kwargs that conflict with the batch."""
        name = kwargs.get("path")
        suffix = validate_cassette_name(name)

        if "record_mode" in kwargs:
            given = kwargs["record_mode"]
            given_value = given.value if isinstance(given, RecordMode) else given
            forced = RecordMode.ALL.value if self.mode == MODE_RECORD else RecordMode.NONE.value
            if given_value != forced:
                raise ValueError(
                    f"batch {self.mode!r} forces record_mode={forced!r} but "
                    f"record_mode={given_value!r} was supplied",
                )

        if "serializer" in kwargs:
            given = kwargs["serializer"]
            canonical = SERIALIZER_NAME_BY_SUFFIX[suffix]
            expected_module = SERIALIZER_BY_SUFFIX[suffix]
            if isinstance(given, str):
                if given != canonical:
                    raise ValueError(
                        f"cassette name suffix {suffix!r} requires serializer "
                        f"{canonical!r}, got serializer={given!r}",
                    )
            elif given is expected_module:
                # Accept the serializer module object and normalize so the
                # normal name-based resolution keeps working.
                kwargs["serializer"] = canonical
            else:
                raise ValueError(
                    f"cassette name suffix {suffix!r} requires the "
                    f"{canonical!r} serializer; the supplied serializer does not match",
                )

    def apply_merged_config(self, kwargs, merged_config):
        """Force batch-owned configuration onto the merged cassette config."""
        name = kwargs.get("path")
        suffix = validate_cassette_name(name)
        merged_config["batch"] = self
        merged_config["path"] = name
        merged_config["serializer"] = SERIALIZER_BY_SUFFIX[suffix]
        merged_config["record_mode"] = RecordMode.ALL if self.mode == MODE_RECORD else RecordMode.NONE
        merged_config["persister"] = self.persister
        return merged_config

    # ------------------------------------------------------------------
    # Tape open/close accounting (called by CassetteContextDecorator)
    # ------------------------------------------------------------------

    def begin_tape(self, name):
        """Validate a tape open and enforce one-open-at-a-time."""
        self._ensure_entered()
        validate_cassette_name(name)
        with self._state_lock:
            if self._active_tapes > 0:
                raise ValueError(
                    "nested cassette opening is not allowed in a cassette batch: "
                    "close the active tape before opening another",
                )
            if self.mode == MODE_RECORD and name in self._name_set:
                raise ValueError(f"duplicate cassette name {name!r} in record batch")
            self._active_tapes += 1
            self._tapes_opened += 1
            if self.mode == MODE_RECORD:
                self._name_set.add(name)
                self._names.append(name)

    def tape_loaded(self, cassette):
        """Tag a successfully loaded cassette with batch replay semantics."""
        cassette.batch = self
        cassette.batch_strict_replay = self.mode == MODE_REPLAY

    def enter_failed(self):
        """Roll back open accounting when cassette entry failed."""
        with self._state_lock:
            if self._active_tapes > 0:
                self._active_tapes -= 1

    def end_tape(self, cassette, had_exception):
        """Record tape close and release the one-open slot."""
        with self._state_lock:
            if self._active_tapes > 0:
                self._active_tapes -= 1
            if had_exception:
                self._tape_raised = True

    # ------------------------------------------------------------------
    # Persister callbacks
    # ------------------------------------------------------------------

    def persist_recorded(self, name, cassette_dict, serializer):
        """Serialize a recorded cassette into the batch staging area."""
        data = serialize_cassette(cassette_dict, serializer)
        physical = os.path.join(self._staging_dir, name)
        os.makedirs(os.path.dirname(physical), exist_ok=True)
        # Atomic temp-file + rename so a crash never exposes a partial tape.
        self._write_atomic_text(physical, data)
        self._saved_names.add(name)

    def load_cassette(self, name, serializer):
        """Load a cassette for the current batch mode."""
        self._ensure_entered()
        if self.mode == MODE_RECORD:
            return self._load_record_staging(name, serializer)
        return self._load_pinned(name, serializer)

    def _load_record_staging(self, name, serializer):
        physical = os.path.join(self._staging_dir, name)
        if not os.path.isfile(physical):
            # Fresh empty tape: let Cassette._load treat this as no cassette.
            raise CassetteNotFoundError()
        with open(physical, "rb") as handle:
            raw = handle.read()
        return self._decode_bytes(name, raw, serializer)

    def _load_pinned(self, name, serializer):
        if self._manifest is None or name not in self._manifest:
            raise ValueError(
                f"replay cassette {name!r} is not part of approved revision {self.expected!r}",
            )
        physical = os.path.join(self._pinned_files_dir, name)
        try:
            with open(physical, "rb") as handle:
                raw = handle.read()
        except FileNotFoundError as exc:
            raise ValueError(
                f"replay cassette {name!r} is missing from revision {self.expected!r}",
            ) from exc
        entry = self._manifest[name]
        if len(raw) != entry["size"] or sha256_bytes(raw) != entry["sha256"]:
            raise ValueError(
                f"replay cassette {name!r} failed SHA-256 verification for revision {self.expected!r}",
            )
        return self._decode_bytes(name, raw, serializer)

    @staticmethod
    def _decode_bytes(name, raw, serializer):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"cassette {name!r} is not valid UTF-8") from exc
        try:
            return deserialize_cassette(text, serializer)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"cassette {name!r} is corrupt and cannot be decoded") from exc

    # ------------------------------------------------------------------
    # Replay pinning / verification
    # ------------------------------------------------------------------

    def _read_pointer(self):
        try:
            with open(self._pointer_path, "rb") as handle:
                raw = handle.read()
        except FileNotFoundError:
            return None
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"batch pointer {self._pointer_path!r} is corrupt") from exc
        if not isinstance(data, dict):
            raise ValueError(f"batch pointer {self._pointer_path!r} is corrupt")
        return data

    def _read_current_revision(self):
        pointer = self._read_pointer()
        if pointer is None:
            return None
        revision = pointer.get("revision")
        if not isinstance(revision, str) or REVISION_RE.fullmatch(revision) is None:
            raise ValueError("batch pointer metadata is corrupt: invalid revision")
        return revision

    def _enter_replay(self):
        current = self._read_current_revision()
        if current != self.expected:
            raise ValueError(
                f"batch version mismatch: current revision {current!r} does not equal "
                f"expected {self.expected!r}",
            )
        self._load_revision_snapshot(self.expected)
        self._pinned_revision = self.expected
        self.revision = self.expected

    def _load_revision_snapshot(self, revision):
        version_dir = os.path.join(self._versions_dir, revision)
        meta_path = os.path.join(version_dir, META_FILENAME)
        try:
            with open(meta_path, "rb") as handle:
                meta_raw = handle.read()
        except FileNotFoundError as exc:
            raise ValueError(f"batch revision {revision!r} metadata is missing") from exc
        try:
            meta = json.loads(meta_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"batch revision {revision!r} metadata is corrupt") from exc
        if not isinstance(meta, dict) or meta.get("revision") != revision:
            raise ValueError(f"batch revision {revision!r} metadata is corrupt")
        manifest = meta.get("manifest")
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError(f"batch revision {revision!r} manifest is missing or empty")

        files_dir = os.path.join(version_dir, FILES_DIRNAME)
        verified = {}
        for name, entry in manifest.items():
            validate_cassette_name(name)
            if not isinstance(entry, dict):
                raise ValueError(f"batch manifest entry for {name!r} is corrupt")
            digest = entry.get("sha256")
            size = entry.get("size")
            if (
                not isinstance(digest, str)
                or REVISION_RE.fullmatch(digest) is None
                or isinstance(size, bool)
                or not isinstance(size, int)
                or size < 0
            ):
                raise ValueError(f"batch manifest entry for {name!r} is corrupt")
            cassette_path = os.path.join(files_dir, name)
            try:
                with open(cassette_path, "rb") as handle:
                    data = handle.read()
            except FileNotFoundError as exc:
                raise ValueError(
                    f"replay cassette {name!r} is missing from revision {revision!r}",
                ) from exc
            if len(data) != size or sha256_bytes(data) != digest:
                raise ValueError(
                    f"replay cassette {name!r} failed verification for revision {revision!r}",
                )
            verified[name] = {"sha256": digest, "size": size}

        self._manifest = verified
        self._pinned_files_dir = files_dir

    # ------------------------------------------------------------------
    # Record publishing
    # ------------------------------------------------------------------

    def _commit(self):
        try:
            if self._tape_raised:
                raise RuntimeError(
                    "cassette batch was not published: at least one cassette block exited with an exception",
                )

            files = self._collect_staged_files()
            if not files:
                raise RuntimeError(
                    "cassette batch is empty: at least one cassette must be recorded "
                    "before the batch can be published",
                )

            manifest = {
                name: {"sha256": sha256_bytes(data), "size": len(data)} for name, data in files.items()
            }
            # A fresh random nonce makes every publication a distinct revision
            # even when the cassette bytes are identical; the digest still
            # commits to the complete set of file names and byte digests.
            nonce = secrets.token_hex(16)
            revision = self._make_revision(self._base_revision, manifest, nonce)

            with self._commit_lock:
                os.makedirs(self._state_dir, exist_ok=True)
                with open(self._lock_path, "a+") as lock_handle:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                    try:
                        current_revision = self._read_current_revision()
                        if current_revision != self._base_revision:
                            raise RuntimeError(
                                "cassette batch commit conflict: the published revision "
                                f"changed since this record batch started "
                                f"(base={self._base_revision!r}, current={current_revision!r})",
                            )
                        self._publish_revision(revision, nonce, manifest, files)
                    finally:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

            self.revision = revision
        finally:
            self._discard_staging()

    def _collect_staged_files(self):
        files = {}
        for name in self._names:
            path = os.path.join(self._staging_dir, name)
            if os.path.isfile(path):
                with open(path, "rb") as handle:
                    files[name] = handle.read()
        # Also include anything the persister wrote under a name not tracked
        # (defensive; normal flow tracks every opened name).
        if os.path.isdir(self._staging_dir):
            for entry in sorted(os.listdir(self._staging_dir)):
                if entry in files or entry.startswith(".tmp-"):
                    continue
                path = os.path.join(self._staging_dir, entry)
                if os.path.isfile(path) and CASSETTE_NAME_RE.fullmatch(entry):
                    with open(path, "rb") as handle:
                        files[entry] = handle.read()
        return files

    @staticmethod
    def _make_revision(base_revision, manifest, nonce):
        payload = {
            "schema": BATCH_SCHEMA,
            "base": base_revision or "",
            "nonce": nonce,
            "files": {name: manifest[name] for name in sorted(manifest)},
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _publish_revision(self, revision, nonce, manifest, files):
        version_dir = os.path.join(self._versions_dir, revision)
        files_dir = os.path.join(version_dir, FILES_DIRNAME)
        # exist_ok=False: a revision directory must be brand new.
        os.makedirs(files_dir, exist_ok=False)
        try:
            for name, data in files.items():
                destination = os.path.join(files_dir, name)
                # Atomic temp-file + rename into the immutable version store.
                self._write_bytes_atomic(destination, data)
            metadata = {
                "schema": BATCH_SCHEMA,
                "revision": revision,
                "base_revision": self._base_revision,
                "nonce": nonce,
                "published_at": time.time(),
                "manifest": manifest,
            }
            self._write_json_atomic(os.path.join(version_dir, META_FILENAME), metadata)
            _fsync_directory(version_dir)

            pointer = {
                "schema": BATCH_SCHEMA,
                "revision": revision,
                "published_at": metadata["published_at"],
            }
            # The pointer swap is the single linearization point: readers see
            # either the previous complete revision or this complete one.
            self._write_json_atomic(self._pointer_path, pointer)
            _fsync_directory(self._state_dir)
        except BaseException:
            # Never leave a half-published revision reachable; the pointer was
            # not swapped yet, so the published version is untouched.
            shutil.rmtree(version_dir, ignore_errors=True)
            raise

    def _discard_staging(self):
        shutil.rmtree(self._staging_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Atomic file helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _write_bytes_atomic(destination, data):
        directory = os.path.dirname(destination) or "."
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, destination)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        return tmp_name

    def _write_atomic_text(self, destination, text):
        return self._write_bytes_atomic(destination, text.encode("utf-8"))

    @staticmethod
    def _write_json_atomic(path, payload):
        directory = os.path.dirname(path) or "."
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise


def _fsync_directory(directory):
    """Best-effort fsync of a directory so renames are durable."""
    try:
        flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            flags |= os.O_DIRECTORY
        fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        # Some filesystems (e.g. certain tmpfs/network mounts) do not support
        # directory fsync; atomicity of the rename itself is still guaranteed.
        pass
    finally:
        os.close(fd)
