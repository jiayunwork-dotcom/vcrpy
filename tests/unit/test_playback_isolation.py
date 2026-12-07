"""Acceptance tests for isolated, correct cassette playback.

These tests encode the guarantees requested for the playback fix:

* ``Cassette.append`` snapshots the callback results: mutating the original
  arguments or objects retained by ``before_record_*`` callbacks after the
  append returns cannot change the tape.  Callback rejection or a raised
  exception adds no interaction.
* Every delivery API (``requests``, ``responses``, ``responses_of``,
  ``play_response`` and ``find_requests_with_most_matches``) returns mutable
  objects that are independent of the tape and of every other delivery.
* Within one (request, stored-request) pair the matcher chain shares private
  copies, so a later matcher sees an earlier matcher's mutations; those
  mutations never reach the tape, another pair, another call or a raising
  matcher's surroundings.
* A matcher parked inside a callback does not block another thread's
  ``play_response`` or ``append``.
* Each ``play_response`` matches only interactions present at call start,
  runs each entry's chain exactly once, returns the first still-playable
  hit, honours ``allow_playback_repeats``/``rewind`` and raises
  ``UnhandledHTTPRequestError`` without incrementing counts on a miss.
* ``VCRHTTPResponse`` and the ``http.client`` playback path deliver
  de-chunked bodies and no ``Transfer-Encoding: chunked`` header, while the
  response dict passed in and the cassette reopened from disk keep the
  original headers and body.  Both YAML and JSON tapes are covered through
  ``VCR().use_cassette(..., serializer=...)``.
"""

import copy
import http.client as httplib
import json
import threading

import pytest
import yaml

import vcr
from vcr.cassette import Cassette
from vcr.errors import UnhandledHTTPRequestError
from vcr.matchers import method as method_matcher
from vcr.matchers import uri as uri_matcher
from vcr.request import Request
from vcr.serializers import jsonserializer, yamlserializer
from vcr.stubs import VCRHTTPResponse


def make_request(uri="http://example.test/path", method="GET", body=b"", headers=None):
    return Request(method, uri, body, dict(headers or {}))


def make_response(body=b"hello world", headers=None, chunked=False):
    response_headers = {"Content-Type": ["text/plain"]}
    if headers:
        response_headers.update(headers)
    if chunked:
        response_headers["Transfer-Encoding"] = ["chunked"]
    if isinstance(body, str):
        body = body.encode("utf-8")
    return {
        "status": {"code": 200, "message": "OK"},
        "headers": response_headers,
        "body": {"string": body},
    }


CHUNKED_BODY = b"10\r\n0123456789abcdef\r\n0\r\n\r\n"
DECHUNKED_BODY = b"0123456789abcdef"


# ---------------------------------------------------------------------------
# append(): snapshot semantics, callback rejection and exceptions
# ---------------------------------------------------------------------------


def test_append_snapshots_inputs_and_callback_retained_objects():
    retained_requests = []
    retained_responses = []

    def before_record_request(request):
        retained_requests.append(request)
        return request

    def before_record_response(response):
        retained_responses.append(response)
        return response

    tape = Cassette(
        "/tmp/should-not-be-used.yaml",
        before_record_request=before_record_request,
        before_record_response=before_record_response,
    )
    request = make_request(uri="http://recorded.test/a", headers={"X-Req": ["1"]})
    response = make_response(b"payload", headers={"X-Resp": ["1"]})

    tape.append(request, response)

    # Mutate every object the caller and the callbacks still hold.
    request.uri = "http://mutated.test/"
    request.headers["X-Req"] = "mutated"
    request.body = b"mutated-body"
    response["body"]["string"] = b"mutated-response"
    response["headers"]["X-Resp"] = ["mutated"]
    retained_requests[0].uri = "http://retained-request.test/"
    retained_requests[0].headers["X-Req"] = "retained"
    retained_responses[0]["body"]["string"] = b"retained-response"
    retained_responses[0]["headers"]["X-Resp"] = ["retained"]

    stored_request = tape.requests[0]
    stored_response = tape.responses[0]
    assert stored_request.uri == "http://recorded.test/a"
    assert stored_request.headers["X-Req"] == "1"
    assert stored_request.body == b""  # the test request carried no body
    assert stored_response["body"]["string"] == b"payload"
    assert stored_response["headers"]["X-Resp"] == ["1"]
    # The canonical storage is not the caller's/callback's object.
    assert tape.data[0][0] is not request
    assert tape.data[0][1] is not response


def test_append_snapshots_objects_returned_by_callbacks():
    held = {}

    def before_record_request(request):
        new_request = make_request(uri="http://callback-returned.test/")
        held["request"] = new_request
        return new_request

    def before_record_response(response):
        new_response = make_response(b"callback-returned")
        held["response"] = new_response
        return new_response

    tape = Cassette(
        "tape",
        before_record_request=before_record_request,
        before_record_response=before_record_response,
    )
    tape.append(make_request(), make_response())

    held["request"].uri = "http://held-mutated.test/"
    held["response"]["body"]["string"] = b"held-mutated"

    assert tape.requests[0].uri == "http://callback-returned.test/"
    assert tape.responses[0]["body"]["string"] == b"callback-returned"


def test_append_request_callback_rejection_adds_nothing():
    tape = Cassette("tape", before_record_request=lambda request: None)
    tape.append(make_request(), make_response())
    assert len(tape) == 0
    assert tape.play_count == 0
    assert tape.data == []


def test_append_response_callback_rejection_adds_nothing():
    tape = Cassette("tape", before_record_response=lambda response: None)
    tape.append(make_request(), make_response())
    assert len(tape) == 0
    assert tape.play_count == 0


class _CallbackBoom(RuntimeError):
    pass


@pytest.mark.parametrize(
    "callback_kind",
    ["request", "response"],
)
def test_append_callback_exception_propagates_and_adds_nothing(callback_kind):
    def boom(request_or_response):
        raise _CallbackBoom("callback failed")

    kwargs = {}
    if callback_kind == "request":
        kwargs["before_record_request"] = boom
    else:
        kwargs["before_record_response"] = boom

    tape = Cassette("tape", **kwargs)
    with pytest.raises(_CallbackBoom, match="callback failed"):
        tape.append(make_request(), make_response())
    assert len(tape) == 0
    assert tape.data == []
    assert not tape.dirty


# ---------------------------------------------------------------------------
# Delivery APIs hand out independent mutable copies
# ---------------------------------------------------------------------------


def test_requests_and_responses_are_independent_mutable_copies():
    tape = Cassette("tape")
    tape.append(
        make_request(headers={"X-List": ["a", "b"]}),
        make_response(b"one", headers={"X-List": ["a", "b"]}),
    )
    tape.append(
        make_request(uri="http://example.test/two"),
        make_response(b"two", headers={"X-List": ["c"]}),
    )

    requests_a = tape.requests
    requests_b = tape.requests
    responses_a = tape.responses
    responses_b = tape.responses

    assert requests_a is not requests_b
    assert requests_a[0] is not requests_b[0]
    assert responses_a is not responses_b
    assert responses_a[0] is not responses_b[0]

    # Mutating nested containers of one delivery ...
    requests_a[0].headers["X-List"] = "changed"
    requests_a[0].headers["X-New"] = "new"
    responses_a[0]["headers"]["X-List"] = ["changed"]
    responses_a[0]["headers"]["X-New"] = ["new"]
    responses_a[0]["body"]["string"] = b"changed-body"

    # ... must not reach the tape or another delivery.
    assert tape.requests[0].headers["X-List"] == "a"
    assert "X-New" not in tape.requests[0].headers
    assert tape.responses[0]["headers"]["X-List"] == ["a", "b"]
    assert "X-New" not in tape.responses[0]["headers"]
    assert tape.responses[0]["body"]["string"] == b"one"
    assert requests_b[0].headers["X-List"] == "a"
    assert "X-New" not in requests_b[0].headers
    assert responses_b[0]["headers"]["X-List"] == ["a", "b"]
    assert responses_b[0]["body"]["string"] == b"one"

    # The second interaction is untouched as well.
    assert tape.responses[1]["body"]["string"] == b"two"


def test_responses_of_returns_isolated_copies():
    tape = Cassette("tape")
    request = make_request()
    tape.append(request, make_response(b"r1"))
    tape.append(request, make_response(b"r2"))

    first = tape.responses_of(make_request())
    second = tape.responses_of(make_request())
    assert [r["body"]["string"] for r in first] == [b"r1", b"r2"]
    assert first is not second
    assert first[0] is not second[0]
    assert first[0] is not tape.responses[0]

    first[0]["body"]["string"] = b"mutated"
    first[0]["headers"]["X-Mut"] = ["1"]
    again = tape.responses_of(make_request())
    assert again[0]["body"]["string"] == b"r1"
    assert "X-Mut" not in again[0]["headers"]
    assert tape.responses[0]["body"]["string"] == b"r1"


def test_play_response_returns_isolated_copy_and_counts_once():
    tape = Cassette("tape")
    tape.append(make_request(), make_response(b"played"))

    delivered = tape.play_response(make_request())
    assert delivered["body"]["string"] == b"played"
    assert delivered is not tape.responses[0]
    delivered["body"]["string"] = b"mutated"
    delivered["headers"]["X-Mut"] = ["1"]

    assert tape.responses[0]["body"]["string"] == b"played"
    assert "X-Mut" not in tape.responses[0]["headers"]
    assert tape.play_count == 1

    tape.rewind()
    redelivered = tape.play_response(make_request())
    assert redelivered is not delivered
    assert redelivered["body"]["string"] == b"played"


def test_find_requests_with_most_matches_returns_mutable_isolated_requests():
    tape = Cassette("tape", match_on=(method_matcher, uri_matcher))
    tape.append(make_request(uri="http://example.test/one"), make_response(b"1"))
    tape.append(make_request(uri="http://example.test/two"), make_response(b"2"))

    best = tape.find_requests_with_most_matches(make_request(uri="http://example.test/one"))
    assert len(best) == 1
    matched_request, successes, fails = best[0]
    assert matched_request.uri == "http://example.test/one"
    assert "uri" in successes and "method" in successes
    assert fails == []

    matched_request.uri = "http://mutated.test/"
    matched_request.headers["X-Mut"] = "x"

    fresh = tape.find_requests_with_most_matches(
        make_request(uri="http://example.test/one"),
    )
    assert fresh[0][0].uri == "http://example.test/one"
    assert "X-Mut" not in fresh[0][0].headers
    assert tape.requests[0].uri == "http://example.test/one"
    assert "X-Mut" not in tape.requests[0].headers

    # Each call delivers a distinct request object.
    other = tape.find_requests_with_most_matches(make_request(uri="http://example.test/one"))
    assert other[0][0] is not fresh[0][0]


# ---------------------------------------------------------------------------
# Matcher chain mutation visibility and isolation
# ---------------------------------------------------------------------------


def test_later_matcher_sees_earlier_matcher_changes_on_same_pair_only():
    observations = []

    def first_matcher(r1, r2):
        r1.headers["X-Chain"] = "by-first"
        r2.headers["X-Chain"] = "stored-by-first"
        observations.append(("first", r1.headers.get("X-Chain"), r2.headers.get("X-Chain")))
        return True

    def second_matcher(r1, r2):
        # The same pair copies are shared across the chain.
        assert r1.headers.get("X-Chain") == "by-first"
        assert r2.headers.get("X-Chain") == "stored-by-first"
        r1.uri = "http://changed-by-second/"
        return True

    tape = Cassette("tape", match_on=(first_matcher, second_matcher))
    stored = make_request(uri="http://pair.test/", headers={"X-Original": "1"})
    tape.append(stored, make_response(b"chain"))

    incoming = make_request(uri="http://pair.test/")
    response = tape.play_response(incoming)
    assert response["body"]["string"] == b"chain"

    # Matcher mutations stayed inside the per-pair copies.
    assert incoming.uri == "http://pair.test/"
    assert "X-Chain" not in incoming.headers
    assert stored.uri == "http://pair.test/"
    assert "X-Chain" not in stored.headers
    canonical = tape.requests[0]
    assert canonical.uri == "http://pair.test/"
    assert "X-Chain" not in canonical.headers

    # A second call starts from clean copies again.
    tape.rewind()
    tape.play_response(make_request(uri="http://pair.test/"))
    assert observations[-1] == ("first", "by-first", "stored-by-first")
    assert tape.requests[0].uri == "http://pair.test/"


def test_matcher_mutations_do_not_carry_between_pairs():
    seen_stored_tags = []

    def mutating_matcher(r1, r2):
        # Every pair must receive a pristine stored copy.
        seen_stored_tags.append(r2.headers.get("X-PairTag"))
        r2.headers["X-PairTag"] = "tagged"
        return True

    tape = Cassette("tape", match_on=(mutating_matcher,))
    tape.append(make_request(uri="http://pair.test/0"), make_response(b"0"))
    tape.append(make_request(uri="http://pair.test/1"), make_response(b"1"))

    # responses_of evaluates every stored pair in one call.
    responses = tape.responses_of(make_request(uri="http://pair.test/"))
    assert [r["body"]["string"] for r in responses] == [b"0", b"1"]
    assert seen_stored_tags == [None, None]
    for stored in tape.requests:
        assert "X-PairTag" not in stored.headers


class _MatcherBoom(RuntimeError):
    pass


def test_matcher_exception_mutations_do_not_leak_and_count_unchanged():
    def exploding_matcher(r1, r2):
        r1.uri = "http://mutated-by-matcher.test/"
        r2.headers["X-Boom"] = ["leak"]
        raise _MatcherBoom("matcher exploded")

    tape = Cassette("tape", match_on=(exploding_matcher,))
    stored = make_request(uri="http://stored.test/")
    tape.append(stored, make_response(b"x"))
    incoming = make_request(uri="http://incoming.test/")

    with pytest.raises(_MatcherBoom, match="matcher exploded"):
        tape.play_response(incoming)

    assert tape.play_count == 0
    assert tape.play_counts == {}
    assert incoming.uri == "http://incoming.test/"
    assert "X-Boom" not in incoming.headers
    assert stored.uri == "http://stored.test/"
    assert "X-Boom" not in stored.headers
    canonical = tape.requests[0]
    assert canonical.uri == "http://stored.test/"
    assert "X-Boom" not in canonical.headers

    # The same isolation applies through responses_of.
    with pytest.raises(_MatcherBoom):
        tape.responses_of(incoming)
    assert tape.play_count == 0


def test_failing_assertion_matcher_still_misses_without_count():
    def strict_uri_matcher(r1, r2):
        if r1.uri != r2.uri:
            raise AssertionError(f"{r1.uri} != {r2.uri}")

    tape = Cassette("tape", match_on=(strict_uri_matcher,))
    tape.append(make_request(uri="http://stored.test/"), make_response(b"x"))

    with pytest.raises(UnhandledHTTPRequestError):
        tape.play_response(make_request(uri="http://other.test/"))
    assert tape.play_count == 0


# ---------------------------------------------------------------------------
# Concurrency and call semantics
# ---------------------------------------------------------------------------


def test_blocked_matcher_allows_other_play_and_append():
    entered = threading.Event()
    release = threading.Event()

    def blocking_matcher(r1, r2):
        if r1.uri == "http://blocked-live.test/":
            entered.set()
            # Park this matcher until the main thread has exercised the
            # other operations.
            assert release.wait(timeout=10)
        return True

    tape = Cassette("tape", match_on=(blocking_matcher,))
    tape.append(make_request(uri="http://blocked-stored.test/"), make_response(b"blocked"))
    tape.append(make_request(uri="http://other-stored.test/"), make_response(b"other"))

    worker_result = {}
    worker_error = []

    def blocked_play():
        try:
            worker_result["response"] = tape.play_response(
                make_request(uri="http://blocked-live.test/"),
            )
        except BaseException as exc:  # pragma: no cover - reported below
            worker_error.append(exc)

    worker = threading.Thread(target=blocked_play)
    worker.start()
    assert entered.wait(timeout=5)

    # A different play on the same cassette must complete despite the parked
    # matcher (the lock is not held across matcher chains).
    other = tape.play_response(make_request(uri="http://other-live.test/"))
    assert other["body"]["string"] in (b"blocked", b"other")

    # An append on the same cassette must also complete.
    tape.append(make_request(uri="http://concurrent-append.test/"), make_response(b"appended"))
    assert len(tape) == 3

    release.set()
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert worker_error == []
    assert worker_result["response"]["body"]["string"] in (b"blocked", b"other")

    # The appended interaction is usable afterwards; the two earlier
    # entries are already consumed (repeat playback is disabled).
    assert (
        tape.play_response(
            make_request(uri="http://concurrent-append.test/"),
        )["body"]["string"]
        == b"appended"
    )


def test_play_snapshots_interactions_present_at_call_start():
    def appending_matcher(r1, r2):
        if r2.uri == "http://first.test/":
            # Append while this play's matcher chain is running.
            tape.append(
                make_request(uri="http://late.test/"),
                make_response(b"late"),
            )
        return True

    tape = Cassette("tape", match_on=(appending_matcher,))
    tape.append(make_request(uri="http://first.test/"), make_response(b"first"))

    response = tape.play_response(make_request(uri="http://first.test/"))
    assert response["body"]["string"] == b"first"
    assert len(tape) == 2

    # The entry added during the call is a normal playable interaction now.
    late = tape.play_response(make_request(uri="http://late.test/"))
    assert late["body"]["string"] == b"late"


def test_each_entry_runs_chain_once_and_first_playable_hit_wins():
    matcher_calls = []

    def selective_matcher(r1, r2):
        matcher_calls.append(("selective", r2.uri))
        return r2.uri == "http://target.test/"

    def counting_matcher(r1, r2):
        matcher_calls.append(("counting", r2.uri))
        return True

    tape = Cassette("tape", match_on=(selective_matcher, counting_matcher))
    tape.append(make_request(uri="http://entry-0.test/"), make_response(b"zero"))
    tape.append(make_request(uri="http://entry-1.test/"), make_response(b"one"))
    tape.append(make_request(uri="http://target.test/"), make_response(b"target"))

    result = tape.play_response(make_request(uri="http://target.test/"))
    assert result["body"]["string"] == b"target"

    # Every evaluated entry ran each matcher exactly once; the successful
    # entry is the third one, so all three entries were evaluated once.
    selective_calls = [call for call in matcher_calls if call[0] == "selective"]
    assert selective_calls == [
        ("selective", "http://entry-0.test/"),
        ("selective", "http://entry-1.test/"),
        ("selective", "http://target.test/"),
    ]
    assert sum(1 for name, _uri in matcher_calls if name == "counting") == 3
    assert tape.play_counts[2] == 1
    assert tape.play_counts[0] == 0
    assert tape.play_counts[1] == 0


def test_no_repeat_requires_rewind_and_returns_first_still_playable():
    tape = Cassette("tape")
    request = make_request()
    tape.append(request, make_response(b"first"))
    tape.append(request, make_response(b"second"))

    assert tape.play_response(request)["body"]["string"] == b"first"
    assert tape.play_response(request)["body"]["string"] == b"second"
    assert tape.play_count == 2

    with pytest.raises(UnhandledHTTPRequestError):
        tape.play_response(request)
    assert tape.play_count == 2

    tape.rewind()
    assert tape.play_count == 0
    assert tape.play_response(request)["body"]["string"] == b"first"
    assert tape.play_response(request)["body"]["string"] == b"second"


def test_allow_playback_repeats_keeps_returning_matches():
    tape = Cassette("tape", allow_playback_repeats=True)
    request = make_request()
    tape.append(request, make_response(b"again"))
    for _ in range(5):
        assert tape.play_response(request)["body"]["string"] == b"again"
    assert tape.play_count == 5
    assert tape.play_counts[0] == 5


def test_miss_raises_unhandled_and_does_not_increment_counts():
    tape = Cassette("tape")
    tape.append(make_request(uri="http://known.test/"), make_response(b"ok"))
    tape.play_response(make_request(uri="http://known.test/"))

    with pytest.raises(UnhandledHTTPRequestError):
        tape.play_response(make_request(uri="http://unknown.test/"))
    assert tape.play_count == 1
    assert dict(tape.play_counts) == {0: 1}

    with pytest.raises(UnhandledHTTPRequestError):
        tape.responses_of(make_request(uri="http://unknown.test/"))


def test_rewind_and_play_concurrent_stay_consistent():
    tape = Cassette("tape")
    for index in range(12):
        tape.append(
            make_request(uri="http://same.test/"),
            make_response(f"response-{index}".encode()),
        )

    stop = threading.Event()
    errors = []

    def player():
        while not stop.is_set():
            try:
                tape.play_response(make_request(uri="http://same.test/"))
            except UnhandledHTTPRequestError:
                pass
            except BaseException as exc:  # pragma: no cover - failure reporting
                errors.append(exc)

    def rewind_loop():
        while not stop.is_set():
            tape.rewind()

    threads = [threading.Thread(target=player) for _ in range(4)]
    threads += [threading.Thread(target=rewind_loop) for _ in range(2)]
    for thread in threads:
        thread.start()
    threading.Event().wait(0.5)
    stop.set()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert errors == []
    # Counter values are always non-negative integers.
    assert all(count >= 0 for count in tape.play_counts.values())


# ---------------------------------------------------------------------------
# Chunked transfer encoding: stub and http.client playback
# ---------------------------------------------------------------------------


def test_vcr_http_response_dechunks_and_does_not_mutate_input():
    recorded = make_response(CHUNKED_BODY, chunked=True)
    snapshot = copy.deepcopy(recorded)

    response = VCRHTTPResponse(recorded)

    assert response.read() == DECHUNKED_BODY
    assert response.read() == b""  # consumed
    assert response.getheader("Transfer-Encoding") is None
    assert response.headers.get("Transfer-Encoding") is None
    assert response.msg.get("Transfer-Encoding") is None
    info_header_names = {key.lower() for key in response.info().keys()}
    assert "transfer-encoding" not in info_header_names
    assert response.getheaders() and all(
        key.lower() != "transfer-encoding" for key, _value in response.getheaders()
    )

    # The dict the caller passed in keeps the original headers and framing.
    assert recorded == snapshot
    assert recorded["headers"]["Transfer-Encoding"] == ["chunked"]
    assert recorded["body"]["string"] == CHUNKED_BODY


def test_vcr_http_response_with_already_dechunked_body_keeps_body():
    # This is the shape of a cassette produced by VCR's own http.client
    # recording path: http.client already removed the chunk framing while
    # the serialized response still carries the TE header.
    recorded = make_response(b"plain dechunked payload", chunked=True)
    response = VCRHTTPResponse(recorded)
    assert response.read() == b"plain dechunked payload"
    assert response.headers.get("Transfer-Encoding") is None
    assert recorded["headers"]["Transfer-Encoding"] == ["chunked"]
    assert recorded["body"]["string"] == b"plain dechunked payload"


def test_vcr_http_response_non_chunked_unchanged():
    recorded = make_response(b"ordinary", headers={"Content-Length": ["7"]})
    response = VCRHTTPResponse(recorded)
    assert response.read() == b"ordinary"
    assert response.getheader("Content-Length") == "7"
    assert recorded["headers"]["Content-Length"] == ["7"]


@pytest.mark.parametrize("serializer_name", ["yaml", "json"])
def test_http_client_playback_of_chunked_tape_preserves_tape(tmp_path, serializer_name):
    suffix = "yaml" if serializer_name == "yaml" else "json"
    path = tmp_path / f"chunked.{suffix}"
    serializer = yamlserializer if serializer_name == "yaml" else jsonserializer

    # Build a real on-disk cassette through the same save path VCR uses.
    writer = Cassette(str(path), serializer=serializer)
    writer.append(
        make_request(uri="http://chunk.example.com/stream"),
        make_response(CHUNKED_BODY.decode("ascii"), chunked=True),
    )
    writer._save(force=True)

    original_file_bytes = path.read_bytes()
    assert b"Transfer-Encoding" in original_file_bytes
    assert b"chunked" in original_file_bytes

    with vcr.VCR().use_cassette(str(path), serializer=serializer_name) as tape:
        connection = httplib.HTTPConnection("chunk.example.com", 80)
        connection.request("GET", "/stream")
        response = connection.getresponse()

        assert response.read() == DECHUNKED_BODY
        assert response.getheader("Transfer-Encoding") is None
        assert response.headers.get("Transfer-Encoding") is None

        # The live cassette still carries the original headers and body.
        stored_response = tape.responses[0]
        assert stored_response["headers"]["Transfer-Encoding"] == ["chunked"]
        assert stored_response["body"]["string"] == CHUNKED_BODY
        assert tape.play_count == 1

        # Force a save after playback: the persisted tape must still be the
        # original chunked interaction (the old bug deleted TE in place).
        tape._save(force=True)

    assert path.read_bytes() != b""
    reopened = Cassette.load(path=str(path), serializer=serializer)
    reopened_response = reopened.responses[0]
    assert reopened_response["headers"]["Transfer-Encoding"] == ["chunked"]
    assert reopened_response["body"]["string"] == CHUNKED_BODY

    # A second playback from the reopened tape dechunks again and the file
    # remains intact.
    with vcr.VCR().use_cassette(str(path), serializer=serializer_name):
        connection = httplib.HTTPConnection("chunk.example.com", 80)
        connection.request("GET", "/stream")
        response = connection.getresponse()
        assert response.read() == DECHUNKED_BODY
        assert response.getheader("Transfer-Encoding") is None

    assert b"Transfer-Encoding" in path.read_bytes()
    assert CHUNKED_BODY.split(b"\r\n")[0] in path.read_bytes()


def test_yaml_and_json_tapes_open_with_vcr_use_cassette_and_isolate(tmp_path):
    for serializer_name, serializer, suffix in (
        ("yaml", yamlserializer, "yaml"),
        ("json", jsonserializer, "json"),
    ):
        path = tmp_path / f"ordinary.{suffix}"
        tape_writer = Cassette(str(path), serializer=serializer)
        tape_writer.append(
            make_request(uri="http://ordinary.test/"),
            make_response(b"ordinary-body"),
        )
        tape_writer._save(force=True)

        with vcr.VCR().use_cassette(str(path), serializer=serializer_name) as tape:
            assert len(tape) == 1
            delivered = tape.play_response(make_request(uri="http://ordinary.test/"))
            assert delivered["body"]["string"] == b"ordinary-body"
            delivered["body"]["string"] = b"corrupt"
            delivered["headers"]["X-Mut"] = ["1"]
            assert tape.responses[0]["body"]["string"] == b"ordinary-body"
            assert "X-Mut" not in tape.responses[0]["headers"]


def test_json_cassette_file_is_valid_json(tmp_path):
    path = tmp_path / "tape.json"
    tape = Cassette(str(path), serializer=jsonserializer)
    tape.append(make_request(), make_response(b"json-body"))
    tape._save(force=True)
    data = json.loads(path.read_text())
    assert data["version"] == 1
    assert data["interactions"][0]["response"]["body"]["string"] == "json-body"


def test_yaml_cassette_file_is_valid_yaml(tmp_path):
    path = tmp_path / "tape.yaml"
    tape = Cassette(str(path), serializer=yamlserializer)
    tape.append(make_request(), make_response(b"yaml-body"))
    tape._save(force=True)
    data = yaml.safe_load(path.read_text())
    assert data["version"] == 1
    assert data["interactions"][0]["response"]["body"]["string"] == "yaml-body"
