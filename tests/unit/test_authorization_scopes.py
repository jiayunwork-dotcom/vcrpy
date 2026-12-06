"""Tests for ``authorization_scopes`` identity isolation.

These tests exercise the public ``vcr.use_cassette`` / ``Cassette`` API with
YAML and JSON cassette files on disk. They do not perform any network access:
requests and responses are fed to the cassette directly and the recorded files
are reloaded to verify identity persistence and replay partitioning.
"""

import json
from pathlib import Path

import pytest
import yaml

import vcr
from vcr.cassette import Cassette
from vcr.errors import UnhandledHTTPRequestError
from vcr.matchers import headers as headers_matcher
from vcr.matchers import method as method_matcher
from vcr.matchers import uri as uri_matcher
from vcr.request import Request
from vcr.serializers import jsonserializer, yamlserializer

ALICE_V1 = "Bearer alice-secret-v1"
ALICE_V2 = "Bearer alice-secret-v2"
BOB = "Bearer bob-secret"
CAROL_OLD = "Bearer carol-old"
CAROL_NEW = "Bearer carol-new"
CAROL_ROTATED = "Bearer carol-rotated"
EVIL = "Bearer evil-secret"

URL = "http://example.test/api/things"


def make_request(uri=URL, authorization=None, headers=None, method="GET"):
    request_headers = dict(headers or {})
    if authorization is not None:
        request_headers["Authorization"] = authorization
    return Request(method, uri, "", request_headers)


def make_response(body):
    if isinstance(body, str):
        body = body.encode("utf-8")
    return {
        "status": {"code": 200, "message": "OK"},
        "headers": {"Content-Type": ["application/json"]},
        "body": {"string": body},
    }


def load_yaml_interactions(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["interactions"]


# ---------------------------------------------------------------------------
# Parameter validation and snapshot semantics
# ---------------------------------------------------------------------------


def test_authorization_scopes_defaults_to_disabled():
    cassette = Cassette("whatever")
    assert cassette.authorization_scopes is None
    assert cassette.authorization_isolation is False


@pytest.mark.parametrize(
    "bad_mapping",
    [
        ["not", "a", "mapping"],
        ("Bearer x", "alice"),
        "Bearer x: alice",
        123,
    ],
)
def test_invalid_authorization_scopes_raise_value_error(tmp_path, bad_mapping):
    path = str(tmp_path.joinpath("cassette.yaml"))
    with pytest.raises(ValueError):
        with vcr.use_cassette(path, authorization_scopes=bad_mapping):
            pass


@pytest.mark.parametrize(
    "bad_mapping",
    [
        {"": "alice"},
        {ALICE_V1: ""},
        {1: "alice"},
        {b"Bearer x": "alice"},
        {ALICE_V1: 1},
        {ALICE_V1: None},
        {ALICE_V1: ["alice"]},
    ],
)
def test_malformed_mapping_entries_raise_value_error(bad_mapping):
    with pytest.raises(ValueError):
        Cassette("whatever", authorization_scopes=bad_mapping)


def test_whitespace_only_identity_name_is_a_non_empty_string():
    # The spec only requires non-empty strings; whitespace is a valid public
    # identity name (callers choose readable names).
    cassette = Cassette("whatever", authorization_scopes={ALICE_V1: "  "})
    assert cassette.authorization_scopes == {ALICE_V1: "  "}


def test_empty_mapping_is_valid_and_enables_isolation():
    cassette = Cassette("whatever", authorization_scopes={})
    assert cassette.authorization_scopes == {}
    assert cassette.authorization_isolation is True


def test_multiple_keys_can_share_one_identity_name():
    mapping = {CAROL_OLD: "carol", CAROL_NEW: "carol"}
    cassette = Cassette("whatever", authorization_scopes=mapping)
    assert cassette.authorization_scopes == mapping


def test_mapping_is_snapshotted_at_context_entry(tmp_path):
    path = str(tmp_path.joinpath("snapshot.yaml"))
    mapping = {ALICE_V1: "alice"}
    with vcr.use_cassette(path, authorization_scopes=mapping) as cassette:
        mapping[ALICE_V1] = "mutated"
        mapping["Bearer added"] = "intruder"
        assert cassette.authorization_scopes == {ALICE_V1: "alice"}
    # The caller's dict itself is of course left as-is; the cassette kept a
    # private snapshot taken when the context was entered.
    assert mapping[ALICE_V1] == "mutated"


def test_vcr_constructor_default_and_per_use_override(tmp_path):
    default_vcr = vcr.VCR(authorization_scopes={ALICE_V1: "default-id"})
    path = str(tmp_path.joinpath("default.yaml"))
    with default_vcr.use_cassette(path) as cassette:
        assert cassette.authorization_scopes == {ALICE_V1: "default-id"}

    with default_vcr.use_cassette(path, authorization_scopes={ALICE_V2: "override-id"}) as cassette:
        assert cassette.authorization_scopes == {ALICE_V2: "override-id"}

    with default_vcr.use_cassette(path, authorization_scopes=None) as cassette:
        assert cassette.authorization_scopes is None
        assert cassette.authorization_isolation is False


# ---------------------------------------------------------------------------
# YAML round trip: identity partitioning, persistence and rotated credentials
# ---------------------------------------------------------------------------

YAML_MAPPING_V1 = {
    ALICE_V1: "alice",
    BOB: "bob",
    CAROL_OLD: "carol",
    CAROL_NEW: "carol",
}

YAML_MAPPING_V2 = {
    ALICE_V2: "alice",  # rotated credential, same public identity
    BOB: "bob",
    CAROL_ROTATED: "carol",  # yet another credential for carol
}


def _record_scoped_yaml(path):
    with vcr.use_cassette(path, authorization_scopes=YAML_MAPPING_V1) as cassette:
        cassette.append(make_request(authorization=ALICE_V1), make_response("alice-1"))
        cassette.append(make_request(authorization=BOB), make_response("bob-1"))
        cassette.append(make_request(authorization=ALICE_V1), make_response("alice-2"))
        cassette.append(make_request(), make_response("anon-1"))
        cassette.append(make_request(authorization=CAROL_OLD), make_response("carol-1"))
        cassette.append(make_request(authorization=CAROL_NEW), make_response("carol-2"))
    return cassette


def test_yaml_cassette_strips_header_and_persists_identity_labels(tmp_path):
    path = str(tmp_path.joinpath("scoped.yaml"))
    _record_scoped_yaml(path)

    raw = Path(path).read_text(encoding="utf-8")
    for secret in (ALICE_V1, BOB, CAROL_OLD, CAROL_NEW):
        assert secret not in raw
    assert "alice" in raw and "bob" in raw and "carol" in raw
    assert "authorization_scopes" in raw

    interactions = load_yaml_interactions(path)
    assert [item["authorization_scope"] for item in interactions] == [
        "alice",
        "bob",
        "alice",
        None,
        "carol",
        "carol",
    ]
    for item in interactions:
        header_names = {str(key).lower() for key in item["request"]["headers"]}
        assert "authorization" not in header_names
    marker = yaml.safe_load(raw)["authorization_scopes"]
    assert marker == {"enabled": True}


def test_yaml_reopen_partitions_by_identity_with_rotated_credentials(tmp_path):
    path = str(tmp_path.joinpath("scoped.yaml"))
    _record_scoped_yaml(path)

    with vcr.use_cassette(path, authorization_scopes=YAML_MAPPING_V2) as cassette:
        assert len(cassette) == 6
        assert cassette.rewound is True

        alice = make_request(authorization=ALICE_V2)
        bob = make_request(authorization=BOB)
        anon = make_request()
        carol = make_request(authorization=CAROL_ROTATED)

        assert cassette.can_play_response_for(alice) is True
        assert cassette.can_play_response_for(bob) is True
        assert cassette.can_play_response_for(anon) is True
        # can_play must not consume the entry
        assert cassette.play_count == 0

        assert cassette.play_response(alice)["body"]["string"] == b"alice-1"
        assert cassette.play_response(bob)["body"]["string"] == b"bob-1"
        assert cassette.play_response(alice)["body"]["string"] == b"alice-2"
        assert cassette.play_response(anon)["body"]["string"] == b"anon-1"
        assert cassette.play_response(carol)["body"]["string"] == b"carol-1"
        assert cassette.play_response(carol)["body"]["string"] == b"carol-2"
        assert cassette.play_count == 6

        # All entries of every identity are now consumed.
        with pytest.raises(UnhandledHTTPRequestError):
            cassette.play_response(alice)

    # Reopening starts every identity from its first recording entry again.
    with vcr.use_cassette(path, authorization_scopes=YAML_MAPPING_V2) as cassette:
        alice_again = cassette.play_response(make_request(authorization=ALICE_V2))
        assert alice_again["body"]["string"] == b"alice-1"
        carol_again = cassette.play_response(make_request(authorization=CAROL_ROTATED))
        assert carol_again["body"]["string"] == b"carol-1"


def test_rewind_restarts_each_identity_independently(tmp_path):
    path = str(tmp_path.joinpath("rewind.yaml"))
    with vcr.use_cassette(path, authorization_scopes={ALICE_V1: "alice", BOB: "bob"}) as cassette:
        cassette.append(make_request(authorization=ALICE_V1), make_response("alice-1"))
        cassette.append(make_request(authorization=BOB), make_response("bob-1"))
        cassette.append(make_request(authorization=ALICE_V1), make_response("alice-2"))

    with vcr.use_cassette(path, authorization_scopes={ALICE_V2: "alice", BOB: "bob"}) as cassette:
        alice = make_request(authorization=ALICE_V2)
        bob = make_request(authorization=BOB)
        assert cassette.play_response(alice)["body"]["string"] == b"alice-1"
        assert cassette.play_response(bob)["body"]["string"] == b"bob-1"
        assert cassette.play_response(alice)["body"]["string"] == b"alice-2"
        cassette.rewind()
        assert cassette.play_response(alice)["body"]["string"] == b"alice-1"
        assert cassette.play_response(bob)["body"]["string"] == b"bob-1"


def test_allow_playback_repeats_works_per_identity(tmp_path):
    path = str(tmp_path.joinpath("repeats.yaml"))
    with vcr.use_cassette(path, authorization_scopes={ALICE_V1: "alice"}) as cassette:
        cassette.append(make_request(authorization=ALICE_V1), make_response("alice-only"))
        cassette.append(make_request(), make_response("anon-only"))

    cassette = Cassette.load(
        path=path,
        authorization_scopes={ALICE_V2: "alice"},
        allow_playback_repeats=True,
    )
    alice = make_request(authorization=ALICE_V2)
    anon = make_request()
    for _ in range(5):
        assert cassette.play_response(alice)["body"]["string"] == b"alice-only"
    assert cassette.play_counts[0] == 5
    assert cassette.play_response(anon)["body"]["string"] == b"anon-only"
    assert cassette.play_counts[1] == 1


# ---------------------------------------------------------------------------
# Anonymous identity
# ---------------------------------------------------------------------------


def test_anonymous_identity_is_isolated_from_named_identities(tmp_path):
    path = str(tmp_path.joinpath("anon.yaml"))
    with vcr.use_cassette(path, authorization_scopes={ALICE_V1: "alice"}) as cassette:
        # Same URL for both identities; only the Authorization header differs.
        cassette.append(make_request(authorization=ALICE_V1), make_response("alice"))
        cassette.append(make_request(), make_response("anonymous"))

    with vcr.use_cassette(path, authorization_scopes={ALICE_V2: "alice"}) as cassette:
        assert cassette.play_response(make_request(authorization=ALICE_V2))["body"]["string"] == b"alice"
        assert cassette.play_response(make_request())["body"]["string"] == b"anonymous"
        # An anonymous lookup must not see the named entry and vice versa.
        assert len(cassette.responses_of(make_request())) == 1
        assert cassette.responses_of(make_request(authorization=ALICE_V2))[0]["body"]["string"] == b"alice"


def test_empty_mapping_only_allows_anonymous(tmp_path):
    path = str(tmp_path.joinpath("empty.yaml"))
    with vcr.use_cassette(path, authorization_scopes={}) as cassette:
        cassette.append(make_request(), make_response("anon"))

    with vcr.use_cassette(path, authorization_scopes={}) as cassette:
        assert cassette.play_response(make_request())["body"]["string"] == b"anon"
        counts_after_anon_play = dict(cassette.play_counts)
        with pytest.raises(ValueError) as exc_info:
            cassette.can_play_response_for(make_request(authorization=EVIL))
        assert EVIL not in str(exc_info.value)
        # The rejected headed request must not consume any entry.
        assert dict(cassette.play_counts) == counts_after_anon_play


# ---------------------------------------------------------------------------
# Unmapped headers and miss errors
# ---------------------------------------------------------------------------


def test_unmapped_authorization_raises_value_error_without_consumption(tmp_path):
    path = str(tmp_path.joinpath("unmapped.yaml"))
    with vcr.use_cassette(path, authorization_scopes={ALICE_V1: "alice"}) as cassette:
        cassette.append(make_request(authorization=ALICE_V1), make_response("alice"))

    cassette = Cassette.load(path=path, authorization_scopes={ALICE_V1: "alice"})
    evil_request = make_request(authorization=EVIL)

    for call in (
        lambda: cassette.can_play_response_for(evil_request),
        lambda: cassette.play_response(evil_request),
        lambda: cassette.responses_of(evil_request),
        lambda: cassette.append(evil_request, make_response("x")),
        lambda: cassette.find_requests_with_most_matches(evil_request),
    ):
        with pytest.raises(ValueError) as exc_info:
            call()
        message = str(exc_info.value)
        assert EVIL not in message
        assert ALICE_V1 not in message

    assert cassette.play_counts == {}
    assert len(cassette) == 1  # the rejected append did not add anything


def test_mapped_identity_without_entry_raises_unhandled_error(tmp_path):
    path = str(tmp_path.joinpath("missing.yaml"))
    with vcr.use_cassette(path, authorization_scopes={ALICE_V1: "alice", BOB: "bob"}) as cassette:
        cassette.append(make_request(authorization=ALICE_V1, uri=URL), make_response("alice"))

    cassette = Cassette.load(path=path, authorization_scopes={ALICE_V2: "alice", BOB: "bob"})
    bob_request = make_request(authorization=BOB)  # bob has no recorded entries
    other_path = make_request(authorization=ALICE_V2, uri="http://example.test/other")

    with pytest.raises(UnhandledHTTPRequestError) as exc_info:
        cassette.play_response(bob_request)
    assert BOB not in str(exc_info.value)

    with pytest.raises(UnhandledHTTPRequestError):
        cassette.responses_of(bob_request)

    with pytest.raises(UnhandledHTTPRequestError) as exc_info:
        cassette.play_response(other_path)
    assert ALICE_V2 not in str(exc_info.value)


def test_failed_play_does_not_consume_entry(tmp_path):
    path = str(tmp_path.joinpath("consume.yaml"))
    with vcr.use_cassette(path, authorization_scopes={ALICE_V1: "alice"}) as cassette:
        cassette.append(make_request(authorization=ALICE_V1), make_response("one"))
        cassette.append(make_request(authorization=ALICE_V1), make_response("two"))

    cassette = Cassette.load(path=path, authorization_scopes={ALICE_V2: "alice"})
    alice = make_request(authorization=ALICE_V2)
    assert cassette.play_response(alice)["body"]["string"] == b"one"
    assert cassette.play_response(alice)["body"]["string"] == b"two"
    with pytest.raises(UnhandledHTTPRequestError):
        cassette.play_response(alice)
    assert sum(cassette.play_counts.values()) == 2
    cassette.rewind()
    assert cassette.play_response(alice)["body"]["string"] == b"one"


# ---------------------------------------------------------------------------
# Header name case insensitivity and verbatim value lookup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("header_name", ["Authorization", "authorization", "AUTHORIZATION", "AuThOrIzAtIoN"])
def test_authorization_header_name_matching_is_case_insensitive(header_name):
    cassette = Cassette("whatever", authorization_scopes={ALICE_V1: "alice"})
    request = Request("GET", URL, "", {header_name: ALICE_V1})
    assert cassette._scope_for(request) == "alice"


@pytest.mark.parametrize(
    "near_miss",
    [
        ALICE_V1.lower(),
        "Bearer  alice-secret-v1",  # doubled space
        ALICE_V1 + " ",
        " " + ALICE_V1,
        "Bearer alice-secret-v1x",
    ],
)
def test_authorization_value_lookup_is_verbatim(near_miss):
    cassette = Cassette("whatever", authorization_scopes={ALICE_V1: "alice"})
    request = make_request(authorization=near_miss)
    with pytest.raises(ValueError):
        cassette._scope_for(request)


def test_bytes_authorization_value_is_matched_as_latin1():
    # Some stdlib/urllib call paths hand VCR bytes header names/values.
    cassette = Cassette("whatever", authorization_scopes={ALICE_V1: "alice"})
    request = Request("GET", URL, "", {b"Authorization": ALICE_V1.encode("latin-1")})
    assert cassette._scope_for(request) == "alice"


# ---------------------------------------------------------------------------
# Filters and matchers only see the stripped request
# ---------------------------------------------------------------------------


def test_filters_and_matchers_receive_stripped_request_and_original_is_kept(tmp_path):
    path = str(tmp_path.joinpath("filters.yaml"))
    seen_by_filter = []
    seen_by_matcher = []

    def before_record(request):
        seen_by_filter.append({str(k).lower(): v for k, v in request.headers.items()})
        return request

    def observing_matcher(r1, r2):
        seen_by_matcher.append(
            (
                {str(k).lower(): v for k, v in r1.headers.items()},
                {str(k).lower(): v for k, v in r2.headers.items()},
            ),
        )
        return r1.method == r2.method and r1.uri == r2.uri

    cassette = Cassette(
        path=path,
        authorization_scopes={ALICE_V1: "alice"},
        before_record_request=before_record,
        match_on=(observing_matcher,),
    )
    recorded = make_request(authorization=ALICE_V1)
    cassette.append(recorded, make_response("alice"))

    incoming = make_request(authorization=ALICE_V1)
    response = cassette.play_response(incoming)
    assert response["body"]["string"] == b"alice"

    assert seen_by_filter
    assert all("authorization" not in headers for headers in seen_by_filter)
    assert seen_by_matcher
    for r1_headers, r2_headers in seen_by_matcher:
        assert "authorization" not in r1_headers
        assert "authorization" not in r2_headers
    # The caller's request objects must keep the original header so the real
    # transport can send it when a miss triggers a real request.
    assert incoming.headers["Authorization"] == ALICE_V1
    assert recorded.headers["Authorization"] == ALICE_V1
    # The request actually stored in the cassette is the stripped copy.
    stored_request = cassette.requests[0]
    assert stored_request.authorization_scope == "alice"
    assert "authorization" not in {str(k).lower() for k in stored_request.headers}


def test_standard_headers_matcher_does_not_see_authorization(tmp_path):
    path = str(tmp_path.joinpath("headers_matcher.yaml"))
    with vcr.use_cassette(
        path,
        authorization_scopes={ALICE_V1: "alice"},
        match_on=["method", "uri", "headers"],
    ) as cassette:
        cassette.append(make_request(authorization=ALICE_V1, headers={"X-Trace": "1"}), make_response("ok"))

    with vcr.use_cassette(
        path,
        authorization_scopes={ALICE_V2: "alice"},
        match_on=["method", "uri", "headers"],
    ) as cassette:
        # Rotated credential differs, but both requests are stripped before the
        # headers matcher runs, so the recorded and incoming header sets match.
        assert (
            cassette.play_response(
                make_request(authorization=ALICE_V2, headers={"X-Trace": "1"}),
            )["body"]["string"]
            == b"ok"
        )


# ---------------------------------------------------------------------------
# Miss diagnostics stay inside the identity and never leak secrets
# ---------------------------------------------------------------------------


def test_diagnostics_only_consider_same_identity_and_hide_secret(tmp_path):
    path = str(tmp_path.joinpath("diag.yaml"))
    with vcr.use_cassette(path, authorization_scopes={ALICE_V1: "alice", BOB: "bob"}) as cassette:
        cassette.append(make_request(authorization=ALICE_V1, uri=URL + "/known"), make_response("a"))
        cassette.append(make_request(authorization=BOB, uri=URL + "/bob"), make_response("b"))

    cassette = Cassette.load(
        path=path,
        authorization_scopes={ALICE_V1: "alice", BOB: "bob"},
        match_on=(method_matcher, uri_matcher, headers_matcher),
    )
    missing = make_request(authorization=ALICE_V1, uri=URL + "/missing")
    best = cassette.find_requests_with_most_matches(missing)

    assert len(best) == 1
    assert best[0][0].uri == URL + "/known"
    diagnostic_blob = repr(best)
    assert ALICE_V1 not in diagnostic_blob
    assert BOB not in diagnostic_blob


# ---------------------------------------------------------------------------
# Format mismatch validation at context entry
# ---------------------------------------------------------------------------


def _write_legacy_cassette(path):
    cassette = Cassette(path)
    cassette.append(make_request(authorization=ALICE_V1), make_response("legacy"))
    cassette._save()
    return Path(path).read_bytes()


@pytest.mark.parametrize(
    "serializer_name,serializer,filename",
    [
        ("yaml", yamlserializer, "legacy.yaml"),
        ("json", jsonserializer, "legacy.json"),
    ],
)
def test_isolation_enabled_rejects_legacy_cassette(tmp_path, serializer_name, serializer, filename):
    path = str(tmp_path.joinpath(filename))
    legacy = Cassette(path, serializer=serializer)
    legacy.append(make_request(authorization=ALICE_V1), make_response("legacy"))
    legacy._save()
    before = Path(path).read_bytes()

    with pytest.raises(ValueError) as exc_info:
        with vcr.use_cassette(
            path,
            serializer=serializer_name,
            authorization_scopes={ALICE_V1: "alice"},
        ):
            pass
    assert "authorization_scopes" in str(exc_info.value)
    assert Path(path).read_bytes() == before


def test_isolation_disabled_rejects_scoped_cassette(tmp_path):
    path = str(tmp_path.joinpath("scoped.yaml"))
    _record_scoped_yaml(path)
    before = Path(path).read_bytes()

    with pytest.raises(ValueError):
        with vcr.use_cassette(path):
            pass
    with pytest.raises(ValueError):
        with vcr.use_cassette(path, authorization_scopes=None):
            pass
    assert Path(path).read_bytes() == before


def test_legacy_cassette_works_without_option_or_none(tmp_path):
    path = str(tmp_path.joinpath("legacy.yaml"))
    _write_legacy_cassette(path)

    with vcr.use_cassette(path) as cassette:
        assert len(cassette) == 1
        assert cassette.play_response(make_request(authorization=ALICE_V1))["body"]["string"] == b"legacy"

    with vcr.use_cassette(path, authorization_scopes=None) as cassette:
        assert cassette.authorization_isolation is False
        assert len(cassette) == 1


def test_nonexistent_path_with_invalid_mapping_still_raises_at_entry(tmp_path):
    path = str(tmp_path.joinpath("does-not-exist.yaml"))
    with pytest.raises(ValueError):
        with vcr.use_cassette(path, authorization_scopes={"": "alice"}):
            pass
    assert not Path(path).exists()


# ---------------------------------------------------------------------------
# JSON serializer parity
# ---------------------------------------------------------------------------


def test_json_cassette_isolation_roundtrip(tmp_path):
    path = str(tmp_path.joinpath("scoped.json"))
    mapping_v1 = {"Bearer json-alice-token": "alice", "Bearer json-bob-token": "bob"}
    with vcr.use_cassette(path, serializer="json", authorization_scopes=mapping_v1) as cassette:
        cassette.append(
            make_request(authorization="Bearer json-alice-token"),
            make_response("response-alice"),
        )
        cassette.append(
            make_request(authorization="Bearer json-bob-token"),
            make_response("response-bob"),
        )
        cassette.append(make_request(), make_response("response-anon"))

    raw = Path(path).read_text(encoding="utf-8")
    assert "Bearer json-alice-token" not in raw
    assert "Bearer json-bob-token" not in raw
    data = json.loads(raw)
    assert data["authorization_scopes"] == {"enabled": True}
    assert [item["authorization_scope"] for item in data["interactions"]] == ["alice", "bob", None]
    for item in data["interactions"]:
        assert "authorization" not in {str(k).lower() for k in item["request"]["headers"]}

    mapping_v2 = {"Bearer json-alice-rotated": "alice", "Bearer json-bob-token": "bob"}
    with vcr.use_cassette(path, serializer="json", authorization_scopes=mapping_v2) as cassette:
        assert (
            cassette.play_response(
                make_request(authorization="Bearer json-alice-rotated"),
            )["body"]["string"]
            == b"response-alice"
        )
        assert (
            cassette.play_response(
                make_request(authorization="Bearer json-bob-token"),
            )["body"]["string"]
            == b"response-bob"
        )
        assert cassette.play_response(make_request())["body"]["string"] == b"response-anon"

    with pytest.raises(ValueError):
        with vcr.use_cassette(path, serializer="json"):
            pass
