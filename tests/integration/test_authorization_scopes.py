"""End-to-end tests for ``authorization_scopes`` isolation.

These use the repository's ``httpbin`` pytest fixture (a local HTTP server)
and the ``requests`` transport, mirroring the style of ``test_filter.py``.
They cover the workflow described for handing a shared cassette to another
test group: the Authorization header is removed from the recorded requests but
identity partitioning keeps same-URL credentials from mixing during replay.
"""

import base64
import json
from pathlib import Path

import pytest
import requests
import yaml

import vcr


def basic_authorization(user, password):
    token = base64.b64encode(f"{user}:{password}".encode("ascii")).decode("ascii")
    return f"Basic {token}"


def _header_value_ci(headers, name):
    for key, value in headers.items():
        if str(key).lower() == name.lower():
            return value
    return None


def _request_headers_without_authorization(path, serializer):
    raw = Path(path).read_text(encoding="utf-8")
    if serializer == "json":
        interactions = json.loads(raw)["interactions"]
    else:
        interactions = yaml.safe_load(raw)["interactions"]
    header_names = []
    for interaction in interactions:
        header_names.extend(str(key).lower() for key in interaction["request"]["headers"])
    return raw, interactions, header_names


@pytest.mark.parametrize("serializer", ["yaml", "json"])
def test_authorization_scopes_separate_same_url_identities(httpbin, tmp_path, serializer):
    suffix = "yaml" if serializer == "yaml" else "json"
    cassette_path = str(tmp_path.joinpath(f"identity-isolation.{suffix}"))
    url = httpbin.url + "/basic-auth/user/passwd"

    valid_header = basic_authorization("user", "passwd")
    invalid_header = basic_authorization("user", "wrong-password")
    scopes = {valid_header: "valid-user", invalid_header: "invalid-user"}

    # Record both identities against the exact same URL. The valid credential
    # yields 200, the wrong one yields 401.
    with vcr.use_cassette(
        cassette_path,
        serializer=serializer,
        authorization_scopes=scopes,
    ) as cassette:
        valid_response = requests.get(url, headers={"Authorization": valid_header})
        assert valid_response.status_code == 200
        invalid_response = requests.get(url, headers={"Authorization": invalid_header})
        assert invalid_response.status_code == 401

        assert len(cassette) == 2
        assert [request.authorization_scope for request in cassette.requests] == [
            "valid-user",
            "invalid-user",
        ]
        for request in cassette.requests:
            assert "authorization" not in {str(key).lower() for key in request.headers}

    raw, interactions, header_names = _request_headers_without_authorization(
        cassette_path,
        serializer,
    )
    assert "authorization" not in header_names
    # The full secret header values (and therefore the mapping table) are not
    # persisted in the cassette file.
    assert valid_header not in raw
    assert invalid_header not in raw
    assert [item["authorization_scope"] for item in interactions] == [
        "valid-user",
        "invalid-user",
    ]

    # Replay in reverse order. Without identity isolation the second request
    # would match the first recorded interaction and receive the 200 response.
    with vcr.use_cassette(
        cassette_path,
        serializer=serializer,
        authorization_scopes=scopes,
    ) as cassette:
        invalid_replay = requests.get(url, headers={"Authorization": invalid_header})
        assert invalid_replay.status_code == 401
        valid_replay = requests.get(url, headers={"Authorization": valid_header})
        assert valid_replay.status_code == 200
        assert cassette.play_count == 2

    # Reopening the cassette restarts each identity from its own first entry.
    with vcr.use_cassette(
        cassette_path,
        serializer=serializer,
        authorization_scopes=scopes,
    ):
        assert requests.get(url, headers={"Authorization": valid_header}).status_code == 200
        assert requests.get(url, headers={"Authorization": invalid_header}).status_code == 401


def test_authorization_scopes_compose_with_filter_headers_and_rotated_credentials(
    httpbin,
    tmp_path,
):
    cassette_path = str(tmp_path.joinpath("composed-filter.yaml"))
    url = httpbin.url + "/get"

    credential_v1 = "Bearer rotate-token-v1"
    credential_v2 = "Bearer rotate-token-v2"

    # The repository's own filter_headers removal and the new isolation option
    # compose: the outgoing request still carries the original header (httpbin
    # echoes it), while the cassette stores the request without it.
    with vcr.use_cassette(
        cassette_path,
        authorization_scopes={credential_v1: "alice"},
        filter_headers=["authorization"],
    ):
        recorded = requests.get(url, headers={"Authorization": credential_v1})
        assert recorded.status_code == 200
        assert _header_value_ci(recorded.json()["headers"], "Authorization") == credential_v1

    _raw, interactions, header_names = _request_headers_without_authorization(
        cassette_path,
        "yaml",
    )
    assert "authorization" not in header_names
    assert interactions[0]["authorization_scope"] == "alice"

    # A rotated credential that maps to the same public identity name replays
    # the response recorded for the original credential.
    with vcr.use_cassette(
        cassette_path,
        authorization_scopes={credential_v2: "alice"},
        filter_headers=["authorization"],
    ) as cassette:
        replayed = requests.get(url, headers={"Authorization": credential_v2})
        assert replayed.status_code == 200
        # The replayed body is the recorded httpbin response, which echoed the
        # original credential; selection happened inside the "alice" scope.
        assert _header_value_ci(replayed.json()["headers"], "Authorization") == credential_v1
        assert cassette.play_count == 1


def test_unmapped_authorization_fails_without_network_or_cassette_consumption(
    httpbin,
    tmp_path,
):
    cassette_path = str(tmp_path.joinpath("unmapped.yaml"))
    url = httpbin.url + "/get"
    mapped = "Bearer mapped-token"

    with vcr.use_cassette(
        cassette_path,
        authorization_scopes={mapped: "alice"},
        record_mode="all",
    ):
        assert requests.get(url, headers={"Authorization": mapped}).status_code == 200

    # Reopen with a mapping that no longer knows the credential used by the
    # current request. The error must be a ValueError and must not reach the
    # real server or consume the recorded entry.
    with pytest.raises(ValueError, match="authorization_scopes"):
        with vcr.use_cassette(cassette_path, authorization_scopes={"Bearer other": "bob"}) as cassette:
            requests.get(url, headers={"Authorization": "Bearer unmapped-token"})
    assert cassette.play_count == 0

    with vcr.use_cassette(cassette_path, authorization_scopes={mapped: "alice"}) as cassette:
        assert requests.get(url, headers={"Authorization": mapped}).status_code == 200
        assert cassette.play_count == 1
