"""Identity isolation for cassettes that share one URL across credentials.

When ``authorization_scopes`` is passed to ``VCR.use_cassette`` (or directly
to :class:`vcr.cassette.Cassette`), VCR partitions the recorded interactions
by the public identity name associated with the request's original
``Authorization`` header value.

The mapping itself (full, secret header values -> public identity names) is
never written to cassette files or included in error messages. Only the
public identity name of each interaction is persisted alongside the (already
header-stripped) request.
"""

from collections.abc import Mapping

#: The request header used to derive the identity. Header name matching is
#: case-insensitive (HTTP headers are case-insensitive).
AUTHORIZATION_HEADER_NAME = "authorization"

#: Key used inside each serialized interaction for the public identity name.
AUTHORIZATION_SCOPE_FIELD = "authorization_scope"

#: Top-level marker key in isolated cassette files. Its value never contains
#: the mapping table, only a format declaration.
AUTHORIZATION_SCOPES_FORMAT_FIELD = "authorization_scopes"

#: Internal marker for requests loaded from a cassette that carried explicit
#: ``authorization_scope`` metadata (including the anonymous ``None`` label).
SCOPE_PERSISTED_ATTR = "_vcr_authorization_scope_persisted"


def validate_authorization_scopes(authorization_scopes):
    """Validate and snapshot the ``authorization_scopes`` option.

    Returns a plain ``dict`` copy of the mapping, or ``None`` when isolation
    is disabled (option omitted or explicitly ``None``).

    The mapping must be a mapping of non-empty string header values to
    non-empty string identity names. An empty mapping is valid: it enables
    isolation with only the anonymous identity.
    """
    if authorization_scopes is None:
        return None

    if not isinstance(authorization_scopes, Mapping):
        raise ValueError(
            "authorization_scopes must be a dict mapping the exact Authorization "
            "header value (a non-empty string) to a non-empty public identity name",
        )

    snapshot = {}
    for header_value, identity in authorization_scopes.items():
        if not isinstance(header_value, str) or header_value == "":
            raise ValueError(
                "Every authorization_scopes key must be a non-empty string containing "
                "the exact original Authorization header value",
            )
        if not isinstance(identity, str) or identity == "":
            raise ValueError(
                "Every authorization_scopes value must be a non-empty string naming "
                "the public identity represented by the header value",
            )
        snapshot[header_value] = identity
    return snapshot


def _header_name_matches(key, expected=AUTHORIZATION_HEADER_NAME):
    if isinstance(key, bytes):
        return key.lower() == expected.encode("ascii")
    return str(key).lower() == expected


def get_authorization_value(request):
    """Return the request's original Authorization header value as a string.

    The header name is matched case-insensitively and the value is looked up
    verbatim (no scheme parsing, trimming or case folding). Bytes header values
    (which can reach VCR through some stdlib/urllib code paths) are decoded
    with latin-1 so they compare equal to the string values callers put in
    ``authorization_scopes``.

    Returns ``None`` when the request has no Authorization header; a present
    but empty header is returned as ``""``.
    """
    headers = getattr(request, "headers", None)
    if headers is None:
        return None

    for key, value in headers.items():
        if not _header_name_matches(key):
            continue
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if isinstance(value, bytes):
            value = value.decode("latin-1")
        return value
    return None


def remove_authorization_header(request):
    """Remove the Authorization header from ``request`` in place.

    The removal is case-insensitive and tolerates both ``str`` and ``bytes``
    header names. Callers are expected to pass a deepcopy so the request that
    is actually sent to the server keeps its original header.
    """
    headers = request.headers
    for key in list(headers.keys()):
        if _header_name_matches(key):
            del headers[key]
    return request


def resolve_identity(authorization_scopes, request):
    """Resolve the public identity of ``request`` within an isolated cassette.

    Returns the mapped identity name for a request carrying an Authorization
    header, or ``None`` for the anonymous identity (no Authorization header).

    Raises ``ValueError`` if the request carries an Authorization header whose
    exact value is not present in the mapping. The exception message never
    includes the offending header value or the mapping.
    """
    header_value = get_authorization_value(request)
    if header_value is None:
        return None

    try:
        return authorization_scopes[header_value]
    except KeyError:
        raise ValueError(
            "The request has an Authorization header value that is not mapped to "
            "any identity in authorization_scopes; VCR will neither send it to the "
            "real server nor consume a cassette entry",
        ) from None
