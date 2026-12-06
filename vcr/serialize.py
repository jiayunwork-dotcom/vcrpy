import yaml

from vcr.authorization import AUTHORIZATION_SCOPE_FIELD, AUTHORIZATION_SCOPES_FORMAT_FIELD
from vcr.request import Request
from vcr.serializers import compat

# version 1 cassettes started with VCR 1.0.x.
# Before 1.0.x, there was no versioning.
CASSETTE_FORMAT_VERSION = 1

"""
Just a general note on the serialization philosophy here:
I prefer cassettes to be human-readable if possible.  Yaml serializes
bytestrings to !!binary, which isn't readable, so I would like to serialize to
strings and from strings, which yaml will encode as utf-8 automatically.
All the internal HTTP stuff expects bytestrings, so this whole serialization
process feels backwards.

Serializing: bytestring -> string (yaml persists to utf-8)
Deserializing: string (yaml converts from utf-8) -> bytestring
"""


def _looks_like_an_old_cassette(data):
    return isinstance(data, list) and len(data) and "request" in data[0]


def _warn_about_old_cassette_format():
    raise ValueError(
        "Your cassette files were generated in an older version "
        "of VCR. Delete your cassettes or run the migration script."
        "See http://git.io/mHhLBg for more details.",
    )


def deserialize(cassette_string, serializer):
    try:
        data = serializer.deserialize(cassette_string)
    # Old cassettes used to use yaml object thingy so I have to
    # check for some fairly stupid exceptions here
    except (ImportError, yaml.constructor.ConstructorError):
        _warn_about_old_cassette_format()
    if _looks_like_an_old_cassette(data):
        _warn_about_old_cassette_format()

    requests = []
    responses = []
    for interaction in data["interactions"]:
        request = Request._from_dict(interaction["request"])
        if AUTHORIZATION_SCOPE_FIELD in interaction:
            # Isolation-enabled cassette: restore the identity label recorded
            # for this interaction. The Authorization header itself is absent
            # from the serialized request and the mapping is never persisted.
            request.authorization_scope = interaction[AUTHORIZATION_SCOPE_FIELD]
            request._vcr_authorization_scope_persisted = True
        requests.append(request)
        responses.append(compat.convert_to_bytes(interaction["response"]))
    return requests, responses


def serialize(cassette_dict, serializer):
    isolate_authorization_scopes = bool(cassette_dict.get("authorization_scope_isolation"))
    interactions = []
    for request, response in zip(cassette_dict["requests"], cassette_dict["responses"]):
        interaction = {
            "request": compat.convert_to_unicode(request._to_dict()),
            "response": compat.convert_to_unicode(response),
        }
        if isolate_authorization_scopes:
            # Only the public identity name is written; never the header value
            # or the authorization_scopes mapping table.
            interaction[AUTHORIZATION_SCOPE_FIELD] = getattr(request, "authorization_scope", None)
        interactions.append(interaction)
    data = {"version": CASSETTE_FORMAT_VERSION, "interactions": interactions}
    if isolate_authorization_scopes:
        # Format marker so reopening with the wrong isolation setting is
        # rejected up front. This deliberately contains no mapping data.
        data[AUTHORIZATION_SCOPES_FORMAT_FIELD] = {"enabled": True}
    return serializer.serialize(data)
