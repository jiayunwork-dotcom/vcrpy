import collections
import contextlib
import copy
import inspect
import logging
import threading
from asyncio import iscoroutinefunction

import wrapt

from ._handle_coroutine import handle_coroutine
from .authorization import (
    SCOPE_PERSISTED_ATTR,
    remove_authorization_header,
    resolve_identity,
    validate_authorization_scopes,
)
from .errors import UnhandledHTTPRequestError
from .matchers import get_matchers_results, method, requests_match, uri
from .patch import CassettePatcherBuilder
from .persisters.filesystem import CassetteDecodeError, CassetteNotFoundError, FilesystemPersister
from .record_mode import RecordMode
from .serializers import yamlserializer
from .util import partition_dict

log = logging.getLogger(__name__)


class CassetteContextDecorator:
    """Context manager/decorator that handles installing the cassette and
    removing cassettes.

    This class defers the creation of a new cassette instance until
    the point at which it is installed by context manager or
    decorator. The fact that a new cassette is used with each
    application prevents the state of any cassette from interfering
    with another.

    Instances of this class are NOT reentrant as context managers.
    However, functions that are decorated by
    ``CassetteContextDecorator`` instances ARE reentrant. See the
    implementation of ``__call__`` on this class for more details.
    There is also a guard against attempts to reenter instances of
    this class as a context manager in ``__exit__``.
    """

    _non_cassette_arguments = (
        "path_transformer",
        "func_path_generator",
        "record_on_exception",
    )

    @classmethod
    def from_args(cls, cassette_class, **kwargs):
        return cls(cassette_class, lambda: dict(kwargs))

    def __init__(self, cls, args_getter):
        self.cls = cls
        self._args_getter = args_getter
        self.__finish = None
        self.__cassette = None

    def _patch_generator(self, cassette):
        with contextlib.ExitStack() as exit_stack:
            for patcher in CassettePatcherBuilder(cassette).build():
                exit_stack.enter_context(patcher)
            log_format = "{action} context for cassette at {path}."
            log.debug(log_format.format(action="Entering", path=cassette._path))
            yield cassette
            log.debug(log_format.format(action="Exiting", path=cassette._path))

    def __enter__(self):
        # This assertion is here to prevent the dangerous behavior
        # that would result from forgetting about a __finish before
        # completing it.
        # How might this condition be met? Here is an example:
        # context_decorator = Cassette.use('whatever')
        # with context_decorator:
        #     with context_decorator:
        #         pass
        assert self.__finish is None, "Cassette already open."
        other_kwargs, cassette_kwargs = partition_dict(
            lambda key, _: key in self._non_cassette_arguments,
            self._args_getter(),
        )
        if other_kwargs.get("path_transformer"):
            transformer = other_kwargs["path_transformer"]
            cassette_kwargs["path"] = transformer(cassette_kwargs["path"])
        self.__cassette = self.cls.load(**cassette_kwargs)
        self.__finish = self._patch_generator(self.__cassette)
        return next(self.__finish)

    def __exit__(self, *exc_info):
        exception_was_raised = any(exc_info)
        record_on_exception = self._args_getter().get("record_on_exception", True)
        if record_on_exception or not exception_was_raised:
            self.__cassette._save()
            self.__cassette = None
        # Fellow programmer, don't remove this `next`, if `self.__finish` is
        # not consumed the unpatcher functions accumulated in the `exit_stack`
        # object created in `_patch_generator` will not be called until
        # `exit_stack` is not garbage collected.
        # This works in CPython but not in Pypy, where the unpatchers will not
        # be called until much later.
        next(self.__finish, None)
        self.__finish = None

    @wrapt.decorator
    def __call__(self, function, instance, args, kwargs):
        # This awkward cloning thing is done to ensure that decorated
        # functions are reentrant. This is required for thread
        # safety and the correct operation of recursive functions.
        args_getter = self._build_args_getter_for_decorator(function)
        return type(self)(self.cls, args_getter)._execute_function(function, args, kwargs)

    def _execute_function(self, function, args, kwargs):
        def handle_function(cassette):
            if cassette.inject:
                return function(cassette, *args, **kwargs)
            else:
                return function(*args, **kwargs)

        if iscoroutinefunction(function):
            return handle_coroutine(vcr=self, fn=handle_function)
        if inspect.isgeneratorfunction(function):
            return self._handle_generator(fn=handle_function)

        return self._handle_function(fn=handle_function)

    def _handle_generator(self, fn):
        """Wraps a generator so that we're inside the cassette context for the
        duration of the generator.
        """
        with self as cassette:
            return (yield from fn(cassette))

    def _handle_function(self, fn):
        with self as cassette:
            return fn(cassette)

    @staticmethod
    def get_function_name(function):
        return function.__name__

    def _build_args_getter_for_decorator(self, function):
        def new_args_getter():
            kwargs = self._args_getter()
            if "path" not in kwargs:
                name_generator = kwargs.get("func_path_generator") or self.get_function_name
                path = name_generator(function)
                kwargs["path"] = path
            return kwargs

        return new_args_getter


class Cassette:
    """A container for recorded requests and responses"""

    @classmethod
    def load(cls, **kwargs):
        """Instantiate and load the cassette stored at the specified path."""
        new_cassette = cls(**kwargs)
        new_cassette._load()
        return new_cassette

    @classmethod
    def use_arg_getter(cls, arg_getter):
        return CassetteContextDecorator(cls, arg_getter)

    @classmethod
    def use(cls, **kwargs):
        return CassetteContextDecorator.from_args(cls, **kwargs)

    def __init__(
        self,
        path,
        serializer=None,
        persister=None,
        record_mode=RecordMode.ONCE,
        match_on=(uri, method),
        before_record_request=None,
        before_record_response=None,
        custom_patches=(),
        inject=False,
        allow_playback_repeats=False,
        authorization_scopes=None,
    ):
        self._persister = persister or FilesystemPersister
        self._path = path
        self._serializer = serializer or yamlserializer
        self._match_on = match_on
        self._before_record_response = before_record_response or (lambda x: x)
        log.info(self._before_record_response)
        self.inject = inject
        self.record_mode = record_mode
        self.custom_patches = custom_patches
        self.allow_playback_repeats = allow_playback_repeats

        # Authorization-scope isolation. When ``authorization_scopes`` is
        # None (option omitted or explicitly passed as None) the cassette
        # behaves exactly as before and may only use the legacy format.
        # Otherwise the mapping is validated and snapshotted here, i.e. at
        # context entry (Cassette.load is called from the context manager
        # __enter__), so later mutations of the caller's dict do not affect
        # this cassette. The snapshot contains secret header values and is
        # never serialized or included in error messages.
        self.authorization_scopes = validate_authorization_scopes(authorization_scopes)
        self.authorization_isolation = self.authorization_scopes is not None

        user_before_record_request = before_record_request or (lambda x: x)
        if self.authorization_isolation:
            # Strip the Authorization header from a deep copy BEFORE any
            # configured request filter (including the repo's own header
            # filters and custom before_record_request callbacks) and before
            # matchers ever see the request. The original request object held
            # by the transport is untouched, so the request sent to the real
            # server still carries the original header.
            def isolated_before_record_request(request):
                if request is None:
                    return None
                request = copy.deepcopy(request)
                remove_authorization_header(request)
                return user_before_record_request(request)

            self._before_record_request = isolated_before_record_request
        else:
            self._before_record_request = user_before_record_request
        log.info(self._before_record_request)

        # self.data is the list of (req, resp) tuples.  The objects stored
        # here are the cassette's canonical copies: every public accessor
        # hands out deep copies and matchers only ever see private copies,
        # so callers (and user matchers/callbacks) can mutate freely without
        # corrupting the tape.
        self.data = []
        self.play_counts = collections.Counter()
        self.dirty = False
        self.rewound = False
        # Serializes the small state transitions (append, rewind and the
        # play-count check-and-increment).  It is deliberately *not* held
        # while matcher chains run, so a matcher that blocks (e.g. on a
        # threading event) cannot prevent other play/append calls from
        # completing.
        self._state_lock = threading.RLock()

    @property
    def play_count(self):
        return sum(self.play_counts.values())

    @property
    def all_played(self):
        """Returns True if all responses have been played, False otherwise."""
        return len(self.play_counts.values()) == len(self)

    @property
    def requests(self):
        # Return fresh copies so mutating the returned request objects (or
        # their nested headers/body) can never reach the stored interactions
        # or another caller's delivery.
        with self._state_lock:
            requests = [request for (request, _response) in self.data]
        return [copy.deepcopy(request) for request in requests]

    @property
    def responses(self):
        # See ``requests``: each delivery is an independent deep copy.
        with self._state_lock:
            responses = [response for (_request, response) in self.data]
        return [copy.deepcopy(response) for response in responses]

    @property
    def write_protected(self):
        return (self.rewound and self.record_mode == RecordMode.ONCE) or self.record_mode == RecordMode.NONE

    def append(self, request, response):
        """Add a request, response pair to this cassette"""
        log.info("Appending request %s and response %s", request, response)
        if self.authorization_isolation and not getattr(request, SCOPE_PERSISTED_ATTR, False):
            # Resolve the identity from the original, still-header-bearing
            # request before the filtering/stripping chain runs. An
            # unmapped Authorization value raises ValueError here, before
            # anything is recorded or played.
            scope = resolve_identity(self.authorization_scopes, request)
        elif self.authorization_isolation:
            # Request loaded from an isolated cassette: keep the identity
            # label restored from the file (None == anonymous).
            scope = getattr(request, "authorization_scope", None)
        else:
            scope = None

        # The request recording callback runs first and may reject the
        # interaction by returning a falsey value (or raise).  Either way
        # nothing is added below.
        recorded_request = self._before_record_request(request)
        if not recorded_request:
            return

        # Give the response callback a private copy so it cannot mutate the
        # caller's response (the historical behavior).
        recorded_response = self._before_record_response(copy.deepcopy(response))
        if recorded_response is None:
            return

        # Snapshot the callback *results* into the cassette's canonical
        # storage.  This is what makes later mutation of the original
        # arguments, or of objects the callbacks retained, incapable of
        # changing the tape.  It also detaches the stored graph from any
        # mutable objects the callback returned/shared.
        stored_request = copy.deepcopy(recorded_request)
        stored_response = copy.deepcopy(recorded_response)
        if self.authorization_isolation:
            stored_request.authorization_scope = scope

        with self._state_lock:
            self.data.append((stored_request, stored_response))
            self.dirty = True

    def filter_request(self, request):
        return self._before_record_request(request)

    def _scope_for(self, request):
        """Return the identity name for a live request (None = anonymous).

        Raises ValueError for a header-bearing request whose exact
        Authorization value is not part of the mapping.
        """
        if not self.authorization_isolation:
            return None
        return resolve_identity(self.authorization_scopes, request)

    def _snapshot_entries(self):
        """Return ``[(index, stored_request, stored_response), ...]`` for the
        interactions present when the call starts.

        The returned list is a snapshot: interactions appended while
        matching is in progress are not matched by the call in flight, and
        indices stay stable because ``data`` only ever grows.
        """
        with self._state_lock:
            return [
                (index, stored_request, stored_response)
                for index, (stored_request, stored_response) in enumerate(self.data)
            ]

    def _in_scope(self, scope, stored_request):
        return (
            not self.authorization_isolation
            or getattr(
                stored_request,
                "authorization_scope",
                None,
            )
            == scope
        )

    def _matches_pair(self, incoming_request, stored_request):
        """Run the matcher chain for one (incoming, stored) pair.

        Both sides are private deep copies.  The same two copies are passed
        to every matcher in the chain, so a mutation made by an earlier
        matcher is visible to the next matcher for *this pair*.  The copies
        are discarded once the chain returns (or raises), so matcher
        mutations can never reach the cassette, the caller's request,
        another pair or another call.
        """
        return requests_match(
            copy.deepcopy(incoming_request),
            copy.deepcopy(stored_request),
            self._match_on,
        )

    def _prepare_request(self, request):
        """Resolve the identity scope and run the request filter chain."""
        scope = self._scope_for(request)
        filtered_request = self._before_record_request(request)
        return scope, filtered_request

    def _is_playable(self, index):
        with self._state_lock:
            return self.play_counts[index] == 0 or self.allow_playback_repeats

    def _claim_play(self, index):
        """Atomically check-and-mark one entry as played.

        Returns the canonical stored response when the entry is claimed, or
        ``None`` when it has already been consumed with repeat playback
        disabled.  The check and increment share the lock with ``rewind``,
        so rewinding and playback state transitions cannot interleave.
        """
        with self._state_lock:
            if self.play_counts[index] == 0 or self.allow_playback_repeats:
                self.play_counts[index] += 1
                return self.data[index][1]
        return None

    @staticmethod
    def _unhandled_error(path, request):
        return UnhandledHTTPRequestError(
            f"The cassette ({path!r}) doesn't contain the request ({request!r}) asked for",
        )

    def can_play_response_for(self, request):
        # Resolving the identity also validates the Authorization value: an
        # unmapped headed request raises ValueError before any playback or
        # real network activity, regardless of record mode.
        scope, filtered_request = self._prepare_request(request)
        if not filtered_request:
            return False
        if self.record_mode == RecordMode.ALL or not self.rewound:
            return False
        for index, stored_request, _stored_response in self._snapshot_entries():
            if not self._in_scope(scope, stored_request):
                continue
            if self._matches_pair(filtered_request, stored_request) and self._is_playable(index):
                return True
        return False

    def play_response(self, request):
        """
        Get the response corresponding to a request, but only if it
        hasn't been played back before, and mark it as played.

        Only interactions existing when the call starts are considered and
        each entry is run through the matcher chain exactly once.  The first
        matching entry that is still playable is returned as a fresh,
        mutable deep copy.  A miss raises
        ``vcr.errors.UnhandledHTTPRequestError`` and increments no play
        count.
        """
        scope, filtered_request = self._prepare_request(request)
        if not filtered_request:
            raise self._unhandled_error(self._path, request)
        for index, stored_request, _stored_response in self._snapshot_entries():
            if not self._in_scope(scope, stored_request):
                continue
            if not self._matches_pair(filtered_request, stored_request):
                continue
            canonical_response = self._claim_play(index)
            if canonical_response is not None:
                return copy.deepcopy(canonical_response)
        # The cassette doesn't contain a playable request asked for.
        raise self._unhandled_error(self._path, request)

    def responses_of(self, request):
        """
        Find the responses corresponding to a request.
        This function isn't actually used by VCR internally, but is
        provided as an external API.

        The returned list (and every response inside it) consists of fresh,
        mutable deep copies; mutating them never touches the cassette or
        objects returned by another call.
        """
        scope, filtered_request = self._prepare_request(request)
        if not filtered_request:
            raise self._unhandled_error(self._path, request)
        responses = []
        for _index, stored_request, stored_response in self._snapshot_entries():
            if not self._in_scope(scope, stored_request):
                continue
            if self._matches_pair(filtered_request, stored_request):
                responses.append(copy.deepcopy(stored_response))

        if responses:
            return responses
        # The cassette doesn't contain the request asked for.
        raise self._unhandled_error(self._path, request)

    def rewind(self):
        """Reset all per-interaction play counts so entries can play again."""
        with self._state_lock:
            self.play_counts = collections.Counter()

    def find_requests_with_most_matches(self, request):
        """
        Get the most similar request(s) stored in the cassette
        of a given request as a list of tuples like this:
        - the request object
        - the successful matchers as string
        - the failed matchers and the related assertion message with the difference details as strings tuple

        This is useful when a request failed to be found,
        we can get the similar request(s) in order to know what have changed in the request parts.

        In isolation mode only interactions of the request's own identity are
        considered and the request fed to the matchers has its Authorization
        header removed, so diagnostic messages cannot leak header values.
        """
        best_matches = []
        scope = self._scope_for(request)
        filtered_request = self._before_record_request(request)
        for _index, stored_request, _stored_response in self._snapshot_entries():
            if not self._in_scope(scope, stored_request):
                continue
            # Run the chain on private copies shared by the matchers of
            # this pair: earlier matcher mutations are visible to later
            # matchers, but nothing leaks into the cassette or the caller.
            matcher_request = copy.deepcopy(filtered_request)
            matcher_stored = copy.deepcopy(stored_request)
            successes, fails = get_matchers_results(
                matcher_request,
                matcher_stored,
                self._match_on,
            )
            # The request exposed in the diagnostic tuple is itself an
            # independent mutable copy.
            best_matches.append(
                (len(successes), copy.deepcopy(stored_request), successes, fails),
            )
        best_matches.sort(key=lambda t: t[0], reverse=True)
        # Get the first best matches (multiple if equal matches)
        final_best_matches = []

        if not best_matches:
            return final_best_matches

        previous_nb_success = best_matches[0][0]
        for best_match in best_matches:
            nb_success = best_match[0]
            # Do not keep matches that have 0 successes,
            # it means that the request is totally different from
            # the ones stored in the cassette
            if nb_success < 1 or previous_nb_success != nb_success:
                break
            previous_nb_success = nb_success
            final_best_matches.append(best_match[1:])

        return final_best_matches

    def _as_dict(self):
        # Serialize the canonical graphs directly.  The serializer adapters
        # normalize text bodies (bytes -> unicode) while writing, which has
        # historically mutated the stored response dicts during save; keep
        # that behavior for compatibility.  The *public* ``requests`` and
        # ``responses`` properties still hand out deep copies, so caller
        # mutations never reach these canonical objects.
        cassette_dict = {
            "requests": [request for request, _response in self.data],
            "responses": [response for _request, response in self.data],
        }
        if self.authorization_isolation:
            # Signal the serializer to write the per-interaction identity
            # labels and the format marker. The secret mapping itself is
            # intentionally not part of the cassette dict.
            cassette_dict["authorization_scope_isolation"] = True
        return cassette_dict

    def _save(self, force=False):
        if force or self.dirty:
            self._persister.save_cassette(self._path, self._as_dict(), serializer=self._serializer)
            self.dirty = False

    def _load(self):
        try:
            requests, responses = self._persister.load_cassette(
                self._path,
                serializer=self._serializer,
            )
        except (CassetteDecodeError, CassetteNotFoundError):
            return

        on_disk_isolation = any(getattr(request, SCOPE_PERSISTED_ATTR, False) for request in requests)
        if on_disk_isolation != self.authorization_isolation:
            # Raised while Cassette.load runs inside the context manager
            # __enter__, before any patching or saving, so the existing
            # cassette file is left untouched.
            disk_format = "authorization-scoped" if on_disk_isolation else "legacy"
            current_setting = "enabled" if self.authorization_isolation else "disabled"
            raise ValueError(
                f"Cassette {self._path!r} is a {disk_format} cassette but "
                f"authorization_scopes isolation is {current_setting}; the cassette "
                f"format and the authorization_scopes option do not match",
            )

        for request, response in zip(requests, responses):
            self.append(request, response)
        self.dirty = False
        self.rewound = True

    def __str__(self):
        return f"<Cassette containing {len(self)} recorded response(s)>"

    def __len__(self):
        """Return the number of request,response pairs stored in here"""
        return len(self.data)

    def __contains__(self, request):
        """Return whether or not a request has a playable stored response"""
        scope, filtered_request = self._prepare_request(request)
        if not filtered_request:
            return False
        for index, stored_request, _stored_response in self._snapshot_entries():
            if not self._in_scope(scope, stored_request):
                continue
            if self._matches_pair(filtered_request, stored_request) and self._is_playable(index):
                return True
        return False
