# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Index-consumption barrier for deferred public CUDA simplification."""

from contextvars import ContextVar
from threading import RLock

from awkward._nplikes import to_nplike
from awkward.index import Index, Index8, Index32, Index64, IndexU8, IndexU32


class PendingValidation:
    """Validate once before exposing data, retaining failure for every alias.

    The callback must fence the producer stream and raise the canonical error.
    It must not consume this guarded index. Capture invocation-owned status and
    scratch in the callback, never a mutable global stream queue alone: another
    drain must not erase a failure that this index still needs to report.
    """

    def __init__(self, validate):
        self._validate = validate
        self._error = None
        self._ready = False
        self._checking = False
        self._lock = RLock()

    def check(self):
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            if self._error is not None:
                raise self._error
            if self._checking:
                raise RuntimeError("recursive consumption of an unvalidated index")
            self._checking = True
            try:
                self._validate()
            except Exception as error:
                self._error = error
                raise
            else:
                self._ready = True
            finally:
                self._checking = False
                if self._ready or self._error is not None:
                    self._validate = None


class _GuardedIndexMixin:
    """Own a concrete buffer; fence validation at every public data boundary.

    Metadata and contiguous slice aliases never read the buffer. Every path
    exposing values or a pointer checks the shared completion first. Internal
    ``_data`` remains private, just as for an ordinary Index.
    """

    @property
    def data(self):
        self._validation.check()
        return self._data

    @property
    def ptr(self):
        return self.nplike.memory_ptr(self.data)

    @property
    def __cuda_array_interface__(self):
        return self.data.__cuda_array_interface__

    @property
    def __array_interface__(self):
        return self.data.__array_interface__

    def __dlpack__(self, stream=None):
        data = self.data
        return data.__dlpack__() if stream is None else data.__dlpack__(stream=stream)

    def _validate_before_transfer(self, nplike):
        if nplike.known_data:
            # Reject before any content copy, even if content precedes its index
            # in the backend traversal. Typetracer needs only metadata.
            self._validation.check()

    def raw(self, nplike):
        if not nplike.known_data:
            # Do not route a concrete CuPy buffer through host conversion just
            # to construct shape-only metadata (or copy unvalidated values).
            return nplike.empty(self._data.shape, dtype=self.dtype)
        return to_nplike(self.data, nplike, from_nplike=self.nplike)

    def to_nplike(self, nplike):
        # Known-data conversions have completed validation; typetracer has no
        # values to guard. Neither needs to retain the completion record.
        return Index(self.raw(nplike), metadata=self._metadata, nplike=nplike)

    def forget_length(self):
        from awkward._nplikes.typetracer import TypeTracer

        return self.to_nplike(TypeTracer.instance()).forget_length()

    def to64(self):
        return Index64(self.nplike.astype(self.data, dtype=Index64._expected_dtype))

    def materialize(self, type_):
        # There is no deferred buffer to materialize, only validation to fence.
        return Index(self.data, metadata=self._metadata, nplike=self.nplike)

    def __getitem__(self, where):
        if isinstance(where, slice) and where.step in (None, 1):
            # A contiguous slice is a metadata-only view, never a gather/copy.
            # Keep the same completion even when slicing away the failing row.
            return guard_index(
                Index(self._data[where], metadata=self._metadata, nplike=self.nplike),
                self._validation,
            )
        self._validation.check()
        return Index(self._data, metadata=self._metadata, nplike=self.nplike)[where]

    def __setitem__(self, where, what):
        self._validation.check()
        super().__setitem__(where, what)

    def __copy__(self):
        return guard_index(
            Index(self._data, metadata=self._metadata, nplike=self.nplike),
            self._validation,
        )

    def __deepcopy__(self, memo):
        import copy

        return copy.deepcopy(
            Index(self.data, metadata=self._metadata, nplike=self.nplike), memo
        )

    def __reduce_ex__(self, protocol):
        # Pickling exports buffer values and must not serialize locks, stream
        # ownership or a pending/failed completion into another process.
        return _restore_index, (self.data, self._metadata, self.nplike)

    def _repr(self, indent, pre, post):
        self._validation.check()
        return super()._repr(indent, pre, post)

    def _nbytes_part(self):
        return self._data.nbytes


def _restore_index(data, metadata, nplike):
    return Index(data, metadata=metadata, nplike=nplike)


class _GuardedIndex8(_GuardedIndexMixin, Index8):
    pass


class _GuardedIndexU8(_GuardedIndexMixin, IndexU8):
    pass


class _GuardedIndex32(_GuardedIndexMixin, Index32):
    pass


class _GuardedIndexU32(_GuardedIndexMixin, IndexU32):
    pass


class _GuardedIndex64(_GuardedIndexMixin, Index64):
    pass


_guarded_index_classes = {
    cls._expected_dtype: cls
    for cls in (
        _GuardedIndex8,
        _GuardedIndexU8,
        _GuardedIndex32,
        _GuardedIndexU32,
        _GuardedIndex64,
    )
}


def guard_index(index, validation):
    """Attach shared validation to an already allocated concrete index.

    Metadata remains available without waiting. Public buffer/pointer access,
    indexing, copying values and exports validate before touching data. Only
    the returned index and its aliases are guarded; publish no original alias.
    """
    result = _guarded_index_classes[index.dtype](
        index.data, metadata=index._metadata, nplike=index.nplike
    )
    result._validation = validation
    return result


_defer_simplify = ContextVar("awkward_defer_indexed_simplify", default=False)


def simplify_index(backend, result, outer, inner):
    """Opt into deferred simplify only where the output can be guarded.

    Direct kernel callers retain their synchronous error contract. CPU,
    JAX and typetracer callers do not enter this CUDA-only helper.
    """
    token = _defer_simplify.set(True)
    try:
        error = backend[
            "awkward_IndexedArray_simplify",
            result.dtype.type,
            outer.dtype.type,
            inner.dtype.type,
        ](result.data, outer.data, outer.length, inner.data, inner.length)
    finally:
        _defer_simplify.reset(token)
    from awkward._connect.cuda import CompletionRecord

    if isinstance(error, CompletionRecord):
        return guard_index(result, error)
    backend.maybe_kernel_error(error)
    return result
