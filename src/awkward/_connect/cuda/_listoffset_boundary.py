# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Public ListOffsetArray boundaries; direct kernels keep canonical contracts."""

from contextvars import ContextVar

from awkward._connect.cuda._index_guard import guard_index
from awkward.index import Index64

# These scopes are set only by callers that own their output/shape boundary.
_regular_boundary = ContextVar("awkward_cuda_regular_boundary", default=None)
_defer_drop_none = ContextVar("awkward_cuda_defer_drop_none", default=False)


def regular_shape(backend, offsets):
    """Read size, validation and trim bounds together; size is needed on host."""
    from awkward._connect.cuda._listoffsetarray import _regular_error

    # Layouts require at least one offset. Preserve materialization of any
    # guarded input through normal kernel dispatch before reading metadata.
    packed = Index64.empty(4, nplike=backend.nplike)
    scratch = []
    size_output = packed.data[:1]
    token = _regular_boundary.set((packed.data, scratch, size_output))
    try:
        error = backend[
            "awkward_ListOffsetArray_toRegularArray",
            packed.dtype.type,
            offsets.dtype.type,
        ](size_output, offsets.data, offsets.length)
    finally:
        _regular_boundary.reset(token)
    backend.maybe_kernel_error(error)
    # This one required host transfer also completes the producer's scratch.
    size, code, start, stop = packed.data.get().tolist()
    backend.maybe_kernel_error(_regular_error(code))
    return size, start, stop


def drop_none_offsets(backend, result, offsets, none_indexes):
    """Publish offset data only behind the invocation's persistent outcome."""
    from awkward._connect.cuda import CompletionRecord

    # Bind the scope to this exact output so a reentrant virtual-input
    # materializer cannot opt an unrelated direct kernel call into deferral.
    token = _defer_drop_none.set((result.data,))
    try:
        error = backend[
            "awkward_ListOffsetArray_drop_none_indexes",
            result.dtype.type,
            none_indexes.dtype.type,
            offsets.dtype.type,
        ](
            result.data,
            none_indexes.data,
            offsets.data,
            offsets.length,
            none_indexes.length,
        )
    finally:
        _defer_drop_none.reset(token)
    if isinstance(error, CompletionRecord):
        return guard_index(result, error)
    backend.maybe_kernel_error(error)
    return result
