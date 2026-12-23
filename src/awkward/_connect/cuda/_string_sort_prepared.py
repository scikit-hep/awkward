# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Prepared prefix comparison with bounded, stream-owned temporary buffers."""

from collections import OrderedDict
from functools import lru_cache
from threading import RLock, current_thread

from cuda.compute import CountingIterator, make_merge_sort, make_unary_transform
from cuda.compute.op import make_op_adapter

from awkward._connect.cuda._regulararray import _ArrayState, _Stream
from awkward._nplikes.array_like import maybe_materialize
from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy

cp = Cupy.instance()._module
np = Numpy.instance()._module

# These are retention limits, not limits on supported input sizes. Larger calls
# use ordinary per-call buffers. Eight entries retain at most 72 MiB of these
# arrays; the CuPy memory pool and compiled-code caches are separate.
_PREFIX_BYTES = 1 << 20
_WORKSPACE_BYTES = 8 << 20
_QUERY_SIZES = 8
_submission_lock = RLock()


class _PreparedOrder:
    def __init__(self, dtypes, ascending):
        # Keep the stream alive so its handle cannot be recycled under this key.
        self.stream = cp.cuda.get_current_stream()
        self.iterator = CountingIterator(np.int64(0))
        self.states = tuple(_ArrayState(dtype) for dtype in dtypes)
        data, starts, stops, runs = self.states
        self.prefix_state = prefixes = _ArrayState(np.uint64)
        self.prefix_buffer = None
        self.workspace = None
        self.workspace_sizes = OrderedDict()
        self.transform = None
        self.sorter = None

        def prefix(i):
            start = starts[i]
            size = min(stops[i] - start, 8)
            value = np.uint64(0)
            for j in range(8):
                value = value << np.uint64(8)
                if j < size:
                    value = value | np.uint64(data[start + j])
            return value

        def less(left, right):
            if runs[left] != runs[right]:
                return np.int8(runs[left] < runs[right])
            if prefixes[left] != prefixes[right]:
                return np.int8(
                    prefixes[left] < prefixes[right]
                    if ascending
                    else prefixes[left] > prefixes[right]
                )
            left_start, right_start = starts[left], starts[right]
            left_length = stops[left] - left_start
            right_length = stops[right] - right_start
            common = min(left_length, right_length)
            i = 8
            while i < common:
                a, b = data[left_start + i], data[right_start + i]
                if a != b:
                    return np.int8(a < b if ascending else a > b)
                i += 1
            # Prefix zero padding must not hide a short string / NUL-suffix tie.
            if left_length != right_length:
                return np.int8(
                    left_length < right_length
                    if ascending
                    else left_length > right_length
                )
            return np.int8(left < right)

        self.prefix_op = make_op_adapter(prefix)
        self.compare_op = make_op_adapter(less)

    def __call__(self, arrays, order, length):
        # The caller holds the submission lock across binding and both launches.
        # GPU work reuses these buffers in FIFO order on this entry's stream.
        if length * 8 <= _PREFIX_BYTES:
            if self.prefix_buffer is None or self.prefix_buffer.size < length:
                capacity = min(1 << (length - 1).bit_length(), _PREFIX_BYTES // 8)
                self.prefix_buffer = cp.empty(capacity, dtype=cp.uint64)
            prefixes = self.prefix_buffer
        else:
            prefixes = cp.empty(length, dtype=cp.uint64)
        try:
            for state, array in zip(self.states, arrays, strict=True):
                state.bind(array, length=None if state is self.states[0] else length)
            self.prefix_state.bind(prefixes, length)
            if self.transform is None:
                self.transform = make_unary_transform(
                    d_in=self.iterator, d_out=prefixes, op=self.prefix_op
                )
            stream = _Stream()
            self.transform(
                d_in=self.iterator,
                d_out=prefixes,
                op=self.prefix_op,
                num_items=length,
                stream=stream,
            )
            if self.sorter is None:
                self.sorter = make_merge_sort(
                    d_in_keys=self.iterator,
                    d_out_keys=order,
                    op=self.compare_op,
                )
            arguments = {
                "d_in_keys": self.iterator,
                "d_in_values": None,
                "d_out_keys": order,
                "d_out_values": None,
                "op": self.compare_op,
                "num_items": length,
                "stream": stream,
            }
            if length not in self.workspace_sizes:
                size = self.sorter(temp_storage=None, **arguments)
                if len(self.workspace_sizes) >= _QUERY_SIZES:
                    self.workspace_sizes.popitem(last=False)
                self.workspace_sizes[length] = size
            size = self.workspace_sizes[length]
            if size <= _WORKSPACE_BYTES:
                if self.workspace is None or self.workspace.nbytes < size:
                    self.workspace = cp.empty(size, dtype=cp.uint8)
                workspace = self.workspace
            else:
                workspace = cp.empty(size, dtype=cp.uint8)
            self.sorter(temp_storage=workspace, **arguments)
        finally:
            for state in self.states:
                state.clear()
            self.prefix_state.clear()


@lru_cache(maxsize=8)
def _setup(device, context, stream, dtypes, ascending, thread=None):
    return _PreparedOrder(dtypes, ascending)


def string_order(data, starts, stops, runs, length, ascending):
    order = cp.empty(length, dtype=cp.int64)
    if length == 0:
        return order
    arrays = maybe_materialize(data, starts, stops, runs)
    # CCCL captured arrays must really be contiguous; do not fake their strides.
    arrays = tuple(
        array if array.flags.c_contiguous else cp.ascontiguousarray(array)
        for array in arrays
    )
    stream = cp.cuda.get_current_stream()
    # Serialize native descriptor mutation even when factories share a cached
    # prepared object. Independent streams overlap once submission returns.
    with _submission_lock:
        key = (
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            stream.ptr,
            tuple(array.dtype.str for array in arrays),
            bool(ascending),
        )
        # CU_STREAM_PER_THREAD (2) denotes a different GPU stream in each host
        # thread. Keep its Thread object in the bounded key to avoid ID reuse.
        prepared = (
            _setup(*key, thread=current_thread()) if stream.ptr == 2 else _setup(*key)
        )
        prepared(arrays, order, length)
    return order
