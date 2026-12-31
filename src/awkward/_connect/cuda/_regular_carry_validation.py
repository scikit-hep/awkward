# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""One compact host validation boundary for public RegularArray carries."""

from functools import lru_cache
from threading import RLock

from cuda.compute import (
    CountingIterator,
    DiscardIterator,
    make_reduce_into,
    make_unary_transform,
)
from cuda.compute.op import make_op_adapter

from awkward._connect.cuda._regular_prepared import _setup_lock as _native_lock
from awkward._connect.cuda._regular_prepared import _State
from awkward._connect.cuda._regulararray import _Stream
from awkward._nplikes.array_like import maybe_materialize
from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy

cp = Cupy.instance()._module
np = Numpy.instance()._module
_cache_lock = RLock()


class _Validation:
    def __init__(self):
        self.lock = RLock()
        self.stream = cp.cuda.get_current_stream()
        self.length = length = cp.empty(1, dtype=cp.int64)
        self.last_length = None
        self.source = source = _State(np.int64)
        self.status = status = _State(np.int64)
        self.output = output = _State(np.int64)
        self.iterator = CountingIterator(np.int64(0))
        self.discard = DiscardIterator()
        self.initial = np.asarray(-1, dtype=np.int64)
        self.reducer = None
        self.transforms = {}
        self.workspace_sizes = {}

        def small(_):
            flags = np.int64(0)
            for i in range(source.size):
                value = source[i]
                if value < 0:
                    flags |= np.int64(1)
                    value += length[0]
                # Match the existing Python path exactly: it checks only the
                # upper bound after adding length ONCE, not value < -length.
                if value >= length[0]:
                    flags |= np.int64(2)
            # Device store in a cuda.compute op; pylint can't see _State indexing.
            # pylint: disable-next=unsupported-assignment-operation
            status[0] = -1 - flags
            return np.int8(0)

        def combine(left, right):
            # Nonnegative inputs are row indices; negative values are encoded
            # flags. Idempotent normalization makes OR associative over both.
            a, b = -left - 1, -right - 1
            if left >= 0:
                value = source[left]
                a = np.int64(0)
                if value < 0:
                    a = np.int64(1)
                    value += length[0]
                if value >= length[0]:
                    a |= np.int64(2)
            if right >= 0:
                value = source[right]
                b = np.int64(0)
                if value < 0:
                    b = np.int64(1)
                    value += length[0]
                if value >= length[0]:
                    b |= np.int64(2)
            return -1 - (a | b)

        def normalize(i):
            value = source[i]
            # pylint: disable-next=unsupported-assignment-operation
            output[i] = value + length[0] if value < 0 else value
            return np.int8(0)

        self.small, self.normalize = small, normalize
        self.reduce_op = make_op_adapter(combine)

    def transform(self, name, operation, count):
        if name not in self.transforms:
            adapter = make_op_adapter(operation)
            self.transforms[name] = (
                adapter,
                make_unary_transform(
                    d_in=self.iterator, d_out=self.discard, op=adapter
                ),
            )
        adapter, transform = self.transforms[name]
        transform(
            d_in=self.iterator,
            d_out=self.discard,
            op=adapter,
            num_items=count,
            stream=_Stream(),
        )

    def __call__(self, source, length, copied):
        with self.lock:
            try:
                # Only submission is serialized across streams, not the host
                # read: different streams have independent parameter buffers.
                with _native_lock:
                    length = np.int64(length)
                    if self.last_length is None or length != self.last_length:
                        self.length.fill(length)
                        self.last_length = length
                    status = cp.empty(1, dtype=cp.int64)
                    workspace = None
                    self.source.bind(source)
                    self.status.bind(status)
                    try:
                        if source.size <= 64:
                            self.transform("small", self.small, 1)
                        else:
                            if self.reducer is None:
                                self.reducer = make_reduce_into(
                                    d_in=self.iterator,
                                    d_out=self.status,
                                    op=self.reduce_op,
                                    h_init=self.initial,
                                )
                            arguments = {
                                "d_in": self.iterator,
                                "d_out": self.status,
                                "op": self.reduce_op,
                                "h_init": self.initial,
                                "num_items": source.size,
                                "stream": _Stream(),
                            }
                            if source.size not in self.workspace_sizes:
                                if len(self.workspace_sizes) >= 32:
                                    self.workspace_sizes.pop(
                                        next(iter(self.workspace_sizes))
                                    )
                                self.workspace_sizes[source.size] = self.reducer(
                                    temp_storage=None, **arguments
                                )
                            workspace = cp.empty(
                                self.workspace_sizes[source.size], dtype=cp.uint8
                            )
                            self.reducer(temp_storage=workspace, **arguments)
                    finally:
                        self.source.clear()
                        self.status.clear()
                # The sole mandatory host read. Keep reduction scratch alive
                # until it completes; do not defer errors through unsafe gathers.
                flags = -1 - int(status.get()[0])
                del workspace
                result = source
                if flags & 1:
                    # The wrapper supplies contiguous buffers. Preserve copy
                    # permission even on the error path; strided views are
                    # normalized in an owned snapshot before any writeback.
                    result = source if copied else cp.empty_like(source)
                    with _native_lock:
                        self.source.bind(source)
                        self.output.bind(result)
                        try:
                            self.transform("normalize", self.normalize, source.size)
                        finally:
                            self.source.clear()
                            self.output.clear()
                return result, bool(flags & 2), bool(flags & 1)
            except Exception:
                self.last_length = None
                self.source.clear()
                self.status.clear()
                self.output.clear()
                raise


@lru_cache(maxsize=32)
def _setup(device, context, stream):
    return _Validation()


def validate_carry(source, length, copied):
    # Resolve virtual inputs before touching cached parameter state; a reentrant
    # materializer must not overwrite the outer call's bound length or buffers.
    (source,) = maybe_materialize(source)
    if source.size == 0:
        return source, False
    # CCCL 1.3 requires C-contiguous captured state. Do not disguise strided
    # arrays as contiguous: validate/normalize a real snapshot and preserve the
    # original caller's identity and mutation permissions during writeback.
    contiguous = source.flags.c_contiguous
    work = source if contiguous else cp.ascontiguousarray(source)
    with _cache_lock, _native_lock:
        setup = _setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            cp.cuda.get_current_stream().ptr,
        )
    result, invalid, negative = setup(work, length, copied if contiguous else True)
    if contiguous:
        return result, invalid
    if not negative:
        return source, invalid
    if copied:
        source[...] = result
        return source, invalid
    return result, invalid
