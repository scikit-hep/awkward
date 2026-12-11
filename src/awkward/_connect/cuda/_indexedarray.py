# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Prepared IndexedArray simplification with canonical first-error writes."""

from functools import lru_cache
from threading import RLock

from cuda.compute import (
    CountingIterator,
    DiscardIterator,
    make_reduce_into,
    make_unary_transform,
)
from cuda.compute.op import make_op_adapter

from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy

cp = Cupy.instance()._module
np = Numpy.instance()._module
_setup_lock = RLock()


class _Stream:
    def __init__(self):
        self.stream = cp.cuda.get_current_stream()

    def __cuda_stream__(self):
        return (0, self.stream.ptr)


class _ArrayState:
    # CCCL rewrites captured CUDA-array-interface objects into device arrays.
    # These proxies carry launch metadata only; indexing in compiled operators
    # acts on the replacement arrays, not on this Python class.
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
        self.clear()

    def bind(self, array):
        interface = array.__cuda_array_interface__
        self.__cuda_array_interface__ = {
            "shape": tuple(interface["shape"]),
            "strides": interface.get("strides"),
            "typestr": interface["typestr"],
            "data": (interface["data"][0], False),
            "version": 3,
        }

    def __len__(self):
        return self.__cuda_array_interface__["shape"][0]

    def data_ptr(self):
        return self.__cuda_array_interface__["data"][0]

    def clear(self):
        self.__cuda_array_interface__ = {
            "shape": (0,),
            "strides": None,
            "typestr": self.dtype.str,
            "data": (0, False),
            "version": 3,
        }


class _Simplify:
    def __init__(self, output_dtype, outer_dtype, inner_dtype):
        self.lock = RLock()
        self.output = output = _ArrayState(output_dtype)
        self.outer = outer = _ArrayState(outer_dtype)
        self.inner = inner = _ArrayState(inner_dtype)
        self.status = status = _ArrayState(np.int64)

        def small(_):
            # CCCL substitutes device arrays for metadata proxies.
            # pylint: disable=unsupported-assignment-operation
            length, innerlength = status[2], status[3]
            status[0] = length
            status[1] = np.int64(9223372036854775807)
            for row in range(length):
                index = np.int64(outer[row])
                if index >= 0 and index >= innerlength:
                    status[0] = row
                    status[1] = index
                    break
                output[row] = -1 if index < 0 else np.int64(inner[index])
            return np.int8(0)

        def combine(left, right):
            # Map valid row numbers to the length sentinel, then take MIN.
            # The map is idempotent, making this associative/commutative on
            # row numbers plus the sentinel. No stateful iterator is needed.
            length, innerlength = status[2], status[3]
            a = np.int64(length)
            if left < length:
                index = np.int64(outer[left])
                if index >= 0 and index >= innerlength:
                    a = left
            b = np.int64(length)
            if right < length:
                index = np.int64(outer[right])
                if index >= 0 and index >= innerlength:
                    b = right
            return a if a < b else b

        def write(row):
            # pylint: disable=unsupported-assignment-operation
            length = status[2]
            first = status[0]
            if row < first:
                index = np.int64(outer[row])
                output[row] = -1 if index < 0 else np.int64(inner[index])
            if row == 0:
                status[1] = (
                    np.int64(outer[first])
                    if first < length
                    else np.int64(9223372036854775807)
                )
            return np.int8(0)

        self.small, self.combine, self.write = small, combine, write
        self.iterator = CountingIterator(np.int64(0))
        self.discard = DiscardIterator()
        self.transforms = {}
        self.reducer = None
        self.reduce_operation = None
        self.initial = np.asarray(9223372036854775807, dtype=np.int64)

    def transform(self, name, operation, output, length, stream):
        if name not in self.transforms:
            adapter = make_op_adapter(operation)
            prepared = make_unary_transform(
                d_in=self.iterator, d_out=output, op=adapter
            )
            self.transforms[name] = (adapter, prepared)
        adapter, prepared = self.transforms[name]
        prepared(
            d_in=self.iterator,
            d_out=output,
            op=adapter,
            num_items=length,
            stream=stream,
        )

    def __call__(
        self, output, outer, length, inner, innerlength, stream, *, keepalive=None
    ):
        with self.lock:
            return self._launch(
                output, outer, length, inner, innerlength, stream, keepalive=keepalive
            )

    def _launch(
        self, output, outer, length, inner, innerlength, stream, *, keepalive=None
    ):
        # Status and reduction workspace belong to this invocation; cached
        # operators retain only descriptors. The small path remains fused.
        status = cp.asarray(
            [length, 9223372036854775807, length, innerlength], dtype=cp.int64
        )
        states = (self.output, self.outer, self.inner, self.status)
        for state, array in zip(states, (output, outer, inner, status), strict=True):
            state.bind(array)
        try:
            if length <= 64:
                self.transform("small", self.small, self.discard, 1, stream)
            else:
                first = status[:1]
                if self.reducer is None:
                    self.reduce_operation = make_op_adapter(self.combine)
                    self.reducer = make_reduce_into(
                        d_in=self.iterator,
                        d_out=first,
                        op=self.reduce_operation,
                        h_init=self.initial,
                    )
                arguments = {
                    "d_in": self.iterator,
                    "d_out": first,
                    "num_items": length,
                    "op": self.reduce_operation,
                    "h_init": self.initial,
                    "stream": stream,
                }
                # Workspace requirements depend on the runtime item count.
                storage_bytes = self.reducer(temp_storage=None, **arguments)
                storage = cp.empty(storage_bytes, dtype=cp.uint8)
                if keepalive is not None:
                    keepalive.append(storage)
                self.reducer(temp_storage=storage, **arguments)
                self.transform("write", self.write, self.discard, length, stream)
        finally:
            for state in states:
                state.clear()
        return status[:2]


@lru_cache(maxsize=32)
def _setup(device, context, output_dtype, outer_dtype, inner_dtype):
    return _Simplify(output_dtype, outer_dtype, inner_dtype)


def simplify_status(output, outer, length, inner, innerlength, *, keepalive=None):
    device = cp.cuda.runtime.getDevice()
    context = cp.cuda.driver.ctxGetCurrent()
    if not context:
        cp.cuda.runtime.setDevice(device)
        context = cp.cuda.driver.ctxGetCurrent()
    # Construction only creates metadata and closures. Compilation and launch
    # take the per-specialization lock, so unrelated cached calls can proceed.
    with _setup_lock:
        setup = _setup(
            device, context, output.dtype.str, outer.dtype.str, inner.dtype.str
        )
    return setup(
        output, outer, length, inner, innerlength, _Stream(), keepalive=keepalive
    )
