# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Bounded, stream-owned prepared transforms for RegularArray carry kernels."""

from functools import lru_cache
from threading import RLock

from cuda.compute import CountingIterator, DiscardIterator, make_unary_transform
from cuda.compute.op import make_op_adapter

from awkward._connect.cuda._regulararray import _ArrayState, _Stream
from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy

cp = Cupy.instance()._module
np = Numpy.instance()._module
_setup_lock = RLock()


class _State(_ArrayState):
    def __init__(self, dtype, rank=1):
        self.rank = rank
        super().__init__(dtype)

    def clear(self):
        super().clear()
        self.__cuda_array_interface__["shape"] = (0,) * self.rank

    @property
    def size(self):
        size = 1
        for length in self.shape:
            size *= length
        return size

    @property
    def shape(self):
        return self.__cuda_array_interface__["shape"]


class _Prepared:
    def __init__(self, kind, dtypes):
        self.lock = RLock()
        # Keep the stream object alive with its cached parameter buffers, so a
        # destroyed stream handle cannot be recycled into this cache entry.
        self.stream = cp.cuda.get_current_stream()
        self.iterator = CountingIterator(np.int64(0))
        self.discard = DiscardIterator()
        self.transform = None
        self.states = tuple(
            _State(dtype, 2 if kind == "range" else 1) for dtype in dtypes
        )
        self.parameters = tuple(
            cp.empty(1, dtype=cp.int64)
            for _ in range(3 if kind == "range" else 1 if kind == "array" else 0)
        )
        self.last_parameters = None
        output = self.states[0]
        if kind == "range":
            size, start, step = self.parameters

            def operation(k):
                width = output.shape[1]
                row, column = k // width, k % width
                output[row, column] = row * size[0] + start[0] + column * step[0]
                return np.int8(0)

        elif kind == "carry":
            source = self.states[1]

            def operation(k):
                width = output.size // source.size
                output[k] = np.int64(source[k // width]) * width + k % width
                return np.int8(0)

        else:
            advanced, source = self.states[1:]
            (size,) = self.parameters

            def operation(k):
                width = source.size
                column = k % width
                output[k] = (k // width) * size[0] + source[column]
                advanced[k] = column
                return np.int8(0)

        self.operation = make_op_adapter(operation)

    def __call__(self, arrays, parameters, items):
        # Updating parameters and enqueueing their consumer is one critical
        # section on this stream. Other streams have independent cache entries.
        with self.lock:
            try:
                values = tuple(np.int64(value) for value in parameters)
                for i, (buffer, value) in enumerate(
                    zip(self.parameters, values, strict=True)
                ):
                    if self.last_parameters is None or value != self.last_parameters[i]:
                        # Device fill passes a scalar kernel argument (zero may
                        # use memset); no host parameter-array upload. Constant
                        # warmed metadata causes no parameter-update launches.
                        buffer.fill(value)
                self.last_parameters = values
                for state, array in zip(self.states, arrays, strict=True):
                    state.bind(array)
                if self.transform is None:
                    self.transform = make_unary_transform(
                        d_in=self.iterator, d_out=self.discard, op=self.operation
                    )
                self.transform(
                    d_in=self.iterator,
                    d_out=self.discard,
                    op=self.operation,
                    num_items=items,
                    stream=_Stream(),
                )
            except Exception:
                self.last_parameters = None
                raise
            finally:
                for state in self.states:
                    state.clear()


@lru_cache(maxsize=32)
def _setup(device, context, stream, kind, dtypes):
    return _Prepared(kind, dtypes)


def _run(kind, arrays, parameters, items):
    if items == 0:
        return
    stream = cp.cuda.get_current_stream()
    with _setup_lock:
        setup = _setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            stream.ptr,
            kind,
            tuple(array.dtype.str for array in arrays),
        )
        # Serialize native descriptor rebinding across entries as well: the
        # cuda.compute factory may share a cached prepared object. GPU work on
        # independent streams still overlaps after submission returns.
        setup(arrays, parameters, items)


def carry(output, source, length, size):
    if length <= 0 or size <= 0:
        return
    count = length * size
    _run("carry", (output[:count], source[:length]), (), count)


def next_array(output, advanced, source, length, lenarray, size):
    if length <= 0 or lenarray <= 0:
        return
    count = length * lenarray
    _run("array", (output[:count], advanced[:count], source[:lenarray]), (size,), count)


def next_range(output, start, step, length, size, nextsize):
    if length <= 0 or nextsize <= 0:
        return
    count = length * nextsize
    _run(
        "range",
        (output[:count].reshape((length, nextsize)),),
        (size, start, step),
        count,
    )
