# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Union kernels consuming the canonical device-resident int64** offset table."""

import ctypes
from functools import lru_cache
from threading import RLock

from cuda.compute import (
    CountingIterator,
    DiscardIterator,
    OpKind,
    TransformIterator,
    gpu_struct,
    make_inclusive_scan,
    make_reduce_into,
    make_unary_transform,
)
from cuda.compute.op import make_op_adapter
from numba_cuda_mlir import cuda as numba_cuda

from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy

cp = Cupy.instance()._module
np = Numpy.instance()._module


@numba_cuda.jit(device=True)
def _load_i64(address, index):
    pointer = ctypes.cast(address, ctypes.POINTER(ctypes.c_int64))
    return pointer[index]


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
        if self.dtype.fields is not None:
            self.__cuda_array_interface__["descr"] = self.dtype.descr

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

        if self.dtype.fields is not None:
            self.__cuda_array_interface__["descr"] = self.dtype.descr


@gpu_struct
class _Prefixes:
    signed: np.int64
    positive: np.int64


def _prefixes(value):
    return _Prefixes(value, max(value, np.int64(0)))


def _add_prefixes(left, right):
    return _Prefixes(left.signed + right.signed, left.positive + right.positive)


class _Flatten:
    def __init__(self, tag_dtype, index_dtype, output_tag_dtype, combine):
        self.combine = combine
        self.stream = cp.cuda.get_current_stream()
        self.workspace = None
        self.tags = tags = _ArrayState(tag_dtype)
        self.index = index = _ArrayState(index_dtype)
        self.pointers = pointers = _ArrayState(np.int64)
        self.sizes = sizes = _ArrayState(np.int64)
        self.prefixes = prefixes = _ArrayState(_Prefixes.dtype)
        self.outtags = outtags = _ArrayState(output_tag_dtype)
        self.outindex = outindex = _ArrayState(np.int64)
        self.outoffsets = outoffsets = _ArrayState(np.int64)
        self.states = (
            tags,
            index,
            pointers,
            sizes,
            prefixes,
            outtags,
            outindex,
            outoffsets,
        )

        def size(row):
            pointer = pointers[tags[row]]
            at = np.int64(index[row])
            return _load_i64(pointer, at + 1) - _load_i64(pointer, at)

        def fill(item):
            # Upper-bound search skips repeated positions (empty/decreasing
            # ranges). Launch over output capacity; preserve the unwritten tail.
            # pylint: disable=unsupported-assignment-operation
            length = len(tags)
            if item < length:
                outoffsets[item + 1] = prefixes[item].signed
            if item < len(outtags) and item < prefixes[length - 1].positive:
                low, high = np.int64(0), np.int64(length)
                while low < high:
                    middle = (low + high) // 2
                    if prefixes[middle].positive <= item:
                        low = middle + 1
                    else:
                        high = middle
                row = low
                before = prefixes[row - 1].positive if row else np.int64(0)
                tag = tags[row]
                start = _load_i64(pointers[tag], np.int64(index[row]))
                outtags[item], outindex[item] = tag, start + item - before
            return np.int8(0)

        self.size, self.fill = size, fill
        self.iterator = CountingIterator(np.int64(0))
        self.discard = DiscardIterator()
        self.transforms = {}
        self.algorithms = {}
        self.initial = np.asarray(0, dtype=np.int64)

    def transform(self, name, operation, output, stream, length=None):
        # Prepared CCCL descriptors retain their last array argument. Bind only
        # metadata proxies, never invocation-owned arrays, into those objects.
        if name not in self.transforms:
            adapter = make_op_adapter(operation)
            state = _ArrayState(output.dtype) if hasattr(output, "dtype") else None
            self.transforms[name] = (adapter, None, state)
        adapter, prepared, state = self.transforms[name]
        if state is not None:
            state.bind(output)
        target = state if state is not None else output
        try:
            if prepared is None:
                prepared = make_unary_transform(
                    d_in=self.iterator, d_out=target, op=adapter
                )
                self.transforms[name] = (adapter, prepared, state)
            prepared(
                d_in=self.iterator,
                d_out=target,
                op=adapter,
                num_items=self.length if length is None else length,
                stream=stream,
            )
        finally:
            if state is not None:
                state.clear()

    def algorithm(self, name, factory, build, arguments):
        if name not in self.algorithms:
            states = {
                key: _ArrayState(build[key].dtype)
                for key in ("d_in", "d_out")
                if not isinstance(build[key], TransformIterator)
            }
            self.algorithms[name] = (None, {}, states)
        prepared, sizes, states = self.algorithms[name]
        for key, state in states.items():
            state.bind(arguments[key])
        build = {**build, **states}
        arguments = {**arguments, **states}
        try:
            if prepared is None:
                prepared = factory(**build)
                self.algorithms[name] = (prepared, sizes, states)
            items = arguments["num_items"]
            if items not in sizes:
                storage_bytes = prepared(temp_storage=None, **arguments)
                if len(sizes) == 32:
                    sizes.pop(next(iter(sizes)))
                sizes[items] = storage_bytes
            # Reuse bounded scratch only within this stream-owned setup.
            # Large one-off requests must not pin large allocations in caches.
            required = sizes[items]
            if required <= 1024 * 1024:
                if self.workspace is None or self.workspace.size < required:
                    self.workspace = cp.empty(required, dtype=cp.uint8)
                storage = self.workspace
            else:
                storage = cp.empty(required, dtype=cp.uint8)
            prepared(temp_storage=storage, **arguments)
        finally:
            for state in states.values():
                state.clear()

    def run(self, tags, index, pointers, outputs, length):
        self.length = length
        sizes = cp.empty(self.length, dtype=cp.int64)
        bindings = [
            (self.tags, tags[:length]),
            (self.index, index[:length]),
            (self.pointers, pointers),
            (self.sizes, sizes),
        ]
        if self.combine:
            prefixes = cp.empty(self.length, dtype=_Prefixes.dtype)
            bindings.extend(
                zip(
                    (self.prefixes, self.outtags, self.outindex, self.outoffsets),
                    (prefixes, *outputs),
                    strict=True,
                )
            )
        for state, array in bindings:
            state.bind(array)
        stream = _Stream()
        try:
            self.transform("sizes", self.size, sizes, stream)
            if self.combine:
                # One associative pair scan preserves both signed offsets and
                # positive carry positions, including decreasing offset pairs.
                source = TransformIterator(self.sizes, _prefixes)
                build = {
                    "d_in": source,
                    "d_out": prefixes,
                    "op": _add_prefixes,
                    "init_value": _Prefixes(np.int64(0), np.int64(0)),
                }
                arguments = {**build, "num_items": length, "stream": stream}
                self.algorithm("prefixes", make_inclusive_scan, build, arguments)
                self.transform(
                    "fill",
                    self.fill,
                    self.discard,
                    stream,
                    length=max(length, len(outputs[0])),
                )
            else:
                build = {
                    "d_in": sizes,
                    "d_out": outputs[0][:1],
                    "op": OpKind.PLUS,
                    "h_init": self.initial,
                }
                arguments = {**build, "num_items": self.length, "stream": stream}
                self.algorithm("total", make_reduce_into, build, arguments)
        finally:
            for state in self.states:
                state.clear()


@lru_cache(maxsize=32)
def _flatten_setup(
    device, context, stream, tag_dtype, index_dtype, output_tag_dtype, combine
):
    return _Flatten(tag_dtype, index_dtype, output_tag_dtype, combine)


_flatten_lock = RLock()


def _flatten(fromtags, fromindex, length, offsetsraws, outputs, combine):
    with _flatten_lock:
        setup = _flatten_setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            cp.cuda.get_current_stream().ptr,
            fromtags.dtype.str,
            fromindex.dtype.str,
            outputs[0].dtype.str,
            combine,
        )
        setup.run(fromtags, fromindex, offsetsraws, outputs, length)


def flatten_length(total_length, fromtags, fromindex, length, offsetsraws):
    total_length[:1] = 0
    if length:
        _flatten(fromtags, fromindex, length, offsetsraws, (total_length,), False)


def flatten_combine(
    totags, toindex, tooffsets, fromtags, fromindex, length, offsetsraws
):
    tooffsets[:1] = 0
    if length:
        _flatten(
            fromtags, fromindex, length, offsetsraws, (totags, toindex, tooffsets), True
        )


class _NestedFill:
    transform = _Flatten.transform
    algorithm = _Flatten.algorithm

    def __init__(self, tag_dtype, index_dtype, starts_dtype, counts_dtype):
        self.stream = cp.cuda.get_current_stream()
        self.parameter = parameter = cp.empty(1, dtype=np.int64)
        self.workspace = None
        self.last_tag = None
        self.tags = tags = _ArrayState(tag_dtype)
        self.index = index = _ArrayState(index_dtype)
        self.scratch = scratch = _ArrayState(starts_dtype)
        self.counts = counts = _ArrayState(counts_dtype)
        self.starts = starts = _ArrayState(starts_dtype)
        self.stops = stops = _ArrayState(starts_dtype)
        self.positive = positive = _ArrayState(np.int64)
        self.present_stops = present_stops = _ArrayState(np.int64)
        self.positions = positions = _ArrayState(np.int64)
        self.maxima = maxima = _ArrayState(np.int64)
        self.serial = serial = _ArrayState(np.int64)
        self.states = (
            tags,
            index,
            scratch,
            counts,
            starts,
            stops,
            positive,
            present_stops,
            positions,
            maxima,
            serial,
        )

        def prepare(row):
            # Fuse the old copy/add/maximum/where launches into one pass.
            # pylint: disable=unsupported-assignment-operation
            start, count = scratch[row], counts[row]
            starts[row], stops[row] = start, start + count
            positive[row] = max(count, 0)
            present_stops[row] = start + count if count > 0 else 0
            return np.int8(0)

        def prepare_small(_):
            # Bounded row metadata work only; output writes remain parallel.
            # pylint: disable=unsupported-assignment-operation
            rank, maximum, overlaps = np.int64(0), np.int64(0), np.int64(0)
            # Index explicitly: scratch is a metadata proxy lowered to a device
            # array, not a Python iterable supported by the CUDA compiler.
            for row in range(len(scratch)):  # pylint: disable=consider-using-enumerate
                start, count = scratch[row], counts[row]
                stop = start + count
                starts[row], stops[row] = start, stop
                if row > 0 and count > 0 and start < maximum:
                    overlaps = np.int64(1)
                maximum = max(maximum, stop if count > 0 else 0)
                maxima[row] = maximum
                rank += max(count, 0)
                positions[row] = rank
            serial[0] = overlaps
            return np.int8(0)

        def check(row):
            return np.int64(
                row > 0 and counts[row] > 0 and starts[row] < maxima[row - 1]
            )

        def fill(item):
            # Each destination has exactly one writer, including overlapping
            # or unordered ranges: the final covering row wins, as in the spec.
            # Ordered disjoint starts use an upper-bound search. The uncommon
            # unordered case searches backwards per output, never on one GPU
            # thread for the whole output. This can still be O(rows * capacity).
            # pylint: disable=unsupported-assignment-operation
            length = len(scratch)
            if item < length:
                scratch[item] = stops[item]
            if item >= len(tags):
                return np.int8(0)
            row = np.int64(-1)
            if serial[0] == 0:
                # maxima is nondecreasing even when empty/negative ranges have
                # arbitrary starts; find the first positive range ending later.
                low, high = np.int64(0), np.int64(length)
                while low < high:
                    middle = (low + high) // 2
                    if maxima[middle] <= item:
                        low = middle + 1
                    else:
                        high = middle
                if low < length and starts[low] <= item and item < stops[low]:
                    row = low
            else:
                for candidate in range(length - 1, -1, -1):
                    if starts[candidate] <= item and item < stops[candidate]:
                        row = candidate
                        break
            if row >= 0:
                rank = positions[row - 1] if row else np.int64(0)
                tags[item], index[item] = parameter[0], rank + item - starts[row]
            return np.int8(0)

        self.prepare, self.prepare_small = prepare, prepare_small
        self.check, self.fill = check, fill
        self.iterator = CountingIterator(np.int64(0))
        self.discard = DiscardIterator()
        self.transforms = {}
        self.algorithms = {}
        self.initial = np.asarray(0, dtype=np.int64)

    def transform_small(self, stream):
        if "small" not in self.transforms:
            adapter = make_op_adapter(self.prepare_small)
            prepared = make_unary_transform(
                d_in=self.iterator, d_out=self.discard, op=adapter
            )
            self.transforms["small"] = adapter, prepared
        adapter, prepared = self.transforms["small"]
        prepared(
            d_in=self.iterator,
            d_out=self.discard,
            op=adapter,
            num_items=1,
            stream=stream,
        )

    def run(self, tags, index, scratch, counts, tag, length):
        self.length = length
        # One arena per invocation; no input copy or scalar upload is needed.
        arena = cp.empty(7 * length + 1, dtype=cp.int64)
        starts, stops, positive, present_stops, positions, maxima, overlap = (
            arena[i * length : (i + 1) * length] for i in range(7)
        )
        serial = arena[-1:]
        arrays = (
            tags,
            index,
            scratch[:length],
            counts[:length],
            starts,
            stops,
            positive,
            present_stops,
            positions,
            maxima,
            serial,
        )
        for state, array in zip(self.states, arrays, strict=True):
            state.bind(array)
        stream = _Stream()
        try:
            # Updates and consumers share a stream; the caller holds the lock.
            if self.last_tag != tag:
                self.parameter.fill(np.int64(tag))
                self.last_tag = tag
            if length <= 64:
                self.transform_small(stream)
            else:
                self.transform("prepare", self.prepare, self.discard, stream)
                for name, source, target, op in (
                    ("positions", positive, positions, OpKind.PLUS),
                    ("maxima", present_stops, maxima, OpKind.MAXIMUM),
                ):
                    build = {
                        "d_in": source,
                        "d_out": target,
                        "op": op,
                        "init_value": self.initial,
                    }
                    arguments = {**build, "num_items": length, "stream": stream}
                    self.algorithm(name, make_inclusive_scan, build, arguments)
                self.transform("check", self.check, overlap, stream)
                build = {
                    "d_in": overlap,
                    "d_out": serial,
                    "op": OpKind.MAXIMUM,
                    "h_init": self.initial,
                }
                arguments = {**build, "num_items": length, "stream": stream}
                self.algorithm("overlap", make_reduce_into, build, arguments)
            self.transform(
                "fill", self.fill, self.discard, stream, length=max(length, len(tags))
            )
        except BaseException:
            self.last_tag = None
            raise
        finally:
            for state in self.states:
                state.clear()


@lru_cache(maxsize=32)
def _nested_setup(
    device, context, stream, tag_dtype, index_dtype, starts_dtype, counts_dtype
):
    return _NestedFill(tag_dtype, index_dtype, starts_dtype, counts_dtype)


_nested_lock = RLock()


def nestedfill_tags_index(totags, toindex, tmpstarts, tag, fromcounts, length):
    if not length:
        return
    with _nested_lock:
        setup = _nested_setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            cp.cuda.get_current_stream().ptr,
            totags.dtype.str,
            toindex.dtype.str,
            tmpstarts.dtype.str,
            fromcounts.dtype.str,
        )
        setup.run(totags, toindex, tmpstarts, fromcounts, int(tag), length)
