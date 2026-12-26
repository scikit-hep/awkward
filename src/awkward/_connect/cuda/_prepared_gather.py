# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Reusable CCCL offset transforms, without owning caller buffers.

Setups are keyed on dtypes (and host-side algorithm choices) only, never on
lengths: cuda.compute keys captured Python ints by value, so capturing a length
would rebuild the kernel for every new input size. Operators read lengths from
the shapes of their bound arrays instead, which are passed at launch time.
"""

from functools import lru_cache
from threading import RLock

import numpy as np
from cuda.compute import (
    CountingIterator,
    DiscardIterator,
    OpKind,
    make_inclusive_scan,
    make_reduce_into,
    make_segmented_reduce,
    make_unary_transform,
)
from cuda.compute.op import make_op_adapter

from awkward._nplikes.cupy import Cupy

cp = Cupy.instance()._module
# CCCL prepared transforms mutate their launch descriptors. Serialize host setup
# and launch, including factories that may share a globally cached descriptor.
_lock = RLock()


class _ArrayState:
    # CCCL rewrites captured CUDA-array-interface objects into device arrays.
    # These proxies carry launch metadata only; indexing in compiled operators
    # acts on the replacement arrays, not on this Python class.
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
        self.clear()

    def bind(self, array, length=None):
        # ``length`` narrows the visible shape to a declared prefix, so that
        # ``len(state)`` inside an operator is the kernel's length argument.
        interface = array.__cuda_array_interface__
        shape = tuple(interface["shape"])
        if length is not None:
            shape = (length, *shape[1:])
        self.__cuda_array_interface__ = {
            "shape": shape,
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


class _Gather:
    def __init__(self, outer_dtype, inner_dtype):
        self.outer = outer = _ArrayState(outer_dtype)
        self.inner = inner = _ArrayState(inner_dtype)

        def gather(i):
            return inner[outer[i]]

        self.operation = None
        self.gather = gather
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None

    def __call__(self, output, outer, inner, length, stream):
        self.outer.bind(outer)
        self.inner.bind(inner)
        try:
            self._launch(output, length, stream)
        finally:
            # Kernel arguments have been copied at launch. Retain no array
            # owners or active pointers in the Python operator's captured state.
            self.outer.clear()
            self.inner.clear()

    def _launch(self, output, length, stream):
        if self.operation is None:
            self.operation = make_op_adapter(self.gather)
        if self.prepared is None:
            self.prepared = make_unary_transform(
                d_in=self.iterator, d_out=output, op=self.operation
            )
        self.prepared(
            d_in=self.iterator,
            d_out=output,
            op=self.operation,
            num_items=length,
            stream=stream,
        )


@lru_cache(maxsize=16)
def _setup(device, context, outer_dtype, inner_dtype, output_dtype):
    return _Gather(outer_dtype, inner_dtype)


def gather_offsets(output, outer, inner, length, stream):
    if not length:
        return
    with _lock:
        setup = _setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            outer.dtype.str,
            inner.dtype.str,
            output.dtype.str,
        )
        setup(output, outer, inner, length, stream)


class _Ranges(_Gather):
    # The backward search avoids materializing one position per element or
    # launching a reduction. ``starts`` is bound to ``groups`` entries and
    # ``source`` to ``groups * width``, so the width is read from their shapes.
    def __init__(self, starts_dtype, source_dtype):
        self.outer = starts = _ArrayState(starts_dtype)
        self.inner = source = _ArrayState(source_dtype)

        def find_stop(i):
            width = len(source) // len(starts)
            start = i * width
            stop = start + width
            while stop > start and source[stop - 1] == -1:
                stop -= 1
            starts[i] = start  # pylint: disable=unsupported-assignment-operation
            return stop

        self.operation = None
        self.gather = find_stop
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None

    def __call__(self, stops, starts, source, groups, width, stream):
        self.outer.bind(starts, groups)
        self.inner.bind(source, groups * width)
        try:
            self._launch(stops, groups, stream)
        finally:
            self.outer.clear()
            self.inner.clear()


@lru_cache(maxsize=16)
def _ranges_setup(device, context, starts_dtype, source_dtype, stops_dtype, parallel):
    # Bound serial scanning to short groups. Long groups need parallel work
    # even when their count is too small to fill the device with one thread each.
    if parallel:
        return _ParallelRanges(starts_dtype, source_dtype)
    return _Ranges(starts_dtype, source_dtype)


def nonlocal_offsets(starts, stops, source, length, groups, stream):
    width = length // groups
    with _lock:
        setup = _ranges_setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            starts.dtype.str,
            source.dtype.str,
            stops.dtype.str,
            width > 64,
        )
        setup(stops, starts, source, groups, width, stream)


class _Missing(_Gather):
    # One work item per (group, column). ``nummissing`` is bound to ``maxcount``
    # entries and ``outer`` to ``outlength + 1``, so both sizes are read from
    # those shapes. Rows of a group stay in order, as in the CPU kernel.
    def __init__(self, nummissing_dtype, missing_dtype, offsets_dtype, outer_dtype):
        self.nummissing = nummissing = _ArrayState(nummissing_dtype)
        self.missing = missing = _ArrayState(missing_dtype)
        self.offsets = offsets = _ArrayState(offsets_dtype)
        self.outer = outer = _ArrayState(outer_dtype)

        def count(i):
            maxcount = len(nummissing)
            group = i // maxcount
            column = i % maxcount
            total = np.int64(0)
            for row in range(outer[group], outer[group + 1]):
                start = offsets[row]
                if column < offsets[row + 1] - start:
                    # Assignment targets the device array substituted by CCCL.
                    # pylint: disable-next=unsupported-assignment-operation
                    missing[start + column] = total
                else:
                    total += 1
            if group == len(outer) - 2:
                # Only the final group's totals are canonical output.
                # pylint: disable-next=unsupported-assignment-operation
                nummissing[column] = total
            return np.int8(0)

        self.operation = None
        self.gather = count
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None
        self.discard = DiscardIterator()

    def __call__(
        self, nummissing, missing, offsets, outer, outlength, maxcount, stream
    ):
        self.nummissing.bind(nummissing, maxcount)
        self.missing.bind(missing)
        self.offsets.bind(offsets)
        self.outer.bind(outer, outlength + 1)
        try:
            self._launch(self.discard, outlength * maxcount, stream)
        finally:
            self.nummissing.clear()
            self.missing.clear()
            self.offsets.clear()
            self.outer.clear()


@lru_cache(maxsize=16)
def _missing_setup(
    device, context, nummissing_dtype, missing_dtype, offsets_dtype, outer_dtype
):
    return _Missing(nummissing_dtype, missing_dtype, offsets_dtype, outer_dtype)


def nonlocal_missing(nummissing, missing, offsets, outer, outlength, maxcount, stream):
    if not outlength * maxcount:
        return
    with _lock:
        setup = _missing_setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            nummissing.dtype.str,
            missing.dtype.str,
            offsets.dtype.str,
            outer.dtype.str,
        )
        setup(nummissing, missing, offsets, outer, outlength, maxcount, stream)


def _first_error(left, right):
    # Zero is success; magnitude orders rows and sign preserves the error kind.
    # row + 1 fits int64 because a row precedes the final declared offset.
    if left == 0:
        return right
    if right == 0:
        return left
    return left if abs(left) <= abs(right) else right


class _Regular(_Gather):
    # ``offsets`` is bound to ``offsetslength`` entries, so ``rows`` is read
    # from its shape. ``chunk_size`` is a tuning constant, not an input size.
    def __init__(self, offsets_dtype, chunk_size, capture_bounds=False):
        self.outer = size = _ArrayState(np.int64)
        self.inner = offsets = _ArrayState(offsets_dtype)
        self.bounds = bounds = _ArrayState(np.int64)
        self.capture_bounds = capture_bounds

        def check(i):
            rows = len(offsets) - 1
            first = np.int64(offsets[1]) - np.int64(offsets[0])
            start = i * chunk_size
            stop = start + 1 if chunk_size == 1 else min(start + chunk_size, rows)
            if start == 0:
                # Assignment targets the device array substituted by CCCL.
                # pylint: disable-next=unsupported-assignment-operation
                size[0] = -1 if first < 0 else first
                if capture_bounds:
                    # Private caller metadata, not additional canonical outputs.
                    bounds[0] = np.int64(offsets[0])  # pylint: disable=unsupported-assignment-operation
                    bounds[1] = np.int64(offsets[len(offsets) - 1])  # pylint: disable=unsupported-assignment-operation
            for row in range(start, stop):
                count = np.int64(offsets[row + 1]) - np.int64(offsets[row])
                if count < 0:
                    return -(row + 1)
                if count != first:
                    return row + 1
            return np.int64(0)

        self.chunk_size = chunk_size
        self.operation = None
        self.gather = check
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None
        self.reducer = None
        self.reduce_operation = None
        self.initial = np.asarray(0, dtype=np.int64)

    def __call__(self, output, size, offsets, length, chunks, stream):
        self.outer.bind(size)
        self.inner.bind(offsets, length)
        try:
            self._launch(output, chunks, stream)
        finally:
            self.outer.clear()
            self.inner.clear()

    def validate(
        self, size, offsets, length, stream, *, status=None, bounds=None, keepalive=None
    ):
        chunks = (length - 1 + self.chunk_size - 1) // self.chunk_size
        if status is None:
            status = cp.empty(1, dtype=cp.int64)
        if self.capture_bounds:
            self.bounds.bind(bounds)
        try:
            if chunks == 1:
                self(status, size, offsets, length, 1, stream)
                return status
            errors = cp.empty(chunks, dtype=cp.int64)
            if keepalive is not None:
                keepalive.append(errors)
            self(errors, size, offsets, length, chunks, stream)
        finally:
            self.bounds.clear()
        if self.reducer is None:
            self.reduce_operation = make_op_adapter(_first_error)
            self.reducer = make_reduce_into(
                d_in=errors,
                d_out=status,
                op=self.reduce_operation,
                h_init=self.initial,
            )
        arguments = {
            "d_in": errors,
            "d_out": status,
            "num_items": chunks,
            "op": self.reduce_operation,
            "h_init": self.initial,
            "stream": stream,
        }
        storage_bytes = self.reducer(temp_storage=None, **arguments)
        storage = cp.empty(storage_bytes, dtype=cp.uint8)
        if keepalive is not None:
            keepalive.append(storage)
        self.reducer(temp_storage=storage, **arguments)
        return status


@lru_cache(maxsize=16)
def _regular_setup(device, context, offsets_dtype, chunk_size, capture_bounds=False):
    return _Regular(offsets_dtype, chunk_size, capture_bounds)


def regular_status(
    size,
    offsets,
    length,
    stream,
    *,
    chunk_size=64,
    status=None,
    bounds=None,
    keepalive=None,
):
    # The A100 sweep favors 64-row chunks: bounded serial work, fewer error
    # values, and no reduction launch for inputs containing at most 64 rows.
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    with _lock:
        setup = _regular_setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            offsets.dtype.str,
            chunk_size,
            bounds is not None,
        )
        return setup.validate(
            size,
            offsets,
            length,
            stream,
            status=status,
            bounds=bounds,
            keepalive=keepalive,
        )


class _ParallelRanges(_Gather):
    # ``starts`` is bound to ``groups`` entries and ``source`` to
    # ``groups * width``; both sizes are read from those shapes.
    def __init__(self, starts_dtype, source_dtype):
        self.outer = starts = _ArrayState(starts_dtype)
        self.inner = source = _ArrayState(source_dtype)
        self.boundaries = boundaries = _ArrayState(np.int64)

        def positions(i):
            groups = len(starts)
            width = len(source) // groups
            if i < groups:
                # pylint: disable-next=unsupported-assignment-operation
                starts[i] = i * width
            if i <= groups:
                # pylint: disable-next=unsupported-assignment-operation
                boundaries[i] = i * width
            # Empty groups reduce to their own start, avoiding a clamp kernel.
            return i + 1 if source[i] != -1 else (i // width) * width

        self.operation = None
        self.gather = positions
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None
        self.reducer = None
        self.reduce_operation = None
        self.initial = np.asarray(0, dtype=np.int64)

    def __call__(self, stops, starts, source, groups, width, stream):
        length = groups * width
        positions = cp.empty(length, dtype=cp.int64)
        boundaries = cp.empty(groups + 1, dtype=cp.int64)
        self.outer.bind(starts, groups)
        self.inner.bind(source, length)
        self.boundaries.bind(boundaries)
        try:
            self._launch(positions, length, stream)
        finally:
            self.outer.clear()
            self.inner.clear()
            self.boundaries.clear()
        first = boundaries[:-1]
        last = boundaries[1:]
        if self.reducer is None:
            self.reduce_operation = make_op_adapter(OpKind.MAXIMUM)
            self.reducer = make_segmented_reduce(
                d_in=positions,
                d_out=stops,
                start_offsets_in=first,
                end_offsets_in=last,
                op=self.reduce_operation,
                h_init=self.initial,
            )
        arguments = {
            "d_in": positions,
            "d_out": stops,
            "num_segments": groups,
            "start_offsets_in": first,
            "end_offsets_in": last,
            "op": self.reduce_operation,
            "h_init": self.initial,
            "max_segment_size": width,
            "stream": stream,
        }
        storage_bytes = self.reducer(temp_storage=None, **arguments)
        storage = cp.empty(storage_bytes, dtype=cp.uint8)
        self.reducer(temp_storage=storage, **arguments)


class _DropCount(_Gather):
    # ``offsets`` is bound to ``length_offsets`` entries and ``indexes`` to
    # ``length_indexes``; both lengths are read from those shapes.
    def __init__(self, dtype):
        self.outer = offsets = _ArrayState(dtype)
        self.inner = indexes = _ArrayState(dtype)

        def count(i):
            if offsets[len(offsets) - 1] > len(indexes):
                return np.int64(-1) if i == 0 else np.int64(0)
            total = np.int64(0)
            j = np.int64(0) if i == 0 else np.int64(offsets[i - 1])
            while j < np.int64(offsets[i]):
                if indexes[j] < 0:
                    total += 1
                j += 1
            return total

        self.operation = None
        self.gather = count
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None

    def __call__(
        self,
        counts,
        offsets,
        indexes,
        length,
        length_indexes,
        stream,
        *,
        keepalive=None,
    ):
        del keepalive  # No scratch in the serial counter.
        self.outer.bind(offsets, length)
        self.inner.bind(indexes, length_indexes)
        try:
            self._launch(counts, length, stream)
        finally:
            self.outer.clear()
            self.inner.clear()


class _DropCountTiled(_Gather):
    # Lengths are read from the bound shapes, as in _DropCount.
    def __init__(self, dtype):
        self.outer = offsets = _ArrayState(dtype)
        self.inner = indexes = _ArrayState(dtype)
        self.boundaries = boundaries = _ArrayState(np.int64)
        lanes = 32

        def count(i):
            length_offsets = len(offsets)
            if i <= length_offsets:
                # pylint: disable-next=unsupported-assignment-operation
                boundaries[i] = i * lanes
            if offsets[length_offsets - 1] > len(indexes):
                return np.int64(-1) if i == 0 else np.int64(0)
            row = i // lanes
            lane = i % lanes
            start = np.int64(0) if row == 0 else np.int64(offsets[row - 1])
            stop = np.int64(offsets[row])
            total = np.int64(0)
            # Logical lanes cooperate on tiles. Decreasing intervals are empty,
            # while later increasing intervals can revisit earlier entries.
            if stop <= start or lane >= stop - start:
                return total
            j = start + lane
            while j < stop:
                if indexes[j] < 0:
                    total += 1
                if stop - j <= lanes:
                    break
                j += lanes
            return total

        self.operation = None
        self.gather = count
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None
        self.reducer = None
        self.reduce_operation = None
        self.initial = np.asarray(0, dtype=np.int64)
        self.lanes = lanes

    def __call__(
        self,
        counts,
        offsets,
        indexes,
        length,
        length_indexes,
        stream,
        *,
        keepalive=None,
    ):
        partials = cp.empty(length * self.lanes, dtype=cp.int64)
        boundaries = cp.empty(length + 1, dtype=cp.int64)
        self.outer.bind(offsets, length)
        self.inner.bind(indexes, length_indexes)
        self.boundaries.bind(boundaries)
        try:
            self._launch(partials, length * self.lanes, stream)
        finally:
            self.outer.clear()
            self.inner.clear()
            self.boundaries.clear()
        first, last = boundaries[:-1], boundaries[1:]
        if self.reducer is None:
            self.reduce_operation = make_op_adapter(OpKind.PLUS)
            self.reducer = make_segmented_reduce(
                d_in=partials,
                d_out=counts,
                start_offsets_in=first,
                end_offsets_in=last,
                op=self.reduce_operation,
                h_init=self.initial,
            )
        arguments = {
            "d_in": partials,
            "d_out": counts,
            "num_segments": length,
            "start_offsets_in": first,
            "end_offsets_in": last,
            "op": self.reduce_operation,
            "h_init": self.initial,
            "max_segment_size": self.lanes,
            "stream": stream,
        }
        storage_bytes = self.reducer(temp_storage=None, **arguments)
        storage = cp.empty(storage_bytes, dtype=cp.uint8)
        if keepalive is not None:
            keepalive.extend((partials, boundaries, storage))
        self.reducer(temp_storage=storage, **arguments)


class _DropWrite(_Gather):
    def __init__(self, dtype):
        self.outer = output = _ArrayState(dtype)
        self.inner = offsets = _ArrayState(dtype)
        self.prefix = prefix = _ArrayState(np.int64)

        def write(i):
            if prefix[0] >= 0:
                # Assignment targets the device array substituted by CCCL.
                # pylint: disable-next=unsupported-assignment-operation
                output[i] = np.int64(offsets[i]) - prefix[i]
            return np.int8(0)

        self.operation = None
        self.gather = write
        self.iterator = CountingIterator(np.int64(0))
        self.prepared = None
        self.discard = DiscardIterator()

    def __call__(self, output, offsets, prefix, length, stream):
        self.outer.bind(output)
        self.inner.bind(offsets)
        self.prefix.bind(prefix)
        try:
            self._launch(self.discard, length, stream)
        finally:
            self.outer.clear()
            self.inner.clear()
            self.prefix.clear()


class _Drop:
    def __init__(self, dtype, tiled):
        self.count = (_DropCountTiled if tiled else _DropCount)(dtype)
        self.write = _DropWrite(dtype)
        self.scanner = None
        self.operation = None
        self.initial = np.asarray(0, dtype=np.int64)

    def __call__(
        self,
        output,
        indexes,
        offsets,
        length,
        length_indexes,
        stream,
        *,
        keepalive=None,
    ):
        counts = cp.empty(length, dtype=cp.int64)
        prefix = cp.empty(length, dtype=cp.int64)
        if keepalive is not None:
            keepalive.extend((counts, prefix))
        self.count(
            counts,
            offsets,
            indexes,
            length,
            length_indexes,
            stream,
            keepalive=keepalive,
        )
        if self.scanner is None:
            self.operation = make_op_adapter(OpKind.PLUS)
            self.scanner = make_inclusive_scan(
                d_in=counts, d_out=prefix, op=self.operation, init_value=self.initial
            )
        arguments = {
            "d_in": counts,
            "d_out": prefix,
            "num_items": length,
            "op": self.operation,
            "init_value": self.initial,
            "stream": stream,
        }
        storage_bytes = self.scanner(temp_storage=None, **arguments)
        storage = cp.empty(storage_bytes, dtype=cp.uint8)
        if keepalive is not None:
            keepalive.append(storage)
        self.scanner(temp_storage=storage, **arguments)
        self.write(output, offsets, prefix, length, stream)
        # Reuse the first count as the error flag instead of allocating status.
        return counts[:1]


@lru_cache(maxsize=16)
def _drop_setup(device, context, dtype, tiled):
    return _Drop(dtype, tiled)


def drop_status(
    output, indexes, offsets, length_offsets, length_indexes, stream, *, keepalive=None
):
    # Select from host metadata; a content-size hint can overestimate work
    # for sliced layouts, so the crossover must also be checked on a GPU.
    tiled = length_indexes > 1024 * max(length_offsets - 1, 1)
    with _lock:
        setup = _drop_setup(
            cp.cuda.runtime.getDevice(),
            cp.cuda.driver.ctxGetCurrent(),
            offsets.dtype.str,
            tiled,
        )
        return setup(
            output,
            indexes,
            offsets,
            length_offsets,
            length_indexes,
            stream,
            keepalive=keepalive,
        )
