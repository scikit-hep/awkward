# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""UTF-8 to padded UTF-32 conversion with the CPU kernel's byte semantics.

Each row decodes only its own ``[start, stop)`` bytes. An invalid leading byte
becomes U+FFFD and consumes one byte; a code point truncated by the end of the
row becomes U+FFFD and consumes the rest of the row. Continuation bytes are
masked, not validated, so valid UTF-8 decodes exactly as before.
"""

from cuda.compute import (
    CountingIterator,
    DiscardIterator,
    OpKind,
    reduce_into,
    unary_transform,
)
from numba_cuda_mlir import cuda as numba_cuda

from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy

cp = Cupy.instance()._module
np = Numpy.instance()._module


@numba_cuda.jit(device=True)
def _width(byte):
    if byte & 0x80 == 0:
        return 1
    if byte & 0xE0 == 0xC0:
        return 2
    if byte & 0xF0 == 0xE0:
        return 3
    if byte & 0xF8 == 0xF0:
        return 4
    return 0


class _Stream:
    def __init__(self):
        self.stream = cp.cuda.get_current_stream()

    def __cuda_stream__(self):
        return (0, self.stream.ptr)


def _transform(op, length, output=None):
    if length:
        unary_transform(
            d_in=CountingIterator(np.int64(0)),
            d_out=DiscardIterator() if output is None else output,
            op=op,
            num_items=length,
            stream=_Stream(),
        )


def prepare(fromptr, fromoffsets, offsetslength, outmaxcodepoints):
    rows = max(0, offsetslength - 1)
    outmaxcodepoints[:1] = 0
    if not rows:
        return
    counts = cp.empty(rows, dtype=cp.int64)

    def count(row):
        position = np.int64(fromoffsets[row])
        stop = np.int64(fromoffsets[row + 1])
        result = np.int64(0)
        while position < stop:
            width = _width(fromptr[position])
            if width == 0:
                width = 1
            elif width > stop - position:
                width = stop - position
            position += width
            result += 1
        return result

    _transform(count, rows, counts)
    reduce_into(
        d_in=counts,
        d_out=outmaxcodepoints[:1],
        op=OpKind.MAXIMUM,
        num_items=rows,
        h_init=np.asarray(0, dtype=np.int64),
        stream=_Stream(),
    )


def decode(fromptr, fromoffsets, offsetslength, maxcodepoints, toptr):
    rows = max(0, offsetslength - 1)
    if not rows:
        return None
    parameters = cp.asarray([maxcodepoints], dtype=cp.int64)

    def fill(row):
        position = np.int64(fromoffsets[row])
        stop = np.int64(fromoffsets[row + 1])
        output = row * parameters[0]
        while position < stop:
            byte = np.int64(fromptr[position])
            width = _width(byte)
            if width == 0:
                toptr[output] = 0xFFFD  # U+FFFD REPLACEMENT CHARACTER
                position += 1
            elif width > stop - position:
                toptr[output] = 0xFFFD  # U+FFFD REPLACEMENT CHARACTER
                position = stop
            else:
                value = byte & (0x7F if width == 1 else (1 << (7 - width)) - 1)
                for j in range(1, width):
                    value = (value << 6) | (np.int64(fromptr[position + j]) & 0x3F)
                toptr[output] = value
                position += width
            output += 1
        return np.int8(0)

    # Zero the padding with one coalesced memset instead of a per-row loop:
    # rows are maxcodepoints apart, so per-thread padding stores don't coalesce
    # and dominated the run time when one long row sets a large padding width.
    toptr[: rows * maxcodepoints].fill(0)
    _transform(fill, rows)
    return None
