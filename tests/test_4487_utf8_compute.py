# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from awkward._backends.numpy import NumpyBackend

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def kernels():
    source = ROOT / "src/awkward/_connect/cuda/_utf8.py"
    tree = ast.parse(source.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]

    def transform(**kw):
        assert kw["stream"].__cuda_stream__() == (0, 123)
        for i in range(kw["num_items"]):
            value = kw["op"](i)
            if kw["d_out"] is not None:
                kw["d_out"][i] = value

    def reduce(**kw):
        assert kw["stream"].__cuda_stream__() == (0, 123)
        values = kw["d_in"][: kw["num_items"]]
        kw["d_out"][0] = (
            values.sum()
            if kw["op"] == "sum"
            else (values.max() if kw["op"] == "max" else values.min())
        )

    class DeviceArray(np.ndarray):
        def get(self):
            return np.asarray(self).copy()

    def zeros(*args, **kwargs):
        return np.zeros(*args, **kwargs).view(DeviceArray)

    module = SimpleNamespace(
        **{
            name: getattr(np, name)
            for name in ("empty", "zeros", "asarray", "maximum", "where", "int64")
        },
        cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=123)),
    )
    module.zeros = zeros
    namespace = {
        "__name__": "awkward._connect.cuda._utf8",
        "cp": module,
        "np": np,
        "numba_cuda": SimpleNamespace(jit=lambda **kwargs: lambda f: f),
        "dataclass": dataclass,
        "OpKind": SimpleNamespace(PLUS="sum", MAXIMUM="max", MINIMUM="min"),
        "CountingIterator": lambda x: x,
        "DiscardIterator": lambda: None,
        "unary_transform": transform,
        "reduce_into": reduce,
    }
    exec(compile(tree, str(source), "exec"), namespace)
    return SimpleNamespace(**namespace)


CASES = [
    [],
    [""],
    ["", ""],
    ["a", "", "abc"],
    ["é", "日本", "😀"],
    ["a\x00b", "Ω𐐷"],
    ["\U0010ffff", "\x7f", "\u0080", "\u07ff", "\u0800"],
]


def buffers(strings, dtype, origin):
    data = bytearray(b"x" * origin)
    offsets = [origin]
    for value in strings:
        data.extend(value.encode("utf-8"))
        offsets.append(len(data))
    return np.asarray(data, dtype=np.uint8), np.asarray(offsets, dtype=dtype)


@pytest.mark.parametrize("strings", CASES)
@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("origin", [0, 3])
def test_conversion(kernels, strings, dtype, origin):
    data, offsets = buffers(strings, dtype, origin)
    maximum = np.full(3, 99, dtype=np.int64)
    native_maximum = maximum.copy()
    backend = NumpyBackend.instance()
    error = backend[
        "awkward_NumpyArray_prepare_utf8_to_utf32_padded", np.uint8, dtype, np.int64
    ](data, offsets, len(offsets), native_maximum)
    assert error.str is None
    kernels.prepare(data, offsets, len(offsets), maximum)
    np.testing.assert_array_equal(maximum, native_maximum)
    width = int(maximum[0]) + 2
    output = np.full(width * len(strings) + 4, 99, dtype=np.uint32)
    native = output.copy()
    error = backend[
        "awkward_NumpyArray_utf8_to_utf32_padded", np.uint8, dtype, np.uint32
    ](data, offsets, len(offsets), width, native)
    assert error.str is None
    assert kernels.decode(data, offsets, len(offsets), width, output) is None
    np.testing.assert_array_equal(output, native)
    expected = [
        ord(c) for value in strings for c in value + "\x00" * (width - len(value))
    ] + [99] * 4
    assert output.tolist() == expected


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


def bounded_reference(row):
    # Independent statement of the contract: decode only this row's bytes; an
    # invalid leading byte -> U+FFFD (1 byte); a code point cut off by the end
    # of the row -> U+FFFD (rest of the row); continuation bytes are masked.
    result, position = [], 0
    while position < len(row):
        width = _width(row[position])
        if width == 0:
            result.append(0xFFFD)
            position += 1
        elif position + width > len(row):
            result.append(0xFFFD)
            position = len(row)
        else:
            value = row[position] & (0x7F if width == 1 else (1 << (7 - width)) - 1)
            for byte in row[position + 1 : position + width]:
                value = (value << 6) | (byte & 0x3F)
            result.append(value)
            position += width
    return result


def expected_padded(rows, width):
    result = []
    for row in rows:
        decoded = bounded_reference(row)
        result.extend(decoded + [0] * (width - len(decoded)))
    return result


def byte_buffers(rows, dtype, origin):
    data = b"x" * origin + b"".join(rows)
    offsets = np.cumsum([origin] + [len(r) for r in rows]).astype(dtype)
    return np.frombuffer(data, dtype=np.uint8).copy(), offsets


ILL_FORMED = [
    [b"a\x80"],
    [b"a\xbfb", b"\x80\x80"],
    [b"a\xc3", b"bc", b"d"],
    [b"\xe6\x97", b"xyz", b""],
    [b"ab", b"c\xe6"],
    [b"q", b"\xf0\x9f\x98", b"\x80z"],
    [b"ab", b"\xf0\x9f"],
    [b"\xf8", b"\xff", b"a\xffb"],
]


@pytest.mark.parametrize("rows", ILL_FORMED)
@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("origin", [0, 3])
def test_ill_formed_rows_are_bounded(kernels, rows, dtype, origin):
    data, offsets = byte_buffers(rows, dtype, origin)
    backend = NumpyBackend.instance()
    expected_max = max(len(bounded_reference(r)) for r in rows)
    native_maximum = np.full(2, 99, dtype=np.int64)
    maximum = native_maximum.copy()
    error = backend[
        "awkward_NumpyArray_prepare_utf8_to_utf32_padded", np.uint8, dtype, np.int64
    ](data, offsets, len(offsets), native_maximum)
    assert error.str is None
    kernels.prepare(data, offsets, len(offsets), maximum)
    assert native_maximum.tolist() == maximum.tolist() == [expected_max, 99]
    width = expected_max + 1
    native = np.full(width * len(rows) + 2, 99, dtype=np.uint32)
    output = native.copy()
    error = backend[
        "awkward_NumpyArray_utf8_to_utf32_padded", np.uint8, dtype, np.uint32
    ](data, offsets, len(offsets), width, native)
    assert error.str is None
    assert kernels.decode(data, offsets, len(offsets), width, output) is None
    expected = [*expected_padded(rows, width), 99, 99]
    assert native.tolist() == expected
    assert output.tolist() == expected


def test_fuzz(kernels):
    rng = np.random.default_rng(4487)
    pool = np.asarray(
        [0x00, 0x41, 0x7F, 0x80, 0xBF, 0xC0, 0xC2, 0xDF, 0xE0, 0xED, 0xEF, 0xF0,
         0xF4, 0xF5, 0xF8, 0xFF],
        dtype=np.uint8,
    )  # fmt: skip
    backend = NumpyBackend.instance()
    for _ in range(200):
        rows = [
            pool[rng.integers(0, len(pool), rng.integers(0, 7))].tobytes()
            for _ in range(rng.integers(1, 6))
        ]
        data, offsets = byte_buffers(rows, np.int64, 0)
        maximum = np.zeros(1, dtype=np.int64)
        backend[
            "awkward_NumpyArray_prepare_utf8_to_utf32_padded",
            np.uint8,
            np.int64,
            np.int64,
        ](data, offsets, len(offsets), maximum)
        emulated = np.zeros(1, dtype=np.int64)
        kernels.prepare(data, offsets, len(offsets), emulated)
        width = int(maximum[0])
        assert emulated[0] == width == max(len(bounded_reference(r)) for r in rows)
        native = np.zeros(width * len(rows), dtype=np.uint32)
        output = native.copy()
        backend[
            "awkward_NumpyArray_utf8_to_utf32_padded", np.uint8, np.int64, np.uint32
        ](data, offsets, len(offsets), width, native)
        kernels.decode(data, offsets, len(offsets), width, output)
        assert native.tolist() == output.tolist() == expected_padded(rows, width)


def test_to_numpy_ill_formed():
    # Used to hang (invalid lead byte) or take bytes from the next row.
    ak = pytest.importorskip("awkward")
    for rows, expected in [
        ([b"a\xffb"], ["a\ufffdb"]),
        ([b"a\xc3", b"bc", b"d"], ["a\ufffd", "bc", "d"]),
        ([b"\xe6\x97", b"xyz", b""], ["\ufffd", "xyz", ""]),
        ([b"ab", b"c\xe6"], ["ab", "c\ufffd"]),
    ]:
        data, offsets = byte_buffers(rows, np.int64, 0)
        array = ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets),
                ak.contents.NumpyArray(data, parameters={"__array__": "char"}),
                parameters={"__array__": "string"},
            )
        )
        assert ak.to_numpy(array).tolist() == expected


@pytest.mark.parametrize(
    "data,expected",
    [
        ([0xC0, 0x80], [0]),
        ([0xC2, 0x41], [129]),
        ([0xED, 0xA0, 0x80], [0xD800]),
        ([0xF4, 0x90, 0x80, 0x80], [0x110000]),
    ],
)
def test_cpu_byte_semantics(kernels, data, expected):
    data = np.asarray(data, dtype=np.uint8)
    offsets = np.asarray([0, len(data)], dtype=np.int64)
    output, native = np.full(3, 99, dtype=np.uint32), np.full(3, 99, dtype=np.uint32)
    error = NumpyBackend.instance()[
        "awkward_NumpyArray_utf8_to_utf32_padded", np.uint8, np.int64, np.uint32
    ](data, offsets, 2, 2, native)
    assert error.str is None
    assert kernels.decode(data, offsets, 2, 2, output) is None
    np.testing.assert_array_equal(output, native)
    assert output.tolist() == [*expected, 0, 99]


def test_native_width():
    numba = pytest.importorskip("numba")
    source = ROOT / "src/awkward/_connect/cuda/_utf8.py"
    tree = ast.parse(source.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_width"
    ]
    namespace = {"numba_cuda": SimpleNamespace(jit=lambda **kwargs: lambda f: f)}
    exec(compile(tree, str(source), "exec"), namespace)
    compiled = numba.njit(namespace["_width"])
    for byte in range(256):
        assert compiled(np.uint8(byte)) == namespace["_width"](byte)
