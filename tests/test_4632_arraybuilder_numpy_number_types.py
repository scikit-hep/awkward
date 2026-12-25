# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import itertools

import numpy as np
import pytest

import awkward as ak

NUMBER_DTYPES = [
    np.dtype(name)
    for name in [
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
    ]
]


def layout_dtype(array):
    return ak.to_layout(array).data.dtype


@pytest.mark.parametrize("dtype", NUMBER_DTYPES, ids=str)
def test_scalars_keep_their_dtype(dtype):
    values = [dtype.type(1), dtype.type(2), dtype.type(3)]
    array = ak.from_iter(values)
    assert layout_dtype(array) == dtype
    assert array.to_list() == [1, 2, 3]


@pytest.mark.parametrize(
    ("first", "second"),
    list(itertools.product(NUMBER_DTYPES, repeat=2)),
    ids=str,
)
def test_promotion_matches_numpy(first, second):
    array = ak.from_iter([first.type(1), second.type(2), first.type(3)])
    assert layout_dtype(array) == np.result_type(first, second)
    assert array.to_list() == [1, 2, 3]


@pytest.mark.parametrize("dtype", NUMBER_DTYPES, ids=str)
def test_python_numbers_are_64_bit(dtype):
    # Python int and float count as int64 and float64 on every platform (NumPy's
    # default integer is 32-bit on some, such as 32-bit Windows and pyodide)
    for python_number, python_dtype in ((2, np.int64), (2.5, np.float64)):
        for values in (
            [dtype.type(1), python_number],
            [python_number, dtype.type(1)],
        ):
            array = ak.from_iter(values)
            expected = np.result_type(dtype, python_dtype)
            assert layout_dtype(array) == expected
            assert array.to_list() == pytest.approx(values)


def test_python_numbers_unchanged():
    assert str(ak.from_iter([1, 2, 3]).type) == "3 * int64"
    assert str(ak.from_iter([1, 2.5]).type) == "2 * float64"
    assert str(ak.from_iter([1, 2.5, 1j]).type) == "3 * complex128"


def test_extreme_integers():
    values = [
        np.uint64(np.iinfo(np.uint64).max),
        np.uint64(0),
    ]
    assert ak.from_iter(values).to_list() == [2**64 - 1, 0]

    values = [np.int64(np.iinfo(np.int64).min), np.int8(-128)]
    array = ak.from_iter(values)
    assert layout_dtype(array) == np.int64
    assert array.to_list() == [-(2**63), -128]


def test_float16_round_trip_is_bit_exact():
    bits = np.arange(2**16, dtype=np.uint32).astype(np.uint16)
    values = bits.view(np.float16)
    array = ak.from_iter(list(values))
    out = ak.to_numpy(array)
    assert out.dtype == np.float16
    finite = ~np.isnan(values)
    assert np.array_equal(out[finite].view(np.uint16), bits[finite])
    assert np.isnan(out[~finite]).all()


def test_nested_numpy_arrays_keep_their_dtype():
    array = ak.from_iter([np.array([1, 2, 3], np.int32), np.array([], np.int32)])
    assert str(array.type) == "2 * var * int32"
    assert array.to_list() == [[1, 2, 3], []]

    array = ak.from_iter(np.array([[1.5, 2.5]], np.float32))
    assert str(array.type) == "1 * var * float32"

    array = ak.Array([np.array([1, 2], np.uint8), np.array([3], np.int8)])
    assert str(array.type) == "2 * var * int16"


def test_records_and_tuples():
    array = ak.from_iter(
        [{"x": np.uint16(1), "y": (np.float32(1.5), np.int8(1))}, {"x": None}]
    )
    assert str(array.type) == "2 * {x: ?uint16, y: ?(float32, int8)}"
    assert array.to_list() == [{"x": 1, "y": (1.5, 1)}, {"x": None, "y": None}]


def test_options():
    for values in (
        [None, np.int8(1), np.int16(2)],
        [np.int8(1), None, np.int16(2)],
    ):
        array = ak.from_iter(values)
        assert str(array.type) == "3 * ?int16"
        assert array.to_list() == [None if x is None else int(x) for x in values]


def test_unions_keep_one_promoted_number_content():
    array = ak.from_iter(["a", np.int8(1), np.uint8(2), np.float16(0.5)])
    assert str(array.type) == "4 * union[string, float32]"
    assert ak.to_layout(array).contents[1].length == 3
    assert array.to_list() == ["a", 1, 2, 0.5]

    array = ak.from_iter([[1], np.int8(1), np.int8(2)])
    assert str(array.type) == "3 * union[var * int64, int8]"

    array = ak.from_iter([True, np.int8(1)])
    assert str(array.type) == "2 * union[bool, int8]"


def test_complex():
    array = ak.from_iter([np.float32(1.5), 1j])
    assert str(array.type) == "2 * complex128"
    assert array.to_list() == [1.5, 1j]

    array = ak.from_iter([1j, np.int8(1)])
    assert str(array.type) == "2 * complex128"
    assert array.to_list() == [1j, 1]


def test_extended_precision_is_float64():
    array = ak.from_iter([np.longdouble(1.5)])
    assert layout_dtype(array) == np.float64


@pytest.mark.parametrize("dtype", NUMBER_DTYPES, ids=str)
def test_arraybuilder_type_and_snapshot(dtype):
    builder = ak.ArrayBuilder()
    builder.append(dtype.type(1))
    builder.append(dtype.type(2))
    assert str(builder.type) == f"2 * {dtype}"
    assert builder.snapshot().to_list() == [1, 2]


def test_arraybuilder_append():
    builder = ak.ArrayBuilder()
    builder.append(np.int16(1))
    builder.append(np.int16(2))
    assert str(builder.type) == "2 * int16"

    builder.integer(3)
    assert str(builder.type) == "3 * int64"
    assert builder.snapshot().to_list() == [1, 2, 3]


def test_arraybuilder_integer_and_real_are_64_bit():
    builder = ak.ArrayBuilder()
    builder.integer(np.int8(1))
    builder.real(np.float32(1.5))
    assert str(builder.type) == "2 * float64"


def test_other_scalar_types_use_their_dtype():
    # np.longlong and np.ulonglong can be distinct types from np.int64 and
    # np.uint64 with the same dtype
    array = ak.from_iter([np.longlong(3), np.int8(1)])
    assert layout_dtype(array) == np.int64
    assert ak.from_iter([np.ulonglong(3)]).to_list() == [3]
    assert layout_dtype(ak.from_iter([np.ulonglong(3)])) == np.uint64

    class Float32Subclass(np.float32):
        pass

    array = ak.from_iter([Float32Subclass(1.5)])
    assert layout_dtype(array) == np.float32
    assert array.to_list() == [1.5]
