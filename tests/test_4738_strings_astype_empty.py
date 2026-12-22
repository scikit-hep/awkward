# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("to", [np.float64, np.int32])
def test_strings_astype_empty(to):
    result = ak.strings_astype(ak.Array(["1", "2"])[:0], to)
    assert result.tolist() == []
    assert result.type == ak.types.ArrayType(ak.types.NumpyType(np.dtype(to).name), 0)


def test_bytestrings_astype_empty():
    result = ak.strings_astype(ak.Array([b"1", b"2"])[:0], np.int32)
    assert result.tolist() == []
    assert result.type == ak.types.ArrayType(ak.types.NumpyType("int32"), 0)


def test_strings_astype_empty_listarray():
    layout = ak.to_layout(["1", "2"])
    listarray = ak.contents.ListArray(
        ak.index.Index64(np.zeros(0, dtype=np.int64)),
        ak.index.Index64(np.zeros(0, dtype=np.int64)),
        layout.content,
        parameters=layout.parameters,
    )
    result = ak.strings_astype(listarray, np.float64)
    assert result.tolist() == []
    assert result.type == ak.types.ArrayType(ak.types.NumpyType("float64"), 0)


def test_strings_astype_nested_empty():
    array = ak.Array([["1.1", "2.2"], ["3.3"]])
    result = ak.strings_astype(array[:, :0], np.float64)
    assert result.tolist() == [[], []]
    assert result.type == ak.types.ArrayType(
        ak.types.ListType(ak.types.NumpyType("float64")), 2
    )

    result = ak.strings_astype(array[:0], np.float64)
    assert result.tolist() == []
    assert result.type == ak.types.ArrayType(
        ak.types.ListType(ak.types.NumpyType("float64")), 0
    )


def test_strings_astype_empty_option():
    result = ak.strings_astype(ak.Array(["1", None])[:0], np.int32)
    assert result.tolist() == []
    assert result.type == ak.types.ArrayType(
        ak.types.OptionType(ak.types.NumpyType("int32")), 0
    )

    masked = ak.mask(ak.Array(["1", "2"])[:0], np.zeros(0, dtype=bool))
    result = ak.strings_astype(masked, np.int32)
    assert result.tolist() == []
    assert result.type == ak.types.ArrayType(
        ak.types.OptionType(ak.types.NumpyType("int32")), 0
    )


def test_strings_astype_empty_typetracer():
    array = ak.to_backend(ak.Array(["1", "2"])[:0], "typetracer")
    result = ak.strings_astype(array, np.float64)
    assert ak.backend(result) == "typetracer"
    assert result.type == ak.types.ArrayType(ak.types.NumpyType("float64"), 0)

    array = ak.to_backend(ak.Array([["1.1", "2.2"], ["3.3"]])[:, :0], "typetracer")
    result = ak.strings_astype(array, np.float64)
    assert ak.backend(result) == "typetracer"
    assert result.type == ak.types.ArrayType(
        ak.types.ListType(ak.types.NumpyType("float64")), 2
    )


def test_strings_astype_nonempty_unchanged():
    result = ak.strings_astype(ak.Array(["1", "22", None, "333"]), np.int64)
    assert result.tolist() == [1, 22, None, 333]


@pytest.mark.parametrize(
    "function",
    [
        lambda a: ak.zeros_like(a, dtype=np.float64),
        lambda a: ak.ones_like(a, dtype=np.float64),
        lambda a: ak.full_like(a, 3, dtype=np.float64),
    ],
)
def test_like_functions_empty_strings(function):
    result = function(ak.Array(["1", "2"])[:0])
    assert result.tolist() == []
    assert result.type == ak.types.ArrayType(ak.types.NumpyType("float64"), 0)


def test_like_functions_nonempty_strings():
    array = ak.Array(["1", "2"])
    assert ak.zeros_like(array, dtype=np.float64).tolist() == [0.0, 0.0]
    assert ak.ones_like(array, dtype=np.float64).tolist() == [1.0, 1.0]
    assert ak.full_like(array, 3, dtype=np.float64).tolist() == [3.0, 3.0]
