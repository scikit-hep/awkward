# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def test_string_scalar_y():
    result = ak.where(ak.Array([True, False]), ak.Array(["ab", "c"]), "z")
    assert str(result.type) == "2 * string"
    assert result.to_list() == ["ab", "z"]


def test_string_scalar_x():
    result = ak.where(ak.Array([True, False]), "z", ak.Array(["ab", "c"]))
    assert str(result.type) == "2 * string"
    assert result.to_list() == ["z", "c"]


def test_string_scalar_both():
    result = ak.where(ak.Array([True, False, True]), "z", "w")
    assert str(result.type) == "3 * string"
    assert result.to_list() == ["z", "w", "z"]


def test_same_as_array():
    condition = ak.Array([True, False])
    x = ak.Array(["ab", "c"])
    expected = ak.where(condition, x, ak.Array(["z", "z"]))
    result = ak.where(condition, x, "z")
    assert result.type == expected.type
    assert result.to_list() == expected.to_list()


def test_bytes_scalar():
    result = ak.where(ak.Array([True, False]), ak.Array([b"ab", b"c"]), b"z")
    assert str(result.type) == "2 * bytes"
    assert result.to_list() == [b"ab", b"z"]


def test_nested():
    result = ak.where(
        ak.Array([[True, False], [False]]), ak.Array([["ab", "c"], ["d"]]), "z"
    )
    assert str(result.type) == "2 * var * string"
    assert result.to_list() == [["ab", "z"], ["z"]]


def test_option():
    result = ak.where(ak.Array([True, False, True]), ak.Array(["ab", None, "c"]), "z")
    assert str(result.type) == "3 * ?string"
    assert result.to_list() == ["ab", "z", "c"]


def test_empty():
    condition = ak.Array(np.array([], dtype=np.bool_))
    result = ak.where(condition, ak.Array(["ab"])[:0], "z")
    assert str(result.type) == "0 * string"
    assert result.to_list() == []


def test_numbers_and_string_scalar():
    result = ak.where(ak.Array([True, False]), ak.Array([1, 2]), "z")
    assert str(result.type) == "2 * union[int64, string]"
    assert result.to_list() == [1, "z"]


@pytest.mark.parametrize("value", ["z", b"z"])
def test_np_where(value):
    x = ak.Array(["ab", "c"]) if isinstance(value, str) else ak.Array([b"ab", b"c"])
    result = np.where(ak.Array([True, False]), x, value)
    assert result.to_list() == [x[0], value]
    assert str(result.type) == str(x.type)
