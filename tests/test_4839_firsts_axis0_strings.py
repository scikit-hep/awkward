# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import pytest

import awkward as ak


@pytest.mark.parametrize("axis", [0, -1])
def test_string(axis):
    array = ak.Array(["abc", "d"])
    first = ak.firsts(array, axis=axis)
    assert isinstance(first, str)
    assert first == "abc"
    assert first == array[0]


def test_bytestring():
    array = ak.Array([b"abc", b"d"])
    first = ak.firsts(array, axis=0)
    assert isinstance(first, bytes)
    assert first == b"abc"


def test_option_string():
    assert ak.firsts(ak.Array(["abc", None]), axis=0) == "abc"
    assert ak.firsts(ak.Array([None, "abc"]), axis=0) is None


def test_empty_string_array():
    assert ak.firsts(ak.Array(["abc"])[:0], axis=0) is None


def test_empty_string():
    first = ak.firsts(ak.Array(["", "d"]), axis=0)
    assert isinstance(first, str)
    assert first == ""


def test_lowlevel():
    first = ak.firsts(ak.Array(["abc", "d"]), axis=0, highlevel=False)
    assert first == "abc"


def test_named_axis():
    array = ak.with_named_axis(ak.Array(["abc", "d"]), ("x",))
    assert ak.firsts(array, axis="x") == "abc"


def test_list_of_strings():
    array = ak.Array([["abc", "d"], []])
    assert ak.firsts(array, axis=0).to_list() == ["abc", "d"]
    assert ak.firsts(array, axis=1).to_list() == ["abc", None]
