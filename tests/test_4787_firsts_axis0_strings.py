# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


@pytest.mark.parametrize(
    "array,expected",
    [
        (ak.Array(["abc", "d"]), "abc"),
        (ak.Array([b"abc", b"d"]), b"abc"),
        (ak.Array([None, "d"]), None),
        (ak.Array(["abc"])[:0], None),
    ],
)
def test_firsts_axis0_strings(array, expected):
    assert ak.firsts(array, axis=0) == expected
    assert ak.firsts(array, axis=0, highlevel=False) == expected


def test_firsts_axis0_unchanged():
    assert ak.firsts(ak.Array([1, 2]), axis=0) == 1
    assert ak.firsts(ak.Array([["abc", "d"], []]), axis=1).to_list() == ["abc", None]
