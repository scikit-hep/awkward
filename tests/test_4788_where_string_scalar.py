# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("where", [ak.where, np.where])
def test_where_string_scalar(where):
    condition = ak.Array([True, False, True])
    strings = ak.Array(["ab", "c", "de"])

    out = where(condition, strings, "z")
    assert out.to_list() == ["ab", "z", "de"]
    assert str(out.type) == "3 * string"

    out = where(condition, "z", strings)
    assert out.to_list() == ["z", "c", "z"]
    assert str(out.type) == "3 * string"

    out = where(condition, "x", "y")
    assert out.to_list() == ["x", "y", "x"]
    assert str(out.type) == "3 * string"


def test_where_string_scalar_other_layouts():
    condition = ak.Array([True, False, True])
    out = ak.where(condition, ak.Array([b"a", b"b", b"c"]), b"z")
    assert out.to_list() == [b"a", b"z", b"c"]
    assert str(out.type) == "3 * bytes"

    out = ak.where(condition, ak.Array(["a", None, "b"]), "z")
    assert out.to_list() == ["a", "z", "b"]
    assert str(out.type) == "3 * ?string"

    out = ak.where(
        ak.Array([[True, False], [False]]), ak.Array([["a", "b"], ["c"]]), "z"
    )
    assert out.to_list() == [["a", "z"], ["z"]]
    assert str(out.type) == "2 * var * string"

    out = ak.where(
        ak.to_backend(condition, "typetracer"),
        ak.to_backend(ak.Array(["ab", "c", "de"]), "typetracer"),
        "z",
    )
    assert str(out.type) == "3 * string"


def test_where_numbers_unchanged():
    condition = ak.Array([True, False, True])
    out = ak.where(condition, ak.Array([1.5, 2.5, 3.5]), 0)
    assert out.to_list() == [1.5, 0.0, 3.5]
    assert str(out.type) == "3 * float64"
    assert ak.where(condition, ak.Array(["ab", "c", "de"]), 1).to_list() == [
        "ab",
        1,
        "de",
    ]
