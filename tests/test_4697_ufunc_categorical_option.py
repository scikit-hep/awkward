# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def categorical_option():
    return ak.with_parameter(ak.Array([None, 1.0, 2.0]), "__array__", "categorical")


def categorical_option_in_lists():
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(np.array([0, 2, 3])),
            ak.contents.IndexedOptionArray(
                ak.index.Index64(np.array([-1, 0, 1])),
                ak.contents.NumpyArray(np.array([1.0, 2.0])),
                parameters={"__array__": "categorical"},
            ),
        )
    )


def test_unary_ufunc():
    out = np.exp(categorical_option())
    assert out.to_list() == [
        None,
        pytest.approx(np.exp(1.0)),
        pytest.approx(np.exp(2.0)),
    ]
    assert str(out.type) == "3 * ?float64"


def test_binary_with_scalar():
    assert (categorical_option() + 1).to_list() == [None, 2.0, 3.0]


def test_binary_with_itself():
    a = categorical_option()
    assert (a + a).to_list() == [None, 2.0, 4.0]


def test_binary_with_plain_array():
    a = categorical_option()
    assert (a + ak.Array([10.0, 20.0, 30.0])).to_list() == [None, 21.0, 32.0]


def test_repeated_index():
    a = ak.Array(
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, -1, 0])),
            ak.contents.NumpyArray(np.array([1.5])),
            parameters={"__array__": "categorical"},
        )
    )
    assert (a + 1).to_list() == [2.5, None, 2.5]


def test_in_lists():
    out = np.exp(categorical_option_in_lists())
    assert out.to_list() == [
        [None, pytest.approx(np.exp(1.0))],
        [pytest.approx(np.exp(2.0))],
    ]
    assert str(out.type) == "2 * var * ?float64"


def test_softmax_in_lists():
    out = ak.softmax(categorical_option_in_lists(), axis=-1)
    assert out.to_list() == [[None, 1.0], [1.0]]


def test_std_in_regular_lists():
    inner = ak.contents.IndexedOptionArray(
        ak.index.Index64(np.array([-1])),
        ak.contents.EmptyArray(),
        parameters={"__array__": "categorical"},
    )
    x = ak.Array(
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0])),
            ak.contents.RegularArray(inner, size=1),
        )
    )
    assert np.isnan(ak.var(x, axis=0).to_list()).all()
    assert np.isnan(ak.std(x, axis=0).to_list()).all()


def test_all_missing():
    a = ak.Array(
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([-1, -1])),
            ak.contents.NumpyArray(np.array([1.0])),
            parameters={"__array__": "categorical"},
        )
    )
    assert np.exp(a).to_list() == [None, None]


def test_empty():
    a = ak.Array(
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([], dtype=np.int64)),
            ak.contents.NumpyArray(np.array([1.0])),
            parameters={"__array__": "categorical"},
        )
    )
    out = np.exp(a)
    assert out.to_list() == []
    assert str(out.type) == "0 * ?float64"


def test_without_missing_values():
    a = ak.Array(
        ak.contents.IndexedArray(
            ak.index.Index64(np.array([1, 0, 1])),
            ak.contents.NumpyArray(np.array([1.0, 2.0])),
            parameters={"__array__": "categorical"},
        )
    )
    assert (a + 1).to_list() == [3.0, 2.0, 3.0]
