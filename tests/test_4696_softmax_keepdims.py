# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def _expected(rows):
    out = []
    for row in rows:
        if row is None:
            out.append(None)
        else:
            e = np.exp(np.asarray(row, dtype=np.float64))
            out.append((e / e.sum()).tolist())
    return out


def _check(result, expected):
    got = result.to_list()
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        if e is None:
            assert g is None
        else:
            assert g == pytest.approx(e)


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("mask_identity", [False, True])
def test_regular_rows_differ_from_length(keepdims, mask_identity):
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    array = ak.Array(data)
    result = ak.softmax(array, keepdims=keepdims, mask_identity=mask_identity)
    _check(result, _expected(data.tolist()))


@pytest.mark.parametrize("keepdims", [False, True])
def test_regular_square(keepdims):
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    array = ak.Array(data)
    result = ak.softmax(array, keepdims=keepdims)
    _check(result, _expected(data.tolist()))
    _check(result, ak.softmax(ak.Array(data.tolist())).to_list())


@pytest.mark.parametrize("keepdims", [False, True])
def test_regular_3d(keepdims):
    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4) / 10
    array = ak.Array(data)
    result = ak.softmax(array, keepdims=keepdims).to_list()
    e = np.exp(data)
    expected = e / e.sum(axis=-1, keepdims=True)
    assert np.asarray(result) == pytest.approx(expected)


@pytest.mark.parametrize("keepdims", [False, True])
def test_regular_axis_1_of_2d(keepdims):
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    array = ak.Array(data)
    result = ak.softmax(array, axis=1, keepdims=keepdims)
    _check(result, _expected(data.tolist()))


@pytest.mark.parametrize("keepdims", [False, True])
def test_mask_identity_flat_none(keepdims):
    array = ak.Array([None])
    result = ak.softmax(array, mask_identity=True, keepdims=keepdims)
    assert result.to_list() == [None]


@pytest.mark.parametrize("keepdims", [False, True])
def test_mask_identity_empty_list(keepdims):
    array = ak.Array([[], [1.0]])
    result = ak.softmax(array, mask_identity=True, keepdims=keepdims)
    assert result.to_list() == [[], [1.0]]


@pytest.mark.parametrize("keepdims", [False, True])
def test_mask_identity_empty_and_none_lists(keepdims):
    array = ak.Array([[1.0, 2.0], [], None, [3.0]])
    result = ak.softmax(array, mask_identity=True, keepdims=keepdims)
    _check(result, [_expected([[1.0, 2.0]])[0], [], None, [1.0]])


@pytest.mark.parametrize("keepdims", [False, True])
def test_mask_identity_regular_size_zero(keepdims):
    array = ak.Array(np.zeros((3, 0)))
    result = ak.softmax(array, mask_identity=True, keepdims=keepdims)
    assert result.to_list() == [[], [], []]


@pytest.mark.parametrize("keepdims", [False, True])
def test_empty_array(keepdims):
    array = ak.Array(np.zeros((0, 2)))
    result = ak.softmax(array, keepdims=keepdims)
    assert result.to_list() == []
