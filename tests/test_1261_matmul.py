# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


def test_issue_example():
    v = np.asarray([1, 2, 3])
    A = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    vT1 = np.asarray([[1], [2], [3]])
    vT2 = np.asarray([1, 2, 3])

    av, aA, avT1, avT2 = (ak.Array(x.tolist()) for x in (v, A, vT1, vT2))

    assert (av @ aA @ avT1).to_list() == (v @ A @ vT1).tolist()
    assert av @ aA @ avT2 == v @ A @ vT2


@pytest.mark.parametrize(
    ("left_shape", "right_shape"),
    [
        ((3,), (3,)),
        ((3,), (3, 4)),
        ((2, 3), (3,)),
        ((2, 3), (3, 4)),
        ((5, 2, 3), (5, 3, 4)),
        ((5, 2, 3), (3, 4)),
        ((2, 3), (5, 3, 4)),
        ((1, 2, 3), (5, 3, 4)),
        ((6, 5, 2, 3), (5, 3, 4)),
        ((3,), (5, 3, 4)),
        ((5, 2, 3), (3,)),
        ((2, 0), (0, 4)),
    ],
)
@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.complex128, np.bool_])
@pytest.mark.parametrize("ragged", [False, True])
def test_matches_numpy(left_shape, right_shape, dtype, ragged):
    rng = np.random.default_rng(1261)
    left = rng.integers(0, 3, left_shape).astype(dtype)
    right = rng.integers(0, 3, right_shape).astype(dtype)
    expected = np.matmul(left, right)

    if ragged:
        # same values, but every dimension stored as a variable-length list
        a, b = ak.Array(left.tolist()), ak.Array(right.tolist())
    else:
        a, b = ak.Array(left), ak.Array(right)

    if ragged and 0 in left_shape:
        # a variable-length matrix with no columns cannot remember how many
        # columns the result should have
        return

    for result in (a @ b, np.matmul(a, b), a @ right, left @ b):
        if expected.ndim == 0:
            assert result == expected
        else:
            assert ak.to_list(result) == expected.tolist()
            if not ragged:
                assert ak.to_numpy(result).dtype == expected.dtype


def test_ragged_batch():
    a = ak.Array(
        [
            [[1, 2], [3, 4]],
            [[1, 2, 3]],
            [],
            [[2.0], [3.0], [4.0]],
        ]
    )
    b = ak.Array(
        [
            [[1, 0], [0, 1]],
            [[1], [1], [1]],
            [],
            [[1, 2]],
        ]
    )
    result = a @ b
    assert result.to_list() == [
        [[1, 2], [3, 4]],
        [[6]],
        [],
        [[2, 4], [3, 6], [4, 8]],
    ]
    assert str(result.type) == "4 * var * var * float64"


def test_ragged_batch_against_single_matrix():
    a = ak.Array([[[1, 2], [3, 4], [5, 6]], [], [[1, 1]]])
    m = np.array([[0, 1], [1, 0]])
    assert (a @ m).to_list() == [[[2, 1], [4, 3], [6, 5]], [], [[1, 1]]]
    assert (a @ ak.Array(m)).to_list() == (a @ m).to_list()
    assert (a @ ak.Array(m.tolist())).to_list() == (a @ m).to_list()


def test_batch_of_ragged_vectors():
    # As in NumPy, a 2-d operand is one matrix, not a batch of vectors; a batch
    # of vectors is written with an explicit length-1 dimension.
    v = ak.Array([[1, 2], [1, 2, 3], []])
    m = ak.Array([[[1, 0], [0, 1]], [[1], [1], [1]], []])
    assert (v[:, np.newaxis, :] @ m)[:, 0].to_list() == [[1, 2], [6], []]
    w = ak.Array([[1, 2], [5], []])
    assert (m @ w[:, :, np.newaxis])[:, :, 0].to_list() == [[1, 2], [5, 5, 5], []]


def test_mismatched_inner_dimensions():
    a = ak.Array([[[1, 2]], [[1, 2, 3]]])
    b = ak.Array([[[1], [1]], [[1], [1]]])
    with pytest.raises(ValueError, match="inner dimensions"):
        a @ b
    with pytest.raises(ValueError):
        ak.Array(np.ones((2, 3))) @ ak.Array(np.ones((2, 3)))


def test_scalar_operand():
    with pytest.raises(ValueError, match="not have enough dimensions"):
        ak.Array([1, 2, 3]) @ 2


def test_unsupported_kwargs():
    with pytest.raises(TypeError, match="does not support"):
        np.matmul(ak.Array([[1, 2]]), ak.Array([[1], [2]]), dtype=np.float64)


@pytest.mark.parametrize(
    "array",
    [
        ak.Array([[1, None], [3, 4]]),
        ak.Array([[{"x": 1}], [{"x": 2}]]),
        ak.Array([["a", "b"], ["c", "d"]]),
    ],
)
def test_unsupported_types_still_raise(array):
    with pytest.raises((NotImplementedError, TypeError)):
        array @ array


def test_typetracer():
    a = ak.Array([[[1.0, 2.0], [3.0, 4.0]], [[1.0]]], backend="typetracer")
    b = ak.Array([[[1.0], [1.0]], [[2.0]]], backend="typetracer")
    result = a @ b
    assert str(result.type) == "2 * var * var * float64"
