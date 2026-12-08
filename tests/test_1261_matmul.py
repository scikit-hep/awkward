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

    if ragged and left_shape == (2, 0):
        # as nested lists, the (0, 4) right operand is just [], a 1-d vector
        assert (a @ b).to_list() == [0, 0]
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


def test_random_ragged_batches_match_numpy_per_matrix():
    rng = np.random.default_rng(4638)
    n = 500
    rows, inner, cols = (rng.integers(0, 6, n) for _ in range(3))
    lefts = [rng.random((i, j)) for i, j in zip(rows, inner, strict=True)]
    rights = [rng.integers(-3, 3, (j, k)) for j, k in zip(inner, cols, strict=True)]
    result = ak.Array([x.tolist() for x in lefts]) @ ak.Array(
        [x.tolist() for x in rights]
    )
    for i, (x, y) in enumerate(zip(lefts, rights, strict=True)):
        expected = x @ y
        if inner[i] == 0:
            # a ragged matrix with no rows cannot say how many columns it has
            assert ak.num(result[i], axis=0) == rows[i]
            assert ak.all(result[i] == 0)
        else:
            np.testing.assert_allclose(
                np.asarray(result[i].to_list()).reshape(expected.shape), expected
            )


def test_regular_batch_of_ragged_matrices_keeps_regular_batch():
    a = ak.to_regular(ak.Array([[[[1, 2]], [[3, 4]]], [[[5, 6]], [[7, 8]]]]), axis=1)
    b = ak.to_regular(
        ak.Array([[[[1], [1]], [[1], [0]]], [[[0], [1]], [[2], [2]]]]), axis=1
    )
    result = a @ b
    assert result.to_list() == [[[[3]], [[3]]], [[[6]], [[30]]]]
    assert str(result.type) == "2 * 2 * var * var * int64"


def test_non_rectangular_matrix():
    with pytest.raises(ValueError, match="rectangular"):
        ak.Array([[[1, 2], [3]]]) @ ak.Array([[[1], [1]]])


def test_mismatched_batch_lengths():
    a = ak.Array([[[1.0]], [[2.0]]])
    b = ak.Array([[[1.0]], [[2.0]], [[3.0]]])
    with pytest.raises(ValueError, match="inner dimensions"):
        a @ b


def _run_on_host(a, b, left_first, right_first, length, stride, out):
    # host emulation of awkward_matmul_ragged in awkward/_connect/cuda/_compute.py
    for t in range(len(out)):
        s = np.arange(length[t])
        out[t] = np.sum(a[left_first[t] + s] * b[right_first[t] + s * stride[t]])


@pytest.mark.parametrize(
    ("left_dtype", "right_dtype"),
    [
        (np.float64, np.float64),
        (np.int32, np.int32),
        (np.int64, np.float32),
        (np.bool_, np.bool_),
        (np.complex128, np.complex128),
        (np.float64, np.complex64),
    ],
)
def test_elementwise_matches_grouped(left_dtype, right_dtype):
    # the CUDA path computes one dot product per output element; check its
    # index arithmetic and dtype handling on the host against the grouped
    # (BLAS) path
    from awkward._connect import matmul

    rng = np.random.default_rng(1261)
    n = 300
    rows, inner, cols = (rng.integers(0, 5, n) for _ in range(3))
    a_start = np.concatenate([[0], np.cumsum(rows * inner)[:-1]])
    b_start = np.concatenate([[0], np.cumsum(inner * cols)[:-1]])

    def random(size, dtype):
        values = rng.integers(-2, 3, size) + 1j * rng.integers(-2, 3, size)
        if np.dtype(dtype).kind != "c":
            values = values.real
        return values.astype(dtype)

    a_data = random(int((rows * inner).sum()), left_dtype)
    b_data = random(int((inner * cols).sum()), right_dtype)
    out_size = rows * cols
    out_start = np.concatenate([[0], np.cumsum(out_size)[:-1]])
    dtype = np.result_type(a_data.dtype, b_data.dtype)

    grouped = np.zeros(int(out_size.sum()), dtype)
    matmul._matmul_by_shape(
        a_data, a_start, b_data, b_start, rows, inner, cols, out_start, grouped, np
    )
    elementwise = np.zeros_like(grouped)
    matmul._matmul_elementwise_any_dtype(
        a_data,
        a_start,
        b_data,
        b_start,
        rows,
        inner,
        cols,
        out_start,
        elementwise,
        np,
        _run_on_host,
    )
    np.testing.assert_array_equal(elementwise, grouped)
    # and both agree with NumPy, matrix by matrix
    for e in range(n):
        i, j, k = rows[e], inner[e], cols[e]
        left = a_data[a_start[e] : a_start[e] + i * j].reshape(i, j)
        right = b_data[b_start[e] : b_start[e] + j * k].reshape(j, k)
        np.testing.assert_array_equal(
            grouped[out_start[e] : out_start[e] + i * k].reshape(i, k), left @ right
        )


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
        ((6, 5, 2, 3), (5, 3, 4)),
        ((3,), (5, 3, 4)),
        ((5, 2, 3), (3,)),
    ],
)
@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.bool_])
@pytest.mark.parametrize("ragged", ["neither", "left", "right", "both"])
def test_typetracer_matches_eager(left_shape, right_shape, dtype, ragged):
    left = np.ones(left_shape, dtype=dtype)
    right = np.ones(right_shape, dtype=dtype)
    a = ak.Array(left.tolist() if ragged in ("left", "both") else left)
    b = ak.Array(right.tolist() if ragged in ("right", "both") else right)
    eager = a @ b
    lazy = ak.to_backend(a, "typetracer") @ ak.to_backend(b, "typetracer")
    if isinstance(eager, ak.Array):
        assert lazy.layout.form == eager.layout.form
    else:
        assert lazy.dtype == np.asarray(eager).dtype


def test_named_axes_are_dropped():
    a = ak.with_named_axis(ak.Array(np.ones((5, 2, 3))), ("batch", "row", "col"))
    result = a @ ak.Array(np.ones(3))
    assert ak.to_list(result) == np.full((5, 2), 3.0).tolist()
    assert result.named_axis == {}
    assert ak.sum(result, axis=1).to_list() == [6.0] * 5


def test_variable_length_batch_of_length_one_does_not_stretch():
    # As in other Awkward broadcasting, a variable-length dimension of length
    # 1 is not stretched to match another length; a regular one is.
    left = np.ones((6, 1, 2, 3))
    right = np.ones((5, 3, 4))
    with pytest.raises(ValueError, match="batch dimensions must broadcast"):
        ak.Array(left.tolist()) @ ak.Array(right.tolist())
    stretched = ak.to_regular(ak.Array(left.tolist()), axis=1) @ ak.Array(
        right.tolist()
    )
    assert stretched.to_list() == (left @ right).tolist()


def test_record_operand_is_not_handled():
    record = ak.Record({"x": 1.0})
    with pytest.raises((NotImplementedError, TypeError)):
        np.matmul(record, ak.Array([1.0]))


def test_empty_vectors():
    assert ak.Array([]) @ ak.Array([]) == 0
    with pytest.raises(ValueError):
        ak.Array([]) @ ak.Array([1.0])


def test_typetracer_unknown_lengths():
    a = ak.Array(ak.Array(np.ones((5, 2, 3))).layout.to_typetracer(forget_length=True))
    b = ak.Array(np.ones((3, 4)), backend="typetracer")
    result = a @ b
    assert result.layout.length is ak._nplikes.shape.unknown_length
    assert result.layout.data.shape[1:] == (2, 4)
    # a length-1 batch dimension on both sides stays 1
    c = ak.Array(np.ones((1, 2, 3)), backend="typetracer")
    d = ak.Array(np.ones((1, 3, 4)), backend="typetracer")
    assert (c @ d).layout.data.shape == (1, 2, 4)


def test_ragged_with_multidimensional_numpy_parts():
    # a NumPy batch of matrices against a ragged batch, and ragged lists of
    # NumPy rows: both reach the grouped path as NumpyArrays
    regular = ak.Array(np.ones((2, 2, 2)))
    ragged = ak.Array([[[1, 2], [3, 4]], [[5, 6]]])
    assert (ragged @ regular).to_list() == [[[3, 3], [7, 7]], [[11, 11]]]
    rows = ak.unflatten(np.arange(10.0).reshape(5, 2), [2, 3])
    assert (rows @ regular).to_list() == [
        [[1, 1], [5, 5]],
        [[9, 9], [13, 13], [17, 17]],
    ]


def test_batch_of_empty_matrices():
    # two matrices with no rows: nothing to compute
    no_rows = ak.unflatten(ak.Array([[1.0]])[:0], [0, 0])
    assert str(no_rows.type) == "2 * var * var * float64"
    result = no_rows @ ak.Array([[[1.0]], [[2.0]]])
    assert result.to_list() == [[], []]


def test_elementwise_with_no_output():
    from awkward._connect import matmul

    empty = np.zeros(0, dtype=np.int64)
    out = np.zeros(0)
    matmul._matmul_elementwise(
        np.zeros(0),
        empty,
        np.zeros(0),
        empty,
        empty,
        empty,
        empty,
        empty,
        out,
        np,
        _run_on_host,
    )
    assert len(out) == 0


def test_cuda_compute_not_available_without_cupy():
    from awkward._connect import matmul

    assert isinstance(matmul._cuda_compute_available(), bool)
