# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

import awkward as ak


@pytest.fixture(scope="function", autouse=True)
def cleanup_cuda():
    yield
    cp.cuda.Device().synchronize()


@pytest.mark.parametrize(
    "dtype", [np.int32, np.int64, np.float32, np.float64, np.complex128, np.bool_]
)
def test_ragged_batch(dtype):
    rng = np.random.default_rng(1261)
    n = 200
    rows, inner, cols = (rng.integers(1, 6, n) for _ in range(3))
    lefts = [
        rng.integers(0, 3, (i, j)).astype(dtype)
        for i, j in zip(rows, inner, strict=True)
    ]
    rights = [
        rng.integers(0, 3, (j, k)).astype(dtype)
        for j, k in zip(inner, cols, strict=True)
    ]
    a = ak.Array([x.tolist() for x in lefts])
    b = ak.Array([x.tolist() for x in rights])
    expected = (a @ b).to_list()

    result = ak.to_backend(a, "cuda") @ ak.to_backend(b, "cuda")
    assert ak.backend(result) == "cuda"
    # the inputs are small integers, so every dtype gives exact results
    assert ak.to_list(ak.to_backend(result, "cpu")) == expected


def test_regular():
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    b = np.arange(40, dtype=np.float64).reshape(2, 4, 5)
    result = ak.to_backend(ak.Array(a), "cuda") @ ak.to_backend(ak.Array(b), "cuda")
    assert ak.backend(result) == "cuda"
    np.testing.assert_allclose(ak.to_numpy(ak.to_backend(result, "cpu")), a @ b)


def test_vectors_and_batch_broadcasting():
    a = ak.Array([[[1, 2], [3, 4]], [[1, 2, 3]], []])
    b = ak.Array([[[1, 0], [0, 1]], [[1], [1], [1]], []])
    expected = (a @ b).to_list()
    result = ak.to_backend(a, "cuda") @ ak.to_backend(b, "cuda")
    assert ak.to_list(ak.to_backend(result, "cpu")) == expected

    v = ak.Array([[1, 2], [1, 2, 3], []])
    expected = (v[:, np.newaxis, :] @ b)[:, 0].to_list()
    vc, bc = ak.to_backend(v, "cuda"), ak.to_backend(b, "cuda")
    assert (
        ak.to_list(ak.to_backend((vc[:, np.newaxis, :] @ bc)[:, 0], "cpu")) == expected
    )
