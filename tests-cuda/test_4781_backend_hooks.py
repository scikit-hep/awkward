# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("nondefault_stream", [False, True])
def test_backend_hooks_keep_public_results(nondefault_stream):
    stream = (
        cp.cuda.Stream(non_blocking=True) if nondefault_stream else cp.cuda.Stream.null
    )
    with stream:
        array = ak.to_backend(ak.Array([[1, 2], [3, 4]]), "cuda")
        regular = ak.to_regular(array, axis=1)
        assert ak.to_list(regular) == [[1, 2], [3, 4]]
        assert ak.to_list(ak.sum(regular, axis=-1)) == [3, 7]
        np.testing.assert_allclose(ak.to_list(ak.var(regular, axis=-1)), [0.25, 0.25])
        missing = ak.to_backend(ak.Array([[1, None, 2], [], [None, 3]]), "cuda")
        assert ak.to_list(ak.drop_none(missing, axis=1)) == [[1, 2], [], [3]]
        mask = ak.to_backend(ak.Array([[True, False], [False, True]]), "cuda")
        assert ak.to_list(array[mask]) == [[1], [4]]
        inner = ak.contents.IndexedArray(
            ak.index.Index64(np.array([2, 0, 1])), ak.Array([10, 20, 30]).layout
        )
        inner = ak.to_backend(inner, "cuda", highlevel=False)
        result = ak.contents.IndexedArray.simplified(
            ak.index.Index64(cp.asarray([1, 0], dtype=cp.int64)), inner
        )
        assert ak.to_list(result) == [10, 30]
        union = ak.contents.UnionArray(
            ak.index.Index8(np.array([0, 1, 0], dtype=np.int8)),
            ak.index.Index64(np.array([0, 0, 1], dtype=np.int64)),
            [ak.Array([[1, 2], []]).layout, ak.Array([["x"], ["y"]]).layout],
        )
        assert ak.to_list(ak.flatten(ak.to_backend(union, "cuda"), axis=1)) == [
            1,
            2,
            "x",
        ]
        assert type(ak.index.Index64(cp.asarray([7], dtype=cp.int64))[0]) is int


def test_invalid_simplification_retains_deferred_error():
    inner = ak.contents.IndexedArray(
        ak.index.Index64(np.array([0, 1])), ak.Array([10, 20]).layout
    )
    inner = ak.to_backend(inner, "cuda", highlevel=False)
    result = ak.contents.IndexedArray.simplified(
        ak.index.Index64(cp.asarray([99], dtype=cp.int64)), inner
    )
    # Access must keep reporting the invocation's failure, including after a drain.
    for _ in range(2):
        with pytest.raises((IndexError, ValueError), match="index out of range"):
            ak.to_list(result)
