# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

pytest.importorskip("cupy")


@pytest.mark.parametrize("binary", [False, True], ids=["utf8", "bytes"])
@pytest.mark.parametrize("axis", [-1, 0, None])
@pytest.mark.parametrize(
    "reducer",
    [
        ak.sum,
        ak.prod,
        ak.min,
        ak.max,
        ak.argmin,
        ak.argmax,
        ak.mean,
        ak.var,
        ak.std,
        ak.ptp,
        ak.nanmean,
        ak.nanvar,
        ak.nanstd,
    ],
)
def test_cuda_reject_numeric_string_reductions(binary, axis, reducer):
    array = ak.Array([b"abc", b"d"] if binary else ["é", "d"])
    array = ak.to_backend(array, "cuda")
    with pytest.raises(
        TypeError, match=r"cannot use reducer .* with string or bytestring values"
    ):
        reducer(array, axis=axis)


@pytest.mark.parametrize(
    "reducer",
    [ak.sum, ak.prod, ak.min, ak.max, ak.argmin, ak.argmax, ak.mean, ak.var, ak.std],
)
@pytest.mark.parametrize("axis", [-1, 0, None])
def test_cuda_explicit_numeric_bytes(reducer, axis):
    strings = ak.to_backend(ak.Array(["abc", "d"]), "cuda")
    numbers = ak.without_parameters(strings)
    expected = reducer(ak.Array([[97, 98, 99], [100]]), axis=axis)
    np.testing.assert_allclose(
        ak.to_list(reducer(numbers, axis=axis)), ak.to_list(expected)
    )
    assert numbers.layout.content.data.data.ptr == strings.layout.content.data.data.ptr
    assert strings.layout.content.data.flags.c_contiguous
