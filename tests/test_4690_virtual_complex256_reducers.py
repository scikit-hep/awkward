# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

extended = [
    dtype
    for dtype in (np.longdouble, np.clongdouble)
    if np.dtype(dtype).itemsize > (8 if np.dtype(dtype).kind == "f" else 16)
]

pytestmark = pytest.mark.skipif(
    not extended, reason="no extended-precision dtype on this platform"
)


def virtualize(array):
    form, length, container = ak.to_buffers(array)
    return ak.from_buffers(
        form, length, {k: (lambda v=v: v) for k, v in container.items()}
    )


@pytest.mark.parametrize("dtype", extended)
@pytest.mark.parametrize("function", [ak.argmin, ak.argmax])
@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize(
    "values", [[1 + 2j, 3, 2], [3, float("nan"), 1, 3], []], ids=["a", "nan", "empty"]
)
def test_arg_reducers_flat(dtype, function, axis, values):
    data = np.array(values, dtype=np.clongdouble)
    if np.dtype(dtype).kind == "f":
        data = data.real.astype(dtype)
    array = ak.Array(data)
    expected = function(array, axis=axis)
    result = function(virtualize(array), axis=axis)
    assert ak.to_list(result) == ak.to_list(expected)


@pytest.mark.parametrize("dtype", extended)
@pytest.mark.parametrize("function", [ak.argmin, ak.argmax, ak.min, ak.max, ak.ptp])
@pytest.mark.parametrize("axis", [None, 1, -1])
def test_reducers_ragged(dtype, function, axis):
    data = np.array([1 + 2j, 3, 2, 5, 4], dtype=np.clongdouble)
    if np.dtype(dtype).kind == "f":
        data = data.real.astype(dtype)
    array = ak.unflatten(ak.Array(data), [2, 0, 1, 2])
    expected = function(array, axis=axis)
    result = function(virtualize(array), axis=axis)
    assert ak.to_list(result) == ak.to_list(expected)
    if axis is not None:
        assert result.layout.form == expected.layout.form


def test_issue_example():
    array = ak.Array(np.array([1 + 2j, 3, 2], dtype=np.clongdouble))
    if np.dtype(np.clongdouble).itemsize <= 16:
        pytest.skip("no complex256 on this platform")
    assert ak.argmax(virtualize(array)) == 1
    assert ak.argmin(virtualize(array)) == 0
    ragged = ak.unflatten(virtualize(array), [2, 1])
    assert ak.to_list(ak.max(ragged, axis=1)) == [3, 2]
    assert ak.to_list(ak.min(ragged, axis=1)) == [1 + 2j, 2]
