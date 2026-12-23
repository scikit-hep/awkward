import numpy as np
import pytest

import awkward as ak


def _virtual(layout):
    form, length, buffers = ak.to_buffers(ak.Array(layout))
    return ak.from_buffers(
        form, length, {k: (lambda v=v: v) for k, v in buffers.items()}
    )


def _unmasked(values, dtype):
    return ak.contents.UnmaskedArray(
        ak.contents.NumpyArray(np.array(values, dtype=dtype))
    )


DTYPES = [np.bool_, np.int8, np.uint8, np.int32, np.int64, np.uint64, np.float32]


@pytest.mark.parametrize("dtype", DTYPES)
def test_var_std_empty_axis_none(dtype):
    layout = _unmasked([], dtype)
    eager = ak.Array(layout)
    for func in (ak.var, ak.std):
        expected = func(eager, axis=None)
        result = func(_virtual(layout), axis=None)
        assert np.isnan(expected)
        assert np.isnan(result)


@pytest.mark.parametrize("dtype", DTYPES)
def test_var_std_empty_list_axis_none(dtype):
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 0], dtype=np.int64)),
        _unmasked([], dtype),
    )
    for func in (ak.var, ak.std):
        assert np.isnan(func(_virtual(layout), axis=None))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", [None, 0, -1])
def test_moment_2_flat(dtype, axis):
    layout = _unmasked([1, 0], dtype)
    expected = ak.moment(ak.Array(layout), 2, axis=axis)
    result = ak.moment(_virtual(layout), 2, axis=axis)
    assert result == pytest.approx(expected)
    assert result == pytest.approx(0.5)


@pytest.mark.parametrize("dtype", DTYPES)
def test_moment_2_list_axis_none(dtype):
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2], dtype=np.int64)),
        _unmasked([1, 0], dtype),
    )
    expected = ak.moment(ak.Array(layout), 2, axis=None)
    result = ak.moment(_virtual(layout), 2, axis=None)
    assert result == pytest.approx(expected)
    assert result == pytest.approx(0.5)


@pytest.mark.parametrize("dtype", DTYPES)
def test_moment_2_empty_axis_none(dtype):
    layout = _unmasked([], dtype)
    assert np.isnan(ak.moment(_virtual(layout), 2, axis=None))
