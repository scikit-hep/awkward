# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.numpy import Numpy


@pytest.mark.parametrize("n", [10, 100000])
@pytest.mark.parametrize("reverse", [False, True])
def test_incompatible_regular_shapes_fail_before_expansion(monkeypatch, n, reverse):
    record = ak.zip({"a": np.ones((n, 3))}, depth_limit=1)
    left, right = record.a, np.ones(n)
    if reverse:
        left, right = right, left

    def forbidden(*args, **kwargs):
        raise AssertionError("shape mismatch must be checked before expansion")

    with monkeypatch.context() as patch:
        patch.setattr(ak.contents.RegularArray, "_carry", forbidden)
        patch.setattr(ak.contents.NumpyArray, "_carry", forbidden)
        patch.setattr(Numpy, "repeat", forbidden)
        with pytest.raises(
            ValueError, match=r"cannot broadcast RegularArray.*in multiply"
        ):
            left * right


@pytest.mark.parametrize("global_behavior", [False, True])
def test_unrelated_behavior_does_not_disable_preflight(monkeypatch, global_behavior):
    behavior = {"unrelated_3129": ak.Array}
    left = ak.Array(
        ak.from_numpy(np.ones((10, 3)), regulararray=True),
        behavior=None if global_behavior else behavior,
    )
    right = np.ones(10)

    def forbidden(*args, **kwargs):
        raise AssertionError("unrelated behavior must not disable preflight")

    with monkeypatch.context() as patch:
        if global_behavior:
            patch.setitem(ak.behavior, "unrelated_3129", ak.Array)
        patch.setattr(Numpy, "repeat", forbidden)
        with pytest.raises(ValueError, match="cannot broadcast RegularArray"):
            left * right


@pytest.mark.parametrize("shape", [(3,), (7, 1), (1, 3)])
def test_compatible_regular_shapes(shape):
    left = np.arange(21).reshape(7, 3)
    right = np.ones(shape)
    # Force regular structural broadcasting, rather than NumPy's direct path.
    array = ak.from_numpy(left, regulararray=True)
    np.testing.assert_array_equal(ak.to_numpy(array * right), left * right)


def test_ragged_broadcasting_unchanged():
    array = ak.Array([[1, 2], [], [3]])
    assert (array * np.array([2, 3, 4])).to_list() == [[2, 4], [], [12]]


def test_zero_size_broadcasting_unchanged():
    array = ak.from_numpy(np.empty((0, 3)), regulararray=True)
    result = array * np.ones((1, 3))
    assert result.to_list() == []
    assert result.layout.form == array.layout.form


def test_typetracer_known_conflict_and_unknown_dimension():
    array = ak.from_numpy(np.ones((10, 3)), regulararray=True)
    other = ak.Array(np.ones(10))
    with pytest.raises(ValueError, match="cannot broadcast RegularArray"):
        ak.Array(array.layout.to_typetracer()) * ak.Array(other.layout.to_typetracer())
    left = ak.Array(array.layout.to_typetracer(forget_length=True))
    right = ak.Array(other.layout.to_typetracer(forget_length=True))
    result = left * right
    assert result.layout.form == array.layout.form


def test_custom_ufunc_dispatch_precedes_shape_validation():
    def multiply(ufunc, method, inputs, kwargs):
        return ak.Array(np.full(len(inputs[0]), 42))

    behavior = {(np.multiply, "custom"): multiply}
    left = ak.with_parameter(
        ak.from_numpy(np.ones((10, 3)), regulararray=True),
        "__list__",
        "custom",
        behavior=behavior,
    )
    right = ak.with_parameter(
        ak.Array(np.ones(10)), "__list__", "custom", behavior=behavior
    )
    assert (left * right).to_list() == [42] * 10


def test_preflight_does_not_materialize_virtual_buffers():
    from awkward._broadcasting import _validate_regular_shapes
    from awkward._nplikes.shape import unknown_length
    from awkward._nplikes.virtual import VirtualNDArray

    def forbidden():
        raise AssertionError("shape validation must not materialize data")

    # Reading the inner shape of this buffer would call its generator.
    buffer = VirtualNDArray(
        Numpy.instance(), (unknown_length, 3), np.dtype(np.float64), forbidden
    )
    content = ak.contents.NumpyArray(buffer)
    _validate_regular_shapes([content, ak.to_layout(np.ones((3, 2)))], {})
    assert not buffer.is_materialized


def test_virtual_regular_shapes_fail_before_expansion(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("shape mismatch must be checked without data or expansion")

    form, length, buffers = ak.to_buffers(
        ak.from_numpy(np.ones((10, 3)), regulararray=True)
    )
    array = ak.from_buffers(form, length, dict.fromkeys(buffers, forbidden))

    with monkeypatch.context() as patch:
        patch.setattr(Numpy, "repeat", forbidden)
        with pytest.raises(ValueError, match="cannot broadcast RegularArray"):
            array * np.ones(10)
